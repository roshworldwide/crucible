//! The multi-tenant, scheduler-driven engine.
//!
//! [`MultiTenantEngine`] wraps the single-sequence [`Engine`](crate::Engine) with the M8
//! [`Scheduler`] and a per-request slot table. Many requests from many tenants are submitted,
//! scheduled fairly, and advanced one token per scheduling round. Each request owns a **private**
//! [`KvCache`] and [`Sampler`], so a request's output is a function only of its own
//! `(prompt, params, seed)` — never of any other tenant's request, regardless of interleaving
//! (output non-interference, CLAUDE.md §2.4). Tenant isolation rests on three structural facts:
//! `submit` takes a `&Tenant` (a capability), the scheduler's `Batch` is single-tenant by
//! construction (no cross-tenant batching), and per-request caches/samplers are disjoint.
//!
//! Physical page-segregation of the KV via `crucible-cache` in the forward pass is the remaining
//! integration step (the model reads KV as a contiguous slice; the paged cache scatters it) — a
//! later milestone that does not change this API or guarantee.

use std::collections::BTreeMap;

use crucible_model::KvCache;
use crucible_sampler::Sampler;
use crucible_scheduler::{Priority, RequestId, Scheduler, SchedulerConfig};
use crucible_tenant::{Tenant, TenantId};
use crucible_tokenizer::Tokenizer;

use crate::error::{EngineError, Result};
use crate::params::{GenerateParams, Generation};
use crate::Engine;

/// The lifecycle phase of a request inside the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Still feeding prompt tokens through the model.
    Prefill,
    /// Autoregressively decoding.
    Decode,
    /// Finished; the [`Generation`] is in `result`.
    Done,
}

/// Per-request state. Each request owns its cache and sampler — the structural basis of
/// output non-interference.
struct RequestSlot {
    tenant: TenantId,
    params: GenerateParams,
    cache: KvCache,
    sampler: Sampler,
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    pos: usize,
    prefill_idx: usize,
    phase: Phase,
    last_logits: Vec<f32>,
    stopped_on_eos: bool,
    result: Option<Generation>,
}

/// What one [`MultiTenantEngine::step`] accomplished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// A batch ran this round (at least one request advanced).
    Ran,
    /// Nothing was runnable — the engine is idle (all requests finished or none submitted).
    Idle,
}

/// The scheduler action to apply to a request after advancing it one token.
enum SchedAction {
    /// Keep the request runnable.
    Advance,
    /// The request is complete.
    Finish,
    /// Leave the scheduler untouched (request already terminal).
    None,
}

/// A multi-tenant, scheduler-driven inference engine.
///
/// See the [module docs](self) for the isolation guarantee.
pub struct MultiTenantEngine {
    engine: Engine,
    scheduler: Scheduler,
    requests: BTreeMap<RequestId, RequestSlot>,
}

impl MultiTenantEngine {
    /// Builds a multi-tenant engine around `engine`, scheduled per `config`.
    ///
    /// # Errors
    /// [`EngineError::Scheduler`] if the scheduler config is invalid.
    pub fn new(engine: Engine, config: SchedulerConfig) -> Result<Self> {
        Ok(Self {
            engine,
            scheduler: Scheduler::new(config)?,
            requests: BTreeMap::new(),
        })
    }

    /// The underlying single-sequence engine (model + tokenizer).
    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Submits a generation request for `tenant` and returns its id. Encodes the prompt and
    /// registers the request with the scheduler; runs no compute (that is [`step`](Self::step)).
    ///
    /// # Errors
    /// [`EngineError::EmptyPrompt`] / [`EngineError::ContextExceeded`] (as for
    /// [`Engine::generate`](crate::Engine::generate)), or [`EngineError::Scheduler`].
    pub fn submit(
        &mut self,
        tenant: &Tenant,
        prompt: &str,
        params: &GenerateParams,
        priority: Priority,
    ) -> Result<RequestId> {
        let prompt_tokens = self
            .engine
            .tokenizer()
            .encode(prompt, params.add_bos, false);
        if prompt_tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        let ctx = self.engine.model().config().context_length;
        if prompt_tokens.len() >= ctx {
            return Err(EngineError::ContextExceeded {
                prompt_tokens: prompt_tokens.len(),
                context_length: ctx,
            });
        }
        let id = self.scheduler.submit(tenant.id(), priority)?;
        self.requests.insert(
            id,
            RequestSlot {
                tenant: tenant.id(),
                params: params.clone(),
                cache: self.engine.model().new_cache(),
                sampler: Sampler::new(params.seed),
                prompt_tokens,
                tokens: Vec::new(),
                pos: 0,
                prefill_idx: 0,
                phase: Phase::Prefill,
                last_logits: Vec::new(),
                stopped_on_eos: false,
                result: None,
            },
        );
        Ok(id)
    }

    /// Drives exactly one scheduling round: forms the next batch and advances each of its
    /// (single-tenant) requests one token. Returns [`StepOutcome::Idle`] when nothing is
    /// runnable, so [`run_to_completion`](Self::run_to_completion) terminates.
    ///
    /// # Errors
    /// A model/sampler/tokenizer error, or [`EngineError::Scheduler`].
    pub fn step(&mut self) -> Result<StepOutcome> {
        let Some(batch) = self.scheduler.next_batch() else {
            return Ok(StepOutcome::Idle);
        };
        // Every request in a batch belongs to one tenant (§2.4, scheduler invariant); each
        // forward below is a single sequence, so no cross-tenant attention can occur.
        for &id in &batch.requests {
            self.advance_request(id)?;
        }
        Ok(StepOutcome::Ran)
    }

    /// Runs scheduling rounds until the engine is idle (every submitted request finished).
    ///
    /// # Errors
    /// Propagates any [`step`](Self::step) error.
    pub fn run_to_completion(&mut self) -> Result<()> {
        while let StepOutcome::Ran = self.step()? {}
        Ok(())
    }

    /// Whether `id`'s request has finished and its result is ready to take.
    #[must_use]
    pub fn is_done(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .is_some_and(|s| s.phase == Phase::Done)
    }

    /// The tenant that owns `id`, if the request is still tracked.
    #[must_use]
    pub fn tenant_of(&self, id: RequestId) -> Option<TenantId> {
        self.requests.get(&id).map(|s| s.tenant)
    }

    /// Removes and returns a finished request's [`Generation`], or `None` if it is unknown or
    /// not yet done. The slot is dropped once taken.
    pub fn take_result(&mut self, id: RequestId) -> Option<Generation> {
        let slot = self.requests.get_mut(&id)?;
        if slot.phase != Phase::Done {
            return None;
        }
        let result = slot.result.take();
        self.requests.remove(&id);
        result
    }

    /// Cancels a request, dropping its slot. Idempotent with respect to an already-finished
    /// request (its scheduler entry is terminal; the slot is simply removed).
    ///
    /// # Errors
    /// [`EngineError::UnknownRequest`] if no such request is tracked.
    pub fn cancel(&mut self, id: RequestId) -> Result<()> {
        if !self.requests.contains_key(&id) {
            return Err(EngineError::UnknownRequest(id));
        }
        // Cancel in the scheduler if still live; a finished request is already terminal there.
        let _ = self.scheduler.cancel(id);
        self.requests.remove(&id);
        Ok(())
    }

    /// Submits one request, runs it to completion, and returns its result — the multi-tenant
    /// analogue of [`Engine::generate`](crate::Engine::generate), tenant-tagged and
    /// scheduler-routed. Produces the same output as `Engine::generate` for the same
    /// `(prompt, params)`.
    ///
    /// # Errors
    /// As for [`submit`](Self::submit) / [`step`](Self::step).
    pub fn generate_blocking(
        &mut self,
        tenant: &Tenant,
        prompt: &str,
        params: &GenerateParams,
    ) -> Result<Generation> {
        let id = self.submit(tenant, prompt, params, Priority::Normal)?;
        self.run_to_completion()?;
        self.take_result(id).ok_or(EngineError::UnknownRequest(id))
    }

    /// Advances one request by exactly one token (one prompt token while prefilling, or one
    /// decode step), then tells the scheduler whether it continues or finished.
    fn advance_request(&mut self, id: RequestId) -> Result<()> {
        let ctx = self.engine.model().config().context_length;
        let eos = self.engine.tokenizer().eos_id();

        let action = {
            let slot = self
                .requests
                .get_mut(&id)
                .ok_or(EngineError::UnknownRequest(id))?;
            match slot.phase {
                Phase::Done => SchedAction::None,
                Phase::Prefill => {
                    if let Some(&tok) = slot.prompt_tokens.get(slot.prefill_idx) {
                        let logits =
                            self.engine
                                .model()
                                .forward(tok as usize, slot.pos, &mut slot.cache)?;
                        slot.last_logits = logits;
                        slot.pos += 1;
                        slot.prefill_idx += 1;
                    }
                    if slot.prefill_idx >= slot.prompt_tokens.len() {
                        slot.phase = Phase::Decode;
                    }
                    SchedAction::Advance
                }
                Phase::Decode => {
                    if slot.tokens.len() >= slot.params.max_tokens || slot.pos >= ctx {
                        Self::finish_slot(slot, self.engine.tokenizer())?;
                        SchedAction::Finish
                    } else {
                        let logits = std::mem::take(&mut slot.last_logits);
                        let next = slot.sampler.sample(&logits, &slot.params.sampling)?;
                        if Some(next) == eos {
                            slot.stopped_on_eos = true;
                            Self::finish_slot(slot, self.engine.tokenizer())?;
                            SchedAction::Finish
                        } else {
                            slot.tokens.push(next);
                            let logits = self.engine.model().forward(
                                next as usize,
                                slot.pos,
                                &mut slot.cache,
                            )?;
                            slot.last_logits = logits;
                            slot.pos += 1;
                            SchedAction::Advance
                        }
                    }
                }
            }
        };

        match action {
            SchedAction::Advance => self.scheduler.advance(id)?,
            SchedAction::Finish => self.scheduler.finish(id)?,
            SchedAction::None => {}
        }
        Ok(())
    }

    /// Builds the request's [`Generation`] from its decoded tokens and marks it `Done`.
    fn finish_slot(slot: &mut RequestSlot, tokenizer: &Tokenizer) -> Result<()> {
        let text = tokenizer.decode(&slot.tokens)?;
        slot.result = Some(Generation {
            prompt_tokens: slot.prompt_tokens.len(),
            tokens: slot.tokens.clone(),
            text,
            stopped_on_eos: slot.stopped_on_eos,
        });
        slot.phase = Phase::Done;
        Ok(())
    }
}
