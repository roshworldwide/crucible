use std::collections::BTreeMap;

use crucible_model::KvCache;
use crucible_sampler::Sampler;
use crucible_scheduler::{Priority, RequestId, Scheduler, SchedulerConfig};
use crucible_tenant::{Tenant, TenantId};
use crucible_tokenizer::Tokenizer;

use crate::error::{EngineError, Result};
use crate::params::{GenerateParams, Generation};
use crate::Engine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
    Done,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Ran,
    Idle,
}

enum SchedAction {
    Advance,
    Finish,
    None,
}

pub struct MultiTenantEngine {
    engine: Engine,
    scheduler: Scheduler,
    requests: BTreeMap<RequestId, RequestSlot>,
}

impl MultiTenantEngine {
    pub fn new(engine: Engine, config: SchedulerConfig) -> Result<Self> {
        Ok(Self {
            engine,
            scheduler: Scheduler::new(config)?,
            requests: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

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

    pub fn step(&mut self) -> Result<StepOutcome> {
        let Some(batch) = self.scheduler.next_batch() else {
            return Ok(StepOutcome::Idle);
        };
        for &id in &batch.requests {
            self.advance_request(id)?;
        }
        Ok(StepOutcome::Ran)
    }

    pub fn run_to_completion(&mut self) -> Result<()> {
        while let StepOutcome::Ran = self.step()? {}
        Ok(())
    }

    #[must_use]
    pub fn is_done(&self, id: RequestId) -> bool {
        self.requests
            .get(&id)
            .is_some_and(|s| s.phase == Phase::Done)
    }

    #[must_use]
    pub fn tenant_of(&self, id: RequestId) -> Option<TenantId> {
        self.requests.get(&id).map(|s| s.tenant)
    }

    pub fn take_result(&mut self, id: RequestId) -> Option<Generation> {
        let slot = self.requests.get_mut(&id)?;
        if slot.phase != Phase::Done {
            return None;
        }
        let result = slot.result.take();
        self.requests.remove(&id);
        result
    }

    pub fn cancel(&mut self, id: RequestId) -> Result<()> {
        if !self.requests.contains_key(&id) {
            return Err(EngineError::UnknownRequest(id));
        }
        let _ = self.scheduler.cancel(id);
        self.requests.remove(&id);
        Ok(())
    }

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
