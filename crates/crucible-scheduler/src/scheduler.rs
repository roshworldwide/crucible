//! The within-tenant batching scheduler with priority, preemption, and a provable
//! no-starvation bound.
//!
//! # Selection and fairness
//!
//! Each call to [`Scheduler::next_batch`] selects exactly **one** tenant and emits a batch of
//! up to `max_batch_size` of *its* runnable requests (highest priority first). "Preemption"
//! is not a special path: because only one tenant runs per round, choosing a different tenant
//! next round naturally returns the previous tenant's requests to `Queued`.
//!
//! A tenant's selection key is `(effective, wait, tenant_id)`, chosen as the maximum, where
//! `wait = round − wait_anchor` and `effective = base_priority + wait / aging_stride`
//! (`base_priority` = the max priority among the tenant's runnable requests). Priority is thus
//! **additive with wait**, never an absolute veto — so a flood of high-priority work can delay
//! but never starve lower-priority work.
//!
//! **No-starvation guarantee.** Any tenant that continuously holds runnable work is served
//! within a *finite, bounded* number of rounds. While a tenant waits, its `effective` rises by
//! 1 every `aging_stride` rounds without bound, while every repeatedly-served rival's `wait`
//! resets to 0 on each service (its `wait_anchor` jumps to `served_round + 1`, leaving it
//! strictly behind an equally-aged peer). So a waiter's `effective` eventually exceeds every
//! rival's and it is selected; no fixed-priority flood can defer it forever. The bound is
//! `O(T·L·s)` with `T` runnable tenants and `L = Priority::LEVELS` — the wait grows while at
//! most `T − 1` aging rivals can repeatedly out-rank the waiter, each only until its own
//! service resets it. The proptest (`tests/scheduling.rs`) enforces a concrete
//! `N = (L − 1)·s + 2T` upper bound across random op sequences; the worst-case flood test
//! measures the actual maximum wait. (The constant is an upper bound, not claimed tight.)

use std::collections::{BTreeMap, BTreeSet};

use crucible_tenant::TenantId;

use crate::config::SchedulerConfig;
use crate::error::{Result, SchedulerError};
use crate::request::{Priority, RequestId, RequestState};

/// A batch the scheduler has selected to run next. All requests belong to **exactly one**
/// tenant (CLAUDE.md §2.4) — `tenant` is chosen first and `requests` is drained only from it,
/// so a cross-tenant batch is unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    /// The single tenant all `requests` belong to.
    pub tenant: TenantId,
    /// The chosen request ids (length `1..=max_batch_size`), highest priority first.
    pub requests: Vec<RequestId>,
}

#[derive(Debug, Clone, Copy)]
struct RequestRecord {
    tenant: TenantId,
    priority: Priority,
    state: RequestState,
}

#[derive(Debug, Default)]
struct TenantState {
    /// Runnable (Queued or Running) requests of this tenant.
    runnable: BTreeSet<RequestId>,
    /// The round to measure waiting from. Set to the current round when the tenant (re)gains
    /// runnable work, and to `served_round + 1` when served — so a just-served tenant sits
    /// strictly behind an equally-aged peer, guaranteeing rotation under ties (no starvation).
    wait_anchor: u64,
}

/// A within-tenant continuous-batching scheduler with priority, preemption, and a provable
/// no-starvation bound (CLAUDE.md §2.4, §7). Standalone policy — it runs no forward pass.
pub struct Scheduler {
    config: SchedulerConfig,
    next_id: u64,
    round: u64,
    /// All requests ever submitted, keyed by id (terminal ones are retained for introspection).
    requests: BTreeMap<RequestId, RequestRecord>,
    /// Per-tenant fairness/queue state. `BTreeMap` for deterministic, order-stable selection.
    tenants: BTreeMap<TenantId, TenantState>,
    /// The ids emitted in the most recent batch (reset to `Queued` at the next selection).
    last_batch: Vec<RequestId>,
}

impl Scheduler {
    /// Creates an empty scheduler.
    ///
    /// # Errors
    /// [`SchedulerError::InvalidConfig`] if the config geometry is invalid.
    pub fn new(config: SchedulerConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            next_id: 0,
            round: 0,
            requests: BTreeMap::new(),
            tenants: BTreeMap::new(),
            last_batch: Vec::new(),
        })
    }

    /// The scheduler policy parameters.
    #[must_use]
    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    /// Admits a new request for `tenant` at `priority`, returning its id. It starts `Queued`.
    ///
    /// # Errors
    /// [`SchedulerError::CounterExhausted`] if the request-id space is exhausted.
    pub fn submit(&mut self, tenant: TenantId, priority: Priority) -> Result<RequestId> {
        let round = self.round;
        let id = RequestId::new(self.next_id);
        let next = self
            .next_id
            .checked_add(1)
            .ok_or(SchedulerError::CounterExhausted)?;
        self.requests.insert(
            id,
            RequestRecord {
                tenant,
                priority,
                state: RequestState::Queued,
            },
        );
        let ts = self.tenants.entry(tenant).or_default();
        // A tenant (re)gaining runnable work starts a fresh waiting window from this round.
        if ts.runnable.is_empty() {
            ts.wait_anchor = round;
        }
        ts.runnable.insert(id);
        self.next_id = next;
        Ok(id)
    }

    /// Forms the next batch: selects the single eligible tenant by `(effective, wait,
    /// tenant_id)` (the fairness rule documented on this module), marks up to `max_batch_size`
    /// of its requests `Running` (highest priority first) and all others `Queued`, records the
    /// tenant as served, and advances the round.
    ///
    /// Returns `None` — without advancing the round — iff no request is runnable. Infallible:
    /// selection over existing state cannot error.
    #[must_use]
    pub fn next_batch(&mut self) -> Option<Batch> {
        // Return the previous batch's still-running members to Queued (the rotate/preempt
        // transition). Terminal members (finished/cancelled meanwhile) are skipped.
        let prev = std::mem::take(&mut self.last_batch);
        for id in &prev {
            if let Some(r) = self.requests.get_mut(id) {
                if r.state == RequestState::Running {
                    r.state = RequestState::Queued;
                }
            }
        }

        let round = self.round;
        let stride = self.config.aging_stride;

        // Select the runnable tenant with the maximum (effective, wait, tenant_id).
        let mut best: Option<(u64, u64, TenantId)> = None;
        for (tid, ts) in &self.tenants {
            if ts.runnable.is_empty() {
                continue;
            }
            let base = self.max_priority_rank(ts);
            let wait = round.saturating_sub(ts.wait_anchor);
            let effective = base.saturating_add(wait / stride);
            let key = (effective, wait, *tid);
            if best.is_none_or(|b| key > b) {
                best = Some(key);
            }
        }
        let chosen = best?.2;

        // Form the batch from the chosen tenant's runnable set: priority desc, then id asc.
        let mut candidates: Vec<(Priority, RequestId)> = {
            let ts = self.tenants.get(&chosen)?;
            ts.runnable
                .iter()
                .filter_map(|id| self.requests.get(id).map(|r| (r.priority, *id)))
                .collect()
        };
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let requests: Vec<RequestId> = candidates
            .into_iter()
            .take(self.config.max_batch_size)
            .map(|(_, id)| id)
            .collect();

        for id in &requests {
            if let Some(r) = self.requests.get_mut(id) {
                r.state = RequestState::Running;
            }
        }
        if let Some(ts) = self.tenants.get_mut(&chosen) {
            // Anchor one past this round so a just-served tenant is strictly behind an
            // equally-aged peer next round (forces rotation, prevents tie-break starvation).
            ts.wait_anchor = round.saturating_add(1);
        }
        self.last_batch.clone_from(&requests);
        self.round = round.saturating_add(1);

        Some(Batch {
            tenant: chosen,
            requests,
        })
    }

    /// Engine callback: the request produced a token and remains runnable. A validated keep —
    /// the request stays `Running` and a candidate for the next batch.
    ///
    /// # Errors
    /// [`SchedulerError::UnknownRequest`], [`SchedulerError::NotRunning`] (the request was not
    /// handed out in a batch), or [`SchedulerError::AlreadyTerminal`].
    pub fn advance(&mut self, req: RequestId) -> Result<()> {
        let r = self
            .requests
            .get(&req)
            .ok_or(SchedulerError::UnknownRequest(req))?;
        match r.state {
            RequestState::Running => Ok(()),
            RequestState::Queued => Err(SchedulerError::NotRunning(req)),
            RequestState::Finished | RequestState::Cancelled => {
                Err(SchedulerError::AlreadyTerminal(req))
            }
        }
    }

    /// Engine callback: the request is complete (terminal `Finished`).
    ///
    /// # Errors
    /// [`SchedulerError::UnknownRequest`], [`SchedulerError::NotRunning`], or
    /// [`SchedulerError::AlreadyTerminal`].
    pub fn finish(&mut self, req: RequestId) -> Result<()> {
        self.terminate(req, RequestState::Finished, true)
    }

    /// Cancels a request from any live state (`Queued` or `Running`) to terminal `Cancelled`.
    ///
    /// # Errors
    /// [`SchedulerError::UnknownRequest`] or [`SchedulerError::AlreadyTerminal`].
    pub fn cancel(&mut self, req: RequestId) -> Result<()> {
        self.terminate(req, RequestState::Cancelled, false)
    }

    // --- introspection (read-only, for callers and tests) ---

    /// The current scheduling round.
    #[must_use]
    pub fn round(&self) -> u64 {
        self.round
    }

    /// The number of `Queued` requests across all tenants.
    #[must_use]
    pub fn queued_count(&self) -> usize {
        self.count_state(RequestState::Queued)
    }

    /// The number of `Running` requests across all tenants.
    #[must_use]
    pub fn running_count(&self) -> usize {
        self.count_state(RequestState::Running)
    }

    /// The lifecycle state of `req`, or `None` if it was never submitted.
    #[must_use]
    pub fn state_of(&self, req: RequestId) -> Option<RequestState> {
        self.requests.get(&req).map(|r| r.state)
    }

    /// The number of rounds `tenant` has been waiting (the `wait` used in selection: rounds
    /// since it was last served, or since it (re)gained runnable work). `None` if unknown.
    #[must_use]
    pub fn wait_rounds(&self, tenant: TenantId) -> Option<u64> {
        self.tenants
            .get(&tenant)
            .map(|ts| self.round.saturating_sub(ts.wait_anchor))
    }

    /// The number of runnable (`Queued` or `Running`) requests for `tenant`.
    #[must_use]
    pub fn runnable_in(&self, tenant: TenantId) -> usize {
        self.tenants.get(&tenant).map_or(0, |ts| ts.runnable.len())
    }

    // --- internals ---

    fn count_state(&self, state: RequestState) -> usize {
        self.requests.values().filter(|r| r.state == state).count()
    }

    /// The maximum priority rank among a tenant's runnable requests (0 if none).
    fn max_priority_rank(&self, ts: &TenantState) -> u64 {
        ts.runnable
            .iter()
            .filter_map(|id| self.requests.get(id))
            .map(|r| r.priority.rank())
            .max()
            .unwrap_or(0)
    }

    fn terminate(&mut self, req: RequestId, to: RequestState, require_running: bool) -> Result<()> {
        let r = self
            .requests
            .get(&req)
            .ok_or(SchedulerError::UnknownRequest(req))?;
        let tenant = match r.state {
            RequestState::Finished | RequestState::Cancelled => {
                return Err(SchedulerError::AlreadyTerminal(req))
            }
            RequestState::Queued if require_running => return Err(SchedulerError::NotRunning(req)),
            _ => r.tenant,
        };
        if let Some(rec) = self.requests.get_mut(&req) {
            rec.state = to;
        }
        if let Some(ts) = self.tenants.get_mut(&tenant) {
            ts.runnable.remove(&req);
        }
        Ok(())
    }
}
