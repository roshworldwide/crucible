use std::collections::{BTreeMap, BTreeSet};

use crucible_tenant::TenantId;

use crate::config::SchedulerConfig;
use crate::error::{Result, SchedulerError};
use crate::request::{Priority, RequestId, RequestState};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Batch {
    pub tenant: TenantId,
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
    runnable: BTreeSet<RequestId>,
    wait_anchor: u64,
}

pub struct Scheduler {
    config: SchedulerConfig,
    next_id: u64,
    round: u64,
    requests: BTreeMap<RequestId, RequestRecord>,
    tenants: BTreeMap<TenantId, TenantState>,
    last_batch: Vec<RequestId>,
}

impl Scheduler {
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

    #[must_use]
    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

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
        if ts.runnable.is_empty() {
            ts.wait_anchor = round;
        }
        ts.runnable.insert(id);
        self.next_id = next;
        Ok(id)
    }

    #[must_use]
    pub fn next_batch(&mut self) -> Option<Batch> {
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
            ts.wait_anchor = round.saturating_add(1);
        }
        self.last_batch.clone_from(&requests);
        self.round = round.saturating_add(1);

        Some(Batch {
            tenant: chosen,
            requests,
        })
    }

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

    pub fn finish(&mut self, req: RequestId) -> Result<()> {
        self.terminate(req, RequestState::Finished, true)
    }

    pub fn cancel(&mut self, req: RequestId) -> Result<()> {
        self.terminate(req, RequestState::Cancelled, false)
    }

    #[must_use]
    pub fn round(&self) -> u64 {
        self.round
    }

    #[must_use]
    pub fn queued_count(&self) -> usize {
        self.count_state(RequestState::Queued)
    }

    #[must_use]
    pub fn running_count(&self) -> usize {
        self.count_state(RequestState::Running)
    }

    #[must_use]
    pub fn state_of(&self, req: RequestId) -> Option<RequestState> {
        self.requests.get(&req).map(|r| r.state)
    }

    #[must_use]
    pub fn wait_rounds(&self, tenant: TenantId) -> Option<u64> {
        self.tenants
            .get(&tenant)
            .map(|ts| self.round.saturating_sub(ts.wait_anchor))
    }

    #[must_use]
    pub fn runnable_in(&self, tenant: TenantId) -> usize {
        self.tenants.get(&tenant).map_or(0, |ts| ts.runnable.len())
    }

    fn count_state(&self, state: RequestState) -> usize {
        self.requests.values().filter(|r| r.state == state).count()
    }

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
