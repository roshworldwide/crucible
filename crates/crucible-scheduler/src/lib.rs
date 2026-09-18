mod config;
mod error;
mod request;
mod scheduler;

pub use config::SchedulerConfig;
pub use error::{Result, SchedulerError};
pub use request::{Priority, RequestId, RequestState};
pub use scheduler::{Batch, Scheduler};

pub const CRATE_NAME: &str = "crucible-scheduler";

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_tenant::{Tenant, TenantId, TenantRegistry};

    fn tenants(n: usize) -> Vec<Tenant> {
        let mut reg = TenantRegistry::new([0x5A; 32]);
        (0..n).map(|_| reg.register()).collect()
    }

    fn id(t: &Tenant) -> TenantId {
        t.id()
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[test]
    fn config_rejects_zero_geometry() {
        assert!(matches!(
            Scheduler::new(SchedulerConfig::new(0)),
            Err(SchedulerError::InvalidConfig(_))
        ));
        assert!(matches!(
            Scheduler::new(SchedulerConfig::new(4).with_aging_stride(0)),
            Err(SchedulerError::InvalidConfig(_))
        ));
    }

    #[test]
    fn empty_scheduler_yields_no_batch() {
        let mut s = Scheduler::new(SchedulerConfig::new(4)).unwrap();
        assert!(s.next_batch().is_none());
        assert_eq!(s.round(), 0);
    }

    #[test]
    fn batch_fills_to_max_in_priority_order() {
        let t = tenants(1);
        let mut s = Scheduler::new(SchedulerConfig::new(2)).unwrap();
        let _lo = s.submit(id(&t[0]), Priority::Low).unwrap();
        let hi = s.submit(id(&t[0]), Priority::High).unwrap();
        let norm = s.submit(id(&t[0]), Priority::Normal).unwrap();
        let batch = s.next_batch().unwrap();
        assert_eq!(batch.tenant, id(&t[0]));
        assert_eq!(batch.requests, vec![hi, norm]);
        assert_eq!(s.running_count(), 2);
        assert_eq!(s.queued_count(), 1);
    }

    #[test]
    fn single_tenant_batch_is_pure() {
        let t = tenants(2);
        let mut s = Scheduler::new(SchedulerConfig::new(8)).unwrap();
        for _ in 0..3 {
            s.submit(id(&t[0]), Priority::Normal).unwrap();
            s.submit(id(&t[1]), Priority::Normal).unwrap();
        }
        let batch = s.next_batch().unwrap();
        for r in &batch.requests {
            assert_eq!(s.state_of(*r), Some(RequestState::Running));
        }
        assert_eq!(batch.requests.len(), 3);
    }

    #[test]
    fn advance_finish_cancel_transitions() {
        let t = tenants(1);
        let mut s = Scheduler::new(SchedulerConfig::new(4)).unwrap();
        let a = s.submit(id(&t[0]), Priority::Normal).unwrap();
        let b = s.submit(id(&t[0]), Priority::Normal).unwrap();

        assert!(matches!(s.advance(a), Err(SchedulerError::NotRunning(_))));
        assert!(matches!(s.finish(a), Err(SchedulerError::NotRunning(_))));

        let _batch = s.next_batch().unwrap();
        assert_eq!(s.state_of(a), Some(RequestState::Running));
        assert!(s.advance(a).is_ok());
        s.finish(b).unwrap();
        assert_eq!(s.state_of(b), Some(RequestState::Finished));
        assert_eq!(s.runnable_in(id(&t[0])), 1);

        assert!(matches!(
            s.finish(b),
            Err(SchedulerError::AlreadyTerminal(_))
        ));
        s.cancel(a).unwrap();
        assert_eq!(s.state_of(a), Some(RequestState::Cancelled));
        assert!(matches!(
            s.cancel(a),
            Err(SchedulerError::AlreadyTerminal(_))
        ));
        assert!(s.next_batch().is_none());
    }

    #[test]
    fn cancel_works_from_queued() {
        let t = tenants(1);
        let mut s = Scheduler::new(SchedulerConfig::new(4)).unwrap();
        let a = s.submit(id(&t[0]), Priority::Normal).unwrap();
        s.cancel(a).unwrap();
        assert_eq!(s.state_of(a), Some(RequestState::Cancelled));
        assert_eq!(s.runnable_in(id(&t[0])), 0);
    }

    #[test]
    fn equal_priority_two_tenants_round_robin() {
        let t = tenants(2);
        let mut s = Scheduler::new(SchedulerConfig::new(4)).unwrap();
        for _ in 0..2 {
            s.submit(id(&t[0]), Priority::Normal).unwrap();
            s.submit(id(&t[1]), Priority::Normal).unwrap();
        }
        let first = s.next_batch().unwrap().tenant;
        let second = s.next_batch().unwrap().tenant;
        let third = s.next_batch().unwrap().tenant;
        assert_ne!(first, second);
        assert_eq!(first, third);
    }

    #[test]
    fn equal_priority_tenants_rotate_strictly() {
        for nt in [3usize, 4] {
            let t = tenants(nt);
            let mut s = Scheduler::new(SchedulerConfig::new(1)).unwrap();
            let mut served = Vec::new();
            for _ in 0..(nt * 4) {
                for ti in &t {
                    s.submit(id(ti), Priority::Normal).unwrap();
                }
                served.push(s.next_batch().unwrap().tenant);
            }
            for window in served.windows(nt) {
                let uniq: std::collections::BTreeSet<_> = window.iter().collect();
                assert_eq!(
                    uniq.len(),
                    nt,
                    "service is not a strict rotation: {served:?}"
                );
            }
        }
    }

    #[test]
    fn aging_stride_paces_overtaking() {
        let t = tenants(2);
        let mut s = Scheduler::new(SchedulerConfig::new(1).with_aging_stride(2)).unwrap();
        let (normal, high) = (id(&t[0]), id(&t[1]));
        s.submit(normal, Priority::Normal).unwrap();

        let mut served_normal_at = None;
        for round in 0..10u64 {
            s.submit(high, Priority::High).unwrap();
            if s.next_batch().unwrap().tenant == normal {
                served_normal_at = Some(round);
                break;
            }
        }
        assert_eq!(served_normal_at, Some(2));
    }

    #[test]
    fn high_priority_preempts_but_aging_prevents_starvation() {
        let t = tenants(2);
        let mut s = Scheduler::new(SchedulerConfig::new(1)).unwrap();
        let low_tenant = id(&t[0]);
        let high_tenant = id(&t[1]);
        s.submit(low_tenant, Priority::Normal).unwrap();

        let bound = (Priority::LEVELS - 1) + 2;
        let mut served_low_at = None;
        for round in 0..20u64 {
            s.submit(high_tenant, Priority::High).unwrap();
            let batch = s.next_batch().unwrap();
            if batch.tenant == low_tenant {
                served_low_at = Some(round);
                break;
            }
        }
        let served = served_low_at.expect("low-priority tenant was never served");
        assert!(
            served < bound,
            "low tenant served at round {served}, expected < {bound}"
        );
    }
}
