//! The headline scheduling test (CLAUDE.md §2.4, §7): random operation sequences over several
//! tenants and priorities, driven through the **public API only**, asserting after every step:
//! (a) batch purity — every emitted batch is single-tenant; (b) no-starvation — a tenant with
//! runnable work waits at most `N = (LEVELS-1)*stride + 2T` rounds; (c) priority modulo aging —
//! the chosen tenant's effective priority dominates, and within the batch the dropped requests
//! are the lowest priority; (d) state-machine conservation; (e) batch validity. Plus a focused
//! worst-case flood test and a determinism check.

use std::collections::BTreeSet;

use crucible_scheduler::{
    Priority, RequestId, RequestState, Scheduler, SchedulerConfig, SchedulerError,
};
use crucible_tenant::{TenantId, TenantRegistry};

use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

const NT: usize = 4;
const MAX_BATCH: usize = 3;

/// The no-starvation upper bound for a given aging stride: `(LEVELS-1)*stride + 2T`, `T ≤ NT`.
/// The measured worst case across random sequences is ~7 for `T = NT = 4` at stride 1 (finish/
/// cancel/refill scenarios push above the simple 1-vs-3 flood's 4), so this leaves a small,
/// non-flaky margin while still failing on any unbounded (regression) starvation.
fn bound(stride: u64) -> u64 {
    (Priority::LEVELS - 1) * stride + 2 * NT as u64
}

#[derive(Debug, Clone)]
enum Op {
    Submit { tenant: usize, prio: Priority },
    NextBatch,
    Advance(usize),
    Finish(usize),
    Cancel(usize),
}

fn op_strategy() -> impl Strategy<Value = Op> {
    let prio = prop_oneof![
        Just(Priority::Low),
        Just(Priority::Normal),
        Just(Priority::High),
    ];
    prop_oneof![
        3 => (0..NT, prio).prop_map(|(tenant, prio)| Op::Submit { tenant, prio }),
        4 => Just(Op::NextBatch),
        1 => (0..256usize).prop_map(Op::Advance),
        1 => (0..256usize).prop_map(Op::Finish),
        1 => (0..256usize).prop_map(Op::Cancel),
    ]
}

fn effective(base: u64, wait: u64, stride: u64) -> u64 {
    base.saturating_add(wait / stride)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Invariants hold for any aging stride (so the `wait / stride` aging term is exercised).
    #[test]
    fn scheduling_invariants(
        stride in 1u64..=3,
        steps in prop::collection::vec(op_strategy(), 0..300),
    ) {
        let limit = bound(stride);
        let mut reg = TenantRegistry::new([0xC3u8; 32]);
        let tids: Vec<TenantId> = (0..NT).map(|_| reg.register().id()).collect();
        let mut s = Scheduler::new(SchedulerConfig::new(MAX_BATCH).with_aging_stride(stride)).unwrap();

        // Harness mirrors of liveness/identity (NOT a reimplementation of the policy).
        let mut tenant_of: std::collections::BTreeMap<RequestId, usize> = std::collections::BTreeMap::new();
        let mut prio_of: std::collections::BTreeMap<RequestId, Priority> = std::collections::BTreeMap::new();
        let mut live: Vec<RequestId> = Vec::new(); // exactly the runnable (Queued|Running) ids
        let mut waiting = [0u64; NT];

        for op in &steps {
            match op {
                Op::Submit { tenant, prio } => {
                    let rid = s.submit(tids[*tenant], *prio).unwrap();
                    tenant_of.insert(rid, *tenant);
                    prio_of.insert(rid, *prio);
                    live.push(rid);
                }
                Op::Advance(k) => {
                    if !live.is_empty() {
                        let target = live[*k % live.len()];
                        let pre = s.state_of(target);
                        let res = s.advance(target);
                        match pre {
                            Some(RequestState::Running) => prop_assert!(res.is_ok()),
                            Some(RequestState::Queued) => {
                                prop_assert!(matches!(res, Err(SchedulerError::NotRunning(_))));
                            }
                            _ => return Err(TestCaseError::fail("live id was terminal")),
                        }
                    }
                }
                Op::Finish(k) => {
                    if !live.is_empty() {
                        let target = live[*k % live.len()];
                        let pre = s.state_of(target);
                        let res = s.finish(target);
                        match pre {
                            Some(RequestState::Running) => {
                                prop_assert!(res.is_ok());
                                prop_assert_eq!(s.state_of(target), Some(RequestState::Finished));
                                live.retain(|r| *r != target);
                            }
                            Some(RequestState::Queued) => {
                                prop_assert!(matches!(res, Err(SchedulerError::NotRunning(_))));
                            }
                            _ => return Err(TestCaseError::fail("live id was terminal")),
                        }
                    }
                }
                Op::Cancel(k) => {
                    if !live.is_empty() {
                        let target = live[*k % live.len()];
                        let res = s.cancel(target);
                        prop_assert!(res.is_ok());
                        prop_assert_eq!(s.state_of(target), Some(RequestState::Cancelled));
                        live.retain(|r| *r != target);
                    }
                }
                Op::NextBatch => {
                    // Capture pre-selection state for the priority/fairness checks.
                    let pre_wait: Vec<u64> = tids.iter().map(|t| s.wait_rounds(*t).unwrap_or(0)).collect();
                    let mut pre_base = [0u64; NT];
                    let mut pre_runnable = [0usize; NT];
                    for &rid in &live {
                        let ti = tenant_of[&rid];
                        pre_runnable[ti] += 1;
                        pre_base[ti] = pre_base[ti].max(prio_of[&rid].rank());
                    }
                    let pre_live: BTreeSet<RequestId> = live.iter().copied().collect();

                    let batch = s.next_batch();

                    // next_batch returns Some iff something is runnable.
                    prop_assert_eq!(batch.is_some(), !live.is_empty());

                    if let Some(batch) = batch {
                        let c = tids.iter().position(|t| *t == batch.tenant)
                            .ok_or_else(|| TestCaseError::fail("batch tenant is unknown"))?;

                        // (a) purity + (e) validity.
                        prop_assert!(!batch.requests.is_empty());
                        prop_assert!(batch.requests.len() <= MAX_BATCH);
                        let uniq: BTreeSet<RequestId> = batch.requests.iter().copied().collect();
                        prop_assert_eq!(uniq.len(), batch.requests.len(), "duplicate in batch");
                        for r in &batch.requests {
                            prop_assert_eq!(tenant_of[r], c, "batch is not single-tenant");
                            prop_assert!(pre_live.contains(r), "batch member was not runnable");
                            prop_assert_eq!(s.state_of(*r), Some(RequestState::Running));
                        }

                        // (c1) within-tenant priority: dropped same-tenant requests are lowest.
                        let min_in_batch = batch.requests.iter()
                            .map(|r| prio_of[r].rank()).min().unwrap_or(0);
                        let max_dropped = live.iter()
                            .filter(|r| tenant_of[r] == c && !uniq.contains(r))
                            .map(|r| prio_of[r].rank()).max();
                        if let Some(md) = max_dropped {
                            prop_assert!(min_in_batch >= md, "a higher-priority request was dropped");
                        }

                        // (c2) across-tenant: chosen tenant's effective priority dominates.
                        let eff_c = effective(pre_base[c], pre_wait[c], stride);
                        for i in 0..NT {
                            if pre_runnable[i] > 0 {
                                prop_assert!(eff_c >= effective(pre_base[i], pre_wait[i], stride),
                                    "chosen tenant did not have the max effective priority");
                            }
                        }

                        // (b) no-starvation: update per-tenant wait counters, assert the bound.
                        for i in 0..NT {
                            // Reset a tenant that was served this round or has no runnable work;
                            // otherwise it waited one more round — which must stay within bound.
                            if i == c || pre_runnable[i] == 0 {
                                waiting[i] = 0;
                            } else {
                                waiting[i] += 1;
                                prop_assert!(waiting[i] <= limit,
                                    "tenant {} starved {} rounds (> {})", i, waiting[i], limit);
                            }
                        }
                    }
                }
            }

            // (d) conservation, after every op: live is exactly the runnable set.
            let runnable_total: usize = tids.iter().map(|t| s.runnable_in(*t)).sum();
            prop_assert_eq!(runnable_total, live.len());
            prop_assert_eq!(s.queued_count() + s.running_count(), live.len());
        }
    }
}

/// The §7 worst case at every aging stride: one Low tenant kept runnable forever while every
/// other tenant floods `High`. Aging must keep the Low tenant's wait bounded — never starved.
#[test]
fn low_priority_tenant_is_never_starved() {
    for stride in 1u64..=3 {
        let mut reg = TenantRegistry::new([1u8; 32]);
        let tids: Vec<TenantId> = (0..NT).map(|_| reg.register().id()).collect();
        let mut s = Scheduler::new(SchedulerConfig::new(1).with_aging_stride(stride)).unwrap();
        s.submit(tids[0], Priority::Low).unwrap(); // one Low request, never finished

        let mut max_wait = 0u64;
        for _ in 0..500 {
            for t in &tids[1..] {
                s.submit(*t, Priority::High).unwrap();
            }
            max_wait = max_wait.max(s.wait_rounds(tids[0]).unwrap());
            s.next_batch().unwrap();
        }
        let limit = bound(stride);
        assert!(
            max_wait <= limit,
            "stride {stride}: Low tenant max wait {max_wait} exceeded bound {limit}"
        );
    }
}

/// Determinism: the same op sequence on two fresh schedulers yields identical batches (no
/// HashMap-iteration-order dependence — selection is over BTree-ordered state).
#[test]
fn scheduling_is_deterministic() {
    let mut reg = TenantRegistry::new([9u8; 32]);
    let tids: Vec<TenantId> = (0..3).map(|_| reg.register().id()).collect();
    let build = || {
        let mut s = Scheduler::new(SchedulerConfig::new(2)).unwrap();
        let prios = [Priority::Normal, Priority::High, Priority::Low];
        for round in 0..30usize {
            s.submit(tids[round % 3], prios[round % 3]).unwrap();
            let _ = s.next_batch();
        }
        // Collect the next 10 batches as the fingerprint.
        (0..10).map(|_| s.next_batch()).collect::<Vec<_>>()
    };
    assert_eq!(build(), build());
}
