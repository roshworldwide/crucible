//! The headline isolation test (CLAUDE.md §2.4, §7): random tenant-operation sequences,
//! driven through the **public API only** (so the test cannot cheat by touching physical
//! ids), checked against a pure shadow model and a tenant-identifying fingerprint scheme.
//!
//! After every step we assert: (a) tenant ranges are pairwise disjoint; (b) every owned
//! physical page lies in its owner's range and the owner count matches the page table;
//! (c) **non-interference** — a successful read returns zeros or the reading tenant's own
//! fingerprint, *never* another tenant's; (d) outcomes match the shadow (correctness across
//! eviction/free/realloc); (e) no read ever trips the tamper-evidence seal.

use std::collections::{HashMap, VecDeque};

use crucible_cache::{CacheConfig, CacheError, PagedKvCache};
use crucible_tenant::{Tenant, TenantRegistry};

use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

const NT: usize = 4; // tenants
const QUOTA: usize = 3; // pages per tenant
const LOGICALS: u64 = 6; // logical-id space (> quota ⇒ forces eviction)
const FPP: usize = 2; // floats per position
const PP: usize = 16; // positions per page (CacheConfig::new fixes this at 16)

/// A tenant-identifying fingerprint, exact in `f32` (all components keep the value < 2^24)
/// and `>= 1_000_000`, so 0.0 (an unwritten slot) is unambiguous.
fn fingerprint(t_idx: usize, logical: u64, pos: usize) -> f32 {
    ((t_idx as u32 + 1) * 1_000_000 + logical as u32 * 1_000 + pos as u32) as f32
}

/// Recovers the owning tenant index from a read value, or `None` for an unwritten (zero) slot.
fn tenant_of(v: f32) -> Option<usize> {
    if v == 0.0 {
        None
    } else {
        Some((v as u32 / 1_000_000 - 1) as usize)
    }
}

#[derive(Debug, Clone)]
enum Op {
    Alloc(u64),
    Write(u64, usize),
    Read(u64, usize),
    Free(u64),
}

/// A normalized operation outcome, compared between the real cache and the shadow.
#[derive(Debug, PartialEq, Eq)]
enum Out {
    AllocOk,
    QuotaExhausted,
    WriteOk,
    ReadOk(u32), // f32 bits of the (uniform) slot value
    UnknownPage,
    FreeOk,
}

/// Pure per-tenant shadow mirroring the cache's documented policy: per-tenant LRU + quota,
/// recency advanced by alloc and write (reads do not mutate).
#[derive(Clone)]
struct Shadow {
    live: HashMap<u64, Vec<Option<f32>>>, // logical -> per-position value (None = zeros)
    lru: VecDeque<u64>,                   // front = least recently used
}

impl Shadow {
    fn new() -> Self {
        Self {
            live: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    fn touch(&mut self, logical: u64) {
        if let Some(i) = self.lru.iter().position(|&l| l == logical) {
            self.lru.remove(i);
        }
        self.lru.push_back(logical);
    }

    fn alloc(&mut self, logical: u64) -> Out {
        if self.live.contains_key(&logical) {
            self.touch(logical);
            return Out::AllocOk;
        }
        if self.live.len() >= QUOTA {
            match self.lru.pop_front() {
                Some(victim) => {
                    self.live.remove(&victim);
                }
                None => return Out::QuotaExhausted, // quota == 0
            }
        }
        self.live.insert(logical, vec![None; PP]);
        self.lru.push_back(logical);
        Out::AllocOk
    }

    fn write(&mut self, logical: u64, pos: usize, v: f32) -> Out {
        if !self.live.contains_key(&logical) {
            return Out::UnknownPage;
        }
        if let Some(page) = self.live.get_mut(&logical) {
            if let Some(slot) = page.get_mut(pos) {
                *slot = Some(v);
            }
        }
        self.touch(logical);
        Out::WriteOk
    }

    fn read(&self, logical: u64, pos: usize) -> Out {
        match self.live.get(&logical).and_then(|page| page.get(pos)) {
            Some(slot) => Out::ReadOk(slot.unwrap_or(0.0).to_bits()),
            None => Out::UnknownPage,
        }
    }

    fn free(&mut self, logical: u64) -> Out {
        if self.live.remove(&logical).is_some() {
            if let Some(i) = self.lru.iter().position(|&l| l == logical) {
                self.lru.remove(i);
            }
            Out::FreeOk
        } else {
            Out::UnknownPage
        }
    }
}

/// Applies an op to the real cache, asserting non-interference on reads.
fn apply_cache(
    c: &mut PagedKvCache,
    t: &Tenant,
    t_idx: usize,
    op: &Op,
) -> Result<Out, TestCaseError> {
    Ok(match *op {
        Op::Alloc(l) => match c.alloc(t, l) {
            Ok(p) => {
                prop_assert!(
                    c.tenant_range(t.id()).is_some_and(|r| r.contains(&p)),
                    "alloc returned a physical page outside the tenant's range"
                );
                Out::AllocOk
            }
            Err(CacheError::QuotaExhausted) => Out::QuotaExhausted,
            Err(e) => {
                return Err(TestCaseError::fail(format!(
                    "unexpected alloc error: {e:?}"
                )))
            }
        },
        Op::Write(l, pos) => {
            let data = vec![fingerprint(t_idx, l, pos); FPP];
            match c.write_position(t, l, pos, &data) {
                Ok(()) => Out::WriteOk,
                Err(CacheError::UnknownPage { .. }) => Out::UnknownPage,
                Err(e) => {
                    return Err(TestCaseError::fail(format!(
                        "unexpected write error: {e:?}"
                    )))
                }
            }
        }
        Op::Read(l, pos) => {
            let mut out = vec![0.0f32; FPP];
            match c.read_position(t, l, pos, &mut out) {
                Ok(()) => {
                    let v = out[0];
                    for &x in &out {
                        prop_assert_eq!(x, v, "slot is not uniform");
                    }
                    // NON-INTERFERENCE: zeros, or this tenant's own fingerprint — never another's.
                    match tenant_of(v) {
                        None => prop_assert_eq!(v, 0.0),
                        Some(owner) => prop_assert_eq!(
                            owner,
                            t_idx,
                            "tenant {} read tenant {}'s data — isolation breach",
                            t_idx,
                            owner
                        ),
                    }
                    Out::ReadOk(v.to_bits())
                }
                Err(CacheError::UnknownPage { .. }) => Out::UnknownPage,
                Err(CacheError::TagMismatch) => {
                    return Err(TestCaseError::fail("seal fired on an untampered read"))
                }
                Err(e) => return Err(TestCaseError::fail(format!("unexpected read error: {e:?}"))),
            }
        }
        Op::Free(l) => match c.free(t, l) {
            Ok(()) => Out::FreeOk,
            Err(CacheError::UnknownPage { .. }) => Out::UnknownPage,
            Err(e) => return Err(TestCaseError::fail(format!("unexpected free error: {e:?}"))),
        },
    })
}

fn apply_shadow(sh: &mut Shadow, t_idx: usize, op: &Op) -> Out {
    match *op {
        Op::Alloc(l) => sh.alloc(l),
        Op::Write(l, pos) => sh.write(l, pos, fingerprint(t_idx, l, pos)),
        Op::Read(l, pos) => sh.read(l, pos),
        Op::Free(l) => sh.free(l),
    }
}

/// Structural invariants checked after every step.
fn check_invariants(c: &PagedKvCache, tenants: &[Tenant]) -> Result<(), TestCaseError> {
    // (a) ranges pairwise disjoint.
    for i in 0..tenants.len() {
        let ri = c.tenant_range(tenants[i].id());
        for tj in &tenants[i + 1..] {
            let rj = c.tenant_range(tj.id());
            let disjoint = match (&ri, &rj) {
                (Some(a), Some(b)) => a.end <= b.start || b.end <= a.start,
                _ => false,
            };
            prop_assert!(
                disjoint,
                "tenant ranges overlap or missing: {:?} vs {:?}",
                ri,
                rj
            );
        }
    }
    // (b) every owned page lies in its owner's range; owner count == allocated_pages.
    let mut owned = vec![0usize; tenants.len()];
    for p in 0..c.physical_pages() {
        if let Some(oid) = c.owner_of(p) {
            let idx = tenants.iter().position(|t| t.id() == oid);
            prop_assert!(idx.is_some(), "owner of page {} is not a known tenant", p);
            prop_assert!(
                c.tenant_range(oid).is_some_and(|r| r.contains(&p)),
                "owned page {} lies outside its owner's range",
                p
            );
            if let Some(i) = idx {
                owned[i] += 1;
            }
        }
    }
    for (i, t) in tenants.iter().enumerate() {
        prop_assert_eq!(
            owned[i],
            c.allocated_pages(t.id()),
            "owner-map count disagrees with the page table"
        );
    }
    Ok(())
}

fn op_strategy() -> impl Strategy<Value = (usize, Op)> {
    let op = prop_oneof![
        (0..LOGICALS).prop_map(Op::Alloc),
        (0..LOGICALS, 0..PP).prop_map(|(l, p)| Op::Write(l, p)),
        (0..LOGICALS, 0..PP).prop_map(|(l, p)| Op::Read(l, p)),
        (0..LOGICALS).prop_map(Op::Free),
    ];
    (0..NT, op)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    /// For any sequence of tenant operations, isolation and correctness hold at every step.
    #[test]
    fn isolation_invariant_holds(steps in prop::collection::vec(op_strategy(), 0..300)) {
        let mut reg = TenantRegistry::new([0xABu8; 32]);
        let tenants: Vec<Tenant> = (0..NT).map(|_| reg.register()).collect();
        let mut cache = PagedKvCache::new(CacheConfig::new(FPP, QUOTA)).unwrap();
        for t in &tenants {
            cache.add_tenant(t).unwrap();
        }
        let mut shadows: Vec<Shadow> = (0..NT).map(|_| Shadow::new()).collect();

        for (t_idx, op) in &steps {
            let co = apply_cache(&mut cache, &tenants[*t_idx], *t_idx, op)?;
            let so = apply_shadow(&mut shadows[*t_idx], *t_idx, op);
            prop_assert_eq!(co, so, "cache and shadow disagree on {:?} for tenant {}", op, t_idx);
            check_invariants(&cache, &tenants)?;
        }
    }
}

/// The §7 canonical "50 from A + 50 from B ⇒ zero cross-contamination", made explicit:
/// two tenants write distinct patterns to the same logical ids and each reads back only its
/// own, and the two never share a physical page.
#[test]
fn cross_tenant_no_contamination() {
    let mut reg = TenantRegistry::new([42u8; 32]);
    let (a, b) = (reg.register(), reg.register());
    let mut c = PagedKvCache::new(CacheConfig::new(2, 50)).unwrap();
    c.add_tenant(&a).unwrap();
    c.add_tenant(&b).unwrap();

    for l in 0..50u64 {
        c.alloc(&a, l).unwrap();
        c.write_position(&a, l, 0, &[100.0 + l as f32, 200.0 + l as f32])
            .unwrap();
        c.alloc(&b, l).unwrap();
        c.write_position(&b, l, 0, &[900.0 + l as f32, 800.0 + l as f32])
            .unwrap();
    }

    let mut out = [0.0; 2];
    for l in 0..50u64 {
        c.read_position(&a, l, 0, &mut out).unwrap();
        assert_eq!(out, [100.0 + l as f32, 200.0 + l as f32]);
        c.read_position(&b, l, 0, &mut out).unwrap();
        assert_eq!(out, [900.0 + l as f32, 800.0 + l as f32]);
        // A and B never share a physical frame for the same logical id.
        let pa = c.alloc(&a, l).unwrap();
        let pb = c.alloc(&b, l).unwrap();
        assert_ne!(pa, pb);
        assert_eq!(c.owner_of(pa), Some(a.id()));
        assert_eq!(c.owner_of(pb), Some(b.id()));
    }
}
