//! Paged KV cache: page allocator, per-tenant page table, and LRU eviction within a
//! tenant's namespace.
//!
//! This crate, together with `crucible-tenant`, holds the isolation invariant
//! (CLAUDE.md §2.4): **each tenant owns a disjoint range of physical page IDs** and the
//! page table rejects any access outside the caller's range. No public method accepts a raw
//! physical id — that disjoint-range allocator is the *wall*; the AES-256 page tag is the
//! tamper-evidence *seal*. See [`PagedKvCache`].
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant, air-gapped LLM
//! runtime. See `CLAUDE.md` for the constitution, `ARCHITECTURE.md` for component
//! responsibilities, and `ISOLATION_MODEL.md` for the guarantee. No `unsafe`.
//!
//! **Status:** Milestone 7b — disjoint-range wall, per-tenant page table + LRU, AES-256 seal.

mod cache;
mod config;
mod error;

pub use cache::PagedKvCache;
pub use config::CacheConfig;
pub use error::{CacheError, Result};

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-cache";

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_tenant::{Tenant, TenantRegistry};

    fn tenant(seed: u8) -> Tenant {
        TenantRegistry::new([seed; 32]).register()
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[test]
    fn rejects_zero_geometry() {
        assert!(matches!(
            PagedKvCache::new(CacheConfig {
                page_positions: 0,
                floats_per_position: 4,
                pages_per_tenant: 2
            }),
            Err(CacheError::InvalidConfig(_))
        ));
        assert!(matches!(
            PagedKvCache::new(CacheConfig {
                page_positions: 16,
                floats_per_position: 0,
                pages_per_tenant: 2
            }),
            Err(CacheError::InvalidConfig(_))
        ));
    }

    #[test]
    fn floats_per_page_overflow_is_capacity_error() {
        let cfg = CacheConfig {
            page_positions: 16,
            floats_per_position: usize::MAX,
            pages_per_tenant: 1,
        };
        assert!(matches!(
            PagedKvCache::new(cfg),
            Err(CacheError::CapacityExhausted)
        ));
    }

    #[test]
    fn add_tenant_assigns_disjoint_ranges() {
        let mut c = PagedKvCache::new(CacheConfig::new(4, 3)).unwrap();
        let (a, b) = (tenant(1), tenant(2));
        c.add_tenant(&a).unwrap();
        c.add_tenant(&b).unwrap();
        let ra = c.tenant_range(a.id()).unwrap();
        let rb = c.tenant_range(b.id()).unwrap();
        assert_eq!(ra, 0..3);
        assert_eq!(rb, 3..6);
        assert!(ra.end <= rb.start || rb.end <= ra.start); // disjoint
                                                           // Re-adding the same tenant is rejected.
        assert!(matches!(
            c.add_tenant(&a),
            Err(CacheError::TenantAlreadyAdded)
        ));
    }

    #[test]
    fn add_tenant_storage_overflow_is_capacity_error() {
        let mut c = PagedKvCache::new(CacheConfig::new(4, usize::MAX)).unwrap();
        // end = usize::MAX fits, but end * floats_per_page (64) overflows.
        assert!(matches!(
            c.add_tenant(&tenant(1)),
            Err(CacheError::CapacityExhausted)
        ));
    }

    #[test]
    fn alloc_is_in_range_and_idempotent() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        let p = c.alloc(&t, 5).unwrap();
        assert!(c.tenant_range(t.id()).unwrap().contains(&p));
        assert_eq!(c.alloc(&t, 5).unwrap(), p); // idempotent
        assert_eq!(c.allocated_pages(t.id()), 1);
        assert_eq!(c.owner_of(p), Some(t.id()));
    }

    #[test]
    fn write_read_roundtrip() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        c.alloc(&t, 0).unwrap();
        c.write_position(&t, 0, 1, &[3.0, 4.0]).unwrap();
        let mut out = [0.0; 2];
        c.read_position(&t, 0, 1, &mut out).unwrap();
        assert_eq!(out, [3.0, 4.0]);
        // An allocated-but-unwritten position reads as zeros (its own zeroed page).
        c.read_position(&t, 0, 0, &mut out).unwrap();
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn position_and_length_errors() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        c.alloc(&t, 0).unwrap();
        assert!(matches!(
            c.write_position(&t, 0, 16, &[1.0, 2.0]),
            Err(CacheError::PositionOutOfRange { pos: 16, .. })
        ));
        assert!(matches!(
            c.write_position(&t, 0, 0, &[1.0]),
            Err(CacheError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        ));
    }

    #[test]
    fn free_unmaps_and_realloc_is_zeroed() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        c.alloc(&t, 0).unwrap();
        c.write_position(&t, 0, 0, &[1.0, 2.0]).unwrap();
        c.free(&t, 0).unwrap();
        let mut out = [9.0; 2];
        assert!(matches!(
            c.read_position(&t, 0, 0, &mut out),
            Err(CacheError::UnknownPage { logical: 0 })
        ));
        // Realloc the same logical page: it must come back zeroed, never stale.
        c.alloc(&t, 0).unwrap();
        c.read_position(&t, 0, 0, &mut out).unwrap();
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn lru_eviction_within_quota() {
        let mut c = PagedKvCache::new(CacheConfig::new(1, 2)).unwrap(); // quota = 2
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        c.alloc(&t, 0).unwrap();
        c.write_position(&t, 0, 0, &[10.0]).unwrap();
        c.alloc(&t, 1).unwrap();
        c.write_position(&t, 1, 0, &[11.0]).unwrap();
        // Quota full; allocating a third logical evicts the LRU (logical 0).
        c.alloc(&t, 2).unwrap();
        c.write_position(&t, 2, 0, &[12.0]).unwrap();
        let mut out = [0.0; 1];
        assert!(matches!(
            c.read_position(&t, 0, 0, &mut out),
            Err(CacheError::UnknownPage { logical: 0 })
        ));
        c.read_position(&t, 1, 0, &mut out).unwrap();
        assert_eq!(out, [11.0]);
        c.read_position(&t, 2, 0, &mut out).unwrap();
        assert_eq!(out, [12.0]);
        assert_eq!(c.allocated_pages(t.id()), 2);
    }

    #[test]
    fn zero_quota_exhausts() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 0)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        assert_eq!(c.tenant_range(t.id()).unwrap(), 0..0);
        assert!(matches!(c.alloc(&t, 0), Err(CacheError::QuotaExhausted)));
    }

    #[test]
    fn unknown_tenant_and_page() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 2)).unwrap();
        let t = tenant(1);
        // Not added yet.
        assert!(matches!(c.alloc(&t, 0), Err(CacheError::UnknownTenant)));
        c.add_tenant(&t).unwrap();
        let mut out = [0.0; 2];
        assert!(matches!(
            c.read_position(&t, 7, 0, &mut out),
            Err(CacheError::UnknownPage { logical: 7 })
        ));
    }

    #[test]
    fn remove_tenant_clears_ownership_but_reserves_range() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 3)).unwrap();
        let (a, b) = (tenant(1), tenant(2));
        c.add_tenant(&a).unwrap();
        c.add_tenant(&b).unwrap();
        let pa = c.alloc(&a, 0).unwrap();
        assert_eq!(c.owner_of(pa), Some(a.id()));
        assert!(c.remove_tenant(&a));
        assert_eq!(c.owner_of(pa), None);
        assert!(c.tenant_range(a.id()).is_none());
        // b's range is unchanged — a's range stays reserved (not reclaimed).
        assert_eq!(c.tenant_range(b.id()).unwrap(), 3..6);
        assert!(!c.remove_tenant(&a)); // already gone
    }

    #[test]
    fn removed_tenant_range_is_not_reclaimed_after_writes() {
        // §2.4 disjoint-range property after a *real* (written-to, then removed) tenant: the
        // physical range stays reserved, so a removed tenant's frames are never re-handed out.
        let mut c = PagedKvCache::new(CacheConfig::new(2, 3)).unwrap();
        let a = tenant(1);
        c.add_tenant(&a).unwrap(); // range 0..3
        let pa = c.alloc(&a, 0).unwrap();
        c.write_position(&a, 0, 0, &[7.0, 8.0]).unwrap();
        assert!(c.remove_tenant(&a));
        assert_eq!(c.owner_of(pa), None);
        // A new tenant gets a FRESH range above a's old one, which can never name pa.
        let b = tenant(2);
        c.add_tenant(&b).unwrap();
        assert_eq!(c.tenant_range(b.id()).unwrap(), 3..6);
        assert!(!c.tenant_range(b.id()).unwrap().contains(&pa));
    }

    #[test]
    fn seal_rejects_tampered_storage() {
        // The tamper-evidence seal must FIRE: corrupting a page's bytes (without re-tagging)
        // makes the recomputed tag mismatch the stored tag on read. Kills a "disable verify"
        // mutant, which the public-API tests cannot.
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        let p = c.alloc(&t, 0).unwrap();
        c.write_position(&t, 0, 0, &[1.0, 2.0]).unwrap();
        c.test_scribble_page(p, 9.0); // tamper with storage, leave the tag stale
        let mut out = [0.0; 2];
        assert!(matches!(
            c.read_position(&t, 0, 0, &mut out),
            Err(CacheError::TagMismatch)
        ));
    }

    #[test]
    fn seal_rejects_missing_tag() {
        let mut c = PagedKvCache::new(CacheConfig::new(2, 4)).unwrap();
        let t = tenant(1);
        c.add_tenant(&t).unwrap();
        let p = c.alloc(&t, 0).unwrap();
        c.test_drop_tag(t.id(), p);
        let mut out = [0.0; 2];
        assert!(matches!(
            c.read_position(&t, 0, 0, &mut out),
            Err(CacheError::TagMismatch)
        ));
    }

    #[test]
    fn wall_rejects_out_of_range_mapping() {
        // The wall's release-mode behavior (not just a debug assertion): a page-table entry
        // pointing outside the tenant's range is rejected with AccessDenied on every access.
        // Kills a "remove the range guard" mutant.
        let mut c = PagedKvCache::new(CacheConfig::new(2, 3)).unwrap();
        let (a, b) = (tenant(1), tenant(2));
        c.add_tenant(&a).unwrap(); // range 0..3
        c.add_tenant(&b).unwrap(); // range 3..6
                                   // Corrupt a's page table to point logical 0 at one of b's frames (physical 3).
        c.test_inject_mapping(a.id(), 0, 3);
        let mut out = [0.0; 2];
        assert!(matches!(
            c.read_position(&a, 0, 0, &mut out),
            Err(CacheError::AccessDenied)
        ));
        assert!(matches!(
            c.write_position(&a, 0, 0, &[1.0, 2.0]),
            Err(CacheError::AccessDenied)
        ));
        assert!(matches!(c.free(&a, 0), Err(CacheError::AccessDenied)));
    }
}
