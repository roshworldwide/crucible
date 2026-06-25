//! Paged KV cache: page allocator, per-tenant page table, and LRU eviction within a
//! tenant's namespace.
//!
//! This crate, together with crucible-tenant, holds the isolation invariant
//! (CLAUDE.md §2.4): each tenant owns a disjoint range of physical page IDs and the
//! page table rejects any access outside the caller's range.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution, `ARCHITECTURE.md`
//! for component responsibilities, and `ISOLATION_MODEL.md` for the guarantee.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-cache";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
