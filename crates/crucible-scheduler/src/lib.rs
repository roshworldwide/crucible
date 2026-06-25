//! Within-tenant continuous batching, priority queues, and preemption.
//!
//! Requests from different tenants are never batched together in one attention
//! computation (CLAUDE.md §2.4); only within-tenant batching is allowed.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-scheduler";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
