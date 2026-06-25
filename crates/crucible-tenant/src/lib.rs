//! Tenant registry: 256-bit identities (ChaCha20 CSPRNG) and AES-256 page tags.
//!
//! With crucible-cache, this crate holds the isolation invariant (CLAUDE.md §2.4).
//! The page tag is the tamper-evidence seal, not the primary wall — the allocator
//! in crucible-cache is the wall.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution, `ARCHITECTURE.md`
//! for component responsibilities, and `ISOLATION_MODEL.md` for the guarantee.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-tenant";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
