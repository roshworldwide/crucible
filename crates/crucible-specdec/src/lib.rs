//! Speculative decoding: a small draft model proposes tokens that the main model
//! verifies, accepting a drafted token iff `rand() < min(1, p_main / p_draft)`
//! (lossless — CLAUDE.md §6).
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-specdec";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
