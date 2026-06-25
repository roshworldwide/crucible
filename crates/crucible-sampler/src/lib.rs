//! Token sampling: greedy, temperature, top-K, top-P, and min-P, driven by an
//! explicitly seeded RNG so `(prompt, seed, params)` reproduces the same tokens.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-sampler";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
