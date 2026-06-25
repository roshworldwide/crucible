// Permitted `unsafe` for memory-mapped file access (CLAUDE.md §2.3, §4). Every
// `unsafe` block must carry a `// SAFETY:` note and an entry in ARCHITECTURE.md.
// None used yet (Milestone 0).
#![allow(unsafe_code)]

//! GGUF binary parser, mmap-based loader, and dequantization (Q4_K_M/Q8_0/FP16/FP32).
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities and the `unsafe` inventory.
//!
//! **Status:** Milestone 0 scaffold — module layout only, no functionality yet.

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-gguf";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
