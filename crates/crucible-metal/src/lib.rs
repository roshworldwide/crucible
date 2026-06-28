// Permitted `unsafe` for Metal FFI (CLAUDE.md §2.3, §4), gated behind the `metal`
// feature. Every `unsafe` block must carry a `// SAFETY:` note and an entry in
// ARCHITECTURE.md. None used yet (Milestone 0).
#![allow(unsafe_code)]

//! Optional Metal GPU kernels for Apple Silicon (feature `metal`).
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities and the `unsafe` inventory.
//!
//! **Status:** Milestone 13 — an optional Metal `matmul_bt` GPU kernel (feature `metal`); the
//! default build is empty-but-valid (CPU SIMD in `crucible-core` is the fallback).

#[cfg(feature = "metal")]
mod error;
#[cfg(feature = "metal")]
mod matmul;

#[cfg(feature = "metal")]
pub use error::MetalError;
#[cfg(feature = "metal")]
pub use matmul::MetalContext;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-metal";

/// Whether the `metal` feature was compiled in. The engine uses this to decide
/// between the GPU path and the CPU SIMD fallback in crucible-core.
pub const METAL_ENABLED: bool = cfg!(feature = "metal");

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
