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

// The GPU path needs both the `metal` feature AND a macOS target — the `metal` crate links
// Metal.framework (Apple-only), and its deps are macOS-target-scoped (see Cargo.toml). On any
// other target (e.g. a Linux `--all-features` CI build) these modules compile to nothing.
#[cfg(all(feature = "metal", target_os = "macos"))]
mod error;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod matmul;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use error::MetalError;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use matmul::MetalContext;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-metal";

/// Whether the GPU path is actually compiled in — the `metal` feature **and** a macOS target.
/// The engine uses this to decide between the GPU path and the CPU SIMD fallback in crucible-core
/// (it is `false` on a Linux `--features metal` build, where the kernel does not exist).
pub const METAL_ENABLED: bool = cfg!(all(feature = "metal", target_os = "macos"));

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
