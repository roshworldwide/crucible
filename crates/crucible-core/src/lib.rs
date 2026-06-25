// Permitted `unsafe` for SIMD intrinsics (CLAUDE.md §2.3, §4). Every `unsafe`
// block must carry a `// SAFETY:` note and an entry in ARCHITECTURE.md.
// None used yet (Milestone 0).
#![allow(unsafe_code)]

//! Dtypes, tensors, hand-written SIMD math, GEMM, softmax, and FlashAttention tiling.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant,
//! air-gapped LLM runtime. See `CLAUDE.md` for the constitution and
//! `ARCHITECTURE.md` for component responsibilities and the `unsafe` inventory.
//!
//! **Status:** Milestone 1 — error types, an owned [`Tensor`], the SIMD [`dot`]
//! primitive, [`matmul`]/[`matmul_bt`], stable [`softmax_in_place`], and [`rmsnorm`]
//! are implemented. FlashAttention tiling is later work.

pub mod error;
pub mod gemm;
pub mod rmsnorm;
pub mod simd;
pub mod softmax;
pub mod tensor;

pub use error::{CoreError, Result};
pub use gemm::{matmul, matmul_bt};
pub use rmsnorm::{rmsnorm, rmsnorm_in_place};
pub use simd::{dot, dot_checked};
pub use softmax::{softmax_in_place, softmax_rows};
pub use tensor::Tensor;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-core";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
