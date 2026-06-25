//! Hand-written SIMD primitives (CLAUDE.md §2.1: no BLAS).
//!
//! The workhorse is [`dot`]. On `aarch64` it uses a NEON kernel; on every other
//! architecture it falls back to the scalar reference. Both paths use a **single,
//! fixed-order accumulator**, so the result is deterministic across runs.
//!
//! ## Determinism & floating-point (CLAUDE.md §2.5)
//! The NEON path accumulates with `vfmaq_f32` (fused multiply-add: one rounding per
//! term) into one `float32x4_t`, then reduces the four lanes once. The scalar path
//! uses separate `*` then `+` (two roundings) in strict left-to-right order. These
//! can therefore differ by up to ~½ ULP per term — intentional and bounded. The
//! single accumulator (rather than several interleaved ones) fixes the reduction
//! tree; any future multi-accumulator optimization must re-pass the SIMD-vs-scalar
//! parity proptest before landing, because it changes the rounding.

use crate::error::{CoreError, Result};

/// Dot product of two `f32` slices: `Σ a[i] * b[i]`.
///
/// If the slices differ in length, the shorter length governs (extra trailing
/// elements of the longer slice are ignored). Use [`dot_checked`] to require equal
/// lengths. Never panics.
#[inline]
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `neon` is enabled by default on aarch64-apple-darwin (verified via
        // `rustc --print cfg`), so the NEON intrinsics in `dot_neon` are available.
        // `dot_neon` reads only `a` and `b`, which have equal length `n` here.
        unsafe { dot_neon(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_scalar(a, b)
    }
}

/// Length-checked [`dot`].
///
/// # Errors
/// [`CoreError::DimMismatch`] if `a.len() != b.len()`.
pub fn dot_checked(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(CoreError::DimMismatch {
            lhs: a.len(),
            rhs: b.len(),
            context: "dot: a vs b",
        });
    }
    Ok(dot(a, b))
}

/// Scalar reference dot product: strict left-to-right `mul` then `add`, no FMA.
///
/// This is the deterministic oracle the NEON path is parity-tested against and the
/// implementation used on non-`aarch64` targets. Compiled only where it is actually
/// used (tests on any arch, or the scalar fallback off `aarch64`) so it does not
/// trip `dead_code` in `aarch64` library builds.
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
#[must_use]
pub(crate) fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    a[..n]
        .iter()
        .zip(&b[..n])
        .fold(0.0f32, |acc, (x, y)| acc + x * y)
}

/// NEON dot product over equal-length slices: 4-lane FMA accumulation + in-order tail.
///
/// # Safety
/// Requires the `neon` target feature (guaranteed on aarch64-apple-darwin). Callers
/// must pass slices of equal length; only `a` and `b` are read, never written.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut acc = vdupq_n_f32(0.0);
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    for (ca, cb) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        // SAFETY: `chunks_exact(4)` yields slices of exactly 4 `f32`; `vld1q_f32`
        // reads exactly 4 contiguous `f32` from each pointer, so both loads are in
        // bounds. The slices are distinct borrows but reads do not alias-write.
        let va = vld1q_f32(ca.as_ptr());
        let vb = vld1q_f32(cb.as_ptr());
        acc = vfmaq_f32(acc, va, vb);
    }
    let mut sum = vaddvq_f32(acc);
    // Tail (< 4 elements), accumulated in the same left-to-right order as the scalar
    // reference's tail so the two implementations stay maximally close.
    sum += a_chunks
        .remainder()
        .iter()
        .zip(b_chunks.remainder())
        .fold(0.0f32, |acc, (x, y)| acc + x * y);
    sum
}

#[cfg(test)]
mod tests {
    use super::{dot, dot_checked, dot_scalar};

    #[test]
    fn dot_known_value() {
        // 1*4 + 2*5 + 3*6 = 32
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
    }

    #[test]
    fn dot_empty_is_zero() {
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn dot_handles_non_multiple_of_four() {
        // Length 7 exercises one 4-lane chunk + a 3-element tail.
        let a: Vec<f32> = (1..=7).map(|x| x as f32).collect();
        let b: Vec<f32> = (1..=7).map(|x| x as f32).collect();
        // Σ i^2 for i=1..=7 = 140
        assert_eq!(dot(&a, &b), 140.0);
        assert_eq!(dot(&a, &b), dot_scalar(&a, &b));
    }

    #[test]
    fn dot_uses_min_length() {
        assert_eq!(dot(&[1.0, 1.0, 1.0], &[2.0, 2.0]), 4.0);
    }

    #[test]
    fn dot_checked_requires_equal_length() {
        assert!(dot_checked(&[1.0], &[1.0]).is_ok());
        assert!(dot_checked(&[1.0, 2.0], &[1.0]).is_err());
    }
}
