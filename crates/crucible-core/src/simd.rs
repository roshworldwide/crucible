use crate::error::{CoreError, Result};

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
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
    }

    #[test]
    fn dot_empty_is_zero() {
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn dot_handles_non_multiple_of_four() {
        let a: Vec<f32> = (1..=7).map(|x| x as f32).collect();
        let b: Vec<f32> = (1..=7).map(|x| x as f32).collect();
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
