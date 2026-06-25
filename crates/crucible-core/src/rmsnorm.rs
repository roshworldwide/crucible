//! Root-mean-square layer normalisation (CLAUDE.md §6):
//! `out[i] = x[i] / sqrt(mean(x²) + eps) * gain[i]`.
//!
//! The sum of squares is accumulated in a fixed left-to-right order (deterministic).
//! `eps` is supplied by the caller (model config — Llama/Mistral use `1e-5`/`1e-6`)
//! and must be `> 0` so a zero-variance (e.g. all-zero) input yields a finite result.

use crate::error::{CoreError, Result};

/// RMSNorm into a separate output buffer.
///
/// `gain` (the learned weight `g`) must match `x` in length, as must `out`.
///
/// Edge cases: empty input → no-op; all-zero input with `eps > 0` → all-zero output
/// (denominator `sqrt(eps)`, finite).
///
/// # Errors
/// [`CoreError::DimMismatch`] if `x.len() != gain.len()`; [`CoreError::LengthMismatch`]
/// if `out.len() != x.len()`.
pub fn rmsnorm(x: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    check_lengths(x, gain, out.len())?;
    if x.is_empty() {
        return Ok(());
    }
    let scale = inv_rms(x, eps);
    for ((o, &xi), &g) in out.iter_mut().zip(x).zip(gain) {
        *o = xi * scale * g;
    }
    Ok(())
}

/// In-place RMSNorm: `x[i] = x[i] / sqrt(mean(x²) + eps) * gain[i]`.
///
/// # Errors
/// [`CoreError::DimMismatch`] if `x.len() != gain.len()`.
pub fn rmsnorm_in_place(x: &mut [f32], gain: &[f32], eps: f32) -> Result<()> {
    if x.len() != gain.len() {
        return Err(CoreError::DimMismatch {
            lhs: x.len(),
            rhs: gain.len(),
            context: "rmsnorm: x vs gain",
        });
    }
    if x.is_empty() {
        return Ok(());
    }
    let scale = inv_rms(x, eps);
    for (xi, &g) in x.iter_mut().zip(gain) {
        *xi = *xi * scale * g;
    }
    Ok(())
}

/// `1 / sqrt(mean(x²) + eps)`, with a fixed-order sum of squares. `x` is non-empty.
fn inv_rms(x: &[f32], eps: f32) -> f32 {
    let sum_sq = x.iter().map(|v| v * v).sum::<f32>();
    let mean = sum_sq / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

fn check_lengths(x: &[f32], gain: &[f32], out_len: usize) -> Result<()> {
    if x.len() != gain.len() {
        return Err(CoreError::DimMismatch {
            lhs: x.len(),
            rhs: gain.len(),
            context: "rmsnorm: x vs gain",
        });
    }
    if out_len != x.len() {
        return Err(CoreError::LengthMismatch {
            expected: x.len(),
            actual: out_len,
            context: "rmsnorm: out",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{rmsnorm, rmsnorm_in_place};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5
    }

    #[test]
    fn known_values() {
        // x=[1,2,3,4], gain=1, eps=0: mean(x²)=7.5, scale=1/sqrt(7.5).
        let x = [1.0, 2.0, 3.0, 4.0];
        let gain = [1.0; 4];
        let mut out = [0.0; 4];
        rmsnorm(&x, &gain, 0.0, &mut out).unwrap();
        let s = 1.0 / 7.5f32.sqrt();
        assert!(approx(out[0], s));
        assert!(approx(out[3], 4.0 * s));
        // Output RMS is exactly 1 when eps=0.
        let ms = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!(approx(ms.sqrt(), 1.0));
    }

    #[test]
    fn gain_scales_output() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let g1 = [1.0; 4];
        let g2 = [2.0; 4];
        let (mut o1, mut o2) = ([0.0; 4], [0.0; 4]);
        rmsnorm(&x, &g1, 1e-6, &mut o1).unwrap();
        rmsnorm(&x, &g2, 1e-6, &mut o2).unwrap();
        for (a, b) in o1.iter().zip(&o2) {
            assert!(approx(2.0 * a, *b));
        }
    }

    #[test]
    fn zero_input_is_finite_zero() {
        let x = [0.0; 4];
        let gain = [1.0; 4];
        let mut out = [9.0; 4];
        rmsnorm(&x, &gain, 1e-5, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn in_place_matches_out_of_place() {
        let x = [0.5, -1.5, 2.0, -3.0, 4.0];
        let gain = [1.1, 0.9, 1.0, 1.2, 0.8];
        let mut a = x;
        let mut b = [0.0; 5];
        rmsnorm_in_place(&mut a, &gain, 1e-6).unwrap();
        rmsnorm(&x, &gain, 1e-6, &mut b).unwrap();
        for (p, q) in a.iter().zip(&b) {
            assert!(approx(*p, *q));
        }
    }

    #[test]
    fn rejects_mismatched_lengths() {
        assert!(rmsnorm(&[1.0, 2.0], &[1.0], 1e-6, &mut [0.0, 0.0]).is_err());
        assert!(rmsnorm(&[1.0, 2.0], &[1.0, 1.0], 1e-6, &mut [0.0]).is_err());
        assert!(rmsnorm_in_place(&mut [1.0], &[1.0, 1.0], 1e-6).is_err());
    }
}

#[cfg(test)]
mod proptests {
    use super::rmsnorm;
    use proptest::prelude::*;

    fn mean_sq(x: &[f32]) -> f32 {
        x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32
    }

    proptest! {
        /// With `gain = 1` and tiny `eps`, the output has unit RMS (away from zero,
        /// where `eps` would dominate).
        #[test]
        fn output_has_unit_rms(x in prop::collection::vec(-10.0f32..10.0, 1..64)) {
            prop_assume!(mean_sq(&x) > 1.0);
            let gain = vec![1.0f32; x.len()];
            let mut out = vec![0.0f32; x.len()];
            rmsnorm(&x, &gain, 1e-8, &mut out).unwrap();
            prop_assert!((mean_sq(&out).sqrt() - 1.0).abs() <= 1e-3);
        }

        /// RMSNorm normalises magnitude: scaling the input by `k > 0` leaves the
        /// (tiny-eps) output essentially unchanged.
        #[test]
        fn scale_invariant(
            x in prop::collection::vec(-10.0f32..10.0, 1..64),
            k in 0.25f32..4.0,
        ) {
            prop_assume!(mean_sq(&x) > 1.0);
            let gain = vec![1.0f32; x.len()];
            let xk: Vec<f32> = x.iter().map(|v| v * k).collect();
            let mut o1 = vec![0.0f32; x.len()];
            let mut o2 = vec![0.0f32; x.len()];
            rmsnorm(&x, &gain, 1e-8, &mut o1).unwrap();
            rmsnorm(&xk, &gain, 1e-8, &mut o2).unwrap();
            for (a, b) in o1.iter().zip(&o2) {
                prop_assert!((a - b).abs() <= 1e-3);
            }
        }

        #[test]
        fn finite_in_finite_out(
            x in prop::collection::vec(-100.0f32..100.0, 1..64),
            eps in 1e-6f32..1e-2,
        ) {
            let gain: Vec<f32> = x.iter().map(|v| 0.5 + (v.abs() % 1.5)).collect();
            let mut out = vec![0.0f32; x.len()];
            rmsnorm(&x, &gain, eps, &mut out).unwrap();
            prop_assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}
