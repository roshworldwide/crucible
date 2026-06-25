//! Numerically-stable softmax (CLAUDE.md §2.5: subtract the row max before `exp`).
//!
//! Inputs are expected to be finite or `-inf` (the latter is how attention masks an
//! position). `+inf` is **not** a supported input. The all-`-inf` case (e.g. a fully
//! masked row) is defined to produce a uniform distribution rather than `NaN`.

use crate::error::{CoreError, Result};

/// Stable softmax in place over `x`: subtract the max, exponentiate, normalise.
///
/// * empty slice → no-op.
/// * single element → `1.0`.
/// * all `-inf` → uniform `1/len` (the max-shift would otherwise give `0/0`).
///
/// Never panics.
pub fn softmax_in_place(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    // Row max via `fold` (not `max_by(...).unwrap()`, which §2.6 forbids). `f32::max`
    // returns the non-NaN operand, so a stray NaN does not poison the reduction.
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        // Every element is `-inf` (a fully masked row): define the result as uniform.
        x.fill(1.0 / x.len() as f32);
        return;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    // The max lane contributes `exp(0) == 1`, so `sum >= 1.0` — never a divide-by-zero.
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Row-wise stable softmax over a row-major `[rows, cols]` matrix, in place.
///
/// # Errors
/// [`CoreError::ZeroDim`] if `cols == 0`; [`CoreError::LengthMismatch`] if
/// `x.len() != rows * cols`.
pub fn softmax_rows(x: &mut [f32], rows: usize, cols: usize) -> Result<()> {
    if cols == 0 {
        return Err(CoreError::ZeroDim {
            context: "softmax_rows: cols",
        });
    }
    let expected = rows * cols;
    if x.len() != expected {
        return Err(CoreError::LengthMismatch {
            expected,
            actual: x.len(),
            context: "softmax_rows",
        });
    }
    for row in x.chunks_mut(cols) {
        softmax_in_place(row);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{softmax_in_place, softmax_rows};

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6
    }

    #[test]
    fn known_distribution() {
        let mut x = [1.0, 2.0, 3.0];
        softmax_in_place(&mut x);
        // exp normalised: ~[0.0900, 0.2447, 0.6652]
        assert!(approx(x[0], 0.090_030_57));
        assert!(approx(x[1], 0.244_728_47));
        assert!(approx(x[2], 0.665_240_96));
        assert!(approx(x.iter().sum::<f32>(), 1.0));
    }

    #[test]
    fn empty_and_single() {
        let mut e: [f32; 0] = [];
        softmax_in_place(&mut e); // no panic
        let mut s = [42.0];
        softmax_in_place(&mut s);
        assert_eq!(s, [1.0]);
    }

    #[test]
    fn all_equal_is_uniform() {
        let mut x = [5.0, 5.0, 5.0, 5.0];
        softmax_in_place(&mut x);
        assert!(x.iter().all(|&v| approx(v, 0.25)));
    }

    #[test]
    fn masking_with_neg_inf() {
        // A masked position (-inf) contributes 0 probability; the rest normalise.
        let mut x = [1.0, f32::NEG_INFINITY, 1.0];
        softmax_in_place(&mut x);
        assert!(approx(x[0], 0.5));
        assert_eq!(x[1], 0.0);
        assert!(approx(x[2], 0.5));
    }

    #[test]
    fn fully_masked_row_is_uniform() {
        let mut x = [f32::NEG_INFINITY; 3];
        softmax_in_place(&mut x);
        assert!(x.iter().all(|&v| approx(v, 1.0 / 3.0)));
    }

    #[test]
    fn rows_are_independent_and_validated() {
        let mut x = [1.0, 1.0, 0.0, 1.0]; // 2 rows of 2
        softmax_rows(&mut x, 2, 2).unwrap();
        assert!(approx(x[0], 0.5) && approx(x[1], 0.5));
        assert!(approx(x[2] + x[3], 1.0));
        assert!(softmax_rows(&mut [0.0; 3], 2, 2).is_err()); // bad length
        assert!(softmax_rows(&mut [], 0, 0).is_err()); // zero cols
    }
}

#[cfg(test)]
mod proptests {
    use super::softmax_in_place;
    use proptest::prelude::*;

    /// Finite inputs in a range that keeps `exp` well within f32.
    fn finite_row() -> impl Strategy<Value = Vec<f32>> {
        prop::collection::vec(-30.0f32..30.0, 1..64)
    }

    proptest! {
        #[test]
        fn sums_to_one(mut x in finite_row()) {
            softmax_in_place(&mut x);
            let sum: f32 = x.iter().sum();
            prop_assert!((sum - 1.0).abs() <= 1e-5);
        }

        #[test]
        fn outputs_in_unit_range(mut x in finite_row()) {
            softmax_in_place(&mut x);
            prop_assert!(x.iter().all(|&v| (0.0..=1.0).contains(&v)));
        }

        /// §2.5 stability made executable: softmax is invariant to adding a constant.
        #[test]
        fn shift_invariant(x in finite_row(), c in -20.0f32..20.0) {
            let mut a = x.clone();
            let mut b: Vec<f32> = x.iter().map(|v| v + c).collect();
            softmax_in_place(&mut a);
            softmax_in_place(&mut b);
            for (p, q) in a.iter().zip(&b) {
                prop_assert!((p - q).abs() <= 1e-4);
            }
        }

        #[test]
        fn finite_in_finite_out(mut x in finite_row()) {
            softmax_in_place(&mut x);
            prop_assert!(x.iter().all(|v| v.is_finite()));
        }
    }
}
