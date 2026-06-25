//! Hand-written single-precision matrix multiply (CLAUDE.md §2.1: no BLAS).
//!
//! All matrices are row-major. Two forms are provided:
//! * [`matmul`] — `C = A · B`, the general form (B stored `[k, n]`).
//! * [`matmul_bt`] — `C = A · Bᵀ`, B stored `[n, k]`. This is the layout linear
//!   layers use (`Y[tokens, out] = X[tokens, in] · W[out, in]ᵀ`) and the `QKᵀ`
//!   form in attention. Its inner product is over two contiguous rows, so it rides
//!   directly on the SIMD [`crate::simd::dot`] kernel.
//!
//! Downstream model code should prefer [`matmul_bt`]; [`matmul`] exists as the
//! general/reference form and runs a scalar `ikj` loop.

use crate::error::{CoreError, Result};
use crate::simd::dot;

/// `C[m,n] = A[m,k] · B[k,n]`, all row-major. Results are written into `c`.
///
/// # Errors
/// [`CoreError::ZeroDim`] if `m`, `k`, or `n` is zero; [`CoreError::LengthMismatch`]
/// if `a`, `b`, or `c` does not match its `m*k` / `k*n` / `m*n` dimensions.
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    validate(a, b, c, m, k, n)?;
    matmul_into(a, b, c, k, n);
    Ok(())
}

/// `C[m,n] = A[m,k] · Bᵀ`, with B stored row-major as `[n, k]`. Results into `c`.
///
/// Each output element is the dot product of a row of `A` with a row of `B`, both
/// contiguous — so this is the SIMD-accelerated path.
///
/// # Errors
/// As [`matmul`] (note `b` is `[n, k]`, same element count `n*k`).
pub fn matmul_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    validate(a, b, c, m, k, n)?;
    matmul_bt_into(a, b, c, k, n, dot);
    Ok(())
}

/// Validates dimensions and buffer lengths shared by both matmul forms.
fn validate(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) -> Result<()> {
    check_nonzero(m, "matmul: m")?;
    check_nonzero(k, "matmul: k")?;
    check_nonzero(n, "matmul: n")?;
    check_len(a.len(), m * k, "matmul: a")?;
    check_len(b.len(), k * n, "matmul: b")?;
    check_len(c.len(), m * n, "matmul: c")?;
    Ok(())
}

fn check_nonzero(v: usize, context: &'static str) -> Result<()> {
    if v == 0 {
        return Err(CoreError::ZeroDim { context });
    }
    Ok(())
}

fn check_len(actual: usize, expected: usize, context: &'static str) -> Result<()> {
    if actual != expected {
        return Err(CoreError::LengthMismatch {
            expected,
            actual,
            context,
        });
    }
    Ok(())
}

/// Pre-validated scalar `ikj` matmul (B is `[k, n]`). `m` is implied by the chunking.
fn matmul_into(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        c_row.fill(0.0);
        // `a_row` (len k) pairs element l with B's row l (len n), accumulating into c_row.
        for (&a_il, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
            for (c_j, &b_lj) in c_row.iter_mut().zip(b_row) {
                *c_j += a_il * b_lj;
            }
        }
    }
}

/// Pre-validated `C = A · Bᵀ` (B is `[n, k]`), using the supplied dot kernel so the
/// SIMD path and the scalar reference share one implementation.
fn matmul_bt_into(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    k: usize,
    n: usize,
    dotf: fn(&[f32], &[f32]) -> f32,
) {
    for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (c_j, b_row) in c_row.iter_mut().zip(b.chunks_exact(k)) {
            *c_j = dotf(a_row, b_row);
        }
    }
}

/// Scalar reference for [`matmul_bt`], using the FMA-free [`crate::simd::dot_scalar`].
///
/// This is the parity oracle: on `aarch64`, [`matmul_bt`] uses the NEON dot while
/// this uses the scalar dot, so comparing them genuinely exercises the SIMD path.
#[cfg(test)]
pub(crate) fn matmul_bt_ref(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) -> Result<()> {
    validate(a, b, c, m, k, n)?;
    matmul_bt_into(a, b, c, k, n, crate::simd::dot_scalar);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{matmul, matmul_bt, matmul_bt_ref};

    #[test]
    fn matmul_known_value() {
        // A = [[1,2,3],[4,5,6]] (2x3); B = [[7,8],[9,10],[11,12]] (3x2)
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0; 4];
        matmul(&a, &b, &mut c, 2, 3, 2).unwrap();
        assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_bt_known_value() {
        // Same product with B stored transposed as [n,k]=[2,3]: Bt=[[7,9,11],[8,10,12]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bt = [7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
        let mut c = [0.0; 4];
        matmul_bt(&a, &bt, &mut c, 2, 3, 2).unwrap();
        assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn identity_is_a_noop() {
        // A (2x2) times I (2x2) == A.
        let a = [1.0, 2.0, 3.0, 4.0];
        let id = [1.0, 0.0, 0.0, 1.0];
        let mut c = [0.0; 4];
        matmul(&a, &id, &mut c, 2, 2, 2).unwrap();
        assert_eq!(c, a);
    }

    #[test]
    fn rejects_bad_dims() {
        let a = [0.0; 6];
        let b = [0.0; 6];
        let mut c = [0.0; 4];
        assert!(matmul(&a, &b, &mut c, 2, 3, 0).is_err()); // zero n
        assert!(matmul(&a, &b, &mut c, 2, 0, 2).is_err()); // zero k
        assert!(matmul(&a, &b, &mut c, 3, 3, 2).is_err()); // a too short for 3*3
    }

    #[test]
    fn bt_ref_matches_bt_on_small_input() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bt = [7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
        let (mut c1, mut c2) = ([0.0; 4], [0.0; 4]);
        matmul_bt(&a, &bt, &mut c1, 2, 3, 2).unwrap();
        matmul_bt_ref(&a, &bt, &mut c2, 2, 3, 2).unwrap();
        assert_eq!(c1, c2);
    }
}

#[cfg(test)]
mod proptests {
    use super::{matmul, matmul_bt, matmul_bt_ref};
    use crate::simd::{dot, dot_scalar};
    use proptest::prelude::*;

    /// Sum of absolute term products — the backward-error scale of a dot product.
    fn dot_abs_sum(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum()
    }

    /// Tolerance for two valid f32 summation orders of an `n`-term dot whose terms sum
    /// in magnitude to `abs_sum`: `~n·eps·Σ|terms|` with margin. The bound scales with
    /// the accumulation magnitude, NOT the (possibly cancelled, near-zero) result —
    /// keying tolerance off `|result|` wrongly rejects legitimate FMA-vs-scalar drift.
    fn dot_tol(n: usize, abs_sum: f32) -> f32 {
        4.0 * (n as f32) * f32::EPSILON * abs_sum + 1e-6
    }

    /// Materialize Bᵀ: turn a `[n, k]` matrix into the `[k, n]` layout `matmul` wants.
    fn transpose(b: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; k * n];
        for j in 0..n {
            for l in 0..k {
                out[l * n + j] = b[j * k + l];
            }
        }
        out
    }

    fn small_matmul() -> impl Strategy<Value = (usize, usize, usize, Vec<f32>, Vec<f32>)> {
        (1usize..8, 1usize..8, 1usize..8).prop_flat_map(|(m, k, n)| {
            let a = prop::collection::vec(-10.0f32..10.0, m * k);
            let b = prop::collection::vec(-10.0f32..10.0, n * k);
            (Just(m), Just(k), Just(n), a, b)
        })
    }

    proptest! {
        /// SIMD dot agrees with the scalar reference (the real NEON gate on aarch64).
        #[test]
        fn dot_parity(v in (0usize..512).prop_flat_map(|len| {
            (prop::collection::vec(-10.0f32..10.0, len),
             prop::collection::vec(-10.0f32..10.0, len))
        })) {
            let (a, b) = v;
            let diff = (dot(&a, &b) - dot_scalar(&a, &b)).abs();
            prop_assert!(diff <= dot_tol(a.len(), dot_abs_sum(&a, &b)));
        }

        /// `matmul_bt` (SIMD dot) agrees with `matmul_bt_ref` (scalar dot) elementwise.
        #[test]
        fn matmul_bt_parity((m, k, n, a, b) in small_matmul()) {
            let mut c1 = vec![0.0f32; m * n];
            let mut c2 = vec![0.0f32; m * n];
            matmul_bt(&a, &b, &mut c1, m, k, n).unwrap();
            matmul_bt_ref(&a, &b, &mut c2, m, k, n).unwrap();
            for (a_row, (c1_row, c2_row)) in a
                .chunks_exact(k)
                .zip(c1.chunks_exact(n).zip(c2.chunks_exact(n)))
            {
                for ((b_row, &x), &y) in b.chunks_exact(k).zip(c1_row).zip(c2_row) {
                    prop_assert!((x - y).abs() <= dot_tol(k, dot_abs_sum(a_row, b_row)));
                }
            }
        }

        /// The general `matmul` (B as [k,n]) agrees with `matmul_bt` (B as [n,k]) when
        /// the latter's B is the transpose of the former's.
        #[test]
        fn matmul_vs_matmul_bt((m, k, n, a, b) in small_matmul()) {
            // `b` is [n,k] (matmul_bt layout); transpose to [k,n] for matmul.
            let b_general = transpose(&b, n, k);
            let mut c_general = vec![0.0f32; m * n];
            let mut c_bt = vec![0.0f32; m * n];
            matmul(&a, &b_general, &mut c_general, m, k, n).unwrap();
            matmul_bt(&a, &b, &mut c_bt, m, k, n).unwrap();
            for (a_row, (cg_row, cb_row)) in a
                .chunks_exact(k)
                .zip(c_general.chunks_exact(n).zip(c_bt.chunks_exact(n)))
            {
                for ((b_row, &x), &y) in b.chunks_exact(k).zip(cg_row).zip(cb_row) {
                    prop_assert!((x - y).abs() <= dot_tol(k, dot_abs_sum(a_row, b_row)));
                }
            }
        }

        /// No finite input ever produces a NaN/Inf output.
        #[test]
        fn finite_in_finite_out((m, k, n, a, b) in small_matmul()) {
            let mut c = vec![0.0f32; m * n];
            matmul_bt(&a, &b, &mut c, m, k, n).unwrap();
            prop_assert!(c.iter().all(|v| v.is_finite()));
        }
    }
}
