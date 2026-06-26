//! Rotary position embeddings (RoPE), CLAUDE.md §6.
//!
//! Convention: each head's first `rope_dims` dimensions are rotated as **consecutive
//! pairs** `(x[2i], x[2i+1])` by angle `pos * theta^(-2i/rope_dims)` — the interleaved
//! "NORM" convention used by llama.cpp for Llama. (The NeoX/HF "rotate-half" layout is a
//! different convention; reconciling against a specific real model is integration work.)

/// Applies RoPE in place to a packed `[n_heads * head_dim]` activation at position `pos`.
///
/// Only the first `rope_dims` (`<= head_dim`, even) dimensions of each head are rotated;
/// any remaining dimensions are left unchanged. Never panics for valid dimensions.
pub fn apply_rope_inplace(
    x: &mut [f32],
    pos: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    theta: f32,
) {
    let p = pos as f32;
    let half = rope_dims / 2;
    let inv_dims = 1.0 / rope_dims as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = theta.powf(-2.0 * i as f32 * inv_dims);
            let (sin, cos) = (p * freq).sin_cos();
            let a = base + 2 * i;
            let (x0, x1) = (x[a], x[a + 1]);
            x[a] = x0 * cos - x1 * sin;
            x[a + 1] = x0 * sin + x1 * cos;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::apply_rope_inplace;

    fn approx(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn position_zero_is_identity() {
        let orig = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut x = orig;
        apply_rope_inplace(&mut x, 0, 2, 4, 4, 10000.0);
        assert!(approx(&x, &orig, 1e-6));
    }

    #[test]
    fn hand_traced_single_pair() {
        // head_dim=2, rope_dims=2, theta=10000, pos=1, i=0: freq=1, angle=1 rad.
        // [1,0] -> [cos 1, sin 1].
        let mut x = [1.0, 0.0];
        apply_rope_inplace(&mut x, 1, 1, 2, 2, 10000.0);
        assert!(approx(&x, &[1.0f32.cos(), 1.0f32.sin()], 1e-6));
    }

    #[test]
    fn rotation_preserves_pair_norm() {
        let mut x: [f32; 4] = [0.3, -1.2, 2.5, 0.7];
        let norm0 = (x[0] * x[0] + x[1] * x[1]).sqrt();
        let norm1 = (x[2] * x[2] + x[3] * x[3]).sqrt();
        apply_rope_inplace(&mut x, 5, 1, 4, 4, 10000.0);
        assert!(((x[0] * x[0] + x[1] * x[1]).sqrt() - norm0).abs() <= 1e-5);
        assert!(((x[2] * x[2] + x[3] * x[3]).sqrt() - norm1).abs() <= 1e-5);
    }
}
