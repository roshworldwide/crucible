use crucible_core::{matmul_bt, CoreError};

#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn swiglu(
    h: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    w_down: &[f32],
    d_model: usize,
    ffn_dim: usize,
) -> Result<Vec<f32>, CoreError> {
    let mut gate = vec![0.0f32; ffn_dim];
    let mut up = vec![0.0f32; ffn_dim];
    matmul_bt(h, w_gate, &mut gate, 1, d_model, ffn_dim)?;
    matmul_bt(h, w_up, &mut up, 1, d_model, ffn_dim)?;
    for (g, &u) in gate.iter_mut().zip(&up) {
        *g = silu(*g) * u;
    }
    let mut out = vec![0.0f32; d_model];
    matmul_bt(&gate, w_down, &mut out, 1, ffn_dim, d_model)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{silu, swiglu};

    #[test]
    fn silu_known_values() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 1.0 / (1.0 + (-1.0f32).exp())).abs() <= 1e-7);
        assert!(silu(-20.0).abs() <= 1e-6);
        assert!((silu(20.0) - 20.0).abs() <= 1e-3);
    }

    #[test]
    fn swiglu_shape_and_finite() {
        let h = [0.5, -0.5];
        let wg = [0.1, 0.2, 0.3, -0.1, 0.0, 0.4];
        let wu = [0.2, -0.2, 0.1, 0.3, -0.4, 0.5];
        let wd = [0.1, 0.0, -0.2, 0.3, 0.4, -0.1];
        let out = swiglu(&h, &wg, &wu, &wd, 2, 3).unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
