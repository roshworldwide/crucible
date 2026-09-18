use crucible_core::{dot, softmax_in_place};

#[must_use]
pub fn attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    let kv_dim = n_kv_heads * head_dim;
    let group = (n_heads / n_kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; n_heads * head_dim];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..n_heads {
        let kv = h / group;
        let q_h = &q[h * head_dim..h * head_dim + head_dim];

        for (j, score) in scores.iter_mut().enumerate() {
            let off = j * kv_dim + kv * head_dim;
            *score = dot(q_h, &k_cache[off..off + head_dim]) * scale;
        }
        softmax_in_place(&mut scores);

        let out_h = &mut out[h * head_dim..h * head_dim + head_dim];
        for (j, &w) in scores.iter().enumerate() {
            let off = j * kv_dim + kv * head_dim;
            let v_hj = &v_cache[off..off + head_dim];
            for (o, &vv) in out_h.iter_mut().zip(v_hj) {
                *o += w * vv;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::attention;

    fn approx(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn single_position_returns_value() {
        let q = [9.0, -3.0];
        let k = [0.5, 0.5];
        let v = [4.0, 7.0];
        let out = attention(&q, &k, &v, 1, 1, 2, 1);
        assert!(approx(&out, &v, 1e-6));
    }

    #[test]
    fn zero_query_averages_values() {
        let q = [0.0, 0.0];
        let k = [1.0, 2.0, 3.0, 4.0];
        let v = [2.0, 4.0, 6.0, 8.0];
        let out = attention(&q, &k, &v, 1, 1, 2, 2);
        assert!(approx(&out, &[4.0, 6.0], 1e-6));
    }

    #[test]
    fn grouped_query_shares_kv_head() {
        let q = [1.0, 2.0, 3.0, 4.0];
        let k = [0.0, 0.0];
        let v = [5.0, 6.0];
        let out = attention(&q, &k, &v, 2, 1, 2, 1);
        assert!(approx(&out, &[5.0, 6.0, 5.0, 6.0], 1e-6));
    }
}
