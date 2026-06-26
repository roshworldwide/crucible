//! Causal, grouped-query scaled-dot-product attention (CLAUDE.md §6).

use crucible_core::{dot, softmax_in_place};

/// Computes attention for a single query position over a KV cache of `seq_len` rows.
///
/// * `q`: the query, `[n_heads * head_dim]` (RoPE already applied).
/// * `k_cache`, `v_cache`: `[seq_len * kv_dim]` row-major by position, where
///   `kv_dim = n_kv_heads * head_dim`. They hold exactly the visible positions
///   (causality is enforced by the caller only appending up to the current token).
///
/// Grouped-query attention maps query head `h` to KV head `h / (n_heads / n_kv_heads)`.
/// Returns the attention output `[n_heads * head_dim]`. Never panics for valid dims.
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
        // seq_len=1 → softmax of one score is 1.0, so output == v[0] regardless of q.
        let q = [9.0, -3.0];
        let k = [0.5, 0.5];
        let v = [4.0, 7.0];
        let out = attention(&q, &k, &v, 1, 1, 2, 1);
        assert!(approx(&out, &v, 1e-6));
    }

    #[test]
    fn zero_query_averages_values() {
        // q=0 → all scores 0 → uniform softmax → output is the mean of V over positions.
        let q = [0.0, 0.0];
        let k = [1.0, 2.0, 3.0, 4.0]; // 2 positions, kv_dim=2
        let v = [2.0, 4.0, 6.0, 8.0]; // v[0]=[2,4], v[1]=[6,8]
        let out = attention(&q, &k, &v, 1, 1, 2, 2);
        assert!(approx(&out, &[4.0, 6.0], 1e-6)); // mean of the two rows
    }

    #[test]
    fn grouped_query_shares_kv_head() {
        // 2 query heads, 1 kv head → both heads attend over the same single-position KV,
        // so each head's output equals v[0].
        let q = [1.0, 2.0, 3.0, 4.0]; // 2 heads × head_dim 2
        let k = [0.0, 0.0]; // 1 kv head, 1 position
        let v = [5.0, 6.0];
        let out = attention(&q, &k, &v, 2, 1, 2, 1);
        assert!(approx(&out, &[5.0, 6.0, 5.0, 6.0], 1e-6));
    }
}
