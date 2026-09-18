#![allow(clippy::excessive_precision)]

use crucible_model::{apply_rope_inplace, attention};

include!("fixtures/parity_data.rs");

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn rope_matches_numpy_reference() {
    let mut x = ROPE_INPUT.to_vec();
    apply_rope_inplace(
        &mut x,
        ROPE_POS,
        ROPE_N_HEADS,
        ROPE_HEAD_DIM,
        ROPE_DIMS,
        ROPE_THETA,
    );
    let diff = max_abs_diff(&x, ROPE_EXPECTED);
    assert!(diff <= 1e-3, "RoPE max abs diff {diff} exceeds 1e-3");
}

#[test]
fn attention_matches_numpy_reference() {
    let out = attention(
        ATTN_Q,
        ATTN_K,
        ATTN_V,
        ATTN_N_HEADS,
        ATTN_N_KV_HEADS,
        ATTN_HEAD_DIM,
        ATTN_SEQ_LEN,
    );
    let diff = max_abs_diff(&out, ATTN_EXPECTED);
    assert!(diff <= 1e-3, "attention max abs diff {diff} exceeds 1e-3");
}
