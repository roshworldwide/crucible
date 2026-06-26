//! Numerical parity of RoPE and grouped-query attention against an independent numpy
//! reference (CLAUDE.md §2.5 — "attention/RoPE must match a trusted reference to 1e-3").
//!
//! Fixtures are committed Rust `const` data; regenerate with
//! `python3 reference/gen_model_fixtures.py`. CI runs only the committed fixtures (no
//! Python). Bit-exact parity vs llama.cpp on a real model is a later integration test.

// The fixture is @generated numpy output: its f32 literals carry more decimal digits than
// f32 can distinguish (they still round to the intended value), so allow the precision lint.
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
