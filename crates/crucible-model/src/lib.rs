//! Model config, weights, RoPE, attention, FFN (SwiGLU/ReLU), RMSNorm, blocks, and
//! the LM head — the Llama-style transformer forward pass.
//!
//! Reads config from GGUF metadata and dequantized weights (`crucible-gguf`), and runs
//! the forward pass on the hand-written kernels in `crucible-core`. See `CLAUDE.md` for
//! the constitution. This crate uses no `unsafe`.
//!
//! **Status:** Milestone 3 — config, weights, embedding (M3a); RoPE + GQA attention
//! with 1e-3 parity (M3b); SwiGLU FFN, KV cache, and the end-to-end `forward` (M3c).
//! Next: tokenizer (M4) and the sampler/engine to drive real generation.

mod attention;
mod cache;
mod config;
mod error;
mod ffn;
mod rope;
mod weights;

pub use attention::attention;
pub use cache::KvCache;
pub use config::ModelConfig;
pub use error::{ModelError, Result};
pub use ffn::{silu, swiglu};
pub use rope::apply_rope_inplace;
pub use weights::{LayerWeights, Weights};

use crucible_core::{matmul_bt, rmsnorm};
use crucible_gguf::GgufFile;
use std::path::Path;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-model";

/// A loaded model: resolved [`ModelConfig`] plus dequantized [`Weights`].
pub struct Model {
    config: ModelConfig,
    weights: Weights,
}

impl Model {
    /// Loads a model from a GGUF file on disk.
    ///
    /// # Errors
    /// I/O, GGUF parse, or config/weight errors (see [`ModelError`]).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf)
    }

    /// Builds a model from an already-parsed GGUF file.
    ///
    /// # Errors
    /// Config or weight errors (see [`ModelError`]).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let config = ModelConfig::from_metadata(gguf.metadata())?;
        let weights = Weights::load(gguf, &config)?;
        Ok(Self { config, weights })
    }

    /// The model's configuration.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The model's weights.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Borrows the embedding row for `token_id` (`[d_model]`).
    ///
    /// # Errors
    /// [`ModelError::TokenOutOfRange`] if `token_id >= n_vocab`.
    pub fn embedding(&self, token_id: usize) -> Result<&[f32]> {
        let d = self.config.d_model;
        let oor = || ModelError::TokenOutOfRange {
            id: token_id,
            vocab: self.config.n_vocab,
        };
        if token_id >= self.config.n_vocab {
            return Err(oor());
        }
        let start = token_id * d;
        self.weights
            .token_embd
            .get(start..start + d)
            .ok_or_else(oor)
    }

    /// Allocates a fresh [`KvCache`] sized for this model (one sequence).
    #[must_use]
    pub fn new_cache(&self) -> KvCache {
        KvCache::new(self.config.n_layers, self.config.kv_dim())
    }

    /// Runs the transformer forward pass for the token at sequence position `pos`,
    /// appending this token's K/V to `cache`, and returns the next-token logits
    /// (`[n_vocab]`).
    ///
    /// Call once per token in order (prefill = positions `0..prompt_len`; decode = the
    /// next position), reusing the same `cache`.
    ///
    /// # Errors
    /// [`ModelError::TokenOutOfRange`] for a bad token, or a kernel error.
    pub fn forward(&self, token_id: usize, pos: usize, cache: &mut KvCache) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let d = cfg.d_model;
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());

        let mut x = self.embedding(token_id)?.to_vec();
        let mut normed = vec![0.0f32; d];

        for (l, layer) in self.weights.layers.iter().enumerate() {
            // --- attention sub-layer ---
            rmsnorm(&x, &layer.attn_norm, cfg.rms_eps, &mut normed)?;
            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            matmul_bt(&normed, &layer.wq, &mut q, 1, d, q_dim)?;
            matmul_bt(&normed, &layer.wk, &mut k, 1, d, kv_dim)?;
            matmul_bt(&normed, &layer.wv, &mut v, 1, d, kv_dim)?;
            apply_rope_inplace(
                &mut q,
                pos,
                cfg.n_heads,
                cfg.head_dim,
                cfg.rope_dims,
                cfg.rope_theta,
            );
            apply_rope_inplace(
                &mut k,
                pos,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rope_dims,
                cfg.rope_theta,
            );
            cache.append(l, &k, &v);
            let seq_len = cache.seq_len(l);
            let attn = attention(
                &q,
                cache.keys(l),
                cache.values(l),
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                seq_len,
            );
            let mut attn_proj = vec![0.0f32; d];
            matmul_bt(&attn, &layer.wo, &mut attn_proj, 1, q_dim, d)?;
            for (xi, &oi) in x.iter_mut().zip(&attn_proj) {
                *xi += oi;
            }

            // --- feed-forward sub-layer ---
            rmsnorm(&x, &layer.ffn_norm, cfg.rms_eps, &mut normed)?;
            let ffn_out = swiglu(
                &normed,
                &layer.w_gate,
                &layer.w_up,
                &layer.w_down,
                d,
                cfg.ffn_dim,
            )?;
            for (xi, &fi) in x.iter_mut().zip(&ffn_out) {
                *xi += fi;
            }
        }

        // --- final norm + LM head ---
        let mut final_normed = vec![0.0f32; d];
        rmsnorm(
            &x,
            &self.weights.output_norm,
            cfg.rms_eps,
            &mut final_normed,
        )?;
        let mut logits = vec![0.0f32; cfg.n_vocab];
        matmul_bt(
            &final_normed,
            &self.weights.output,
            &mut logits,
            1,
            d,
            cfg.n_vocab,
        )?;
        Ok(logits)
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! A minimal little-endian GGUF image builder for model tests (all tensors F32).

    pub(crate) struct GgufBuilder {
        kv: Vec<u8>,
        kv_count: u64,
        tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
    }

    impl GgufBuilder {
        pub(crate) fn new() -> Self {
            Self {
                kv: Vec::new(),
                kv_count: 0,
                tensors: Vec::new(),
            }
        }

        fn push_string(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        pub(crate) fn kv_u64(&mut self, key: &str, v: u64) {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&10u32.to_le_bytes()); // UINT64
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }

        pub(crate) fn kv_f32(&mut self, key: &str, v: f32) {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }

        pub(crate) fn kv_string(&mut self, key: &str, v: &str) {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&8u32.to_le_bytes()); // STRING
            Self::push_string(&mut self.kv, v);
            self.kv_count += 1;
        }

        pub(crate) fn kv_string_array(&mut self, key: &str, vals: &[&str]) {
            Self::push_string(&mut self.kv, key);
            self.kv.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            self.kv.extend_from_slice(&8u32.to_le_bytes()); // element STRING
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                Self::push_string(&mut self.kv, v);
            }
            self.kv_count += 1;
        }

        pub(crate) fn tensor(&mut self, name: &str, dims: &[u64], data: Vec<f32>) {
            self.tensors.push((name.to_owned(), dims.to_vec(), data));
        }

        pub(crate) fn build(self) -> Vec<u8> {
            fn align32(o: usize) -> usize {
                o.div_ceil(32) * 32
            }
            let mut off = 0usize;
            let mut offsets = Vec::with_capacity(self.tensors.len());
            for (_, _, data) in &self.tensors {
                let a = align32(off);
                offsets.push(a as u64);
                off = a + data.len() * 4;
            }

            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            buf.extend_from_slice(&self.kv_count.to_le_bytes());
            buf.extend_from_slice(&self.kv);
            for ((name, dims, _), &offset) in self.tensors.iter().zip(&offsets) {
                Self::push_string(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&0u32.to_le_bytes()); // F32
                buf.extend_from_slice(&offset.to_le_bytes());
            }
            while !buf.len().is_multiple_of(32) {
                buf.push(0);
            }
            let data_start = buf.len();
            for ((_, _, data), &offset) in self.tensors.iter().zip(&offsets) {
                let abs = data_start + offset as usize;
                if buf.len() < abs {
                    buf.resize(abs, 0);
                }
                for &x in data {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            buf
        }
    }

    /// A 1-block toy Llama model: d_model=4, heads=2, kv_heads=1, head_dim=2, ffn=8, vocab=3.
    pub(crate) fn toy_gguf() -> Vec<u8> {
        let mut b = GgufBuilder::new();
        b.kv_string("general.architecture", "llama");
        b.kv_u64("llama.block_count", 1);
        b.kv_u64("llama.embedding_length", 4);
        b.kv_u64("llama.attention.head_count", 2);
        b.kv_u64("llama.attention.head_count_kv", 1);
        b.kv_u64("llama.feed_forward_length", 8);
        b.kv_u64("llama.context_length", 8);
        b.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
        b.kv_string_array("tokenizer.ggml.tokens", &["<a>", "<b>", "<c>"]);
        b.tensor(
            "token_embd.weight",
            &[4, 3],
            vec![
                0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
            ],
        );
        b.tensor("blk.0.attn_norm.weight", &[4], vec![1.0; 4]);
        b.tensor("blk.0.attn_q.weight", &[4, 4], vec![0.1; 16]);
        b.tensor("blk.0.attn_k.weight", &[4, 2], vec![0.1; 8]);
        b.tensor("blk.0.attn_v.weight", &[4, 2], vec![0.1; 8]);
        b.tensor("blk.0.attn_output.weight", &[4, 4], vec![0.1; 16]);
        b.tensor("blk.0.ffn_norm.weight", &[4], vec![1.0; 4]);
        b.tensor("blk.0.ffn_gate.weight", &[4, 8], vec![0.1; 32]);
        b.tensor("blk.0.ffn_up.weight", &[4, 8], vec![0.1; 32]);
        b.tensor("blk.0.ffn_down.weight", &[8, 4], vec![0.1; 32]);
        b.tensor("output_norm.weight", &[4], vec![1.0; 4]);
        b.tensor("output.weight", &[4, 3], vec![0.1; 12]);
        b.build()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::excessive_precision)]

    use super::{Model, ModelError};
    use crate::test_support::{toy_gguf, GgufBuilder};
    use crucible_gguf::GgufFile;

    include!("../tests/fixtures/forward_data.rs");

    #[test]
    fn loads_config_and_weights() {
        let g = GgufFile::from_bytes(&toy_gguf()).unwrap();
        let m = Model::from_gguf(&g).unwrap();
        let c = m.config();
        assert_eq!(c.n_layers, 1);
        assert_eq!(c.d_model, 4);
        assert_eq!(c.n_heads, 2);
        assert_eq!(c.n_kv_heads, 1);
        assert_eq!(c.head_dim, 2);
        assert_eq!(c.ffn_dim, 8);
        assert_eq!(c.n_vocab, 3);
        assert_eq!(c.rope_theta, 10000.0);
        assert_eq!(c.rope_dims, 2);
        assert_eq!(m.weights().layers.len(), 1);
        assert_eq!(m.weights().token_embd.len(), 12);
        assert_eq!(m.weights().layers[0].wq.len(), 16);
        assert_eq!(m.weights().layers[0].wk.len(), 8);
        assert_eq!(m.weights().output.len(), 12);
    }

    #[test]
    fn embedding_lookup() {
        let g = GgufFile::from_bytes(&toy_gguf()).unwrap();
        let m = Model::from_gguf(&g).unwrap();
        assert_eq!(m.embedding(0).unwrap(), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(m.embedding(1).unwrap(), &[10.0, 11.0, 12.0, 13.0]);
        assert!(matches!(
            m.embedding(3),
            Err(ModelError::TokenOutOfRange { id: 3, vocab: 3 })
        ));
    }

    #[test]
    fn rejects_non_llama_architecture() {
        let mut b = GgufBuilder::new();
        b.kv_string("general.architecture", "gpt2");
        let g = GgufFile::from_bytes(&b.build()).unwrap();
        assert!(matches!(
            Model::from_gguf(&g),
            Err(ModelError::UnsupportedArchitecture(_))
        ));
    }

    #[test]
    fn missing_tensor_is_an_error() {
        // Valid metadata but only the embedding tensor present.
        let mut b = GgufBuilder::new();
        b.kv_string("general.architecture", "llama");
        b.kv_u64("llama.block_count", 1);
        b.kv_u64("llama.embedding_length", 4);
        b.kv_u64("llama.attention.head_count", 2);
        b.kv_u64("llama.feed_forward_length", 8);
        b.kv_u64("llama.context_length", 8);
        b.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
        b.kv_string_array("tokenizer.ggml.tokens", &["<a>", "<b>", "<c>"]);
        b.tensor("token_embd.weight", &[4, 3], vec![0.0; 12]);
        let g = GgufFile::from_bytes(&b.build()).unwrap();
        assert!(Model::from_gguf(&g).is_err());
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    /// Builds a GGUF for the numpy-generated toy model from the `FW_*` fixture consts.
    fn build_forward_gguf() -> Vec<u8> {
        let d = FW_D_MODEL;
        let head_dim = d / FW_N_HEADS;
        let q_dim = FW_N_HEADS * head_dim;
        let kv_dim = FW_N_KV_HEADS * head_dim;

        let mut b = GgufBuilder::new();
        b.kv_string("general.architecture", "llama");
        b.kv_u64("llama.block_count", FW_N_LAYERS as u64);
        b.kv_u64("llama.embedding_length", d as u64);
        b.kv_u64("llama.attention.head_count", FW_N_HEADS as u64);
        b.kv_u64("llama.attention.head_count_kv", FW_N_KV_HEADS as u64);
        b.kv_u64("llama.feed_forward_length", FW_FFN_DIM as u64);
        b.kv_u64("llama.context_length", 16);
        b.kv_f32("llama.attention.layer_norm_rms_epsilon", FW_EPS);
        b.kv_f32("llama.rope.freq_base", FW_THETA);
        let toks: Vec<String> = (0..FW_N_VOCAB).map(|i| format!("t{i}")).collect();
        let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        b.kv_string_array("tokenizer.ggml.tokens", &tok_refs);

        b.tensor(
            "token_embd.weight",
            &[d as u64, FW_N_VOCAB as u64],
            FW_TOKEN_EMBD.to_vec(),
        );
        for l in 0..FW_N_LAYERS {
            let qd = q_dim * d;
            let kd = kv_dim * d;
            let fd = FW_FFN_DIM * d;
            b.tensor(
                &format!("blk.{l}.attn_norm.weight"),
                &[d as u64],
                FW_ATTN_NORM[l * d..(l + 1) * d].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.attn_q.weight"),
                &[d as u64, q_dim as u64],
                FW_WQ[l * qd..(l + 1) * qd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.attn_k.weight"),
                &[d as u64, kv_dim as u64],
                FW_WK[l * kd..(l + 1) * kd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.attn_v.weight"),
                &[d as u64, kv_dim as u64],
                FW_WV[l * kd..(l + 1) * kd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.attn_output.weight"),
                &[q_dim as u64, d as u64],
                FW_WO[l * qd..(l + 1) * qd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.ffn_norm.weight"),
                &[d as u64],
                FW_FFN_NORM[l * d..(l + 1) * d].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.ffn_gate.weight"),
                &[d as u64, FW_FFN_DIM as u64],
                FW_W_GATE[l * fd..(l + 1) * fd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.ffn_up.weight"),
                &[d as u64, FW_FFN_DIM as u64],
                FW_W_UP[l * fd..(l + 1) * fd].to_vec(),
            );
            b.tensor(
                &format!("blk.{l}.ffn_down.weight"),
                &[FW_FFN_DIM as u64, d as u64],
                FW_W_DOWN[l * fd..(l + 1) * fd].to_vec(),
            );
        }
        b.tensor("output_norm.weight", &[d as u64], FW_OUTPUT_NORM.to_vec());
        b.tensor(
            "output.weight",
            &[d as u64, FW_N_VOCAB as u64],
            FW_OUTPUT.to_vec(),
        );
        b.build()
    }

    fn run_forward(m: &Model) -> Vec<f32> {
        let mut cache = m.new_cache();
        let mut logits = Vec::new();
        for (pos, &tok) in FW_TOKENS.iter().enumerate() {
            logits = m.forward(tok, pos, &mut cache).unwrap();
        }
        logits
    }

    #[test]
    fn forward_matches_numpy_reference() {
        let g = GgufFile::from_bytes(&build_forward_gguf()).unwrap();
        let m = Model::from_gguf(&g).unwrap();
        let logits = run_forward(&m);
        assert_eq!(logits.len(), FW_N_VOCAB);
        let diff = logits
            .iter()
            .zip(FW_EXPECTED)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff <= 1e-3,
            "forward logits max abs diff {diff} exceeds 1e-3"
        );
    }

    #[test]
    fn forward_is_deterministic() {
        let g = GgufFile::from_bytes(&build_forward_gguf()).unwrap();
        let m = Model::from_gguf(&g).unwrap();
        assert_eq!(run_forward(&m), run_forward(&m));
    }
}
