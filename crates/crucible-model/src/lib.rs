//! Model config, weights, RoPE, attention, FFN (SwiGLU/ReLU), RMSNorm, blocks, and
//! the LM head — the Llama-style transformer forward pass.
//!
//! Reads config from GGUF metadata and dequantized weights (`crucible-gguf`), and runs
//! the forward pass on the hand-written kernels in `crucible-core`. See `CLAUDE.md` for
//! the constitution. This crate uses no `unsafe`.
//!
//! **Status:** Milestone 3 (in progress) — config, weights, and embedding (M3a). RoPE,
//! attention, FFN, the block stack, and `forward` land in M3b/M3c.

mod attention;
mod config;
mod error;
mod rope;
mod weights;

pub use attention::attention;
pub use config::ModelConfig;
pub use error::{ModelError, Result};
pub use rope::apply_rope_inplace;
pub use weights::{LayerWeights, Weights};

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
    use super::{Model, ModelError};
    use crate::test_support::{toy_gguf, GgufBuilder};
    use crucible_gguf::GgufFile;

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
}
