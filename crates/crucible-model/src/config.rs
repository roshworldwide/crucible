//! Model hyperparameters parsed from GGUF metadata (Llama-architecture).

use crate::error::{ModelError, Result};
use crucible_gguf::Metadata;

/// Resolved model hyperparameters for a Llama-style transformer.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Number of transformer blocks.
    pub n_layers: usize,
    /// Embedding/hidden dimension.
    pub d_model: usize,
    /// Number of attention (query) heads.
    pub n_heads: usize,
    /// Number of key/value heads (`<= n_heads` for grouped-query attention).
    pub n_kv_heads: usize,
    /// Per-head dimension (`d_model / n_heads`).
    pub head_dim: usize,
    /// Feed-forward hidden dimension.
    pub ffn_dim: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// RoPE frequency base (θ).
    pub rope_theta: f32,
    /// Number of dimensions RoPE rotates (usually `head_dim`).
    pub rope_dims: usize,
    /// Maximum context length.
    pub context_length: usize,
}

impl ModelConfig {
    /// Parses a [`ModelConfig`] from GGUF metadata.
    ///
    /// # Errors
    /// [`ModelError::UnsupportedArchitecture`] if not `llama`;
    /// [`ModelError::MissingMetadata`] for an absent required key;
    /// [`ModelError::InvalidConfig`] if `d_model` is not divisible by `n_heads`.
    pub fn from_metadata(md: &Metadata) -> Result<Self> {
        let arch = md
            .get_string("general.architecture")
            .ok_or(ModelError::MissingMetadata("general.architecture"))?;
        if arch != "llama" {
            return Err(ModelError::UnsupportedArchitecture(arch.to_owned()));
        }

        let req = |key: &'static str| -> Result<usize> {
            md.get_u64(key)
                .map(|v| v as usize)
                .ok_or(ModelError::MissingMetadata(key))
        };

        let n_layers = req("llama.block_count")?;
        let d_model = req("llama.embedding_length")?;
        let n_heads = req("llama.attention.head_count")?;
        let ffn_dim = req("llama.feed_forward_length")?;
        let context_length = req("llama.context_length")?;
        let rms_eps = md.get_f32("llama.attention.layer_norm_rms_epsilon").ok_or(
            ModelError::MissingMetadata("llama.attention.layer_norm_rms_epsilon"),
        )?;

        if n_heads == 0 || !d_model.is_multiple_of(n_heads) {
            return Err(ModelError::InvalidConfig(
                "embedding_length must be a positive multiple of head_count",
            ));
        }
        let head_dim = d_model / n_heads;

        // Optional keys with Llama defaults.
        let n_kv_heads = md
            .get_u64("llama.attention.head_count_kv")
            .map_or(n_heads, |v| v as usize);
        let rope_theta = md.get_f32("llama.rope.freq_base").unwrap_or(10_000.0);
        let rope_dims = md
            .get_u64("llama.rope.dimension_count")
            .map_or(head_dim, |v| v as usize);

        // Vocabulary size from the tokenizer token list.
        let n_vocab = md
            .get_string_array("tokenizer.ggml.tokens")
            .map(<[String]>::len)
            .ok_or(ModelError::MissingMetadata("tokenizer.ggml.tokens"))?;

        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ModelError::InvalidConfig(
                "head_count must be a positive multiple of head_count_kv",
            ));
        }

        Ok(Self {
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            n_vocab,
            rms_eps,
            rope_theta,
            rope_dims,
            context_length,
        })
    }

    /// Query projection output width (`n_heads * head_dim`).
    #[must_use]
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Key/value projection output width (`n_kv_heads * head_dim`).
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}
