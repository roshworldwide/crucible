use crate::error::{ModelError, Result};
use crucible_gguf::Metadata;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub n_vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dims: usize,
    pub context_length: usize,
}

impl ModelConfig {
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

        let n_kv_heads = md
            .get_u64("llama.attention.head_count_kv")
            .map_or(n_heads, |v| v as usize);
        let rope_theta = md.get_f32("llama.rope.freq_base").unwrap_or(10_000.0);
        let rope_dims = md
            .get_u64("llama.rope.dimension_count")
            .map_or(head_dim, |v| v as usize);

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

    #[must_use]
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}
