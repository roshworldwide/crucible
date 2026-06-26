//! Dequantized model weights, loaded by tensor name from a GGUF file.
//!
//! All weights are dequantized to `f32` at load. Projection matrices are stored
//! row-major `[out, in]`, matching `crucible_core::matmul_bt(act[1,in], W[out,in])`.

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crucible_gguf::GgufFile;

/// The weights of a single transformer block.
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// RMSNorm gain before attention (`[d_model]`).
    pub attn_norm: Vec<f32>,
    /// Query projection (`[q_dim, d_model]`).
    pub wq: Vec<f32>,
    /// Key projection (`[kv_dim, d_model]`).
    pub wk: Vec<f32>,
    /// Value projection (`[kv_dim, d_model]`).
    pub wv: Vec<f32>,
    /// Attention output projection (`[d_model, q_dim]`).
    pub wo: Vec<f32>,
    /// RMSNorm gain before the FFN (`[d_model]`).
    pub ffn_norm: Vec<f32>,
    /// SwiGLU gate projection (`[ffn_dim, d_model]`).
    pub w_gate: Vec<f32>,
    /// SwiGLU up projection (`[ffn_dim, d_model]`).
    pub w_up: Vec<f32>,
    /// FFN down projection (`[d_model, ffn_dim]`).
    pub w_down: Vec<f32>,
}

/// All weights of a model.
#[derive(Debug, Clone)]
pub struct Weights {
    /// Token embedding table (`[n_vocab, d_model]`, row-major by token).
    pub token_embd: Vec<f32>,
    /// Per-block weights.
    pub layers: Vec<LayerWeights>,
    /// Final RMSNorm gain (`[d_model]`).
    pub output_norm: Vec<f32>,
    /// LM head (`[n_vocab, d_model]`); tied to `token_embd` if absent in the file.
    pub output: Vec<f32>,
}

impl Weights {
    /// Loads and dequantizes every weight named by the Llama tensor convention,
    /// validating each tensor's element count against `cfg`.
    ///
    /// # Errors
    /// [`ModelError::Gguf`] (incl. a missing tensor) or [`ModelError::ShapeMismatch`].
    pub fn load(gguf: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let d = cfg.d_model;
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());

        let dq = |name: &str, expect: usize| -> Result<Vec<f32>> {
            let v = gguf.dequantize(name)?;
            if v.len() != expect {
                return Err(ModelError::ShapeMismatch {
                    tensor: name.to_owned(),
                    expected: expect,
                    actual: v.len(),
                });
            }
            Ok(v)
        };

        let token_embd = dq("token_embd.weight", cfg.n_vocab * d)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(LayerWeights {
                attn_norm: dq(&format!("blk.{i}.attn_norm.weight"), d)?,
                wq: dq(&format!("blk.{i}.attn_q.weight"), q_dim * d)?,
                wk: dq(&format!("blk.{i}.attn_k.weight"), kv_dim * d)?,
                wv: dq(&format!("blk.{i}.attn_v.weight"), kv_dim * d)?,
                wo: dq(&format!("blk.{i}.attn_output.weight"), d * q_dim)?,
                ffn_norm: dq(&format!("blk.{i}.ffn_norm.weight"), d)?,
                w_gate: dq(&format!("blk.{i}.ffn_gate.weight"), cfg.ffn_dim * d)?,
                w_up: dq(&format!("blk.{i}.ffn_up.weight"), cfg.ffn_dim * d)?,
                w_down: dq(&format!("blk.{i}.ffn_down.weight"), d * cfg.ffn_dim)?,
            });
        }

        let output_norm = dq("output_norm.weight", d)?;
        // Many models tie the LM head to the embedding table (no `output.weight`).
        let output = if gguf.tensor("output.weight").is_some() {
            dq("output.weight", cfg.n_vocab * d)?
        } else {
            token_embd.clone()
        };

        Ok(Self {
            token_embd,
            layers,
            output_norm,
            output,
        })
    }
}
