use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crucible_gguf::GgufFile;

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Weights {
    pub token_embd: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
}

impl Weights {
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
