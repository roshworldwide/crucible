mod error;
mod multi;
mod params;

pub use error::{EngineError, Result};
pub use multi::{MultiTenantEngine, StepOutcome};
pub use params::{GenerateParams, Generation};
pub use crucible_sampler::SamplingParams;
pub use crucible_scheduler::{Priority, RequestId, SchedulerConfig};
pub use crucible_tenant::{Tenant, TenantId, TenantRegistry};

use crucible_gguf::GgufFile;
use crucible_model::Model;
use crucible_sampler::Sampler;
use crucible_tokenizer::Tokenizer;
use std::path::Path;

pub const CRATE_NAME: &str = "crucible-engine";

pub struct Engine {
    model: Model,
    tokenizer: Tokenizer,
}

impl Engine {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let gguf = GgufFile::open(path)?;
        Self::from_gguf(&gguf)
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model = Model::from_gguf(gguf)?;
        let tokenizer = Tokenizer::from_gguf(gguf)?;
        let (m, t) = (model.config().n_vocab, tokenizer.vocab_size());
        if m != t {
            return Err(EngineError::VocabMismatch {
                model: m,
                tokenizer: t,
            });
        }
        Ok(Self { model, tokenizer })
    }

    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn generate(&self, prompt: &str, params: &GenerateParams) -> Result<Generation> {
        self.generate_stream(prompt, params, |_| {})
    }

    pub fn generate_stream(
        &self,
        prompt: &str,
        params: &GenerateParams,
        mut on_token: impl FnMut(u32),
    ) -> Result<Generation> {
        let prompt_ids = self.tokenizer.encode(prompt, params.add_bos, false);
        if prompt_ids.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }

        let ctx = self.model.config().context_length;
        if prompt_ids.len() >= ctx {
            return Err(EngineError::ContextExceeded {
                prompt_tokens: prompt_ids.len(),
                context_length: ctx,
            });
        }
        let eos = self.tokenizer.eos_id();
        let mut cache = self.model.new_cache();
        let mut sampler = Sampler::new(params.seed);
        let mut pos = 0usize;

        let mut logits = Vec::new();
        for &tok in &prompt_ids {
            logits = self.model.forward(tok as usize, pos, &mut cache)?;
            pos += 1;
        }

        let mut tokens = Vec::new();
        let mut stopped_on_eos = false;
        while tokens.len() < params.max_tokens && pos < ctx {
            let next = sampler.sample(&logits, &params.sampling)?;
            if Some(next) == eos {
                stopped_on_eos = true;
                break;
            }
            tokens.push(next);
            on_token(next);
            logits = self.model.forward(next as usize, pos, &mut cache)?;
            pos += 1;
        }

        let text = self.tokenizer.decode(&tokens)?;
        Ok(Generation {
            prompt_tokens: prompt_ids.len(),
            tokens,
            text,
            stopped_on_eos,
        })
    }
}

#[cfg(feature = "test-fixtures")]
pub mod fixtures {
    #[must_use]
    pub fn toy_engine_gguf(eos: u32, add_space_prefix: bool) -> Vec<u8> {
        crate::test_support::toy_engine_gguf(eos, add_space_prefix)
    }
}

#[cfg(any(test, feature = "test-fixtures"))]
mod test_support {

    fn fill(n: usize, salt: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.37 + salt).sin() * 0.25)
            .collect()
    }

    struct GgufBuilder {
        kv: Vec<u8>,
        kv_count: u64,
        tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                kv: Vec::new(),
                kv_count: 0,
                tensors: Vec::new(),
            }
        }
        fn string(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn kv_string(&mut self, key: &str, v: &str) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            Self::string(&mut self.kv, v);
            self.kv_count += 1;
        }
        fn kv_u32(&mut self, key: &str, v: u32) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&4u32.to_le_bytes());
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }
        fn kv_u64(&mut self, key: &str, v: u64) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&10u32.to_le_bytes());
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }
        fn kv_f32(&mut self, key: &str, v: f32) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&6u32.to_le_bytes());
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }
        fn kv_bool(&mut self, key: &str, v: bool) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&7u32.to_le_bytes());
            self.kv.push(u8::from(v));
            self.kv_count += 1;
        }
        fn kv_string_array(&mut self, key: &str, vals: &[&str]) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                Self::string(&mut self.kv, v);
            }
            self.kv_count += 1;
        }
        fn kv_f32_array(&mut self, key: &str, vals: &[f32]) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&6u32.to_le_bytes());
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                self.kv.extend_from_slice(&x.to_le_bytes());
            }
            self.kv_count += 1;
        }
        fn kv_i32_array(&mut self, key: &str, vals: &[i32]) {
            Self::string(&mut self.kv, key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&5u32.to_le_bytes());
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                self.kv.extend_from_slice(&(x as u32).to_le_bytes());
            }
            self.kv_count += 1;
        }
        fn tensor(&mut self, name: &str, dims: &[u64], data: Vec<f32>) {
            self.tensors.push((name.to_owned(), dims.to_vec(), data));
        }
        fn build(self) -> Vec<u8> {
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
                Self::string(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&0u32.to_le_bytes());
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

    pub(crate) fn toy_engine_gguf(eos: u32, add_space_prefix: bool) -> Vec<u8> {
        let (d, n_vocab, ffn): (u64, u64, u64) = (4, 8, 8);
        let (n_heads, n_kv, head_dim): (u64, u64, u64) = (2, 1, 2);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let usz = |x: u64| x as usize;

        let mut b = GgufBuilder::new();
        b.kv_string("general.architecture", "llama");
        b.kv_u64("llama.block_count", 1);
        b.kv_u64("llama.embedding_length", d);
        b.kv_u64("llama.attention.head_count", n_heads);
        b.kv_u64("llama.attention.head_count_kv", n_kv);
        b.kv_u64("llama.feed_forward_length", ffn);
        b.kv_u64("llama.context_length", 32);
        b.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);

        let tokens = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}the",
            "cat",
            "sat",
            "\u{2581}",
            "s",
        ];
        let types = [2i32, 3, 3, 1, 1, 1, 1, 1];
        let scores = [0.0f32, 0.0, 0.0, -1.0, -2.0, -2.0, -3.0, -3.0];
        b.kv_string("tokenizer.ggml.model", "llama");
        b.kv_string_array("tokenizer.ggml.tokens", &tokens);
        b.kv_f32_array("tokenizer.ggml.scores", &scores);
        b.kv_i32_array("tokenizer.ggml.token_type", &types);
        b.kv_u32("tokenizer.ggml.bos_token_id", 1);
        b.kv_u32("tokenizer.ggml.eos_token_id", eos);
        b.kv_u32("tokenizer.ggml.unknown_token_id", 0);
        b.kv_bool("tokenizer.ggml.add_space_prefix", add_space_prefix);

        b.tensor(
            "token_embd.weight",
            &[d, n_vocab],
            fill(usz(d * n_vocab), 1.0),
        );
        b.tensor("blk.0.attn_norm.weight", &[d], fill(usz(d), 2.0));
        b.tensor(
            "blk.0.attn_q.weight",
            &[d, q_dim],
            fill(usz(q_dim * d), 3.0),
        );
        b.tensor(
            "blk.0.attn_k.weight",
            &[d, kv_dim],
            fill(usz(kv_dim * d), 4.0),
        );
        b.tensor(
            "blk.0.attn_v.weight",
            &[d, kv_dim],
            fill(usz(kv_dim * d), 5.0),
        );
        b.tensor(
            "blk.0.attn_output.weight",
            &[q_dim, d],
            fill(usz(d * q_dim), 6.0),
        );
        b.tensor("blk.0.ffn_norm.weight", &[d], fill(usz(d), 7.0));
        b.tensor("blk.0.ffn_gate.weight", &[d, ffn], fill(usz(ffn * d), 8.0));
        b.tensor("blk.0.ffn_up.weight", &[d, ffn], fill(usz(ffn * d), 9.0));
        b.tensor("blk.0.ffn_down.weight", &[ffn, d], fill(usz(d * ffn), 10.0));
        b.tensor("output_norm.weight", &[d], fill(usz(d), 11.0));
        b.tensor("output.weight", &[d, n_vocab], fill(usz(n_vocab * d), 12.0));
        b.build()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::toy_engine_gguf;
    use super::{
        Engine, EngineError, GenerateParams, MultiTenantEngine, Priority, SamplingParams,
        SchedulerConfig, StepOutcome, TenantRegistry,
    };
    use crucible_gguf::GgufFile;

    fn stochastic(seed: u64, max_tokens: usize) -> GenerateParams {
        GenerateParams::default()
            .with_max_tokens(max_tokens)
            .with_seed(seed)
            .with_sampling(SamplingParams::greedy().with_temperature(1.0))
    }

    fn engine(eos: u32) -> Engine {
        let g = GgufFile::from_bytes(&toy_engine_gguf(eos, true)).unwrap();
        Engine::from_gguf(&g).unwrap()
    }

    #[test]
    fn greedy_generation_is_deterministic() {
        let e = engine(99);
        let p = GenerateParams::default().with_max_tokens(6);
        let a = e.generate("the cat", &p).unwrap();
        let b = e.generate("the cat", &p).unwrap();
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.text, b.text);
        assert!(a.tokens.len() <= 6);
        assert!(a
            .tokens
            .iter()
            .all(|&t| (t as usize) < e.tokenizer().vocab_size()));
    }

    #[test]
    fn fills_exact_token_budget() {
        let e = engine(99);
        let out = e
            .generate("the", &GenerateParams::default().with_max_tokens(3))
            .unwrap();
        assert_eq!(out.tokens.len(), 3);
        assert!(!out.stopped_on_eos);
        assert!(out.prompt_tokens >= 1);
    }

    #[test]
    fn greedy_sequence_is_a_known_golden() {
        let e = engine(99);
        let out = e
            .generate("the cat", &GenerateParams::default().with_max_tokens(8))
            .unwrap();
        assert_eq!(out.tokens, vec![3, 6, 1, 4, 3, 6, 1, 4]);
    }

    #[test]
    fn stops_at_context_length() {
        let e = engine(99);
        let out = e
            .generate("cat", &GenerateParams::default().with_max_tokens(64))
            .unwrap();
        assert_eq!(out.prompt_tokens + out.tokens.len(), 32);
        assert!(!out.stopped_on_eos);
    }

    #[test]
    fn prompt_exceeding_context_errors() {
        let e = engine(99);
        let prompt = "cat ".repeat(40);
        assert!(matches!(
            e.generate(&prompt, &GenerateParams::default()),
            Err(EngineError::ContextExceeded { .. })
        ));
    }

    #[test]
    fn max_tokens_zero_generates_nothing() {
        let e = engine(99);
        let mut calls = 0;
        let out = e
            .generate_stream("the", &GenerateParams::default().with_max_tokens(0), |_| {
                calls += 1
            })
            .unwrap();
        assert!(out.tokens.is_empty());
        assert_eq!(out.text, "");
        assert!(!out.stopped_on_eos);
        assert_eq!(calls, 0);
    }

    #[test]
    fn seeded_stochastic_reproducible_and_seed_matters() {
        let e = engine(99);
        let stochastic = |seed| {
            let p = GenerateParams::default()
                .with_max_tokens(8)
                .with_seed(seed)
                .with_sampling(SamplingParams::greedy().with_temperature(1.0));
            e.generate("the cat sat", &p).unwrap().tokens
        };
        let greedy = e
            .generate("the cat sat", &GenerateParams::default().with_max_tokens(8))
            .unwrap()
            .tokens;
        assert_eq!(stochastic(7), stochastic(7));
        assert_ne!(stochastic(7), stochastic(8));
        assert_ne!(stochastic(7), greedy);
    }

    #[test]
    fn stops_on_eos() {
        let p = GenerateParams::default().with_max_tokens(6);
        let first = *engine(99)
            .generate("the cat", &p)
            .unwrap()
            .tokens
            .first()
            .unwrap();
        let out = engine(first).generate("the cat", &p).unwrap();
        assert!(out.tokens.is_empty());
        assert!(out.stopped_on_eos);
    }

    #[test]
    fn empty_prompt_without_bos_errors() {
        let g = GgufFile::from_bytes(&toy_engine_gguf(99, false)).unwrap();
        let e = Engine::from_gguf(&g).unwrap();
        let p = GenerateParams::default().with_add_bos(false);
        assert!(matches!(e.generate("", &p), Err(EngineError::EmptyPrompt)));
    }

    #[test]
    fn streaming_emits_each_token() {
        let e = engine(99);
        let p = GenerateParams::default().with_max_tokens(5);
        let mut streamed = Vec::new();
        let out = e.generate_stream("cat", &p, |t| streamed.push(t)).unwrap();
        assert_eq!(streamed, out.tokens);
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[test]
    fn interleaved_requests_match_single_tenant_baselines() {
        let base = engine(99);
        let pa = stochastic(7, 6);
        let pb = stochastic(13, 5);
        let base_a = base.generate("the cat", &pa).unwrap();
        let base_b = base.generate("cat sat", &pb).unwrap();
        assert_ne!(
            base_a.tokens, base_b.tokens,
            "baselines must differ (non-vacuous)"
        );

        let mut reg = TenantRegistry::new([3u8; 32]);
        let (ta, tb) = (reg.register(), reg.register());
        let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(4)).unwrap();
        let a1 = mte.submit(&ta, "the cat", &pa, Priority::Normal).unwrap();
        let b1 = mte.submit(&tb, "cat sat", &pb, Priority::High).unwrap();
        let a2 = mte.submit(&ta, "the cat", &pa, Priority::Low).unwrap();
        mte.run_to_completion().unwrap();

        let oa1 = mte.take_result(a1).unwrap();
        let ob1 = mte.take_result(b1).unwrap();
        let oa2 = mte.take_result(a2).unwrap();
        assert_eq!(
            oa1.tokens, base_a.tokens,
            "tenant A perturbed by interleaving"
        );
        assert_eq!(oa1.text, base_a.text);
        assert_eq!(
            ob1.tokens, base_b.tokens,
            "tenant B perturbed by interleaving"
        );
        assert_eq!(
            oa2.tokens, base_a.tokens,
            "identical requests must match (private caches)"
        );
    }

    #[test]
    fn generate_blocking_matches_engine_generate() {
        let base = engine(99);
        let p = stochastic(42, 6);
        let baseline = base.generate("the cat", &p).unwrap();

        let mut reg = TenantRegistry::new([1u8; 32]);
        let t = reg.register();
        let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(2)).unwrap();
        let out = mte.generate_blocking(&t, "the cat", &p).unwrap();
        assert_eq!(out.tokens, baseline.tokens);
        assert_eq!(out.text, baseline.text);
        assert_eq!(out.prompt_tokens, baseline.prompt_tokens);
        assert_eq!(out.stopped_on_eos, baseline.stopped_on_eos);
    }

    #[test]
    fn multi_tenant_run_is_deterministic() {
        let run = || {
            let mut reg = TenantRegistry::new([5u8; 32]);
            let (ta, tb) = (reg.register(), reg.register());
            let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(3)).unwrap();
            let a = mte
                .submit(&ta, "the cat", &stochastic(7, 6), Priority::Normal)
                .unwrap();
            let b = mte
                .submit(&tb, "cat sat", &stochastic(7, 6), Priority::High)
                .unwrap();
            mte.run_to_completion().unwrap();
            (
                mte.take_result(a).unwrap().tokens,
                mte.take_result(b).unwrap().tokens,
            )
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn respects_per_request_max_tokens() {
        let mut reg = TenantRegistry::new([6u8; 32]);
        let t = reg.register();
        let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(2)).unwrap();
        let out = mte
            .generate_blocking(&t, "the", &GenerateParams::default().with_max_tokens(3))
            .unwrap();
        assert_eq!(out.tokens.len(), 3);
    }

    #[test]
    fn cancel_removes_a_request_and_idles() {
        let mut reg = TenantRegistry::new([2u8; 32]);
        let t = reg.register();
        let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(2)).unwrap();
        let id = mte
            .submit(
                &t,
                "the cat",
                &GenerateParams::default().with_max_tokens(100),
                Priority::Normal,
            )
            .unwrap();
        mte.step().unwrap();
        mte.cancel(id).unwrap();
        assert!(mte.take_result(id).is_none());
        assert!(matches!(
            mte.cancel(id),
            Err(EngineError::UnknownRequest(_))
        ));
        assert_eq!(mte.step().unwrap(), StepOutcome::Idle);
    }

    #[test]
    fn submit_rejects_overlong_prompt() {
        let mut reg = TenantRegistry::new([4u8; 32]);
        let t = reg.register();
        let mut mte = MultiTenantEngine::new(engine(99), SchedulerConfig::new(2)).unwrap();
        let long = "cat ".repeat(40);
        assert!(matches!(
            mte.submit(&t, &long, &GenerateParams::default(), Priority::Normal),
            Err(EngineError::ContextExceeded { .. })
        ));
    }
}
