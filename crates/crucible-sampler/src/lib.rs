//! Token samplers: greedy, temperature, top-K, top-P, and min-P, with a seeded,
//! reproducible RNG (CLAUDE.md §6, §2.5).
//!
//! `(seed, logits, params)` deterministically reproduce the same token sequence. Built on
//! the stable softmax in `crucible-core`; no `unsafe`. See `CLAUDE.md`.
//!
//! **Status:** Milestone 5 — greedy / temperature / top-K / top-P / min-P sampling with a
//! hand-rolled `splitmix64` RNG.

mod error;
mod params;
mod rng;

pub use error::{Result, SamplerError};
pub use params::SamplingParams;
pub use rng::SplitMix64;

use crucible_core::softmax_in_place;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-sampler";

/// A stateful, seeded token sampler.
///
/// Each call advances the RNG, so repeated calls with the same seed, logits, and params
/// reproduce the same token sequence (§2.5).
pub struct Sampler {
    rng: SplitMix64,
}

impl Sampler {
    /// Creates a sampler seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
        }
    }

    /// Samples the next token id from `logits` under `params`.
    ///
    /// `temperature <= 0` (or NaN) is greedy (argmax). Otherwise the logits are
    /// temperature-scaled, softmaxed, then truncated by top-K → top-P → min-P, and one
    /// token is drawn proportional to the surviving candidate probabilities. Always returns
    /// an id in `[0, logits.len())`.
    ///
    /// Note: temperature is applied *before* the truncation filters, which differs from
    /// llama.cpp's stochastic order. Greedy decoding (the §2.5 bit-identical target) uses
    /// the separate argmax path and is unaffected; matching the stochastic chain exactly is
    /// later real-model-parity work.
    ///
    /// # Errors
    /// [`SamplerError::EmptyLogits`] if `logits` is empty.
    pub fn sample(&mut self, logits: &[f32], params: &SamplingParams) -> Result<u32> {
        if logits.is_empty() {
            return Err(SamplerError::EmptyLogits);
        }
        // `<= 0` and NaN (e.g. a malformed config field) both route to greedy, so the
        // documented `temperature <= 0 => argmax` contract is never silently bypassed.
        if params.temperature <= 0.0 || params.temperature.is_nan() {
            return Ok(argmax(logits));
        }

        // Temperature-scaled softmax → probabilities.
        let inv = 1.0 / params.temperature;
        let mut probs: Vec<f32> = logits.iter().map(|&l| l * inv).collect();
        softmax_in_place(&mut probs);

        // Candidates sorted by descending probability, ties broken by ascending id
        // (total_cmp is a total order, so this is deterministic even with NaN).
        let mut cands: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p))
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        apply_filters(&mut cands, params);
        Ok(self.choose(&cands))
    }

    /// Draws one id from the (already filtered, descending) candidates by walking the
    /// cumulative probability. Falls back to the last candidate on NaN/rounding so it
    /// never panics and always returns a valid id.
    fn choose(&mut self, cands: &[(u32, f32)]) -> u32 {
        let total: f32 = cands.iter().map(|&(_, p)| p).sum();
        let fallback = cands.last().map_or(0, |&(id, _)| id);
        if total <= 0.0 || !total.is_finite() {
            return fallback;
        }
        let r = self.rng.next_f32() * total;
        let mut cum = 0.0;
        for &(id, p) in cands {
            cum += p;
            if cum > r {
                return id;
            }
        }
        fallback
    }
}

/// Index of the maximum logit (lowest index on ties).
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if l > best_v {
            best_v = l;
            best = i as u32;
        }
    }
    best
}

/// Applies top-K → top-P → min-P truncation to descending-sorted candidates in place.
/// Always leaves at least one candidate.
fn apply_filters(cands: &mut Vec<(u32, f32)>, params: &SamplingParams) {
    // top-K: keep the K highest.
    if params.top_k > 0 && params.top_k < cands.len() {
        cands.truncate(params.top_k);
    }

    // top-P (nucleus): keep the shortest descending prefix reaching cumulative `top_p`.
    if params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in cands.iter() {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    // min-P: keep tokens with prob >= min_p * max_prob (max is the first candidate).
    if params.min_p > 0.0 {
        if let Some(&top) = cands.first() {
            let threshold = params.min_p * top.1;
            cands.retain(|&(_, p)| p >= threshold);
            if cands.is_empty() {
                cands.push(top); // never drop everything (guards min_p > 1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SamplerError, SamplingParams};
    use proptest::prelude::*;

    #[test]
    fn temperature_zero_is_argmax() {
        let mut s = Sampler::new(0);
        // max 3.5 first appears at index 1.
        let logits = [0.1, 3.5, -1.0, 3.5, 2.0];
        assert_eq!(s.sample(&logits, &SamplingParams::greedy()).unwrap(), 1);
    }

    #[test]
    fn empty_logits_errors() {
        let mut s = Sampler::new(0);
        assert!(matches!(
            s.sample(&[], &SamplingParams::greedy()),
            Err(SamplerError::EmptyLogits)
        ));
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let logits = [1.0, 2.0, 3.0, 0.5, 1.5];
        let p = SamplingParams::greedy().with_temperature(1.0);
        let draw = |seed| {
            let mut s = Sampler::new(seed);
            (0..20)
                .map(|_| s.sample(&logits, &p).unwrap())
                .collect::<Vec<u32>>()
        };
        assert_eq!(draw(42), draw(42));
        assert_ne!(draw(42), draw(43));
    }

    #[test]
    fn top_k_restricts_to_k_highest() {
        // A flat-ish distribution so the top-K truncation is load-bearing: the tail
        // would be sampled often without it (proving the filter, not just the shape).
        let logits = [3.0, 2.9, 2.8, 2.7, 2.6];
        let mut s = Sampler::new(7);
        let p = SamplingParams::greedy().with_temperature(1.0).with_top_k(2);
        for _ in 0..400 {
            let id = s.sample(&logits, &p).unwrap();
            assert!(
                id == 0 || id == 1,
                "top_k=2 sampled id {id} outside the top 2"
            );
        }
        // With top-K disabled, the tail IS reached.
        let off = SamplingParams::greedy().with_temperature(1.0);
        let saw_tail = (0..500).any(|_| s.sample(&logits, &off).unwrap() >= 2);
        assert!(
            saw_tail,
            "flat distribution should reach the tail without top-K"
        );
    }

    #[test]
    fn top_p_nucleus_truncates() {
        // softmax(ln p) reproduces probs ≈ [0.5, 0.3, 0.15, 0.05].
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.15f32.ln(), 0.05f32.ln()];
        let mut s = Sampler::new(5);
        // top_p=0.75 keeps {0, 1} (cum 0.5 then 0.8 ≥ 0.75).
        let p = SamplingParams::greedy()
            .with_temperature(1.0)
            .with_top_p(0.75);
        for _ in 0..300 {
            let id = s.sample(&logits, &p).unwrap();
            assert!(id == 0 || id == 1, "top_p=0.75 sampled tail id {id}");
        }
        // top_p=0.3: the first token alone reaches 0.5 ≥ 0.3 → only id 0.
        let p = SamplingParams::greedy()
            .with_temperature(1.0)
            .with_top_p(0.3);
        for _ in 0..50 {
            assert_eq!(s.sample(&logits, &p).unwrap(), 0);
        }
        // top_p=1.0 (disabled): the tail is reachable.
        let off = SamplingParams::greedy().with_temperature(1.0);
        let saw_tail = (0..500).any(|_| s.sample(&logits, &off).unwrap() >= 2);
        assert!(saw_tail, "top_p disabled should allow tail tokens");
    }

    #[test]
    fn temperature_shapes_the_distribution() {
        let logits = [3.0, 2.0, 1.0, 0.0]; // clear argmax at id 0
        let argmax_count = |temperature: f32| {
            let mut s = Sampler::new(99);
            let p = SamplingParams::greedy().with_temperature(temperature);
            (0..500)
                .filter(|_| s.sample(&logits, &p).unwrap() == 0)
                .count()
        };
        let low = argmax_count(0.1); // very peaked → id 0 dominates
        let high = argmax_count(5.0); // flat → id 0 much less dominant
        assert!(low > 450, "low-temp argmax count too small: {low}/500");
        assert!(
            high < low,
            "high temp ({high}) should be flatter than low ({low})"
        );
    }

    #[test]
    fn nan_temperature_is_greedy() {
        // A NaN temperature must not silently fall through to uniform sampling.
        let mut s = Sampler::new(0);
        let logits = [0.1, 5.0, 2.0];
        let p = SamplingParams::greedy().with_temperature(f32::NAN);
        for _ in 0..20 {
            assert_eq!(s.sample(&logits, &p).unwrap(), 1); // argmax
        }
    }

    #[test]
    fn min_p_keeps_only_the_dominant_token() {
        let logits = [0.0, 1.0, 8.0, 2.0]; // id 2 dominates after softmax
        let p = SamplingParams::greedy()
            .with_temperature(1.0)
            .with_min_p(0.99);
        let mut s = Sampler::new(1);
        for _ in 0..50 {
            assert_eq!(s.sample(&logits, &p).unwrap(), 2);
        }
    }

    #[test]
    fn handles_pathological_logits() {
        let mut s = Sampler::new(0);
        let p = SamplingParams::greedy().with_temperature(1.0);
        for logits in [
            vec![f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY],
            vec![2.0, 2.0, 2.0],
            vec![1.0, f32::NAN, 0.5],
            vec![5.0],
        ] {
            let id = s.sample(&logits, &p).unwrap();
            assert!((id as usize) < logits.len());
        }
    }

    proptest! {
        /// The result is always a valid token id, for any logits/params/seed.
        #[test]
        fn always_in_range(
            logits in prop::collection::vec(-20.0f32..20.0, 1..200),
            temperature in 0.0f32..3.0,
            top_k in 0usize..50,
            top_p in 0.0f32..1.0,
            min_p in 0.0f32..1.0,
            seed in any::<u64>(),
        ) {
            let p = SamplingParams { temperature, top_k, top_p, min_p };
            let mut s = Sampler::new(seed);
            let id = s.sample(&logits, &p).unwrap();
            prop_assert!((id as usize) < logits.len());
        }

        /// temperature == 0 always returns an argmax id.
        #[test]
        fn temp_zero_is_argmax(
            logits in prop::collection::vec(-20.0f32..20.0, 1..200),
            seed in any::<u64>(),
        ) {
            let mut s = Sampler::new(seed);
            let id = s.sample(&logits, &SamplingParams::greedy()).unwrap();
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            prop_assert_eq!(logits[id as usize], max);
        }

        /// Same seed ⇒ same draw.
        #[test]
        fn reproducible(
            logits in prop::collection::vec(-20.0f32..20.0, 1..100),
            seed in any::<u64>(),
        ) {
            let p = SamplingParams::greedy().with_temperature(0.8);
            let mut a = Sampler::new(seed);
            let mut b = Sampler::new(seed);
            prop_assert_eq!(a.sample(&logits, &p).unwrap(), b.sample(&logits, &p).unwrap());
        }
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
