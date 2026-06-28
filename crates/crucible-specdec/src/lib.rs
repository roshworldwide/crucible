//! Lossless speculative sampling: the accept/reject/resample step of speculative decoding
//! (CLAUDE.md §6; Leviathan et al. 2023 / Chen et al.).
//!
//! A draft model proposes `K` tokens `x_1..x_K`, each sampled from a draft distribution
//! `q_i`; the main model produces a distribution `p_i` at each drafted position plus one bonus
//! position `p_{K+1}`. [`speculative_step`] commits the tokens the main model accepts: accept
//! `x_i` iff `rand() < min(1, p_i(x_i)/q_i(x_i))`, else resample one token from the residual
//! `normalize(max(0, p_i − q_i))` and stop; on full acceptance, sample one bonus token from
//! `p_{K+1}`. The output is distributed **exactly** as if sampled from the main model `p` — so
//! speculative decoding changes throughput, never the output law (**lossless**).
//!
//! The per-position acceptance probability equals the overlap `Σ_x min(p_i, q_i) = 1 −
//! TV(p_i, q_i)`: a better draft model means more overlap and more speedup, while losslessness
//! is independent of the draft's quality.
//!
//! This is the **standalone algorithm** over probability distributions — it runs no model. The
//! engine forms `p_i`/`q_i` (applying temperature/top-K/top-P) and orchestrates the draft/verify
//! loop; that integration is a later milestone. The same seeded [`SplitMix64`] the sampler uses
//! drives the acceptance coin and the categorical draws, so `(prompt, seed, params)` reproduces
//! the output (§2.5).
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant, air-gapped LLM
//! runtime. See `CLAUDE.md` for the constitution and `ARCHITECTURE.md` for responsibilities.
//! No `unsafe`.
//!
//! **Status:** Milestone 10 — lossless speculative sampling (accept/reject/resample).

mod error;

pub use error::{Result, SpecdecError};

use crucible_sampler::SplitMix64;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-specdec";

/// Tolerance for the "distribution sums to 1" validity check. Loose enough to absorb f32
/// accumulation over a large vocab, tight enough to catch a real normalization bug.
const SUM_TOLERANCE: f32 = 1e-3;

/// Verifies one speculative step, returning the tokens the main model commits.
///
/// `draft_tokens` are the `K` drafted tokens; `draft_dists` the `K` draft distributions
/// (`q_1..q_K`); `main_dists` the `K+1` main distributions (`p_1..p_{K+1}`, one per drafted
/// position plus a bonus). All distributions must be over the same vocab `V > 0`, be
/// non-negative and finite, and sum to `1.0` within [`SUM_TOLERANCE`]. `rng` is advanced in a
/// fixed order (one draw per accept test; then exactly one draw for the residual on the first
/// reject, or for the bonus on full acceptance), so a given seed reproduces the output.
///
/// Returns between `1` and `K + 1` token ids, each distributed exactly as the corresponding
/// main distribution (the lossless property).
///
/// # Errors
/// See [`SpecdecError`] — all are input-validation failures (counts, vocab lengths, token
/// range, distribution validity). With consistent inputs this function is total.
pub fn speculative_step(
    draft_tokens: &[u32],
    draft_dists: &[&[f32]],
    main_dists: &[&[f32]],
    rng: &mut SplitMix64,
) -> Result<Vec<u32>> {
    let k = draft_tokens.len();

    // 1. Counts: one draft distribution per drafted token, one main distribution per drafted
    //    position plus a bonus.
    if draft_dists.len() != k {
        return Err(SpecdecError::DraftDistCountMismatch {
            expected: k,
            actual: draft_dists.len(),
        });
    }
    if main_dists.len() != k + 1 {
        return Err(SpecdecError::MainDistCountMismatch {
            expected: k + 1,
            actual: main_dists.len(),
        });
    }

    // 2. Vocab agreement (main_dists is non-empty: it has k + 1 >= 1 entries).
    let v = main_dists[0].len();
    if v == 0 {
        return Err(SpecdecError::EmptyVocab);
    }
    for (index, d) in main_dists.iter().enumerate() {
        if d.len() != v {
            return Err(SpecdecError::VocabMismatch {
                kind: "main",
                index,
                expected: v,
                actual: d.len(),
            });
        }
    }
    for (index, d) in draft_dists.iter().enumerate() {
        if d.len() != v {
            return Err(SpecdecError::VocabMismatch {
                kind: "draft",
                index,
                expected: v,
                actual: d.len(),
            });
        }
    }

    // 3. Token range.
    for (index, &token) in draft_tokens.iter().enumerate() {
        if token as usize >= v {
            return Err(SpecdecError::TokenOutOfRange {
                index,
                token,
                vocab: v,
            });
        }
    }

    // 4. Distribution validity.
    for (index, d) in main_dists.iter().enumerate() {
        validate_distribution(d, "main", index)?;
    }
    for (index, d) in draft_dists.iter().enumerate() {
        validate_distribution(d, "draft", index)?;
    }

    // 5. Accept/reject loop. Indices are all in bounds by the validation above.
    let mut out = Vec::with_capacity(k + 1);
    for i in 0..k {
        let xi = draft_tokens[i] as usize;
        let p_i = main_dists[i];
        let q_i = draft_dists[i];
        let r = rng.next_f32();
        // Accept iff r < min(1, p(x_i)/q(x_i)). `q(x_i) == 0` is impossible for a token the
        // draft actually sampled; guard the division and treat it as the q→0⁺ accept limit.
        let accept = q_i[xi] <= 0.0 || r < (p_i[xi] / q_i[xi]).min(1.0);
        if accept {
            out.push(draft_tokens[i]);
            continue;
        }
        // Reject: resample from normalize(max(0, p_i − q_i)) and stop.
        out.push(sample_residual(p_i, q_i, rng));
        return Ok(out);
    }

    // 6. All K accepted: one bonus token from p_{K+1}.
    out.push(sample_categorical(main_dists[k], rng));
    Ok(out)
}

/// Validates `dist` is a finite, non-negative probability vector summing to `1.0` within
/// [`SUM_TOLERANCE`].
fn validate_distribution(dist: &[f32], kind: &'static str, index: usize) -> Result<()> {
    let mut sum = 0.0f32;
    for &p in dist {
        if !p.is_finite() {
            return Err(SpecdecError::InvalidDistribution {
                kind,
                index,
                reason: "non-finite entry",
            });
        }
        if p < 0.0 {
            return Err(SpecdecError::InvalidDistribution {
                kind,
                index,
                reason: "negative entry",
            });
        }
        sum += p;
    }
    if (sum - 1.0).abs() > SUM_TOLERANCE {
        return Err(SpecdecError::InvalidDistribution {
            kind,
            index,
            reason: "sum not within tolerance of 1.0",
        });
    }
    Ok(())
}

/// Draws one token id in `0..dist.len()` proportional to `dist`. Total. On the floating-point
/// rounding tail (no cumulative bucket trips) or a non-positive/non-finite total, returns the
/// last index — always a valid token, never off the end. `dist` is assumed non-empty.
fn sample_categorical(dist: &[f32], rng: &mut SplitMix64) -> u32 {
    let total: f32 = dist.iter().sum();
    let fallback = dist.len().saturating_sub(1) as u32;
    if total <= 0.0 || !total.is_finite() {
        return fallback;
    }
    let r = rng.next_f32() * total;
    let mut cum = 0.0f32;
    for (i, &p) in dist.iter().enumerate() {
        cum += p;
        if cum > r {
            return i as u32;
        }
    }
    fallback
}

/// Samples one token from the residual distribution `normalize(max(0, p − q))`.
///
/// The residual mass `Z = Σ max(0, p − q)` is zero only when `q ≥ p` everywhere, i.e. `q == p`
/// (up to rounding) — in which case the drafted token was already accepted, so this is
/// unreachable in theory. Defensively, on `Z == 0` (or non-finite) sample from `p` directly:
/// at the `q == p` limit the residual reduces to `p`, so the lossless target is preserved.
/// Draws exactly one `f32` on every path (so the caller's RNG advances branch-independently).
fn sample_residual(p: &[f32], q: &[f32], rng: &mut SplitMix64) -> u32 {
    let mut z = 0.0f32;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let d = pi - qi;
        if d > 0.0 {
            z += d;
        }
    }
    if z <= 0.0 || !z.is_finite() {
        return sample_categorical(p, rng);
    }
    let r = rng.next_f32() * z;
    let mut cum = 0.0f32;
    let mut last_positive = 0u32;
    for (i, (&pi, &qi)) in p.iter().zip(q.iter()).enumerate() {
        let d = pi - qi;
        if d > 0.0 {
            last_positive = i as u32;
            cum += d;
            if cum > r {
                return i as u32;
            }
        }
    }
    last_positive
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    /// THE headline test: the first output token is distributed exactly as the main model's
    /// first-position distribution `p_1`, regardless of the (different) draft `q_1`. Deterministic
    /// (seeds fixed → byte-identical histogram), yet a real bug blows past the TV tolerance.
    #[test]
    fn first_output_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let p1 = [0.5f32, 0.3, 0.15, 0.05];
        let q1 = [0.25f32; 4]; // deliberately different from p1
        let uni = [0.25f32; 4];
        let draft_dists: [&[f32]; 3] = [&q1, &uni, &uni];
        let main_dists: [&[f32]; 4] = [&p1, &uni, &uni, &uni];

        let mut counts = [0u32; V];
        for seed in 0..N {
            let mut rng = SplitMix64::new(u64::from(seed));
            // Losslessness requires each draft token to be SAMPLED from its q (the draft model's
            // job); the accept/residual machinery then makes the output distributed as p.
            let draft_tokens = [
                sample_categorical(&q1, &mut rng),
                sample_categorical(&uni, &mut rng),
                sample_categorical(&uni, &mut rng),
            ];
            let out = speculative_step(&draft_tokens, &draft_dists, &main_dists, &mut rng).unwrap();
            counts[out[0] as usize] += 1;
        }
        let mut tv = 0.0f32;
        for t in 0..V {
            let phat = counts[t] as f32 / N as f32;
            tv += (phat - p1[t]).abs();
        }
        tv *= 0.5;
        assert!(
            tv < 0.01,
            "TV(empirical, p1) = {tv} exceeded 0.01; counts = {counts:?}"
        );
    }

    #[test]
    fn full_acceptance_when_q_equals_p() {
        let d = [0.4f32, 0.3, 0.2, 0.1];
        let tokens = [0u32, 1, 2];
        let draft: [&[f32]; 3] = [&d, &d, &d];
        let main: [&[f32]; 4] = [&d, &d, &d, &d];
        for seed in 0..1000u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&tokens, &draft, &main, &mut rng).unwrap();
            assert_eq!(out.len(), 4, "all 3 drafts accepted + bonus");
            assert_eq!(&out[..3], &tokens);
            assert!((out[3] as usize) < 4);
        }
    }

    #[test]
    fn low_acceptance_rejects_and_redirects_to_residual() {
        let q = [0.99f32, 0.01]; // draft concentrates on token 0
        let p = [0.01f32, 0.99]; // main concentrates on token 1
        let tokens = [0u32]; // draft proposed token 0, which the main model dislikes
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];

        let mut rejects = 0;
        let mut out_is_zero = 0;
        for seed in 0..2000u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&tokens, &draft, &main, &mut rng).unwrap();
            if out.len() == 1 {
                rejects += 1; // rejected at position 0 (no bonus)
            }
            if out[0] == 0 {
                out_is_zero += 1;
            }
        }
        // p(0)/q(0) ≈ 0.0101 ⇒ ~99% rejection; residual max(0,p−q)=[0,0.98] ⇒ output token 1.
        assert!(
            rejects > 1800,
            "expected mostly rejections, got {rejects}/2000"
        );
        assert!(
            out_is_zero < 100,
            "out[0] should rarely be token 0, got {out_is_zero}"
        );
    }

    #[test]
    fn per_position_acceptance_rate_equals_overlap() {
        // overlap = Σ min(p,q) = min(.5,.8) + min(.5,.2) = 0.7.
        let p = [0.5f32, 0.5];
        let q = [0.8f32, 0.2];
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];

        let mut g = SplitMix64::new(123);
        let n = 20_000;
        let mut accepts = 0;
        for _ in 0..n {
            let x = u32::from(g.next_f32() >= 0.8); // draft token ~ q (token 0 w.p. 0.8)
            let tokens = [x];
            let mut rng = SplitMix64::new(g.next_u64());
            let out = speculative_step(&tokens, &draft, &main, &mut rng).unwrap();
            if out.len() == 2 {
                accepts += 1; // accepted ⇒ bonus ⇒ length 2
            }
        }
        let rate = f64::from(accepts) / f64::from(n);
        assert!(
            (rate - 0.7).abs() < 0.02,
            "accept rate {rate} != overlap 0.7"
        );
    }

    #[test]
    fn k_zero_returns_one_bonus_token() {
        let p = [0.7f32, 0.3];
        let main: [&[f32]; 1] = [&p];
        for seed in 0..100u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&[], &[], &main, &mut rng).unwrap();
            assert_eq!(out.len(), 1);
            assert!((out[0] as usize) < 2);
        }
    }

    #[test]
    fn input_validation_errors() {
        let d = [0.5f32, 0.5];
        let d3 = [0.3f32, 0.3, 0.4];
        let mut rng = SplitMix64::new(0);

        assert!(matches!(
            speculative_step(&[0], &[], &[&d[..], &d[..]], &mut rng),
            Err(SpecdecError::DraftDistCountMismatch {
                expected: 1,
                actual: 0
            })
        ));
        assert!(matches!(
            speculative_step(&[0], &[&d[..]], &[&d[..]], &mut rng),
            Err(SpecdecError::MainDistCountMismatch {
                expected: 2,
                actual: 1
            })
        ));
        let empty: [f32; 0] = [];
        assert!(matches!(
            speculative_step(&[], &[], &[&empty[..]], &mut rng),
            Err(SpecdecError::EmptyVocab)
        ));
        assert!(matches!(
            speculative_step(&[0], &[&d[..]], &[&d[..], &d3[..]], &mut rng),
            Err(SpecdecError::VocabMismatch {
                kind: "main",
                index: 1,
                ..
            })
        ));
        assert!(matches!(
            speculative_step(&[5], &[&d[..]], &[&d[..], &d[..]], &mut rng),
            Err(SpecdecError::TokenOutOfRange { token: 5, .. })
        ));
        let bad_sum = [0.5f32, 0.7];
        assert!(matches!(
            speculative_step(&[0], &[&bad_sum[..]], &[&d[..], &d[..]], &mut rng),
            Err(SpecdecError::InvalidDistribution { kind: "draft", .. })
        ));
        let neg = [1.5f32, -0.5];
        assert!(matches!(
            speculative_step(&[0], &[&neg[..]], &[&d[..], &d[..]], &mut rng),
            Err(SpecdecError::InvalidDistribution {
                reason: "negative entry",
                ..
            })
        ));
    }

    /// Losslessness at the **bonus** position: on full acceptance the bonus token must be
    /// distributed as `p_{K+1}`. Mirrors the first-token test at the fast-path output.
    #[test]
    fn bonus_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let d = [0.25f32; 4]; // positions 0..2: q == p ⇒ every draft accepted
        let p_bonus = [0.5f32, 0.3, 0.15, 0.05];
        let draft_dists: [&[f32]; 3] = [&d, &d, &d];
        let main_dists: [&[f32]; 4] = [&d, &d, &d, &p_bonus];

        let mut counts = [0u32; V];
        for seed in 0..N {
            let mut rng = SplitMix64::new(u64::from(seed));
            let tokens = [
                sample_categorical(&d, &mut rng),
                sample_categorical(&d, &mut rng),
                sample_categorical(&d, &mut rng),
            ];
            let out = speculative_step(&tokens, &draft_dists, &main_dists, &mut rng).unwrap();
            assert_eq!(out.len(), 4, "full acceptance ⇒ K drafts + bonus");
            counts[out[3] as usize] += 1;
        }
        let mut tv = 0.0f32;
        for t in 0..V {
            tv += (counts[t] as f32 / N as f32 - p_bonus[t]).abs();
        }
        tv *= 0.5;
        assert!(tv < 0.01, "bonus TV = {tv}; counts = {counts:?}");
    }

    /// Losslessness at a position **> 0**: forcing position 0 to always accept (`p_1 == q_1`),
    /// the second output token must be distributed as `p_2`. Catches a wrong-index / wrong-p
    /// mutation inside the accept/residual loop that the position-0 test cannot see.
    #[test]
    fn second_output_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let uni = [0.25f32; 4];
        let p2 = [0.5f32, 0.3, 0.15, 0.05];
        let q2 = [0.1f32, 0.2, 0.3, 0.4]; // deliberately different from p2
        let draft_dists: [&[f32]; 3] = [&uni, &q2, &uni];
        let main_dists: [&[f32]; 4] = [&uni, &p2, &uni, &uni];

        let mut counts = [0u32; V];
        for seed in 0..N {
            let mut rng = SplitMix64::new(u64::from(seed));
            let tokens = [
                sample_categorical(&uni, &mut rng), // x_1 ~ q_1
                sample_categorical(&q2, &mut rng),  // x_2 ~ q_2
                sample_categorical(&uni, &mut rng), // x_3 ~ q_3
            ];
            let out = speculative_step(&tokens, &draft_dists, &main_dists, &mut rng).unwrap();
            // p_1 == q_1 ⇒ position 0 always accepts ⇒ out[1] always exists.
            counts[out[1] as usize] += 1;
        }
        let mut tv = 0.0f32;
        for t in 0..V {
            tv += (counts[t] as f32 / N as f32 - p2[t]).abs();
        }
        tv *= 0.5;
        assert!(tv < 0.01, "position-1 TV = {tv}; counts = {counts:?}");
    }

    #[test]
    fn zero_probability_draft_token_is_accepted() {
        // q(token 0) == 0 (impossible for a real draft, but a valid distribution): the guard
        // treats it as the q→0⁺ accept limit, so token 0 is accepted with no division by zero.
        let q = [0.0f32, 0.5, 0.5];
        let p = [0.3f32, 0.3, 0.4];
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];
        for seed in 0..50u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&[0], &draft, &main, &mut rng).unwrap();
            assert_eq!(out.len(), 2); // accepted token 0 + bonus
            assert_eq!(out[0], 0);
        }
    }

    #[test]
    fn residual_samples_only_positive_residual_tokens() {
        let mut rng = SplitMix64::new(7);
        // residual = max(0, p − q) = max(0, [0.6, −0.6]) = [0.6, 0] ⇒ always token 0.
        let p = [0.8f32, 0.2];
        let q = [0.2f32, 0.8];
        for _ in 0..100 {
            assert_eq!(sample_residual(&p, &q, &mut rng), 0);
        }
        // Z == 0 fallback (q == p): samples from p, always a valid token.
        for _ in 0..100 {
            assert!((sample_residual(&p, &p, &mut rng) as usize) < 2);
        }
    }

    /// Builds a valid normalized distribution of length `v` from `g`.
    fn make_dist(g: &mut SplitMix64, v: usize) -> Vec<f32> {
        let mut d: Vec<f32> = (0..v).map(|_| g.next_f32() + 0.01).collect();
        let s: f32 = d.iter().sum();
        for x in &mut d {
            *x /= s;
        }
        d
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        /// Structural invariants for any valid input: bounded output length, in-range tokens,
        /// determinism (same seed ⇒ same output), and the prefix-accept shape.
        #[test]
        fn structural_invariants(
            v in 1usize..=8,
            k in 0usize..=5,
            seed in any::<u64>(),
            gen in any::<u64>(),
        ) {
            let mut g = SplitMix64::new(gen);
            let draft: Vec<Vec<f32>> = (0..k).map(|_| make_dist(&mut g, v)).collect();
            let main: Vec<Vec<f32>> = (0..k + 1).map(|_| make_dist(&mut g, v)).collect();
            let tokens: Vec<u32> = (0..k).map(|_| (g.next_u64() % v as u64) as u32).collect();
            let draft_refs: Vec<&[f32]> = draft.iter().map(Vec::as_slice).collect();
            let main_refs: Vec<&[f32]> = main.iter().map(Vec::as_slice).collect();

            let mut rng1 = SplitMix64::new(seed);
            let out = speculative_step(&tokens, &draft_refs, &main_refs, &mut rng1).unwrap();

            prop_assert!(!out.is_empty() && out.len() <= k + 1);
            for &t in &out {
                prop_assert!((t as usize) < v);
            }

            // Determinism: a fresh RNG with the same seed reproduces the output.
            let mut rng2 = SplitMix64::new(seed);
            let out2 = speculative_step(&tokens, &draft_refs, &main_refs, &mut rng2).unwrap();
            prop_assert_eq!(&out, &out2);

            // Prefix-accept shape: a full run keeps all K drafts then a bonus; a short run keeps
            // the accepted prefix then one resampled token.
            let m = out.len();
            if m == k + 1 {
                prop_assert_eq!(&out[..k], &tokens[..]);
            } else {
                prop_assert_eq!(&out[..m - 1], &tokens[..m - 1]);
            }
        }
    }
}
