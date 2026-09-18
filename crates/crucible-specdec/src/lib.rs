mod error;

pub use error::{Result, SpecdecError};

use crucible_sampler::SplitMix64;

pub const CRATE_NAME: &str = "crucible-specdec";

const SUM_TOLERANCE: f32 = 1e-3;

pub fn speculative_step(
    draft_tokens: &[u32],
    draft_dists: &[&[f32]],
    main_dists: &[&[f32]],
    rng: &mut SplitMix64,
) -> Result<Vec<u32>> {
    let k = draft_tokens.len();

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

    for (index, &token) in draft_tokens.iter().enumerate() {
        if token as usize >= v {
            return Err(SpecdecError::TokenOutOfRange {
                index,
                token,
                vocab: v,
            });
        }
    }

    for (index, d) in main_dists.iter().enumerate() {
        validate_distribution(d, "main", index)?;
    }
    for (index, d) in draft_dists.iter().enumerate() {
        validate_distribution(d, "draft", index)?;
    }

    let mut out = Vec::with_capacity(k + 1);
    for i in 0..k {
        let xi = draft_tokens[i] as usize;
        let p_i = main_dists[i];
        let q_i = draft_dists[i];
        let r = rng.next_f32();
        let accept = q_i[xi] <= 0.0 || r < (p_i[xi] / q_i[xi]).min(1.0);
        if accept {
            out.push(draft_tokens[i]);
            continue;
        }
        out.push(sample_residual(p_i, q_i, rng));
        return Ok(out);
    }

    out.push(sample_categorical(main_dists[k], rng));
    Ok(out)
}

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

    #[test]
    fn first_output_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let p1 = [0.5f32, 0.3, 0.15, 0.05];
        let q1 = [0.25f32; 4];
        let uni = [0.25f32; 4];
        let draft_dists: [&[f32]; 3] = [&q1, &uni, &uni];
        let main_dists: [&[f32]; 4] = [&p1, &uni, &uni, &uni];

        let mut counts = [0u32; V];
        for seed in 0..N {
            let mut rng = SplitMix64::new(u64::from(seed));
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
        let q = [0.99f32, 0.01];
        let p = [0.01f32, 0.99];
        let tokens = [0u32];
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];

        let mut rejects = 0;
        let mut out_is_zero = 0;
        for seed in 0..2000u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&tokens, &draft, &main, &mut rng).unwrap();
            if out.len() == 1 {
                rejects += 1;
            }
            if out[0] == 0 {
                out_is_zero += 1;
            }
        }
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
        let p = [0.5f32, 0.5];
        let q = [0.8f32, 0.2];
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];

        let mut g = SplitMix64::new(123);
        let n = 20_000;
        let mut accepts = 0;
        for _ in 0..n {
            let x = u32::from(g.next_f32() >= 0.8);
            let tokens = [x];
            let mut rng = SplitMix64::new(g.next_u64());
            let out = speculative_step(&tokens, &draft, &main, &mut rng).unwrap();
            if out.len() == 2 {
                accepts += 1;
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

    #[test]
    fn bonus_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let d = [0.25f32; 4];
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

    #[test]
    fn second_output_token_is_distributed_as_the_main_model() {
        const N: u32 = 200_000;
        const V: usize = 4;
        let uni = [0.25f32; 4];
        let p2 = [0.5f32, 0.3, 0.15, 0.05];
        let q2 = [0.1f32, 0.2, 0.3, 0.4];
        let draft_dists: [&[f32]; 3] = [&uni, &q2, &uni];
        let main_dists: [&[f32]; 4] = [&uni, &p2, &uni, &uni];

        let mut counts = [0u32; V];
        for seed in 0..N {
            let mut rng = SplitMix64::new(u64::from(seed));
            let tokens = [
                sample_categorical(&uni, &mut rng),
                sample_categorical(&q2, &mut rng),
                sample_categorical(&uni, &mut rng),
            ];
            let out = speculative_step(&tokens, &draft_dists, &main_dists, &mut rng).unwrap();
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
        let q = [0.0f32, 0.5, 0.5];
        let p = [0.3f32, 0.3, 0.4];
        let draft: [&[f32]; 1] = [&q];
        let main: [&[f32]; 2] = [&p, &p];
        for seed in 0..50u64 {
            let mut rng = SplitMix64::new(seed);
            let out = speculative_step(&[0], &draft, &main, &mut rng).unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(out[0], 0);
        }
    }

    #[test]
    fn residual_samples_only_positive_residual_tokens() {
        let mut rng = SplitMix64::new(7);
        let p = [0.8f32, 0.2];
        let q = [0.2f32, 0.8];
        for _ in 0..100 {
            assert_eq!(sample_residual(&p, &q, &mut rng), 0);
        }
        for _ in 0..100 {
            assert!((sample_residual(&p, &p, &mut rng) as usize) < 2);
        }
    }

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

            let mut rng2 = SplitMix64::new(seed);
            let out2 = speculative_step(&tokens, &draft_refs, &main_refs, &mut rng2).unwrap();
            prop_assert_eq!(&out, &out2);

            let m = out.len();
            if m == k + 1 {
                prop_assert_eq!(&out[..k], &tokens[..]);
            } else {
                prop_assert_eq!(&out[..m - 1], &tokens[..m - 1]);
            }
        }
    }
}
