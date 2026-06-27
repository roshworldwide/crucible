//! A small deterministic, seedable PRNG (`splitmix64`) for reproducible sampling.
//!
//! This is **not** a CSPRNG — token sampling needs reproducibility, not cryptographic
//! strength (CLAUDE.md §2.5). The tenant-identity CSPRNG (`rand_chacha`, §5) is a
//! separate concern in `crucible-tenant`. All arithmetic is `wrapping_*` because the
//! release profile enables `overflow-checks`.

/// The `splitmix64` generator: a single `u64` of state, fully determined by its seed.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next pseudo-random `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in `[0, 1)` (24 bits of randomness, never reaching 1.0).
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32; // top 24 bits → 0..2^24
        bits as f32 / (1u32 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn deterministic_from_seed() {
        let mut a = SplitMix64::new(123);
        let mut b = SplitMix64::new(123);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        // a different seed diverges
        let mut c = SplitMix64::new(124);
        assert_ne!(SplitMix64::new(123).next_u64(), c.next_u64());
    }

    #[test]
    fn f32_in_unit_range() {
        let mut r = SplitMix64::new(0xDEAD_BEEF);
        for _ in 0..10_000 {
            let x = r.next_f32();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
