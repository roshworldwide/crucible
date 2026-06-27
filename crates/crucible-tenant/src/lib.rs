//! Tenant registry: 256-bit identities (ChaCha20 CSPRNG) and AES-256 page tags.
//!
//! With `crucible-cache`, this crate holds the isolation invariant (CLAUDE.md §2.4).
//! The [`PageTag`] is the tamper-evidence **seal**, not the primary wall — the disjoint
//! page allocator in `crucible-cache` is the wall. A [`Tenant`] handle carries both the
//! public [`TenantId`] and the secret tag key; since every cache operation takes a
//! `&Tenant`, a caller can only ever act as a tenant it holds.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant, air-gapped LLM
//! runtime. See `CLAUDE.md` for the constitution, `ARCHITECTURE.md` for component
//! responsibilities, and `ISOLATION_MODEL.md` for the guarantee. No `unsafe`.
//!
//! **Status:** Milestone 7a — identities, registry, and AES-256 page-tag seal.

mod id;
mod registry;
mod tag;

pub use id::{Tenant, TenantId, TenantKey};
pub use registry::TenantRegistry;
pub use tag::PageTag;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-tenant";

#[cfg(test)]
mod tests {
    use super::*;

    const SEED_A: [u8; 32] = [7u8; 32];
    const SEED_B: [u8; 32] = [9u8; 32];

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[test]
    fn register_mints_distinct_identities() {
        let mut reg = TenantRegistry::new(SEED_A);
        let ids: Vec<TenantId> = (0..64).map(|_| reg.register().id()).collect();
        for (i, a) in ids.iter().enumerate() {
            for b in &ids[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(reg.len(), 64);
        assert!(!reg.is_empty());
        assert!(reg.contains(ids[0]));
    }

    #[test]
    fn registry_is_deterministic_from_seed() {
        let mut r1 = TenantRegistry::new(SEED_A);
        let mut r2 = TenantRegistry::new(SEED_A);
        let (t1, t2) = (r1.register(), r2.register());
        assert_eq!(t1.id(), t2.id());
        // Same seed ⇒ same secret key ⇒ identical tags for the same input.
        let c = [1.0f32, 2.0, 3.0];
        assert_eq!(t1.tag(5, &c), t2.tag(5, &c));
    }

    #[test]
    fn different_seeds_give_different_identities() {
        let a = TenantRegistry::new(SEED_A).register().id();
        let b = TenantRegistry::new(SEED_B).register().id();
        assert_ne!(a, b);
    }

    #[test]
    fn register_mints_distinct_keys() {
        use std::collections::HashSet;
        let mut reg = TenantRegistry::new(SEED_A);
        let tenants: Vec<Tenant> = (0..32).map(|_| reg.register()).collect();
        // Every secret tag key is distinct (a fixed/constant-key mutant fails here) — the
        // forgery-resistance premise of the seal does not rest on identity difference alone.
        let keys: HashSet<[u8; 32]> = tenants.iter().map(|t| *t.key_bytes()).collect();
        assert_eq!(keys.len(), tenants.len());
        // The key is independent of the identity (an id-as-key mutant fails here).
        for t in &tenants {
            assert_ne!(t.key_bytes(), t.id().as_bytes());
        }
    }

    #[test]
    fn remove_reports_presence() {
        let mut reg = TenantRegistry::new(SEED_A);
        let id = reg.register().id();
        assert!(reg.contains(id));
        assert!(reg.remove(id));
        assert!(!reg.contains(id));
        assert!(!reg.remove(id)); // already gone
        assert!(reg.is_empty());
    }

    #[test]
    fn tag_verifies_for_its_own_tenant() {
        let mut reg = TenantRegistry::new(SEED_A);
        let t = reg.register();
        let c = [0.5f32, -1.0, 3.25];
        let tag = t.tag(42, &c);
        assert!(t.verify_tag(42, &c, &tag));
    }

    #[test]
    fn tag_is_forgery_resistant_across_tenants() {
        let mut reg = TenantRegistry::new(SEED_A);
        let (a, b) = (reg.register(), reg.register());
        let c = [1.0f32, 2.0];
        let tag_a = a.tag(3, &c);
        // Different identity AND different secret key ⇒ different tag; B cannot verify A's.
        assert_ne!(tag_a, b.tag(3, &c));
        assert!(!b.verify_tag(3, &c, &tag_a));
    }

    #[test]
    fn tag_detects_tampering() {
        let mut reg = TenantRegistry::new(SEED_A);
        let t = reg.register();
        let c = [1.0f32, 2.0, 3.0];
        let tag = t.tag(7, &c);

        // Tamper with the contents.
        let mut tampered = c;
        tampered[1] = 2.0001;
        assert!(!t.verify_tag(7, &tampered, &tag));
        // Tamper with the logical page id.
        assert!(!t.verify_tag(8, &c, &tag));
        // Tamper with the tag bytes.
        let mut bad = *tag.as_bytes();
        bad[0] ^= 0x01;
        assert!(!t.verify_tag(7, &c, &PageTag::from_bytes(bad)));
    }

    #[test]
    fn tag_distinguishes_page_and_length() {
        let mut reg = TenantRegistry::new(SEED_A);
        let t = reg.register();
        let c = [1.0f32, 2.0, 3.0];
        // Same contents, different logical page ⇒ different tag.
        assert_ne!(t.tag(1, &c), t.tag(2, &c));
        // Length is bound: [1.0,2.0] must not verify against the tag for [1.0,2.0,0.0].
        let tag_two = t.tag(1, &[1.0, 2.0]);
        assert!(!t.verify_tag(1, &[1.0, 2.0, 0.0], &tag_two));
    }

    #[test]
    fn empty_contents_tag_roundtrips() {
        let mut reg = TenantRegistry::new(SEED_A);
        let t = reg.register();
        let tag = t.tag(0, &[]);
        assert!(t.verify_tag(0, &[], &tag));
        assert!(!t.verify_tag(0, &[1.0], &tag));
    }

    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// For any page id and contents, a tag verifies under its own tenant, fails under a
        /// different tenant, and fails if any content float is perturbed.
        #[test]
        fn tag_roundtrip_and_isolation(
            page in any::<u64>(),
            contents in prop::collection::vec(-1e6f32..1e6f32, 0..40),
            flip in 0usize..40,
        ) {
            let mut reg = TenantRegistry::new(SEED_A);
            let (a, b) = (reg.register(), reg.register());
            let tag = a.tag(page, &contents);
            prop_assert!(a.verify_tag(page, &contents, &tag));
            prop_assert!(!b.verify_tag(page, &contents, &tag));

            if !contents.is_empty() {
                let mut tampered = contents.clone();
                let i = flip % contents.len();
                tampered[i] = f32::from_bits(tampered[i].to_bits() ^ 1);
                if tampered[i].to_bits() != contents[i].to_bits() {
                    prop_assert!(!a.verify_tag(page, &tampered, &tag));
                }
            }
        }
    }
}
