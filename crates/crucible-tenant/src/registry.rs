//! The in-memory tenant registry.

use crate::id::{Tenant, TenantId, TenantKey};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use std::collections::HashSet;

/// In-memory registry that mints 256-bit tenant identities and secret tag keys from a
/// ChaCha20 CSPRNG (CLAUDE.md §5).
///
/// Deterministic given its seed — so tests and audited deployments can reproduce the
/// identity stream — and cryptographically unpredictable given a random seed. Secret keys
/// travel with the returned [`Tenant`] handle and are not retained here.
pub struct TenantRegistry {
    rng: ChaCha20Rng,
    ids: HashSet<TenantId>,
}

impl TenantRegistry {
    /// Creates a registry whose identities derive deterministically from `seed`.
    #[must_use]
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            rng: ChaCha20Rng::from_seed(seed),
            ids: HashSet::new(),
        }
    }

    /// Mints a fresh tenant: a 256-bit identity and an independent 256-bit tag key, both
    /// drawn from the CSPRNG.
    ///
    /// The id-collision probability is ~2⁻²⁵⁶ (negligible); on the astronomically unlikely
    /// collision the id is re-drawn, so this is infallible.
    pub fn register(&mut self) -> Tenant {
        let id = loop {
            let mut bytes = [0u8; 32];
            self.rng.fill_bytes(&mut bytes); // rand_core 0.9 `fill_bytes` is infallible
            let candidate = TenantId::from_bytes(bytes);
            if !self.ids.contains(&candidate) {
                break candidate;
            }
        };
        let mut key_bytes = [0u8; 32];
        self.rng.fill_bytes(&mut key_bytes);
        self.ids.insert(id);
        Tenant::new(id, TenantKey::from_bytes(key_bytes))
    }

    /// Whether `id` is currently registered.
    #[must_use]
    pub fn contains(&self, id: TenantId) -> bool {
        self.ids.contains(&id)
    }

    /// The number of registered tenants.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the registry has no tenants.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Removes a tenant, returning whether it was present.
    pub fn remove(&mut self, id: TenantId) -> bool {
        self.ids.remove(&id)
    }
}
