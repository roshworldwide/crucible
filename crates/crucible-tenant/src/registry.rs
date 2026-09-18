use crate::id::{Tenant, TenantId, TenantKey};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use std::collections::HashSet;

pub struct TenantRegistry {
    rng: ChaCha20Rng,
    ids: HashSet<TenantId>,
}

impl TenantRegistry {
    #[must_use]
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            rng: ChaCha20Rng::from_seed(seed),
            ids: HashSet::new(),
        }
    }

    pub fn register(&mut self) -> Tenant {
        let id = loop {
            let mut bytes = [0u8; 32];
            self.rng.fill_bytes(&mut bytes);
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

    #[must_use]
    pub fn contains(&self, id: TenantId) -> bool {
        self.ids.contains(&id)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn remove(&mut self, id: TenantId) -> bool {
        self.ids.remove(&id)
    }
}
