//! A simple per-sequence key/value cache.
//!
//! Holds the K and V vectors for every cached position, per layer, for ONE sequence.
//! The paged, per-tenant, cryptographically-isolated cache is `crucible-cache` (a later
//! milestone); this is the single-sequence stand-in the forward pass uses now.

/// Growing K/V storage, one flat `Vec<f32>` per layer (row-major by position).
#[derive(Debug, Clone)]
pub struct KvCache {
    kv_dim: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    /// Creates an empty cache for `n_layers` layers, each row being `kv_dim` floats.
    #[must_use]
    pub fn new(n_layers: usize, kv_dim: usize) -> Self {
        Self {
            kv_dim,
            k: vec![Vec::new(); n_layers],
            v: vec![Vec::new(); n_layers],
        }
    }

    /// Appends one position's `k`/`v` (each `kv_dim` floats) to `layer`. Out-of-range
    /// layers are ignored (the caller iterates valid layers), keeping this panic-free.
    pub fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        if let Some(buf) = self.k.get_mut(layer) {
            buf.extend_from_slice(k);
        }
        if let Some(buf) = self.v.get_mut(layer) {
            buf.extend_from_slice(v);
        }
    }

    /// All cached keys for `layer` (`[seq_len * kv_dim]`), or empty if out of range.
    #[must_use]
    pub fn keys(&self, layer: usize) -> &[f32] {
        self.k.get(layer).map_or(&[], Vec::as_slice)
    }

    /// All cached values for `layer` (`[seq_len * kv_dim]`), or empty if out of range.
    #[must_use]
    pub fn values(&self, layer: usize) -> &[f32] {
        self.v.get(layer).map_or(&[], Vec::as_slice)
    }

    /// Number of cached positions in `layer`.
    #[must_use]
    pub fn seq_len(&self, layer: usize) -> usize {
        if self.kv_dim == 0 {
            return 0;
        }
        self.k.get(layer).map_or(0, |b| b.len() / self.kv_dim)
    }

    /// Number of layers this cache holds.
    #[must_use]
    pub fn n_layers(&self) -> usize {
        self.k.len()
    }

    /// Clears all cached positions (resets the sequence) without freeing capacity.
    pub fn clear(&mut self) {
        for b in &mut self.k {
            b.clear();
        }
        for b in &mut self.v {
            b.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::KvCache;

    #[test]
    fn append_and_query() {
        let mut c = KvCache::new(2, 2); // 2 layers, kv_dim 2
        assert_eq!(c.seq_len(0), 0);
        c.append(0, &[1.0, 2.0], &[3.0, 4.0]);
        c.append(0, &[5.0, 6.0], &[7.0, 8.0]);
        assert_eq!(c.seq_len(0), 2);
        assert_eq!(c.keys(0), &[1.0, 2.0, 5.0, 6.0]);
        assert_eq!(c.values(0), &[3.0, 4.0, 7.0, 8.0]);
        assert_eq!(c.seq_len(1), 0); // untouched layer
        c.append(9, &[0.0, 0.0], &[0.0, 0.0]); // out of range → ignored, no panic
        c.clear();
        assert_eq!(c.seq_len(0), 0);
    }
}
