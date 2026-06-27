//! Cache geometry.

use crate::error::CacheError;

/// Immutable geometry of a [`PagedKvCache`](crate::PagedKvCache), validated at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    /// KV pairs (positions) per page. CLAUDE.md §6 fixes this at 16; must be `> 0`.
    pub page_positions: usize,
    /// Floats stored per position (e.g. `2 * kv_dim` for packed key+value). Must be `> 0`.
    pub floats_per_position: usize,
    /// Per-tenant physical page quota — the width of each tenant's disjoint range. May be 0
    /// (a degenerate tenant that can hold no pages).
    pub pages_per_tenant: usize,
}

impl CacheConfig {
    /// A config with the constitution's fixed 16-positions-per-page geometry (§6).
    #[must_use]
    pub fn new(floats_per_position: usize, pages_per_tenant: usize) -> Self {
        Self {
            page_positions: 16,
            floats_per_position,
            pages_per_tenant,
        }
    }

    /// Floats in one full page = `page_positions * floats_per_position`, or `None` on overflow.
    #[must_use]
    pub fn floats_per_page(&self) -> Option<usize> {
        self.page_positions.checked_mul(self.floats_per_position)
    }

    /// Validates the geometry and returns the floats-per-page. A page must hold at least one
    /// position and one float.
    pub(crate) fn validate(&self) -> Result<usize, CacheError> {
        if self.page_positions == 0 {
            return Err(CacheError::InvalidConfig("page_positions must be > 0"));
        }
        if self.floats_per_position == 0 {
            return Err(CacheError::InvalidConfig("floats_per_position must be > 0"));
        }
        self.floats_per_page().ok_or(CacheError::CapacityExhausted)
    }
}
