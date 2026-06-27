//! Error type for `crucible-cache`.

use thiserror::Error;

/// Errors from paged-KV-cache operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CacheError {
    /// The cache geometry is invalid (a page would hold zero positions or zero floats).
    #[error("invalid cache config: {0}")]
    InvalidConfig(&'static str),

    /// The tenant has not been added to this cache.
    #[error("tenant not present in cache")]
    UnknownTenant,

    /// The tenant was already added to this cache.
    #[error("tenant already added to cache")]
    TenantAlreadyAdded,

    /// The logical page is not currently allocated for this tenant.
    #[error("logical page {logical} not allocated for this tenant")]
    UnknownPage {
        /// The unmapped logical page id.
        logical: u64,
    },

    /// The position index is outside `0..page_positions`.
    #[error("position {pos} out of range (0..{page_positions})")]
    PositionOutOfRange {
        /// The offending position index.
        pos: usize,
        /// The page's position count.
        page_positions: usize,
    },

    /// A read/write slice length did not equal `floats_per_position`.
    #[error("slot length {actual} != expected {expected} floats per position")]
    LengthMismatch {
        /// Expected length (`floats_per_position`).
        expected: usize,
        /// The provided length.
        actual: usize,
    },

    /// The tenant's physical page quota is full and nothing is evictable.
    #[error("tenant page quota exhausted")]
    QuotaExhausted,

    /// Physical address arithmetic overflowed `usize` (config too large for this machine).
    #[error("cache capacity exhausted (address overflow)")]
    CapacityExhausted,

    /// A resolved physical page fell outside the caller's range — the isolation **wall**
    /// fired. Unreachable in correct code; surfaced (not only `debug_assert`ed) so a future
    /// refactor that broke the invariant would fail loudly even in release.
    #[error("access denied: physical page outside tenant range")]
    AccessDenied,

    /// AES-256 page-tag verification failed — the tamper-evidence **seal** fired.
    #[error("page tag mismatch")]
    TagMismatch,
}

/// Convenience alias for fallible `crucible-cache` operations.
pub type Result<T> = core::result::Result<T, CacheError>;
