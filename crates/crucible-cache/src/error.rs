use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CacheError {
    #[error("invalid cache config: {0}")]
    InvalidConfig(&'static str),

    #[error("tenant not present in cache")]
    UnknownTenant,

    #[error("tenant already added to cache")]
    TenantAlreadyAdded,

    #[error("logical page {logical} not allocated for this tenant")]
    UnknownPage {
        logical: u64,
    },

    #[error("position {pos} out of range (0..{page_positions})")]
    PositionOutOfRange {
        pos: usize,
        page_positions: usize,
    },

    #[error("slot length {actual} != expected {expected} floats per position")]
    LengthMismatch {
        expected: usize,
        actual: usize,
    },

    #[error("tenant page quota exhausted")]
    QuotaExhausted,

    #[error("cache capacity exhausted (address overflow)")]
    CapacityExhausted,

    #[error("access denied: physical page outside tenant range")]
    AccessDenied,

    #[error("page tag mismatch")]
    TagMismatch,
}

pub type Result<T> = core::result::Result<T, CacheError>;
