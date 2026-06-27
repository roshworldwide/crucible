//! Error type for `crucible-sampler`.

use thiserror::Error;

/// Errors returned by the sampler. Sampling is otherwise total: pathological logits
/// (NaN, all `-inf`, over-aggressive filters) never panic and always yield a valid id.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SamplerError {
    /// `sample` was called with an empty logits slice.
    #[error("cannot sample from empty logits")]
    EmptyLogits,
}

/// Convenience alias for fallible `crucible-sampler` operations.
pub type Result<T> = core::result::Result<T, SamplerError>;
