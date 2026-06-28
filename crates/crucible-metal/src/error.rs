//! Error type for the Metal GPU path.

use thiserror::Error;

/// Errors from `crucible-metal`'s GPU kernels.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MetalError {
    /// No usable Metal device (`Device::system_default()` was `None`) — e.g. a headless or CI
    /// host. An environment limitation, **not** a kernel bug.
    #[error("no Metal device available")]
    NoDevice,

    /// Runtime MSL compilation (`new_library_with_source`) failed.
    #[error("MSL compilation failed: {0}")]
    Compile(String),

    /// Locating the kernel function or building its compute pipeline failed.
    #[error("pipeline creation failed: {0}")]
    PipelineCreation(String),

    /// A buffer length did not match the product of the declared dimensions.
    #[error("{context}: length {actual} != expected {expected}")]
    DimensionMismatch {
        /// The expected length (from the declared dims).
        expected: usize,
        /// The provided length.
        actual: usize,
        /// Which operand the mismatch is for (`"a"` / `"b"`).
        context: &'static str,
    },

    /// A declared dimension was zero (or a dimension product overflowed `usize`).
    #[error("zero/overflowing dimension: {context}")]
    ZeroDim {
        /// A short description of the offending dimension.
        context: &'static str,
    },
}
