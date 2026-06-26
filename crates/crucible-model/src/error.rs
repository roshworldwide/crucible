//! Error types for `crucible-model`.

use thiserror::Error;

/// Errors returned while loading a model or running its forward pass.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ModelError {
    /// An error from the GGUF loader (`crucible-gguf`).
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    /// An error from a core math kernel (`crucible-core`).
    #[error("core: {0}")]
    Core(#[from] crucible_core::CoreError),

    /// The model's `general.architecture` is not one this crate supports.
    #[error("unsupported architecture `{0}` (only `llama` is supported)")]
    UnsupportedArchitecture(String),

    /// A required metadata key was absent.
    #[error("missing required metadata key `{0}`")]
    MissingMetadata(&'static str),

    /// A config invariant was violated (e.g. `embedding_length` not divisible by `head_count`).
    #[error("invalid config: {0}")]
    InvalidConfig(&'static str),

    /// A loaded tensor's element count did not match the config.
    #[error("tensor `{tensor}`: expected {expected} elements, got {actual}")]
    ShapeMismatch {
        /// The tensor's name.
        tensor: String,
        /// Element count the config implied.
        expected: usize,
        /// Element count actually loaded.
        actual: usize,
    },

    /// A token id was outside `[0, vocab_size)`.
    #[error("token id {id} out of range for vocab size {vocab}")]
    TokenOutOfRange {
        /// The offending token id.
        id: usize,
        /// The model's vocabulary size.
        vocab: usize,
    },
}

/// Convenience alias for fallible `crucible-model` operations.
pub type Result<T> = core::result::Result<T, ModelError>;
