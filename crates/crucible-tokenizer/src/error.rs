//! Error types for `crucible-tokenizer`.

use thiserror::Error;

/// Errors returned while loading a vocabulary or decoding token ids.
///
/// Note: [`crate::Tokenizer::encode`] is infallible (it always produces some
/// segmentation via byte fallback), so it does not return this type.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TokenizerError {
    /// An error from the GGUF loader (`crucible-gguf`).
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    /// A required `tokenizer.ggml.*` metadata key was absent.
    #[error("missing required metadata key `{0}`")]
    MissingMetadata(&'static str),

    /// `tokenizer.ggml.model` was present but not a SentencePiece (`llama`) vocabulary.
    #[error("unsupported tokenizer model `{0}` (only `llama`/SPM is supported)")]
    UnsupportedModel(String),

    /// The `tokens`, `scores`, and `token_type` arrays had mismatched lengths.
    #[error("vocab length mismatch: tokens={tokens}, scores={scores}, types={types}")]
    VocabLengthMismatch {
        /// Length of the `tokens` array.
        tokens: usize,
        /// Length of the `scores` array.
        scores: usize,
        /// Length of the `token_type` array.
        types: usize,
    },

    /// A `token_type` value was not one of the known SPM type codes (1..=6).
    #[error("unknown token_type code {0}")]
    UnknownTokenType(i32),

    /// A token id supplied to [`crate::Tokenizer::decode`] was `>= vocab_size`.
    #[error("token id {id} out of range for vocab size {vocab}")]
    TokenOutOfRange {
        /// The offending token id.
        id: u32,
        /// The vocabulary size.
        vocab: usize,
    },
}

/// Convenience alias for fallible `crucible-tokenizer` operations.
pub type Result<T> = core::result::Result<T, TokenizerError>;
