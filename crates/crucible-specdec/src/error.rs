//! Error type for `crucible-specdec`.

use thiserror::Error;

/// Errors returned by speculative-sampling verification.
///
/// Every variant is an *input-validation* failure: with well-formed, mutually consistent
/// distributions the algorithm is total and never errors (and never panics — §2.6).
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SpecdecError {
    /// `main_dists.len()` was not `draft_tokens.len() + 1`. One speculative step needs a main
    /// distribution at each of the `K` drafted positions plus one bonus position: exactly `K+1`.
    #[error("expected {expected} main distributions (K+1), got {actual}")]
    MainDistCountMismatch {
        /// Required count (`draft_tokens.len() + 1`).
        expected: usize,
        /// The provided count.
        actual: usize,
    },

    /// `draft_dists.len()` was not equal to `draft_tokens.len()` (`K`).
    #[error("expected {expected} draft distributions (K), got {actual}")]
    DraftDistCountMismatch {
        /// Required count (`draft_tokens.len()`).
        expected: usize,
        /// The provided count.
        actual: usize,
    },

    /// Two distributions had different vocab lengths. Every draft and main distribution must be
    /// over the same vocab `V`.
    #[error(
        "vocab length mismatch: {kind} distribution {index} has len {actual}, expected {expected}"
    )]
    VocabMismatch {
        /// Which family the offending distribution is in (`"main"` or `"draft"`).
        kind: &'static str,
        /// Index of the offending distribution within its slice.
        index: usize,
        /// The agreed vocab length `V` (from the first main distribution).
        expected: usize,
        /// This distribution's length.
        actual: usize,
    },

    /// The vocab length `V` was zero — there is no token to sample.
    #[error("empty vocab (V == 0): no token can be sampled")]
    EmptyVocab,

    /// A drafted token id was `>= V`.
    #[error("draft token {token} at position {index} is out of range (vocab size {vocab})")]
    TokenOutOfRange {
        /// Position of the offending token in `draft_tokens`.
        index: usize,
        /// The offending token id.
        token: u32,
        /// The vocab size `V`.
        vocab: usize,
    },

    /// A distribution was not a valid probability vector: it had a negative or non-finite entry,
    /// or its sum was not within tolerance of `1.0`.
    #[error("invalid {kind} distribution at index {index}: {reason}")]
    InvalidDistribution {
        /// Which family (`"main"` or `"draft"`).
        kind: &'static str,
        /// Index within that family's slice.
        index: usize,
        /// Human-readable reason (negative entry / non-finite / bad sum).
        reason: &'static str,
    },
}

/// Convenience alias for fallible `crucible-specdec` operations.
pub type Result<T> = core::result::Result<T, SpecdecError>;
