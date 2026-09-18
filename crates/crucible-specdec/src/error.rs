use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SpecdecError {
    #[error("expected {expected} main distributions (K+1), got {actual}")]
    MainDistCountMismatch {
        expected: usize,
        actual: usize,
    },

    #[error("expected {expected} draft distributions (K), got {actual}")]
    DraftDistCountMismatch {
        expected: usize,
        actual: usize,
    },

    #[error(
        "vocab length mismatch: {kind} distribution {index} has len {actual}, expected {expected}"
    )]
    VocabMismatch {
        kind: &'static str,
        index: usize,
        expected: usize,
        actual: usize,
    },

    #[error("empty vocab (V == 0): no token can be sampled")]
    EmptyVocab,

    #[error("draft token {token} at position {index} is out of range (vocab size {vocab})")]
    TokenOutOfRange {
        index: usize,
        token: u32,
        vocab: usize,
    },

    #[error("invalid {kind} distribution at index {index}: {reason}")]
    InvalidDistribution {
        kind: &'static str,
        index: usize,
        reason: &'static str,
    },
}

pub type Result<T> = core::result::Result<T, SpecdecError>;
