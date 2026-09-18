use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TokenizerError {
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    #[error("missing required metadata key `{0}`")]
    MissingMetadata(&'static str),

    #[error("unsupported tokenizer model `{0}` (only `llama`/SPM is supported)")]
    UnsupportedModel(String),

    #[error("vocab length mismatch: tokens={tokens}, scores={scores}, types={types}")]
    VocabLengthMismatch {
        tokens: usize,
        scores: usize,
        types: usize,
    },

    #[error("unknown token_type code {0}")]
    UnknownTokenType(i32),

    #[error("token id {id} out of range for vocab size {vocab}")]
    TokenOutOfRange {
        id: u32,
        vocab: usize,
    },
}

pub type Result<T> = core::result::Result<T, TokenizerError>;
