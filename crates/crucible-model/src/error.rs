use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ModelError {
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    #[error("core: {0}")]
    Core(#[from] crucible_core::CoreError),

    #[error("unsupported architecture `{0}` (only `llama` is supported)")]
    UnsupportedArchitecture(String),

    #[error("missing required metadata key `{0}`")]
    MissingMetadata(&'static str),

    #[error("invalid config: {0}")]
    InvalidConfig(&'static str),

    #[error("tensor `{tensor}`: expected {expected} elements, got {actual}")]
    ShapeMismatch {
        tensor: String,
        expected: usize,
        actual: usize,
    },

    #[error("token id {id} out of range for vocab size {vocab}")]
    TokenOutOfRange {
        id: usize,
        vocab: usize,
    },
}

pub type Result<T> = core::result::Result<T, ModelError>;
