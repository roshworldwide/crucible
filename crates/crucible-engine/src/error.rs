//! Error type for `crucible-engine`.

use thiserror::Error;

/// Errors returned while loading an engine or generating.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// An error from the GGUF loader.
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    /// An error from the model (config/weights/forward).
    #[error("model: {0}")]
    Model(#[from] crucible_model::ModelError),

    /// An error from the tokenizer.
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] crucible_tokenizer::TokenizerError),

    /// An error from the sampler.
    #[error("sampler: {0}")]
    Sampler(#[from] crucible_sampler::SamplerError),

    /// An error from the scheduler (multi-tenant engine).
    #[error("scheduler: {0}")]
    Scheduler(#[from] crucible_scheduler::SchedulerError),

    /// No request with this id exists in the multi-tenant engine.
    #[error("unknown request {0}")]
    UnknownRequest(crucible_scheduler::RequestId),

    /// The prompt produced no tokens to generate from (empty prompt with `add_bos = false`).
    #[error("empty prompt: nothing to generate from")]
    EmptyPrompt,

    /// The prompt fills or exceeds the model's context window, leaving no room to generate.
    #[error("prompt ({prompt_tokens} tokens) does not fit the context length {context_length}")]
    ContextExceeded {
        /// Number of prompt tokens (including BOS if added).
        prompt_tokens: usize,
        /// The model's context length.
        context_length: usize,
    },

    /// The model and tokenizer disagree on vocabulary size (a malformed or mismatched file).
    #[error("vocab size mismatch: model {model}, tokenizer {tokenizer}")]
    VocabMismatch {
        /// The model's vocabulary size (`config().n_vocab`).
        model: usize,
        /// The tokenizer's vocabulary size.
        tokenizer: usize,
    },
}

/// Convenience alias for fallible `crucible-engine` operations.
pub type Result<T> = core::result::Result<T, EngineError>;
