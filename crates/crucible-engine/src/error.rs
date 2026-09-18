use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    #[error("gguf: {0}")]
    Gguf(#[from] crucible_gguf::GgufError),

    #[error("model: {0}")]
    Model(#[from] crucible_model::ModelError),

    #[error("tokenizer: {0}")]
    Tokenizer(#[from] crucible_tokenizer::TokenizerError),

    #[error("sampler: {0}")]
    Sampler(#[from] crucible_sampler::SamplerError),

    #[error("scheduler: {0}")]
    Scheduler(#[from] crucible_scheduler::SchedulerError),

    #[error("unknown request {0}")]
    UnknownRequest(crucible_scheduler::RequestId),

    #[error("empty prompt: nothing to generate from")]
    EmptyPrompt,

    #[error("prompt ({prompt_tokens} tokens) does not fit the context length {context_length}")]
    ContextExceeded {
        prompt_tokens: usize,
        context_length: usize,
    },

    #[error("vocab size mismatch: model {model}, tokenizer {tokenizer}")]
    VocabMismatch {
        model: usize,
        tokenizer: usize,
    },
}

pub type Result<T> = core::result::Result<T, EngineError>;
