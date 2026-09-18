use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SamplerError {
    #[error("cannot sample from empty logits")]
    EmptyLogits,
}

pub type Result<T> = core::result::Result<T, SamplerError>;
