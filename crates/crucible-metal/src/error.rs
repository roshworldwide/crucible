use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MetalError {
    #[error("no Metal device available")]
    NoDevice,

    #[error("MSL compilation failed: {0}")]
    Compile(String),

    #[error("pipeline creation failed: {0}")]
    PipelineCreation(String),

    #[error("{context}: length {actual} != expected {expected}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },

    #[error("zero/overflowing dimension: {context}")]
    ZeroDim {
        context: &'static str,
    },
}
