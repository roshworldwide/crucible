use crate::request::RequestId;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchedulerError {
    #[error("invalid scheduler config: {0}")]
    InvalidConfig(&'static str),

    #[error("unknown request {0}")]
    UnknownRequest(RequestId),

    #[error("request {0} is not running")]
    NotRunning(RequestId),

    #[error("request {0} is already terminal")]
    AlreadyTerminal(RequestId),

    #[error("scheduler request-id counter exhausted")]
    CounterExhausted,
}

pub type Result<T> = core::result::Result<T, SchedulerError>;
