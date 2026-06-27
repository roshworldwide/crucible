//! Error type for `crucible-scheduler`.

use crate::request::RequestId;
use thiserror::Error;

/// Errors from scheduler operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchedulerError {
    /// The scheduler config is invalid (a zero batch size or aging stride).
    #[error("invalid scheduler config: {0}")]
    InvalidConfig(&'static str),

    /// No request exists with this id.
    #[error("unknown request {0}")]
    UnknownRequest(RequestId),

    /// The operation requires the request to be running, but it is not.
    #[error("request {0} is not running")]
    NotRunning(RequestId),

    /// The request is already in a terminal state (finished or cancelled).
    #[error("request {0} is already terminal")]
    AlreadyTerminal(RequestId),

    /// The monotonic request-id counter is exhausted.
    #[error("scheduler request-id counter exhausted")]
    CounterExhausted,
}

/// Convenience alias for fallible `crucible-scheduler` operations.
pub type Result<T> = core::result::Result<T, SchedulerError>;
