//! Error type for `crucible-net`.

use thiserror::Error;

/// Errors from `crucible-net` server setup and lifecycle.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NetError {
    /// The bind address string could not be parsed as `host:port`.
    #[error("invalid bind address {addr:?}: {source}")]
    InvalidAddr {
        /// The offending address string.
        addr: String,
        /// The underlying parse error.
        source: std::net::AddrParseError,
    },

    /// Binding the inbound TCP listener failed (port in use, permission denied, ...).
    #[error("failed to bind {addr:?}: {source}")]
    Bind {
        /// The address we tried to bind.
        addr: String,
        /// The underlying OS error.
        source: std::io::Error,
    },

    /// The internal Tokio runtime could not be constructed.
    #[error("failed to build the async runtime: {source}")]
    Runtime {
        /// The underlying runtime build error.
        source: std::io::Error,
    },

    /// The server terminated with an I/O error (not a clean shutdown).
    #[error("server error: {source}")]
    Serve {
        /// The underlying serve error.
        source: std::io::Error,
    },
}

/// Convenience alias for fallible `crucible-net` operations.
pub type Result<T> = core::result::Result<T, NetError>;
