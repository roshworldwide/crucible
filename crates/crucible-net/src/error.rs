use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NetError {
    #[error("invalid bind address {addr:?}: {source}")]
    InvalidAddr {
        addr: String,
        source: std::net::AddrParseError,
    },

    #[error("failed to bind {addr:?}: {source}")]
    Bind {
        addr: String,
        source: std::io::Error,
    },

    #[error("failed to build the async runtime: {source}")]
    Runtime {
        source: std::io::Error,
    },

    #[error("server error: {source}")]
    Serve {
        source: std::io::Error,
    },
}

pub type Result<T> = core::result::Result<T, NetError>;
