//! Server configuration, deserialized from a TOML file (CLAUDE.md §5).

use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

/// Server configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)] // a typo'd key is a clear error, not a silent default
pub struct Config {
    /// Path to the GGUF model file to load.
    pub model_path: PathBuf,
    /// Inbound bind address, e.g. `"127.0.0.1:8080"`. A plain string (NOT a `SocketAddr` — naming
    /// that type here would trip `lint-no-outbound`, §2.2); `crucible-net` parses it.
    #[serde(default = "default_bind")]
    pub bind: String,
    /// Scheduler max batch size (within-tenant). Must be `> 0`.
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: usize,
    /// Default new-token budget when a request omits `max_tokens`; also the clamp ceiling.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Base RNG seed for generation (reproducibility, §2.5).
    #[serde(default)]
    pub seed: u64,
    /// Default sampling temperature when a request omits `temperature` (`0.0` ⇒ greedy).
    #[serde(default)]
    pub temperature: f32,
}

fn default_bind() -> String {
    "127.0.0.1:8080".to_owned()
}
fn default_max_batch_size() -> usize {
    8
}
fn default_max_tokens() -> u32 {
    256
}

impl Config {
    /// Reads and parses a TOML config file, then validates it.
    ///
    /// # Errors
    /// [`ServerError::Io`] (read), [`ServerError::Toml`] (parse), or
    /// [`ServerError::InvalidConfig`] (semantic validation).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ServerError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ServerError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let config: Config = toml::from_str(&text)?;
        config.validate()?;
        Ok(config)
    }

    /// Validates the semantic constraints the type system cannot express.
    pub(crate) fn validate(&self) -> Result<(), ServerError> {
        if self.max_batch_size == 0 {
            return Err(ServerError::InvalidConfig("max_batch_size must be > 0"));
        }
        if self.max_tokens == 0 {
            return Err(ServerError::InvalidConfig("max_tokens must be > 0"));
        }
        // Only a cheap shape check — crucible-net does the real parse and surfaces InvalidAddr.
        if !self.bind.contains(':') {
            return Err(ServerError::InvalidConfig("bind must be \"host:port\""));
        }
        Ok(())
    }
}

/// Errors raised while configuring or starting the server.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ServerError {
    /// Reading the config file failed.
    #[error("reading config {path}: {source}")]
    Io {
        /// The config path that could not be read.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Parsing the TOML config failed.
    #[error("parsing config: {0}")]
    Toml(#[from] toml::de::Error),

    /// The config parsed but violated a semantic constraint.
    #[error("invalid config: {0}")]
    InvalidConfig(&'static str),

    /// Loading the model or building the engine failed.
    #[error("engine: {0}")]
    Engine(#[from] crucible_engine::EngineError),

    /// The server failed to bind or serve (surfaced by `crucible-net`).
    #[error("net: {0}")]
    Net(#[from] crucible_net::NetError),
}

#[cfg(test)]
mod tests {
    use super::{Config, ServerError};
    use std::path::PathBuf;

    #[test]
    fn parses_a_full_config() {
        let toml = r#"
            model_path = "model.gguf"
            bind = "0.0.0.0:9000"
            max_batch_size = 4
            max_tokens = 128
            seed = 7
            temperature = 0.8
        "#;
        let c: Config = toml::from_str(toml).unwrap();
        assert_eq!(c.model_path, PathBuf::from("model.gguf"));
        assert_eq!(c.bind, "0.0.0.0:9000");
        assert_eq!(c.max_batch_size, 4);
        assert_eq!(c.max_tokens, 128);
        assert_eq!(c.seed, 7);
        assert!((c.temperature - 0.8).abs() < 1e-6);
        c.validate().unwrap();
    }

    #[test]
    fn applies_defaults() {
        let c: Config = toml::from_str(r#"model_path = "m.gguf""#).unwrap();
        assert_eq!(c.bind, "127.0.0.1:8080");
        assert_eq!(c.max_batch_size, 8);
        assert_eq!(c.max_tokens, 256);
        assert_eq!(c.seed, 0);
    }

    #[test]
    fn rejects_unknown_key() {
        assert!(toml::from_str::<Config>("model_path = \"m.gguf\"\nbogus = 1").is_err());
    }

    #[test]
    fn validate_rejects_bad_values() {
        let with = |extra: &str| -> Config {
            toml::from_str(&format!("model_path = \"m.gguf\"\n{extra}")).unwrap()
        };
        assert!(matches!(
            with("max_batch_size = 0").validate(),
            Err(ServerError::InvalidConfig(_))
        ));
        assert!(matches!(
            with("max_tokens = 0").validate(),
            Err(ServerError::InvalidConfig(_))
        ));
        assert!(matches!(
            with("bind = \"noport\"").validate(),
            Err(ServerError::InvalidConfig(_))
        ));
    }

    #[test]
    fn load_missing_file_is_io_error() {
        assert!(matches!(
            Config::load("/nonexistent/crucible/config.toml"),
            Err(ServerError::Io { .. })
        ));
    }
}
