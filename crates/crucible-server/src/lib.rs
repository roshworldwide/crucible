//! Crucible server: TOML config, CLI, and the engine→net adapter — the air-gapped inference
//! daemon. Wires the M11 [`MultiTenantEngine`](crucible_engine::MultiTenantEngine) to the M9
//! [`crucible-net`](crucible_net) HTTP layer, completing the CLAUDE.md §3 request flow
//! (Client HTTP → crucible-net → tenant registry → scheduler → engine → model).
//!
//! This crate reaches the network ONLY transitively through `crucible-net`: it names no
//! networking symbol (the bind address is a plain string; it calls `crucible_net::serve_blocking`
//! and implements `InferenceHandler`), so `cargo xtask lint-no-outbound` passes for it (§2.2).
//! No `unsafe`.
//!
//! **Status:** Milestone 12 — the server binary; the §3 request flow is wired end to end.

mod config;
mod handler;

pub use config::{Config, ServerError};
pub use handler::{EngineHandler, TenantResolver};

use crucible_engine::{Engine, MultiTenantEngine, SchedulerConfig};

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-server";

/// Loads the model, builds the multi-tenant engine + handler, and serves inbound-only until a
/// shutdown signal. Synchronous: `crucible_net::serve_blocking` owns the Tokio runtime internally
/// and binds inbound-only.
///
/// # Errors
/// [`ServerError::Engine`] (model load / scheduler config) or [`ServerError::Net`] (bind/serve).
pub fn run(config: Config) -> Result<(), ServerError> {
    let engine = Engine::load(&config.model_path)?;
    let mte = MultiTenantEngine::new(engine, SchedulerConfig::new(config.max_batch_size))?;
    let resolver = TenantResolver::new(seed_bytes(config.seed));
    let handler = EngineHandler::new(mte, resolver, &config);
    crucible_net::serve_blocking(&config.bind, handler)?;
    Ok(())
}

/// Expands the `u64` config seed to the 32-byte registry seed (little-endian, zero-padded).
fn seed_bytes(seed: u64) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[test]
    fn seed_bytes_embeds_the_seed() {
        let b = super::seed_bytes(0x0102_0304_0506_0708);
        assert_eq!(&b[..8], &0x0102_0304_0506_0708u64.to_le_bytes());
        assert!(b[8..].iter().all(|&x| x == 0));
    }
}
