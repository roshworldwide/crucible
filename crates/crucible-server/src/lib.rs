mod config;
mod handler;

pub use config::{Config, ServerError};
pub use handler::{EngineHandler, TenantResolver};

use crucible_engine::{Engine, MultiTenantEngine, SchedulerConfig};

pub const CRATE_NAME: &str = "crucible-server";

pub fn run(config: Config) -> Result<(), ServerError> {
    let engine = Engine::load(&config.model_path)?;
    let mte = MultiTenantEngine::new(engine, SchedulerConfig::new(config.max_batch_size))?;
    let resolver = TenantResolver::new(seed_bytes(config.seed));
    let handler = EngineHandler::new(mte, resolver, &config);
    crucible_net::serve_blocking(&config.bind, handler)?;
    Ok(())
}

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
