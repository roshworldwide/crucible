//! The `crucible-net` [`InferenceHandler`] adapter over the M11 [`MultiTenantEngine`], plus the
//! wire-credential → tenant resolver.

use std::collections::HashMap;
use std::sync::Mutex;

use crucible_engine::{
    EngineError, GenerateParams, MultiTenantEngine, SamplingParams, Tenant, TenantRegistry,
};
use crucible_net::{GenerateRequest, GenerateResponse, HandlerError, InferenceHandler};

use crate::config::Config;

/// Resolves an opaque wire credential (the `x-crucible-tenant` header value) to a [`Tenant`].
///
/// **Policy: auto-register on first sight.** A credential seen for the first time is minted a
/// fresh 256-bit tenant identity; the same credential always resolves to the same `Tenant`. So
/// distinct credentials get distinct, cryptographically-isolated KV namespaces (§2.4) and a
/// credential's requests share one tenant. Suited to a single-operator air-gapped daemon; a
/// configured allowlist (reject unknown credentials) is future work.
pub struct TenantResolver {
    registry: TenantRegistry,
    by_credential: HashMap<String, Tenant>,
}

impl TenantResolver {
    /// Creates a resolver whose identities derive from `seed` (the registry CSPRNG seed).
    #[must_use]
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            registry: TenantRegistry::new(seed),
            by_credential: HashMap::new(),
        }
    }

    /// Resolves `credential` to its tenant, registering a fresh one on first sight.
    pub fn resolve(&mut self, credential: &str) -> Tenant {
        if let Some(tenant) = self.by_credential.get(credential) {
            return tenant.clone();
        }
        let tenant = self.registry.register();
        self.by_credential
            .insert(credential.to_owned(), tenant.clone());
        tenant
    }

    /// The number of distinct tenants registered so far.
    #[must_use]
    pub fn tenant_count(&self) -> usize {
        self.by_credential.len()
    }
}

/// The engine + resolver, behind one lock so resolution and generation are one critical section.
struct Inner {
    engine: MultiTenantEngine,
    resolver: TenantResolver,
}

/// Adapts the M11 [`MultiTenantEngine`] to `crucible-net`'s [`InferenceHandler`] seam.
///
/// Uses `std::sync::Mutex` (not Tokio's): the critical section is pure blocking CPU with **no**
/// `.await` inside, so the guard is never held across a suspension point and the returned future
/// is `Send`. NOTE: `generate` runs the full forward pass synchronously, so it blocks the runtime
/// thread for the request's duration and serializes requests behind the engine lock — acceptable
/// for a single-operator daemon; a request queue / `spawn_blocking` is a future perf refinement.
pub struct EngineHandler {
    inner: Mutex<Inner>,
    default_max_tokens: u32,
    default_temperature: f32,
    base_seed: u64,
}

impl EngineHandler {
    /// Builds the handler from a constructed engine, a resolver, and the server config defaults.
    #[must_use]
    pub fn new(engine: MultiTenantEngine, resolver: TenantResolver, config: &Config) -> Self {
        Self {
            inner: Mutex::new(Inner { engine, resolver }),
            default_max_tokens: config.max_tokens,
            default_temperature: config.temperature,
            base_seed: config.seed,
        }
    }

    /// Maps a wire request to engine params: clamp `max_tokens` into `1..=default`, pick the
    /// temperature (request override or config default), seed from config.
    fn params_for(&self, request: &GenerateRequest) -> GenerateParams {
        let ceiling = self.default_max_tokens.max(1);
        let max_tokens = request.max_tokens.unwrap_or(ceiling).min(ceiling).max(1) as usize;
        let temperature = request.temperature.unwrap_or(self.default_temperature);
        GenerateParams::default()
            .with_max_tokens(max_tokens)
            .with_seed(self.base_seed)
            .with_sampling(SamplingParams::greedy().with_temperature(temperature))
    }

    /// The synchronous request path: resolve tenant, generate, and shape the response. Run before
    /// the future is constructed, so no lock is ever held across an `.await`.
    fn run(
        &self,
        credential: &str,
        request: GenerateRequest,
    ) -> Result<GenerateResponse, HandlerError> {
        let params = self.params_for(&request);
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| HandlerError::Internal("engine lock poisoned".to_owned()))?;
        let Inner { engine, resolver } = &mut *guard;
        let tenant = resolver.resolve(credential);
        let generation = engine
            .generate_blocking(&tenant, &request.prompt, &params)
            .map_err(map_engine_error)?;
        Ok(GenerateResponse {
            completion: generation.text,
            tokens: u32::try_from(generation.tokens.len()).unwrap_or(u32::MAX),
        })
    }
}

impl InferenceHandler for EngineHandler {
    fn generate(
        &self,
        tenant: &str,
        request: GenerateRequest,
    ) -> impl core::future::Future<Output = core::result::Result<GenerateResponse, HandlerError>> + Send
    {
        // Compute synchronously, then wrap the owned result in a ready future — no `.await` holds
        // the lock, so the future is `Send` and borrows neither `self` nor `tenant`.
        let result = self.run(tenant, request);
        async move { result }
    }
}

/// Maps an engine error to an HTTP-facing handler error: caller-fault → 400, else → 500.
/// Never embeds another tenant's data (the engine errors carry only the caller's own context).
fn map_engine_error(error: EngineError) -> HandlerError {
    match error {
        EngineError::EmptyPrompt | EngineError::ContextExceeded { .. } => {
            HandlerError::BadRequest(error.to_string())
        }
        other => HandlerError::Internal(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{map_engine_error, TenantResolver};
    use crucible_engine::EngineError;
    use crucible_net::HandlerError;

    #[test]
    fn resolver_isolates_distinct_credentials() {
        let mut r = TenantResolver::new([1u8; 32]);
        let a = r.resolve("alice");
        let b = r.resolve("bob");
        assert_ne!(a.id(), b.id(), "distinct credentials → distinct tenants");
        assert_eq!(
            r.resolve("alice").id(),
            a.id(),
            "same credential → same tenant"
        );
        assert_eq!(r.tenant_count(), 2);
    }

    #[test]
    fn engine_errors_map_to_handler_errors() {
        assert!(matches!(
            map_engine_error(EngineError::EmptyPrompt),
            HandlerError::BadRequest(_)
        ));
        assert!(matches!(
            map_engine_error(EngineError::ContextExceeded {
                prompt_tokens: 99,
                context_length: 32
            }),
            HandlerError::BadRequest(_)
        ));
        assert!(matches!(
            map_engine_error(EngineError::VocabMismatch {
                model: 1,
                tokenizer: 2
            }),
            HandlerError::Internal(_)
        ));
    }
}
