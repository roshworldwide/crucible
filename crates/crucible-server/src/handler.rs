use std::collections::HashMap;
use std::sync::Mutex;

use crucible_engine::{
    EngineError, GenerateParams, MultiTenantEngine, SamplingParams, Tenant, TenantRegistry,
};
use crucible_net::{GenerateRequest, GenerateResponse, HandlerError, InferenceHandler};

use crate::config::Config;

pub struct TenantResolver {
    registry: TenantRegistry,
    by_credential: HashMap<String, Tenant>,
}

impl TenantResolver {
    #[must_use]
    pub fn new(seed: [u8; 32]) -> Self {
        Self {
            registry: TenantRegistry::new(seed),
            by_credential: HashMap::new(),
        }
    }

    pub fn resolve(&mut self, credential: &str) -> Tenant {
        if let Some(tenant) = self.by_credential.get(credential) {
            return tenant.clone();
        }
        let tenant = self.registry.register();
        self.by_credential
            .insert(credential.to_owned(), tenant.clone());
        tenant
    }

    #[must_use]
    pub fn tenant_count(&self) -> usize {
        self.by_credential.len()
    }
}

struct Inner {
    engine: MultiTenantEngine,
    resolver: TenantResolver,
}

pub struct EngineHandler {
    inner: Mutex<Inner>,
    default_max_tokens: u32,
    default_temperature: f32,
    base_seed: u64,
}

impl EngineHandler {
    #[must_use]
    pub fn new(engine: MultiTenantEngine, resolver: TenantResolver, config: &Config) -> Self {
        Self {
            inner: Mutex::new(Inner { engine, resolver }),
            default_max_tokens: config.max_tokens,
            default_temperature: config.temperature,
            base_seed: config.seed,
        }
    }

    fn params_for(&self, request: &GenerateRequest) -> GenerateParams {
        let ceiling = self.default_max_tokens.max(1);
        let max_tokens = request.max_tokens.unwrap_or(ceiling).min(ceiling).max(1) as usize;
        let temperature = request.temperature.unwrap_or(self.default_temperature);
        GenerateParams::default()
            .with_max_tokens(max_tokens)
            .with_seed(self.base_seed)
            .with_sampling(SamplingParams::greedy().with_temperature(temperature))
    }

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
        let result = self.run(tenant, request);
        async move { result }
    }
}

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
