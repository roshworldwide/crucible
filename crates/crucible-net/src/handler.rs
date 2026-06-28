//! The inference-handler trait and the request/response DTOs.

use serde::{Deserialize, Serialize};

/// A text-generation request as received on the wire (`POST /v1/generate`).
#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    /// The prompt to complete.
    pub prompt: String,
    /// Maximum new tokens to generate (the handler may clamp).
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Sampling temperature; `None` lets the handler choose its default.
    #[serde(default)]
    pub temperature: Option<f32>,
}

/// A successful generation result, serialized as the JSON response body.
#[derive(Debug, Clone, Serialize)]
pub struct GenerateResponse {
    /// The generated completion text.
    pub completion: String,
    /// Number of tokens produced.
    pub tokens: u32,
}

/// An error from an [`InferenceHandler`], mapped to an HTTP status and a JSON [`ErrorBody`].
#[derive(Debug, Clone)]
pub enum HandlerError {
    /// The request was malformed or referenced unknown resources (→ 400).
    BadRequest(String),
    /// The tenant credential was missing or unrecognized (→ 401).
    Unauthorized(String),
    /// The engine failed to produce a completion (→ 500).
    Internal(String),
}

/// The JSON error envelope returned for any non-2xx response.
#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    /// Stable machine-readable error code, e.g. `"bad_request"`.
    pub error: &'static str,
    /// Human-readable detail (never includes another tenant's data).
    pub message: String,
}

/// The abstraction over the inference engine. `crucible-net` owns transport, routing, and the
/// audit log; an implementor (the engine adapter — a later milestone) owns tenant resolution
/// and the forward pass. The mock in tests implements this directly.
///
/// `Send + Sync + 'static` so it can live in shared axum state across the runtime's worker
/// threads. Dispatch is generic (monomorphized), not `dyn`, so the native `async fn` needs no
/// `async_trait`; the explicit `+ Send` return bound is required by the multi-thread runtime.
pub trait InferenceHandler: Send + Sync + 'static {
    /// Produces a completion for `request` on behalf of the tenant identified by the opaque
    /// `tenant` credential. Credential resolution is the handler's job, not `crucible-net`'s.
    fn generate(
        &self,
        tenant: &str,
        request: GenerateRequest,
    ) -> impl core::future::Future<Output = core::result::Result<GenerateResponse, HandlerError>> + Send;

    /// Liveness signal surfaced by `GET /health`. Defaults to always-healthy.
    fn healthy(&self) -> bool {
        true
    }
}
