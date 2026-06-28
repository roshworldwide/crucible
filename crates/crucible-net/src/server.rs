//! The router builder and the inbound-only blocking server entrypoint.

use std::sync::Arc;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Json, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::Router;

use crate::audit::{audit_middleware, AUDIT_TARGET, TENANT_HEADER};
use crate::error::{NetError, Result};
use crate::handler::{
    ErrorBody, GenerateRequest, GenerateResponse, HandlerError, InferenceHandler,
};

/// Builds the axum router for `handler`, with the audit middleware layered on. Pure and
/// synchronous — no runtime, no socket. This is the unit-test seam (driven in-process via
/// `tower::ServiceExt::oneshot`, so functional tests never open a socket).
pub fn app<H: InferenceHandler>(handler: Arc<H>) -> Router {
    Router::new()
        .route("/health", get(health::<H>))
        .route("/v1/generate", post(generate::<H>))
        .layer(axum::middleware::from_fn(audit_middleware))
        .with_state(handler)
}

/// Binds `bind` as an inbound-only TCP listener, runs the HTTP server on an internally owned
/// Tokio runtime, and blocks until a shutdown signal (SIGINT / SIGTERM). The bind and the
/// shutdown are audit-logged. The caller stays synchronous and never names a socket type —
/// `bind` is a plain string (e.g. `"127.0.0.1:8080"` from TOML config), so no dependent crate
/// references a networking symbol (§2.2).
///
/// # Errors
/// [`NetError::InvalidAddr`] (bad address), [`NetError::Runtime`] (runtime build),
/// [`NetError::Bind`] (listener bind), or [`NetError::Serve`] (serve loop I/O error).
pub fn serve_blocking<H: InferenceHandler>(bind: &str, handler: H) -> Result<()> {
    let addr: std::net::SocketAddr = bind.parse().map_err(|source| NetError::InvalidAddr {
        addr: bind.to_owned(),
        source,
    })?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|source| NetError::Runtime { source })?;
    runtime.block_on(serve_async(addr, Arc::new(handler)))
}

/// The async serve loop: bind inbound, serve until a shutdown signal. Never connects out.
async fn serve_async<H: InferenceHandler>(
    addr: std::net::SocketAddr,
    handler: Arc<H>,
) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|source| {
        // A failed inbound bind (port in use, permission denied) is security-relevant — audit it.
        tracing::warn!(target: AUDIT_TARGET, event = "bind_failed", %addr, error = %source, "inbound bind failed");
        NetError::Bind {
            addr: addr.to_string(),
            source,
        }
    })?;
    tracing::info!(target: AUDIT_TARGET, event = "bind", %addr, "inbound listener bound");

    let result = axum::serve(listener, app(handler))
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|source| NetError::Serve { source });

    tracing::info!(target: AUDIT_TARGET, event = "shutdown", %addr, "server stopped");
    result
}

/// Resolves when the process receives SIGINT (or SIGTERM on unix). No socket is connected.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

/// `GET /health` — 200 if the handler is healthy, else 503.
async fn health<H: InferenceHandler>(State(handler): State<Arc<H>>) -> impl IntoResponse {
    if handler.healthy() {
        (StatusCode::OK, Json(serde_json::json!({ "status": "ok" })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "unavailable" })),
        )
    }
}

/// `POST /v1/generate` — resolves the tenant header, parses the JSON body, and delegates to
/// the handler. Errors map to a status code and a JSON [`ErrorBody`]; no `unwrap`/`panic`.
async fn generate<H: InferenceHandler>(
    State(handler): State<Arc<H>>,
    headers: HeaderMap,
    body: core::result::Result<Json<GenerateRequest>, JsonRejection>,
) -> core::result::Result<Json<GenerateResponse>, (StatusCode, Json<ErrorBody>)> {
    let tenant = headers
        .get(TENANT_HEADER)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| {
            error_response(&HandlerError::Unauthorized(
                "missing or invalid tenant credential".to_owned(),
            ))
        })?;
    let Json(request) = body.map_err(|rejection| {
        (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody {
                error: "bad_request",
                message: rejection.body_text(),
            }),
        )
    })?;

    let response = handler
        .generate(tenant, request)
        .await
        .map_err(|e| error_response(&e))?;
    Ok(Json(response))
}

/// Maps a [`HandlerError`] to its HTTP status and JSON envelope.
fn error_response(error: &HandlerError) -> (StatusCode, Json<ErrorBody>) {
    let (status, code, message) = match error {
        HandlerError::BadRequest(m) => (StatusCode::BAD_REQUEST, "bad_request", m.clone()),
        HandlerError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, "unauthorized", m.clone()),
        HandlerError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, "internal", m.clone()),
    };
    (
        status,
        Json(ErrorBody {
            error: code,
            message,
        }),
    )
}
