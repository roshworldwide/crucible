//! The request audit log: every inbound request is recorded via `tracing` (CLAUDE.md §2.2).

use std::time::Instant;

use axum::extract::Request;
use axum::middleware::Next;
use axum::response::Response;

/// The `tracing` target for audit events; callers (and tests) filter on it.
pub const AUDIT_TARGET: &str = "crucible_net::audit";

/// The request header carrying the tenant credential.
pub const TENANT_HEADER: &str = "x-crucible-tenant";

/// axum middleware that audit-logs every request: method, path, tenant, status, and latency.
/// This is the only place inbound I/O is observed, so it records *all* of it (§2.2).
pub(crate) async fn audit_middleware(request: Request, next: Next) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let tenant = request
        .headers()
        .get(TENANT_HEADER)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_owned();

    let started = Instant::now();
    let response = next.run(request).await;
    let latency_ms = started.elapsed().as_secs_f64() * 1e3;

    tracing::info!(
        target: AUDIT_TARGET,
        event = "request",
        %method,
        path = %path,
        tenant = %tenant,
        status = response.status().as_u16(),
        latency_ms,
        "inbound request",
    );
    response
}
