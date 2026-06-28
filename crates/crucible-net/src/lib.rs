//! The **only** crate permitted to touch the network (CLAUDE.md §2.2): an inbound-only axum
//! HTTP layer over Tokio, with a `tracing` audit log.
//!
//! Every socket here binds/listens only: there is **no** outbound code path — no `connect()`,
//! no DNS, no HTTP client. The Tokio runtime is owned internally by [`serve_blocking`], whose
//! address argument is a plain string, so no dependent crate ever names a socket type;
//! `cargo xtask lint-no-outbound` enforces that no other crate references a networking symbol.
//!
//! The inference engine is reached through the generic [`InferenceHandler`] trait, so this
//! crate is a standalone island (no other Crucible dependency) — the real engine is injected at
//! a later integration milestone. gRPC (tonic) is intentionally deferred. Even the test suite
//! never opens an outbound connection: functional tests drive the [`app`] router in-process via
//! `tower::ServiceExt::oneshot`, and the only socket test merely binds an inbound listener.
//!
//! Part of the Crucible inference engine — a from-scratch, multi-tenant, air-gapped LLM
//! runtime. See `CLAUDE.md` for the constitution and `ARCHITECTURE.md` for responsibilities.
//! No `unsafe`.
//!
//! **Status:** Milestone 9 — inbound-only axum HTTP + tracing audit log.

mod audit;
mod error;
mod handler;
mod server;

pub use audit::{AUDIT_TARGET, TENANT_HEADER};
pub use error::{NetError, Result};
pub use handler::{ErrorBody, GenerateRequest, GenerateResponse, HandlerError, InferenceHandler};
pub use server::{app, serve_blocking};

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-net";

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    // --- a mock inference handler ---

    #[derive(Clone)]
    struct MockHandler {
        healthy: bool,
        fail: Option<HandlerError>,
        seen: Arc<Mutex<Vec<(String, String)>>>, // (tenant, prompt)
    }

    impl MockHandler {
        fn new() -> Self {
            Self {
                healthy: true,
                fail: None,
                seen: Arc::new(Mutex::new(Vec::new())),
            }
        }
        fn failing(err: HandlerError) -> Self {
            Self {
                fail: Some(err),
                ..Self::new()
            }
        }
    }

    impl InferenceHandler for MockHandler {
        fn generate(
            &self,
            tenant: &str,
            request: GenerateRequest,
        ) -> impl core::future::Future<Output = core::result::Result<GenerateResponse, HandlerError>>
               + Send {
            let tenant = tenant.to_owned();
            let prompt = request.prompt.clone();
            let seen = self.seen.clone();
            let fail = self.fail.clone();
            async move {
                if let Ok(mut g) = seen.lock() {
                    g.push((tenant, prompt.clone()));
                }
                if let Some(err) = fail {
                    return Err(err);
                }
                Ok(GenerateResponse {
                    completion: format!("echo:{prompt}"),
                    tokens: 7,
                })
            }
        }

        fn healthy(&self) -> bool {
            self.healthy
        }
    }

    /// Drives one request through the router in-process (no socket, no connect).
    async fn call(handler: MockHandler, request: Request<Body>) -> (StatusCode, Vec<u8>) {
        let response = app(Arc::new(handler)).oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, bytes)
    }

    fn post_generate(tenant: Option<&str>, body: &str) -> Request<Body> {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v1/generate")
            .header("content-type", "application/json");
        if let Some(t) = tenant {
            builder = builder.header(TENANT_HEADER, t);
        }
        builder.body(Body::from(body.to_owned())).unwrap()
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    #[tokio::test]
    async fn health_reflects_handler_liveness() {
        let (status, body) = call(
            MockHandler::new(),
            Request::get("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");

        let unhealthy = MockHandler {
            healthy: false,
            ..MockHandler::new()
        };
        let (status, _) = call(
            unhealthy,
            Request::get("/health").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn generate_routes_to_handler_and_returns_json() {
        let handler = MockHandler::new();
        let seen = handler.seen.clone();
        let (status, body) = call(
            handler,
            post_generate(Some("tenant-abc"), r#"{"prompt":"hello"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["completion"], "echo:hello");
        assert_eq!(v["tokens"], 7);
        // The handler saw the exact tenant credential and prompt.
        let recorded = seen.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![("tenant-abc".to_owned(), "hello".to_owned())]
        );
    }

    #[tokio::test]
    async fn missing_tenant_header_is_401() {
        let (status, body) = call(
            MockHandler::new(),
            post_generate(None, r#"{"prompt":"hi"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"], "unauthorized");
    }

    #[tokio::test]
    async fn handler_errors_map_to_status_and_json() {
        let cases = [
            (
                HandlerError::BadRequest("bad".into()),
                StatusCode::BAD_REQUEST,
                "bad_request",
            ),
            (
                HandlerError::Unauthorized("no".into()),
                StatusCode::UNAUTHORIZED,
                "unauthorized",
            ),
            (
                HandlerError::Internal("boom".into()),
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
            ),
        ];
        for (err, expected_status, expected_code) in cases {
            let (status, body) = call(
                MockHandler::failing(err),
                post_generate(Some("t"), r#"{"prompt":"x"}"#),
            )
            .await;
            assert_eq!(status, expected_status);
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v["error"], expected_code);
        }
    }

    #[tokio::test]
    async fn malformed_json_is_400() {
        let (status, body) = call(MockHandler::new(), post_generate(Some("t"), "not json")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"], "bad_request");
    }

    #[tokio::test]
    async fn bind_only_inbound_works_without_connect() {
        // Proves inbound binding works; NO client ever connects. The only socket a test touches.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert!(addr.port() > 0);
        drop(listener);
    }

    // --- audit-log capture (parallel-safe) ---
    //
    // `tracing` caches per-callsite interest globally, so a thread-local `set_default` can be
    // poisoned by a sibling test firing the audit event first with no subscriber installed.
    // Instead install ONE global subscriber (once — which rebuilds the interest cache) whose
    // layer records audit events into a thread-local buffer; each `#[tokio::test]` runs on a
    // current-thread runtime, so it observes only its own thread's events.

    use std::cell::RefCell;

    thread_local! {
        static AUDIT_EVENTS: RefCell<Vec<BTreeMap<String, String>>> =
            const { RefCell::new(Vec::new()) };
    }

    struct Collector<'a>(&'a mut BTreeMap<String, String>);
    impl tracing::field::Visit for Collector<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
        fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
            self.0.insert(field.name().to_owned(), value.to_string());
        }
    }

    struct CaptureLayer;
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CaptureLayer {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if event.metadata().target() == AUDIT_TARGET {
                let mut fields = BTreeMap::new();
                event.record(&mut Collector(&mut fields));
                AUDIT_EVENTS.with(|e| e.borrow_mut().push(fields));
            }
        }
    }

    fn install_audit_capture() {
        use std::sync::OnceLock;
        use tracing_subscriber::layer::SubscriberExt;
        static INIT: OnceLock<()> = OnceLock::new();
        INIT.get_or_init(|| {
            let subscriber = tracing_subscriber::registry().with(CaptureLayer);
            let _ = tracing::subscriber::set_global_default(subscriber);
        });
    }

    #[tokio::test]
    async fn audit_log_records_every_request() {
        install_audit_capture();
        AUDIT_EVENTS.with(|e| e.borrow_mut().clear());

        let (status, _) = call(
            MockHandler::new(),
            post_generate(Some("tenant-xyz"), r#"{"prompt":"hi"}"#),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let events = AUDIT_EVENTS.with(|e| std::mem::take(&mut *e.borrow_mut()));
        assert_eq!(events.len(), 1, "exactly one audit event per request");
        let e = &events[0];
        assert_eq!(e.get("event").map(String::as_str), Some("request"));
        assert_eq!(e.get("path").map(String::as_str), Some("/v1/generate"));
        assert_eq!(e.get("tenant").map(String::as_str), Some("tenant-xyz"));
        assert_eq!(e.get("status").map(String::as_str), Some("200"));
        assert!(e.contains_key("method"), "audit records the method");
        assert!(e.contains_key("latency_ms"), "audit records the latency");
    }
}
