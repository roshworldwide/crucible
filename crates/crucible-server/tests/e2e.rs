//! End-to-end: a real request flows through the `EngineHandler` adapter → `MultiTenantEngine` →
//! the toy model → a response, exercising the full M12 handler path (tenant resolution, param
//! mapping, generation, response/error shaping). The net→handler HTTP routing + JSON layer is
//! covered by `crucible-net`'s own tests (M9) with a mock handler; this crate is not exempt from
//! `lint-no-outbound`, so it drives the `InferenceHandler` trait directly rather than naming axum.

use crucible_engine::{Engine, MultiTenantEngine, SchedulerConfig};
use crucible_gguf::GgufFile;
use crucible_net::{GenerateRequest, HandlerError, InferenceHandler};
use crucible_server::{Config, EngineHandler, TenantResolver};

/// Builds an `EngineHandler` over the toy GGUF (1-layer Llama + 8-token SPM vocab), with a
/// config ceiling of 8 tokens, greedy, seed 5. Returns `Result` so this free helper stays
/// `unwrap`-free (clippy's test exemption only covers `#[test]` bodies); callers unwrap.
fn toy_handler() -> Result<EngineHandler, Box<dyn std::error::Error>> {
    let bytes = crucible_engine::fixtures::toy_engine_gguf(99, true);
    let gguf = GgufFile::from_bytes(&bytes)?;
    let engine = Engine::from_gguf(&gguf)?;
    let mte = MultiTenantEngine::new(engine, SchedulerConfig::new(4))?;
    let config: Config = toml::from_str(
        "model_path = \"unused.gguf\"\nmax_tokens = 8\ntemperature = 0.0\nseed = 5",
    )?;
    Ok(EngineHandler::new(
        mte,
        TenantResolver::new([9u8; 32]),
        &config,
    ))
}

fn request(prompt: &str, max_tokens: Option<u32>) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.to_owned(),
        max_tokens,
        temperature: Some(0.0),
    }
}

#[tokio::test]
async fn handler_generates_a_completion() {
    let handler = toy_handler().unwrap();
    let resp = handler
        .generate("tenant-1", request("the cat", Some(5)))
        .await
        .unwrap();
    assert!(
        resp.tokens >= 1 && resp.tokens <= 5,
        "tokens = {}",
        resp.tokens
    );
    // completion is the decoded text of `tokens` (may be short, but tokens were produced).
}

#[tokio::test]
async fn max_tokens_is_clamped_to_the_config_ceiling() {
    let handler = toy_handler().unwrap(); // ceiling = 8
    let resp = handler
        .generate("t", request("the", Some(1000)))
        .await
        .unwrap();
    assert!(resp.tokens <= 8, "max_tokens not clamped: {}", resp.tokens);
}

#[tokio::test]
async fn distinct_tenants_both_succeed_without_contamination() {
    let handler = toy_handler().unwrap();
    let a = handler
        .generate("alpha", request("the cat", Some(4)))
        .await
        .unwrap();
    let b = handler
        .generate("beta", request("the cat", Some(4)))
        .await
        .unwrap();
    // Distinct tenants, identical inputs + config seed ⇒ identical deterministic completions, and
    // neither run corrupts the other (no error/contamination).
    assert_eq!(a.completion, b.completion);
    assert!(a.tokens >= 1);
}

#[tokio::test]
async fn overlong_prompt_is_a_bad_request() {
    let handler = toy_handler().unwrap();
    let long = "cat ".repeat(50); // far more than the toy's context length (32)
    let resp = handler.generate("t", request(&long, Some(4))).await;
    assert!(matches!(resp, Err(HandlerError::BadRequest(_))));
}
