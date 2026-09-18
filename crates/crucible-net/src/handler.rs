use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResponse {
    pub completion: String,
    pub tokens: u32,
}

#[derive(Debug, Clone)]
pub enum HandlerError {
    BadRequest(String),
    Unauthorized(String),
    Internal(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorBody {
    pub error: &'static str,
    pub message: String,
}

pub trait InferenceHandler: Send + Sync + 'static {
    fn generate(
        &self,
        tenant: &str,
        request: GenerateRequest,
    ) -> impl core::future::Future<Output = core::result::Result<GenerateResponse, HandlerError>> + Send;

    fn healthy(&self) -> bool {
        true
    }
}
