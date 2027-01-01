use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use mllm_model::EmbeddingPooling;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::server::{AppState, EngineEvent, EngineJob, ToolChoice};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
    Tokens(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbeddingsRequest {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) input: EmbeddingInput,
    #[serde(default)]
    pub(crate) encoding_format: Option<String>,
    #[serde(default)]
    pub(crate) dimensions: Option<usize>,
    #[serde(default)]
    pub(crate) pooling: Option<String>,
}

pub(crate) struct EmbedJob {
    pub(crate) texts: Option<Vec<String>>,
    pub(crate) token_batches: Option<Vec<Vec<u32>>>,
    pub(crate) dimensions: Option<usize>,
    pub(crate) pooling: Option<EmbeddingPooling>,
    pub(crate) reply_tx: oneshot::Sender<Result<(Vec<Vec<f32>>, usize), String>>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Serialize)]
struct EmbeddingItem {
    object: &'static str,
    index: usize,
    embedding: EmbeddingVector,
}

#[derive(Debug, Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct EmbeddingsResponse {
    object: &'static str,
    data: Vec<EmbeddingItem>,
    model: String,
    usage: EmbeddingUsage,
}

fn encode_f32_base64(vec: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

fn parse_pooling(raw: Option<&str>) -> Result<Option<EmbeddingPooling>, String> {
    match raw.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("mean") => Ok(Some(EmbeddingPooling::Mean)),
        Some("last" | "last_token") => Ok(Some(EmbeddingPooling::LastToken)),
        Some(other) => Err(format!(
            "unsupported pooling '{other}' (expected 'mean' or 'last_token')"
        )),
    }
}

pub(crate) async fn embeddings_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingsRequest>,
) -> Response {
    let as_base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": { "message": format!("unsupported encoding_format '{other}'"), "type": "invalid_request_error" }
                })),
            )
                .into_response();
        }
    };

    let pooling = match parse_pooling(req.pooling.as_deref()) {
        Ok(p) => p,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": { "message": msg, "type": "invalid_request_error" }
                })),
            )
                .into_response();
        }
    };

    let (texts, token_batches) = match req.input {
        EmbeddingInput::Single(s) => (Some(vec![s]), None),
        EmbeddingInput::Batch(v) => (Some(v), None),
        EmbeddingInput::Tokens(t) => (None, Some(vec![t])),
        EmbeddingInput::TokenBatch(tb) => (None, Some(tb)),
    };

    if texts.as_ref().is_some_and(Vec::is_empty)
        || token_batches.as_ref().is_some_and(Vec::is_empty)
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": { "message": "input must not be empty", "type": "invalid_request_error" }
            })),
        )
            .into_response();
    }

    let (reply_tx, reply_rx) = oneshot::channel();
    let (dummy_tx, _dummy_rx) = mpsc::unbounded_channel::<EngineEvent>();
    let requested_model = req.model.clone();
    let job = EngineJob {
        requested_model: req.model,
        messages: Vec::new(),
        image_urls: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        schema: None,
        response_format: None,
        stops: Vec::new(),
        enable_thinking: false,
        max_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        embed: Some(EmbedJob {
            texts,
            token_batches,
            dimensions: req.dimensions,
            pooling,
            reply_tx,
        }),
        tx: dummy_tx,
    };

    if state.job_tx.send(job).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": { "message": "engine worker unavailable", "type": "server_error" }
            })),
        )
            .into_response();
    }

    match reply_rx.await {
        Ok(Ok((vectors, prompt_tokens))) => {
            let (active_id, _) = state.active_model_info();
            let model_name = requested_model.unwrap_or(active_id);
            let data = vectors
                .into_iter()
                .enumerate()
                .map(|(index, v)| EmbeddingItem {
                    object: "embedding",
                    index,
                    embedding: if as_base64 {
                        EmbeddingVector::Base64(encode_f32_base64(&v))
                    } else {
                        EmbeddingVector::Float(v)
                    },
                })
                .collect();
            Json(EmbeddingsResponse {
                object: "list",
                data,
                model: model_name,
                usage: EmbeddingUsage {
                    prompt_tokens,
                    total_tokens: prompt_tokens,
                },
            })
            .into_response()
        }
        Ok(Err(msg)) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": { "message": msg, "type": "invalid_request_error" }
            })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "error": { "message": "embedding worker cancelled", "type": "server_error" }
            })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_f32_roundtrip_and_request_deser() {
        let b64 = encode_f32_base64(&[1.0f32, -0.5f32]);
        let raw = base64::engine::general_purpose::STANDARD.decode(&b64).unwrap();
        assert_eq!(raw.len(), 8);
        assert_eq!(f32::from_le_bytes(raw[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(raw[4..8].try_into().unwrap()), -0.5);

        let req: EmbeddingsRequest = serde_json::from_str(
            r#"{"model":"qwen3","input":["hello","world"],"dimensions":256,"encoding_format":"base64"}"#,
        )
        .unwrap();
        assert_eq!(req.dimensions, Some(256));
        assert!(matches!(req.input, EmbeddingInput::Batch(ref v) if v.len() == 2));
    }
}
