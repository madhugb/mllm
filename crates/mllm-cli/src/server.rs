use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use mllm_model::{
    BpeTokenizer, MetalTransformerModel, SpeculativeStrategy, StreamDecoder, TimeInfo,
    generate_speculative,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub stream: bool,
}

fn default_max_tokens() -> usize {
    256
}
fn default_temperature() -> f32 {
    0.0
}
fn default_top_p() -> f32 {
    0.9
}
fn default_seed() -> u64 {
    42
}

#[derive(Debug, Serialize)]
struct TimeInfoJson {
    queue_time: f64,
    prompt_time: f64,
    completion_time: f64,
    total_time: f64,
    tokens_per_second: f64,
    effective_bandwidth_gbps: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative_acceptance_rate: Option<f64>,
}

impl TimeInfoJson {
    fn from_info(queue_sec: f64, info: &TimeInfo) -> Self {
        let prompt_time = info.prompt_ms / 1000.0;
        let completion_time = info.decode_ms / 1000.0;
        Self {
            queue_time: queue_sec,
            prompt_time,
            completion_time,
            total_time: queue_sec + prompt_time + completion_time,
            tokens_per_second: info.decode_tok_per_sec,
            effective_bandwidth_gbps: info.effective_bandwidth_gbps,
            speculative_acceptance_rate: info.speculative_acceptance_rate,
        }
    }
}

#[derive(Debug, Serialize)]
struct UsageJson {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

enum EngineEvent {
    Token(String),
    Done(TimeInfo),
    Error(String),
}

struct EngineJob {
    messages: Vec<(String, String)>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    tx: mpsc::UnboundedSender<EngineEvent>,
}

struct AppState {
    model_id: String,
    job_tx: mpsc::UnboundedSender<EngineJob>,
}

pub struct ServerConfig {
    pub model_dir: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub ngram: bool,
    pub draft_k: usize,
    pub host: String,
    pub port: u16,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn collect_eos_ids(cfg: &mllm_model::ModelConfig, tokenizer: &BpeTokenizer) -> Vec<u32> {
    let mut eos_ids = cfg.eos_token_ids();
    for stop_lit in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"] {
        if let Some(id) = tokenizer.token_to_id(stop_lit)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }
    }
    eos_ids
}

pub fn run_server(cfg: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    let model_id = cfg
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mllm-local")
        .to_string();

    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<EngineJob>();
    let (ready_tx, ready_rx) = oneshot::channel::<std::result::Result<String, String>>();

    let model_dir = cfg.model_dir.clone();
    let draft_dir = cfg.draft_dir.clone();
    let ngram = cfg.ngram;
    let draft_k = cfg.draft_k;

    // Dedicated Metal GPU worker thread (keeps !Send Metal handles owned cleanly on one thread).
    std::thread::spawn(move || {
        let init = (|| -> std::result::Result<(MetalTransformerModel, Option<MetalTransformerModel>, BpeTokenizer, Vec<u32>, String), String> {
            let t0 = Instant::now();
            let tokenizer = BpeTokenizer::from_dir(&model_dir).map_err(|e| e.to_string())?;
            let model = MetalTransformerModel::load_from_dir(&model_dir).map_err(|e| e.to_string())?;
            let draft = if let Some(dd) = &draft_dir {
                Some(MetalTransformerModel::load_from_dir(dd).map_err(|e| e.to_string())?)
            } else {
                None
            };
            let eos_ids = collect_eos_ids(&model.config, &tokenizer);
            let spec_desc = if draft.is_some() {
                format!("draft-model (k={draft_k})")
            } else if ngram {
                format!("n-gram (k={draft_k})")
            } else {
                "standard".to_string()
            };
            let summary = format!(
                "{} on {} ({:.1} MB active weights, speculative: {}) loaded in {:.1} ms",
                model.config.model_type,
                model.device_name(),
                model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                spec_desc,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            Ok((model, draft, tokenizer, eos_ids, summary))
        })();

        let (mut model, mut draft_model, tokenizer, eos_ids, summary) = match init {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let _ = ready_tx.send(Ok(summary));

        while let Some(job) = job_rx.blocking_recv() {
            let msg_refs: Vec<(&str, &str)> = job
                .messages
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect();
            let prompt_str = tokenizer.format_messages(&model.config.model_type, &msg_refs);
            let prompt_tokens = tokenizer.encode(&prompt_str);
            if prompt_tokens.is_empty() {
                let _ = job.tx.send(EngineEvent::Error("encoded prompt is empty".into()));
                continue;
            }

            let mut decoder = StreamDecoder::new(&tokenizer, true);
            let tx_clone = job.tx.clone();
            let mut on_tok = |tok: u32| {
                let piece = decoder.push(tok);
                if !piece.is_empty() {
                    let _ = tx_clone.send(EngineEvent::Token(piece));
                }
            };

            let res = if let Some(draft) = draft_model.as_mut() {
                generate_speculative(
                    &mut model,
                    SpeculativeStrategy::DraftModel { draft, draft_k },
                    &prompt_tokens,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    &eos_ids,
                    &mut on_tok,
                )
            } else if ngram {
                generate_speculative(
                    &mut model,
                    SpeculativeStrategy::NGram { draft_k },
                    &prompt_tokens,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    &eos_ids,
                    &mut on_tok,
                )
            } else {
                model.generate(
                    &prompt_tokens,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    &eos_ids,
                    &mut on_tok,
                )
            };

            let tail = decoder.flush();
            if !tail.is_empty() {
                let _ = job.tx.send(EngineEvent::Token(tail));
            }

            match res {
                Ok(info) => {
                    let _ = job.tx.send(EngineEvent::Done(info));
                }
                Err(e) => {
                    let _ = job.tx.send(EngineEvent::Error(e.to_string()));
                }
            }
        }
    });

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let summary = ready_rx
            .await
            .map_err(|_| "engine worker exited before ready")?
            .map_err(|e| format!("failed to load model: {e}"))?;

        let state = Arc::new(AppState {
            model_id: model_id.clone(),
            job_tx,
        });

        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/v1/models", get(models_handler))
            .route("/v1/chat/completions", post(chat_completions_handler))
            .with_state(state);

        let addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("[mllm-serve] {summary}");
        eprintln!("[mllm-serve] listening on http://{addr} (model: {model_id})");
        eprintln!("[mllm-serve] endpoints: POST /v1/chat/completions | GET /v1/models | GET /health");

        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok::<(), Box<dyn std::error::Error>>(())
    })
}

async fn health_handler() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn models_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": unix_timestamp(),
            "owned_by": "mllm-local"
        }]
    }))
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let req_id = format!(
        "chatcmpl-mllm-{}",
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();
    let model_name = req.model.unwrap_or_else(|| state.model_id.clone());
    let enqueued_at = Instant::now();

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = EngineJob {
        messages: req
            .messages
            .into_iter()
            .map(|m| (m.role, m.content))
            .collect(),
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        tx,
    };

    if state.job_tx.send(job).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": { "message": "engine worker unavailable" } })),
        )
            .into_response();
    }

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::Token(piece) => {
                        let chunk = serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": piece },
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            break;
                        }
                    }
                    EngineEvent::Done(info) => {
                        let total_wall = enqueued_at.elapsed().as_secs_f64();
                        let exec = (info.prompt_ms + info.decode_ms) / 1000.0;
                        let queue_sec = (total_wall - exec).max(0.0);
                        let final_chunk = serde_json::json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop"
                            }],
                            "usage": UsageJson {
                                prompt_tokens: info.prompt_tokens,
                                completion_tokens: info.completion_tokens,
                                total_tokens: info.prompt_tokens + info.completion_tokens,
                            },
                            "time_info": TimeInfoJson::from_info(queue_sec, &info),
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    EngineEvent::Error(msg) => {
                        let err_chunk = serde_json::json!({ "error": { "message": msg } });
                        let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx);
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut full_text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::Token(piece) => full_text.push_str(&piece),
                EngineEvent::Done(info) => {
                    let total_wall = enqueued_at.elapsed().as_secs_f64();
                    let exec = (info.prompt_ms + info.decode_ms) / 1000.0;
                    let queue_sec = (total_wall - exec).max(0.0);
                    let body = serde_json::json!({
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": full_text
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": UsageJson {
                            prompt_tokens: info.prompt_tokens,
                            completion_tokens: info.completion_tokens,
                            total_tokens: info.prompt_tokens + info.completion_tokens,
                        },
                        "time_info": TimeInfoJson::from_info(queue_sec, &info),
                    });
                    return Json(body).into_response();
                }
                EngineEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(serde_json::json!({ "error": { "message": msg } })),
                    )
                        .into_response();
                }
            }
        }

        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": { "message": "engine closed unexpectedly" } })),
        )
            .into_response()
    }
}
