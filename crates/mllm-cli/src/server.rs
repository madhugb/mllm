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
use base64::Engine as _;
use mllm_model::{
    BpeTokenizer, DenseKvSnapshot, Gemma4KvSnapshot, Gemma4MetalModel, Gemma4MetalState,
    Gemma4PreprocessedImage, MetalKvCache, MetalTransformerModel, ModelConfig, PrefixCache,
    PreprocessedImage, Qwen35MetalModel, Qwen35MetalState, Qwen35StateSnapshot,
    SpeculativeStrategy, StreamDecoder, TimeInfo, generate_speculative,
    preprocess_gemma4_image_bytes, preprocess_gemma4_image_path, preprocess_image_bytes,
    preprocess_image_path,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Deserialize)]
pub struct ImageUrlField {
    pub url: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlField },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: MessageContent,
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
    cached_tokens: usize,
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
            cached_tokens: info.cached_tokens,
            speculative_acceptance_rate: info.speculative_acceptance_rate,
        }
    }
}

#[derive(Debug, Serialize)]
struct PromptTokensDetailsJson {
    cached_tokens: usize,
}

#[derive(Debug, Serialize)]
struct UsageJson {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetailsJson,
}

enum EngineEvent {
    Token(String),
    Done(TimeInfo),
    Error(String),
}

struct EngineJob {
    messages: Vec<(String, String)>,
    image_urls: Vec<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    tx: mpsc::UnboundedSender<EngineEvent>,
}

enum LoadedServerModel {
    Dense {
        model: MetalTransformerModel,
        draft: Option<MetalTransformerModel>,
        working_kv: Option<MetalKvCache>,
        working_tokens: Vec<u32>,
        cache: PrefixCache<DenseKvSnapshot>,
    },
    Qwen35 {
        model: Qwen35MetalModel,
        working_state: Option<Qwen35MetalState>,
        working_tokens: Vec<u32>,
        cache: PrefixCache<Qwen35StateSnapshot>,
    },
    Gemma4 {
        model: Gemma4MetalModel,
        working_state: Option<Gemma4MetalState>,
        working_tokens: Vec<u32>,
        cache: PrefixCache<Gemma4KvSnapshot>,
    },
}

fn decode_gemma4_image_url(
    url: &str,
    vcfg: &mllm_model::config::Gemma4VisionConfig,
) -> std::result::Result<Gemma4PreprocessedImage, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once("base64,")
            .ok_or_else(|| "data: URL must contain base64,".to_string())?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|e| format!("invalid base64 image: {e}"))?;
        preprocess_gemma4_image_bytes(&bytes, vcfg).map_err(|e| e.to_string())
    } else {
        let path = url.strip_prefix("file://").unwrap_or(url);
        preprocess_gemma4_image_path(std::path::Path::new(path), vcfg).map_err(|e| e.to_string())
    }
}

fn decode_image_url(
    url: &str,
    vcfg: &mllm_model::config::VisionConfig,
    pp: &mllm_model::config::PreprocessorConfig,
) -> std::result::Result<PreprocessedImage, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (_, b64) = rest
            .split_once("base64,")
            .ok_or_else(|| "data: URL must contain base64,".to_string())?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|e| format!("invalid base64 image: {e}"))?;
        preprocess_image_bytes(&bytes, vcfg, pp).map_err(|e| e.to_string())
    } else {
        let path = url.strip_prefix("file://").unwrap_or(url);
        preprocess_image_path(std::path::Path::new(path), vcfg, pp).map_err(|e| e.to_string())
    }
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
    pub prefix_cache_mb: usize,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn collect_eos_ids(cfg: &mllm_model::ModelConfig, tokenizer: &BpeTokenizer) -> Vec<u32> {
    let mut eos_ids = cfg.eos_token_ids();
    for stop_lit in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>", "<turn|>", "<eos>"] {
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
    let prefix_cache_bytes = cfg.prefix_cache_mb.saturating_mul(1024 * 1024);

    // Dedicated Metal GPU worker thread (keeps !Send Metal handles owned cleanly on one thread).
    std::thread::spawn(move || {
        let init = (|| -> std::result::Result<(LoadedServerModel, BpeTokenizer, Vec<u32>, String), String> {
            let t0 = Instant::now();
            let tokenizer = BpeTokenizer::from_dir(&model_dir).map_err(|e| e.to_string())?;
            let probe = ModelConfig::from_dir(&model_dir).map_err(|e| e.to_string())?;
            let cache_desc = if prefix_cache_bytes > 0 {
                format!("{} MB LRU", prefix_cache_bytes / (1024 * 1024))
            } else {
                "off".to_string()
            };
            if probe.is_gemma4() {
                let model = Gemma4MetalModel::load_from_dir(&model_dir).map_err(|e| e.to_string())?;
                let eos_ids = collect_eos_ids(&model.config, &tokenizer);
                let summary = format!(
                    "{} on {} ({:.1} MB active / {:.1} GB total weights, vision: {}, prefix_cache: {}) loaded in {:.1} ms",
                    model.config.model_type,
                    model.device_name(),
                    model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                    model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    model.has_vision(),
                    cache_desc,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                Ok((
                    LoadedServerModel::Gemma4 {
                        model,
                        working_state: None,
                        working_tokens: Vec::new(),
                        cache: PrefixCache::new(prefix_cache_bytes),
                    },
                    tokenizer,
                    eos_ids,
                    summary,
                ))
            } else if probe.is_qwen3_5() {
                let model = Qwen35MetalModel::load_from_dir(&model_dir).map_err(|e| e.to_string())?;
                let eos_ids = collect_eos_ids(&model.config, &tokenizer);
                let summary = format!(
                    "{} on {} ({:.1} MB active / {:.1} GB total weights, vision: {}, prefix_cache: {}) loaded in {:.1} ms",
                    model.config.model_type,
                    model.device_name(),
                    model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                    model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    model.has_vision(),
                    cache_desc,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                Ok((
                    LoadedServerModel::Qwen35 {
                        model,
                        working_state: None,
                        working_tokens: Vec::new(),
                        cache: PrefixCache::new(prefix_cache_bytes),
                    },
                    tokenizer,
                    eos_ids,
                    summary,
                ))
            } else {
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
                    "{} on {} ({:.1} MB active weights, speculative: {}, prefix_cache: {}) loaded in {:.1} ms",
                    model.config.model_type,
                    model.device_name(),
                    model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                    spec_desc,
                    cache_desc,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                Ok((
                    LoadedServerModel::Dense {
                        model,
                        draft,
                        working_kv: None,
                        working_tokens: Vec::new(),
                        cache: PrefixCache::new(prefix_cache_bytes),
                    },
                    tokenizer,
                    eos_ids,
                    summary,
                ))
            }
        })();

        let (mut loaded, tokenizer, eos_ids, summary) = match init {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let _ = ready_tx.send(Ok(summary));

        while let Some(job) = job_rx.blocking_recv() {
            let mut decoder = StreamDecoder::new(&tokenizer, true);
            let tx_clone = job.tx.clone();
            let mut on_tok = |tok: u32| {
                let piece = decoder.push(tok);
                if !piece.is_empty() {
                    let _ = tx_clone.send(EngineEvent::Token(piece));
                }
            };

            let res: std::result::Result<TimeInfo, String> = match &mut loaded {
                LoadedServerModel::Gemma4 {
                    model,
                    working_state,
                    working_tokens,
                    cache,
                } => (|| {
                    let mut pre_imgs = Vec::with_capacity(job.image_urls.len());
                    if !job.image_urls.is_empty() {
                        let vcfg = model
                            .config
                            .gemma4_vision_config
                            .as_ref()
                            .ok_or_else(|| "model has no gemma4 vision_config".to_string())?;
                        for url in &job.image_urls {
                            pre_imgs.push(decode_gemma4_image_url(url, vcfg)?);
                        }
                    }
                    let prompt_tokens = if pre_imgs.is_empty() {
                        let msg_refs: Vec<(&str, &str)> = job
                            .messages
                            .iter()
                            .map(|(r, c)| (r.as_str(), c.as_str()))
                            .collect();
                        let prompt_str = tokenizer.format_gemma4_messages(&msg_refs, false);
                        tokenizer.encode(&prompt_str)
                    } else {
                        let sys = job
                            .messages
                            .iter()
                            .find(|(r, _)| r == "system")
                            .map(|(_, c)| c.as_str());
                        let user_text = job
                            .messages
                            .iter()
                            .filter(|(r, _)| r != "system")
                            .map(|(_, c)| c.as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        model
                            .build_prompt_tokens(&tokenizer, sys, &user_text, &pre_imgs, false)
                            .map_err(|e| e.to_string())?
                    };
                    if prompt_tokens.is_empty() {
                        return Err("encoded prompt is empty".into());
                    }
                    let (info, _) = model
                        .generate_with_prefix_cache(
                            &prompt_tokens,
                            &pre_imgs,
                            working_state,
                            working_tokens,
                            cache,
                            job.max_tokens,
                            job.temperature,
                            job.top_p,
                            job.seed,
                            &eos_ids,
                            &mut on_tok,
                        )
                        .map_err(|e| e.to_string())?;
                    Ok(info)
                })(),
                LoadedServerModel::Qwen35 {
                    model,
                    working_state,
                    working_tokens,
                    cache,
                } => (|| {
                    let mut pre_imgs = Vec::with_capacity(job.image_urls.len());
                    if !job.image_urls.is_empty() {
                        let vcfg = model
                            .config
                            .vision_config
                            .as_ref()
                            .ok_or_else(|| "model has no vision_config".to_string())?;
                        let pp = model.config.preprocessor.clone().unwrap_or_default();
                        for url in &job.image_urls {
                            pre_imgs.push(decode_image_url(url, vcfg, &pp)?);
                        }
                    }
                    let (prompt_tokens, checkpoint_len) = if pre_imgs.is_empty() {
                        let msg_refs: Vec<(&str, &str)> = job
                            .messages
                            .iter()
                            .map(|(r, c)| (r.as_str(), c.as_str()))
                            .collect();
                        let prompt_str = tokenizer.format_messages(&model.config.model_type, &msg_refs);
                        let cp_len = job.messages.first().and_then(|(role, content)| {
                            if role == "system" {
                                let sys_prefix = format!("<|im_start|>system\n{content}<|im_end|>\n");
                                Some(tokenizer.encode(&sys_prefix).len())
                            } else {
                                None
                            }
                        });
                        (tokenizer.encode(&prompt_str), cp_len)
                    } else {
                        let sys = job
                            .messages
                            .iter()
                            .find(|(r, _)| r == "system")
                            .map(|(_, c)| c.as_str());
                        let user_text = job
                            .messages
                            .iter()
                            .filter(|(r, _)| r != "system")
                            .map(|(_, c)| c.as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        let (toks, _) = model
                            .build_prompt_tokens(&tokenizer, sys, &user_text, &pre_imgs, false)
                            .map_err(|e| e.to_string())?;
                        (toks, None)
                    };
                    if prompt_tokens.is_empty() {
                        return Err("encoded prompt is empty".into());
                    }
                    let (info, _) = model
                        .generate_with_prefix_cache(
                            &prompt_tokens,
                            &pre_imgs,
                            checkpoint_len,
                            working_state,
                            working_tokens,
                            cache,
                            job.max_tokens,
                            job.temperature,
                            job.top_p,
                            job.seed,
                            &eos_ids,
                            &mut on_tok,
                        )
                        .map_err(|e| e.to_string())?;
                    Ok(info)
                })(),
                LoadedServerModel::Dense {
                    model,
                    draft: draft_model,
                    working_kv,
                    working_tokens,
                    cache,
                } => (|| {
                    if !job.image_urls.is_empty() {
                        return Err("loaded dense model does not support image_url inputs".into());
                    }
                    let msg_refs: Vec<(&str, &str)> = job
                        .messages
                        .iter()
                        .map(|(r, c)| (r.as_str(), c.as_str()))
                        .collect();
                    let prompt_str = tokenizer.format_messages(&model.config.model_type, &msg_refs);
                    let prompt_tokens = tokenizer.encode(&prompt_str);
                    if prompt_tokens.is_empty() {
                        return Err("encoded prompt is empty".into());
                    }
                    let out = if let Some(draft) = draft_model.as_mut() {
                        generate_speculative(
                            model,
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
                            model,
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
                        model.generate_with_prefix_cache(
                            &prompt_tokens,
                            working_kv,
                            working_tokens,
                            cache,
                            job.max_tokens,
                            job.temperature,
                            job.top_p,
                            job.seed,
                            &eos_ids,
                            &mut on_tok,
                        )
                    };
                    out.map_err(|e| e.to_string())
                })(),
            };

            let tail = decoder.flush();
            if !tail.is_empty() {
                let _ = job.tx.send(EngineEvent::Token(tail));
            }

            match res {
                Ok(info) => {
                    eprintln!(
                        "[mllm-serve] req: prompt={} tok (cached={} tok) in {:.1} ms | decode={} tok ({:.1} tok/s)",
                        info.prompt_tokens,
                        info.cached_tokens,
                        info.prompt_ms,
                        info.completion_tokens,
                        info.decode_tok_per_sec,
                    );
                    let _ = job.tx.send(EngineEvent::Done(info));
                }
                Err(e) => {
                    let _ = job.tx.send(EngineEvent::Error(e));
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

    let mut messages = Vec::with_capacity(req.messages.len());
    let mut image_urls = Vec::new();
    for m in req.messages {
        match m.content {
            MessageContent::Text(s) => messages.push((m.role, s)),
            MessageContent::Parts(parts) => {
                let mut text_buf = String::new();
                for part in parts {
                    match part {
                        ContentPart::Text { text } => {
                            if !text_buf.is_empty() {
                                text_buf.push('\n');
                            }
                            text_buf.push_str(&text);
                        }
                        ContentPart::ImageUrl { image_url } => {
                            image_urls.push(image_url.url);
                        }
                    }
                }
                messages.push((m.role, text_buf));
            }
        }
    }

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = EngineJob {
        messages,
        image_urls,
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
                                prompt_tokens_details: PromptTokensDetailsJson {
                                    cached_tokens: info.cached_tokens,
                                },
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
                            prompt_tokens_details: PromptTokensDetailsJson {
                                cached_tokens: info.cached_tokens,
                            },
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
