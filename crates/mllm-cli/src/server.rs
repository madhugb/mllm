use std::cell::Cell;
use std::convert::Infallible;
use std::io::{BufRead, Write};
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
    BpeTokenizer, ChatMsg, DenseKvSnapshot, Gemma4KvSnapshot, Gemma4MetalModel, Gemma4MetalState,
    Gemma4PreprocessedImage, JsonGrammarState, MetalKvCache, MetalTransformerModel, ModelConfig,
    PrefixCache, PreprocessedImage, Qwen35MetalModel, Qwen35MetalState, Qwen35StateSnapshot,
    ResponseFormat, SpeculativeStrategy, StreamDecoder, StreamEvent, StreamOutputParser, TimeInfo,
    ToolCall, ToolDefinition, find_stop_sequence, format_gemma4_chat, format_qwen_chat,
    format_qwen_chat_with_checkpoints, generate_speculative, parse_model_output_with_thinking,
    pick_json_constrained_token,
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
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopSpec::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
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
    Delta(String),
    Done {
        info: TimeInfo,
        finish_reason: &'static str,
    },
    Error(String),
}

struct EngineJob {
    messages: Vec<ChatMsg>,
    image_urls: Vec<String>,
    tools: Vec<ToolDefinition>,
    response_format: Option<ResponseFormat>,
    stops: Vec<String>,
    enable_thinking: bool,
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
    model_type: String,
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

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn load_server_model(
    model_dir: &PathBuf,
    draft_dir: Option<&PathBuf>,
    ngram: bool,
    draft_k: usize,
    prefix_cache_bytes: usize,
) -> std::result::Result<(LoadedServerModel, BpeTokenizer, Vec<u32>, String, String), String> {
    let t0 = Instant::now();
    let tokenizer = BpeTokenizer::from_dir(model_dir).map_err(|e| e.to_string())?;
    let probe = ModelConfig::from_dir(model_dir).map_err(|e| e.to_string())?;
    let cache_desc = if prefix_cache_bytes > 0 {
        format!("{} MB LRU", prefix_cache_bytes / (1024 * 1024))
    } else {
        "off".to_string()
    };
    if probe.is_gemma4() {
        let model = Gemma4MetalModel::load_from_dir(model_dir).map_err(|e| e.to_string())?;
        let eos_ids = collect_eos_ids(&model.config, &tokenizer);
        let model_type = model.config.model_type.clone();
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
            model_type,
            summary,
        ))
    } else if probe.is_qwen3_5() || probe.is_qwen4() {
        let model = Qwen35MetalModel::load_from_dir(model_dir).map_err(|e| e.to_string())?;
        let eos_ids = collect_eos_ids(&model.config, &tokenizer);
        let model_type = model.config.model_type.clone();
        let summary = format!(
            "{} on {} ({:.1} MB active / {:.1} GB total weights, vision: {}, mtp: {}, prefix_cache: {}) loaded in {:.1} ms",
            model.config.model_type,
            model.device_name(),
            model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
            model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            model.has_vision(),
            model.has_mtp(),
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
            model_type,
            summary,
        ))
    } else {
        let model = MetalTransformerModel::load_from_dir(model_dir).map_err(|e| e.to_string())?;
        let draft = if let Some(dd) = draft_dir {
            Some(MetalTransformerModel::load_from_dir(dd).map_err(|e| e.to_string())?)
        } else {
            None
        };
        let eos_ids = collect_eos_ids(&model.config, &tokenizer);
        let model_type = model.config.model_type.clone();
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
            model_type,
            summary,
        ))
    }
}

fn execute_engine_job(
    loaded: &mut LoadedServerModel,
    tokenizer: &BpeTokenizer,
    eos_ids: &[u32],
    ngram: bool,
    draft_k: usize,
    job: EngineJob,
) {
    let use_json_grammar = job
        .response_format
        .as_ref()
        .is_some_and(ResponseFormat::is_json);
    let effective_thinking = !use_json_grammar && job.enable_thinking;

    let mut decoder = StreamDecoder::new_preserving_markers(tokenizer);
    let tx_clone = job.tx.clone();
    let stops = job.stops.clone();
    let max_stop_hold = stops
        .iter()
        .map(|s| s.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let mut accumulated = String::new();
    let mut emitted_len = 0usize;
    let mut stopped_by_seq = false;
    let json_done = Cell::new(false);

    let mut json_state = JsonGrammarState::new_object();
    let mut json_picker_fn = |logits: &[f32]| -> Option<u32> {
        if json_state.is_done() {
            return None;
        }
        let tok = pick_json_constrained_token(logits, &json_state, eos_ids, |id| {
            tokenizer.decode_token_bytes(id, true)
        })?;
        if eos_ids.contains(&tok) {
            return None;
        }
        let bytes = tokenizer.decode_token_bytes(tok, true);
        json_state.feed_bytes(&bytes);
        if json_state.is_done() {
            json_done.set(true);
        }
        Some(tok)
    };

    let mut on_tok = |tok: u32| -> bool {
        let piece = decoder.push(tok);
        if !piece.is_empty() {
            if stops.is_empty() {
                let _ = tx_clone.send(EngineEvent::Delta(piece));
            } else {
                accumulated.push_str(&piece);
                if let Some(stop_pos) = find_stop_sequence(&accumulated, &stops) {
                    if stop_pos > emitted_len {
                        let _ = tx_clone.send(EngineEvent::Delta(
                            accumulated[emitted_len..stop_pos].to_string(),
                        ));
                    }
                    emitted_len = stop_pos;
                    stopped_by_seq = true;
                    return false;
                }
                let safe_end = floor_char_boundary(
                    &accumulated,
                    accumulated.len().saturating_sub(max_stop_hold),
                );
                if safe_end > emitted_len {
                    let _ = tx_clone.send(EngineEvent::Delta(
                        accumulated[emitted_len..safe_end].to_string(),
                    ));
                    emitted_len = safe_end;
                }
            }
        }
        !json_done.get()
    };

    let picker_opt: Option<&mut dyn FnMut(&[f32]) -> Option<u32>> = if use_json_grammar {
        Some(&mut json_picker_fn)
    } else {
        None
    };

    let res: std::result::Result<TimeInfo, String> = match loaded {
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
                let prompt_str = format_gemma4_chat(
                    &job.messages,
                    &job.tools,
                    effective_thinking,
                    job.response_format.as_ref(),
                );
                tokenizer.encode(&prompt_str)
            } else {
                let mut sys = job
                    .messages
                    .iter()
                    .find(|m| m.role == "system" || m.role == "developer")
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                if let Some(instr) = job
                    .response_format
                    .as_ref()
                    .and_then(ResponseFormat::system_instruction)
                {
                    if !sys.is_empty() {
                        sys.push('\n');
                    }
                    sys.push_str(&instr);
                }
                let user_text = job
                    .messages
                    .iter()
                    .filter(|m| m.role != "system" && m.role != "developer")
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let sys_opt = (!sys.is_empty()).then_some(sys.as_str());
                model
                    .build_prompt_tokens(
                        tokenizer,
                        sys_opt,
                        &user_text,
                        &pre_imgs,
                        effective_thinking,
                    )
                    .map_err(|e| e.to_string())?
            };
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    working_state,
                    working_tokens,
                    cache,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    eos_ids,
                    picker_opt,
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
            let (prompt_tokens, checkpoint_lens) = if pre_imgs.is_empty() {
                let (prompt_str, cp_strs) = format_qwen_chat_with_checkpoints(
                    &model.config.model_type,
                    &job.messages,
                    &job.tools,
                    effective_thinking,
                    job.response_format.as_ref(),
                );
                let toks = tokenizer.encode(&prompt_str);
                let mut cps = Vec::with_capacity(cp_strs.len());
                for cp_s in cp_strs {
                    let cp_toks = tokenizer.encode(&cp_s);
                    if !cp_toks.is_empty() && toks.starts_with(&cp_toks) {
                        cps.push(cp_toks.len());
                    }
                }
                (toks, cps)
            } else {
                let mut sys = job
                    .messages
                    .iter()
                    .find(|m| m.role == "system" || m.role == "developer")
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                if let Some(instr) = job
                    .response_format
                    .as_ref()
                    .and_then(ResponseFormat::system_instruction)
                {
                    if !sys.is_empty() {
                        sys.push('\n');
                    }
                    sys.push_str(&instr);
                }
                let user_text = job
                    .messages
                    .iter()
                    .filter(|m| m.role != "system" && m.role != "developer")
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let sys_opt = (!sys.is_empty()).then_some(sys.as_str());
                let (toks, _) = model
                    .build_prompt_tokens(
                        tokenizer,
                        sys_opt,
                        &user_text,
                        &pre_imgs,
                        effective_thinking,
                    )
                    .map_err(|e| e.to_string())?;
                (toks, Vec::new())
            };
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    &checkpoint_lens,
                    working_state,
                    working_tokens,
                    cache,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    eos_ids,
                    picker_opt,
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
            let prompt_str = if tokenizer.token_to_id("<|im_start|>").is_some() {
                let (s, _) = format_qwen_chat(
                    &model.config.model_type,
                    &job.messages,
                    &job.tools,
                    effective_thinking,
                    job.response_format.as_ref(),
                );
                s
            } else {
                let msg_refs: Vec<(&str, &str)> = job
                    .messages
                    .iter()
                    .map(|m| (m.role.as_str(), m.content.as_str()))
                    .collect();
                tokenizer.format_messages(&model.config.model_type, &msg_refs)
            };
            let prompt_tokens = tokenizer.encode(&prompt_str);
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            let can_speculate = !use_json_grammar && stops.is_empty();
            let out = if can_speculate && draft_model.is_some() {
                let draft = draft_model.as_mut().unwrap();
                generate_speculative(
                    model,
                    SpeculativeStrategy::DraftModel { draft, draft_k },
                    &prompt_tokens,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    eos_ids,
                    |tok| {
                        let _ = on_tok(tok);
                    },
                )
            } else if can_speculate && ngram {
                generate_speculative(
                    model,
                    SpeculativeStrategy::NGram { draft_k },
                    &prompt_tokens,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    eos_ids,
                    |tok| {
                        let _ = on_tok(tok);
                    },
                )
            } else {
                model.generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    working_kv,
                    working_tokens,
                    cache,
                    job.max_tokens,
                    job.temperature,
                    job.top_p,
                    job.seed,
                    eos_ids,
                    picker_opt,
                    &mut on_tok,
                )
            };
            out.map_err(|e| e.to_string())
        })(),
    };

    if !stopped_by_seq {
        let tail = decoder.flush();
        if stops.is_empty() {
            if !tail.is_empty() {
                let _ = job.tx.send(EngineEvent::Delta(tail));
            }
        } else {
            accumulated.push_str(&tail);
            let end_pos = if let Some(stop_pos) = find_stop_sequence(&accumulated, &stops) {
                stopped_by_seq = true;
                stop_pos
            } else {
                accumulated.len()
            };
            if end_pos > emitted_len {
                let _ = job.tx.send(EngineEvent::Delta(
                    accumulated[emitted_len..end_pos].to_string(),
                ));
            }
        }
    }

    match res {
        Ok(info) => {
            let finish_reason = if stopped_by_seq || json_done.get() {
                "stop"
            } else if info.completion_tokens >= job.max_tokens {
                "length"
            } else {
                "stop"
            };
            let mtp_str = if let Some(rate) = info.speculative_acceptance_rate {
                format!(
                    " | mtp={}/{} ({:.0}%)",
                    info.speculative_accepted,
                    info.speculative_proposed,
                    rate * 100.0
                )
            } else {
                String::new()
            };
            eprintln!(
                "[mllm-serve] req: prompt={} tok (cached={} tok) in {:.1} ms | decode={} tok ({:.1} tok/s){} | json={} think={}",
                info.prompt_tokens,
                info.cached_tokens,
                info.prompt_ms,
                info.completion_tokens,
                info.decode_tok_per_sec,
                mtp_str,
                use_json_grammar,
                effective_thinking,
            );
            let _ = job.tx.send(EngineEvent::Done {
                info,
                finish_reason,
            });
        }
        Err(e) => {
            let _ = job.tx.send(EngineEvent::Error(e));
        }
    }
}

/// Zero-socket offline JSON-lines stdin/stdout chat engine.
/// Loads the model once into Metal 4 GPU, serves unlimited sequential JSON-line
/// `ChatCompletionRequest` objects with prefix caching, and releases GPU memory on EOF.
pub fn run_stdio(cfg: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    let prefix_cache_bytes = cfg.prefix_cache_mb.saturating_mul(1024 * 1024);
    let (mut loaded, tokenizer, eos_ids, model_type, summary) =
        load_server_model(&cfg.model_dir, None, false, 5, prefix_cache_bytes)
            .map_err(|e| format!("failed to load model: {e}"))?;
    eprintln!("[mllm-stdio] {summary}");

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
        let req: ChatCompletionRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err = serde_json::json!({ "ok": false, "error": format!("invalid request JSON: {e}") });
                writeln!(stdout, "{err}")?;
                stdout.flush()?;
                continue;
            }
        };

        let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
        let job = build_engine_job(req, tx);
        let initial_in_thought = model_type.starts_with("qwen4")
            && !job
                .response_format
                .as_ref()
                .is_some_and(ResponseFormat::is_json)
            && job.enable_thinking;
        execute_engine_job(&mut loaded, &tokenizer, &eos_ids, false, 5, job);

        let mut raw_text = String::new();
        let mut resp_json = None;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    mut finish_reason,
                } => {
                    let parsed = parse_model_output_with_thinking(
                        &model_type,
                        &raw_text,
                        req_num,
                        initial_in_thought,
                    );
                    if !parsed.tool_calls.is_empty() {
                        finish_reason = "tool_calls";
                    }
                    let mut obj = serde_json::Map::new();
                    obj.insert("ok".into(), serde_json::json!(true));
                    obj.insert(
                        "content".into(),
                        parsed
                            .content
                            .map(|c| serde_json::json!(c))
                            .unwrap_or(serde_json::Value::Null),
                    );
                    if let Some(rc) = parsed.reasoning_content {
                        obj.insert("reasoning_content".into(), serde_json::json!(rc));
                    }
                    if !parsed.tool_calls.is_empty() {
                        obj.insert("tool_calls".into(), serde_json::json!(parsed.tool_calls));
                    }
                    obj.insert("finish_reason".into(), serde_json::json!(finish_reason));
                    obj.insert(
                        "usage".into(),
                        serde_json::to_value(UsageJson {
                            prompt_tokens: info.prompt_tokens,
                            completion_tokens: info.completion_tokens,
                            total_tokens: info.prompt_tokens + info.completion_tokens,
                            prompt_tokens_details: PromptTokensDetailsJson {
                                cached_tokens: info.cached_tokens,
                            },
                        })?,
                    );
                    obj.insert(
                        "time_info".into(),
                        serde_json::to_value(TimeInfoJson::from_info(0.0, &info))?,
                    );
                    resp_json = Some(serde_json::Value::Object(obj));
                }
                EngineEvent::Error(msg) => {
                    resp_json = Some(serde_json::json!({ "ok": false, "error": msg }));
                }
            }
        }
        let out = resp_json
            .unwrap_or_else(|| serde_json::json!({ "ok": false, "error": "no engine response" }));
        writeln!(stdout, "{out}")?;
        stdout.flush()?;
    }
    Ok(())
}

pub fn run_server(cfg: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    let model_id = cfg
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mllm-local")
        .to_string();

    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<EngineJob>();
    let (ready_tx, ready_rx) =
        oneshot::channel::<std::result::Result<(String, String), String>>();

    let model_dir = cfg.model_dir.clone();
    let draft_dir = cfg.draft_dir.clone();
    let ngram = cfg.ngram;
    let draft_k = cfg.draft_k;
    let prefix_cache_bytes = cfg.prefix_cache_mb.saturating_mul(1024 * 1024);

    // Dedicated Metal GPU worker thread (keeps !Send Metal handles owned cleanly on one thread).
    std::thread::spawn(move || {
        let init = load_server_model(
            &model_dir,
            draft_dir.as_ref(),
            ngram,
            draft_k,
            prefix_cache_bytes,
        );

        let (mut loaded, tokenizer, eos_ids, model_type, summary) = match init {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let _ = ready_tx.send(Ok((model_type, summary)));

        while let Some(job) = job_rx.blocking_recv() {
            let err_tx = job.tx.clone();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute_engine_job(&mut loaded, &tokenizer, &eos_ids, ngram, draft_k, job);
            }));
            if let Err(payload) = res {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                eprintln!("[mllm-serve] ERROR: engine worker caught panic (resetting working state): {msg}");
                match &mut loaded {
                    LoadedServerModel::Dense {
                        working_kv,
                        working_tokens,
                        ..
                    } => {
                        *working_kv = None;
                        working_tokens.clear();
                    }
                    LoadedServerModel::Qwen35 {
                        working_state,
                        working_tokens,
                        ..
                    } => {
                        *working_state = None;
                        working_tokens.clear();
                    }
                    LoadedServerModel::Gemma4 {
                        working_state,
                        working_tokens,
                        ..
                    } => {
                        *working_state = None;
                        working_tokens.clear();
                    }
                }
                let _ = err_tx.send(EngineEvent::Error(format!(
                    "internal engine error: {msg}"
                )));
            }
        }
    });

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let (model_type, summary) = ready_rx
            .await
            .map_err(|_| "engine worker exited before ready")?
            .map_err(|e| format!("failed to load model: {e}"))?;

        let state = Arc::new(AppState {
            model_id: model_id.clone(),
            model_type,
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

async fn health_handler(State(state): State<Arc<AppState>>) -> Response {
    if state.job_tx.is_closed() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "unhealthy", "error": "engine worker unavailable" })),
        )
            .into_response();
    }
    Json(serde_json::json!({ "status": "ok" })).into_response()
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

fn filter_tools_by_choice(
    tools: Vec<ToolDefinition>,
    tool_choice: Option<&serde_json::Value>,
) -> Vec<ToolDefinition> {
    let Some(choice) = tool_choice else {
        return tools;
    };
    if let Some(s) = choice.as_str() {
        if s == "none" {
            return Vec::new();
        }
        return tools;
    }
    if let Some(fn_name) = choice
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
    {
        return tools
            .into_iter()
            .filter(|t| t.function.name == fn_name)
            .collect();
    }
    tools
}

fn emit_stream_event(
    ev: StreamEvent,
    req_id: &str,
    created: u64,
    model_name: &str,
    sent_role: &mut bool,
    sse_tx: &mpsc::UnboundedSender<std::result::Result<Event, Infallible>>,
) -> bool {
    match &ev {
        StreamEvent::Reasoning(r) if r.is_empty() => return true,
        StreamEvent::Content(c) if c.is_empty() => return true,
        _ => {}
    }
    let mut delta = serde_json::Map::new();
    if !*sent_role {
        delta.insert("role".into(), serde_json::json!("assistant"));
        *sent_role = true;
    }
    match ev {
        StreamEvent::Reasoning(r) => {
            delta.insert("reasoning_content".into(), serde_json::json!(r));
        }
        StreamEvent::Content(c) => {
            delta.insert("content".into(), serde_json::json!(c));
        }
        StreamEvent::ToolCall { index, call } => {
            delta.insert(
                "tool_calls".into(),
                serde_json::json!([{
                    "index": index,
                    "id": call.id,
                    "type": call.call_type,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                }]),
            );
        }
    }
    let chunk = serde_json::json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": serde_json::Value::Null
        }]
    });
    sse_tx
        .send(Ok(Event::default().data(chunk.to_string())))
        .is_ok()
}

fn build_engine_job(req: ChatCompletionRequest, tx: mpsc::UnboundedSender<EngineEvent>) -> EngineJob {
    let mut messages = Vec::with_capacity(req.messages.len());
    let mut image_urls = Vec::new();
    for m in req.messages {
        let content_text = match m.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s,
            Some(MessageContent::Parts(parts)) => {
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
                text_buf
            }
        };
        messages.push(ChatMsg {
            role: m.role,
            content: content_text,
            tool_calls: m.tool_calls,
            tool_call_id: m.tool_call_id,
            name: m.name,
        });
    }

    let enable_thinking = match req.enable_thinking {
        Some(v) => v,
        None => req.reasoning_effort.as_deref().is_some_and(|e| {
            !e.eq_ignore_ascii_case("none")
                && !e.eq_ignore_ascii_case("off")
                && !e.is_empty()
        }),
    };
    let effective_tools = filter_tools_by_choice(req.tools, req.tool_choice.as_ref());
    let stops = req.stop.map(StopSpec::into_vec).unwrap_or_default();
    let max_tokens = req.max_completion_tokens.unwrap_or(req.max_tokens);

    EngineJob {
        messages,
        image_urls,
        tools: effective_tools,
        response_format: req.response_format,
        stops,
        enable_thinking,
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        tx,
    }
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-mllm-{req_num}");
    let created = unix_timestamp();
    let model_name = req.model.clone().unwrap_or_else(|| state.model_id.clone());
    let model_type = state.model_type.clone();
    let stream = req.stream;
    let enqueued_at = Instant::now();

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = build_engine_job(req, tx);
    let initial_in_thought = model_type.starts_with("qwen4")
        && !job
            .response_format
            .as_ref()
            .is_some_and(ResponseFormat::is_json)
        && job.enable_thinking;

    if state.job_tx.send(job).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": { "message": "engine worker unavailable" } })),
        )
            .into_response();
    }

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<std::result::Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut parser =
                StreamOutputParser::new_with_thinking(&model_type, req_num, initial_in_thought);
            let mut sent_role = false;
            let mut finished = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::Delta(piece) => {
                        let mut alive = true;
                        for sev in parser.push(&piece) {
                            if !emit_stream_event(
                                sev,
                                &req_id,
                                created,
                                &model_name,
                                &mut sent_role,
                                &sse_tx,
                            ) {
                                alive = false;
                                break;
                            }
                        }
                        if !alive {
                            finished = true;
                            break;
                        }
                    }
                    EngineEvent::Done {
                        info,
                        mut finish_reason,
                    } => {
                        for sev in parser.finish() {
                            if !emit_stream_event(
                                sev,
                                &req_id,
                                created,
                                &model_name,
                                &mut sent_role,
                                &sse_tx,
                            ) {
                                break;
                            }
                        }
                        if parser.fallback_tool_call_count() > 0 {
                            eprintln!(
                                "[mllm-serve] warn: req {req_num} had {} unparsed <tool_call> block(s); emitted as text fallback",
                                parser.fallback_tool_call_count()
                            );
                        }
                        if parser.has_tool_calls() {
                            finish_reason = "tool_calls";
                        }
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
                                "finish_reason": finish_reason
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
                        finished = true;
                        break;
                    }
                    EngineEvent::Error(msg) => {
                        let err_chunk = serde_json::json!({ "error": { "message": msg } });
                        let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        finished = true;
                        break;
                    }
                }
            }
            if !finished {
                let err_chunk = serde_json::json!({
                    "error": { "message": "engine worker terminated unexpectedly" }
                });
                let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx);
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut raw_text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    mut finish_reason,
                } => {
                    let parsed = parse_model_output_with_thinking(
                        &model_type,
                        &raw_text,
                        req_num,
                        initial_in_thought,
                    );
                    if !parsed.tool_calls.is_empty() {
                        finish_reason = "tool_calls";
                    }
                    let mut msg = serde_json::Map::new();
                    msg.insert("role".into(), serde_json::json!("assistant"));
                    match parsed.content {
                        Some(c) => {
                            msg.insert("content".into(), serde_json::json!(c));
                        }
                        None => {
                            msg.insert("content".into(), serde_json::Value::Null);
                        }
                    }
                    if let Some(rc) = parsed.reasoning_content {
                        msg.insert("reasoning_content".into(), serde_json::json!(rc));
                    }
                    if !parsed.tool_calls.is_empty() {
                        msg.insert("tool_calls".into(), serde_json::json!(parsed.tool_calls));
                    }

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
                            "message": msg,
                            "finish_reason": finish_reason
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
            Json(serde_json::json!({ "error": { "message": "engine worker terminated unexpectedly" } })),
        )
            .into_response()
    }
}
