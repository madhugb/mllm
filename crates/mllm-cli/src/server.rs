use std::cell::Cell;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{MetalBackend, MetalModel};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use mllm_model::prefix_cache::PrefixSnapshot;
use mllm_model::tools::ParsedCompletion;
use mllm_model::{
    BpeTokenizer, ChatMsg, DenseKvSnapshot, Gemma4KvSnapshot, Gemma4MetalModel, Gemma4MetalState,
    Gemma4PreprocessedImage, JsonGrammarState, MetalKvCache, MetalPagedKvPool,
    MetalTransformerModel, ModelConfig, PrefixCache, PreprocessedImage, Qwen35MetalModel,
    Qwen35MetalState, Qwen35StateSnapshot, ResponseFormat, SpeculativeStrategy, StreamDecoder,
    StreamEvent, StreamOutputParser, TimeInfo, ToolCall, ToolDefinition, find_stop_sequence,
    format_gemma4_chat, format_qwen_chat, format_qwen_chat_with_checkpoints, generate_speculative,
    parse_model_output_with_thinking, pick_json_constrained_token, preprocess_gemma4_image_bytes,
    preprocess_gemma4_image_path, preprocess_image_bytes, preprocess_image_path,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

pub(crate) static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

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

pub(crate) enum EngineEvent {
    ModelSwitched(String),
    Delta(String),
    Done {
        info: TimeInfo,
        finish_reason: &'static str,
    },
    Error(String),
}

pub(crate) struct EngineJob {
    pub(crate) requested_model: Option<String>,
    pub(crate) messages: Vec<ChatMsg>,
    pub(crate) image_urls: Vec<String>,
    pub(crate) tools: Vec<ToolDefinition>,
    pub(crate) tool_choice: ToolChoice,
    pub(crate) schema: Option<jsonschema::Validator>,
    pub(crate) response_format: Option<ResponseFormat>,
    pub(crate) stops: Vec<String>,
    pub(crate) enable_thinking: bool,
    pub(crate) max_tokens: usize,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) seed: u64,
    pub(crate) tx: mpsc::UnboundedSender<EngineEvent>,
}

struct WorkingSession<State, Snapshot: PrefixSnapshot> {
    state: Option<State>,
    tokens: Vec<u32>,
    cache: PrefixCache<Snapshot>,
}

impl<State, Snapshot: PrefixSnapshot> WorkingSession<State, Snapshot> {
    fn new(cache_bytes: usize, disk_dir: Option<&PathBuf>, model_key: &str) -> Self {
        let cache = match disk_dir {
            Some(dir) if cache_bytes > 0 => {
                PrefixCache::with_disk_dir(cache_bytes, dir.clone(), model_key.to_string())
            }
            _ => PrefixCache::new(cache_bytes),
        };
        Self {
            state: None,
            tokens: Vec::new(),
            cache,
        }
    }

    fn reset(&mut self) {
        self.state = None;
        self.tokens.clear();
    }
}

enum LoadedServerModel {
    Dense {
        model: MetalTransformerModel,
        draft: Option<MetalTransformerModel>,
        session: WorkingSession<MetalKvCache, DenseKvSnapshot>,
        paged_pool: Option<MetalPagedKvPool>,
    },
    Qwen35 {
        model: Qwen35MetalModel,
        session: WorkingSession<Qwen35MetalState, Qwen35StateSnapshot>,
    },
    Gemma4 {
        model: Gemma4MetalModel,
        session: WorkingSession<Gemma4MetalState, Gemma4KvSnapshot>,
    },
}

impl LoadedServerModel {
    fn memory_budget(&self) -> mllm_core::MemoryBudgetSnapshot {
        match self {
            Self::Dense { model, .. } => model.memory_budget(),
            Self::Qwen35 { model, .. } => model.memory_budget(),
            Self::Gemma4 { model, .. } => model.memory_budget(),
        }
    }

    /// Proactively trims or clears the prefix cache when Apple unified memory pressure
    /// rises above Warning/Critical thresholds.
    fn enforce_memory_pressure(&mut self) -> mllm_core::MemoryBudgetSnapshot {
        let budget = self.memory_budget();
        let evict_target = match budget.pressure {
            mllm_core::MemoryPressureLevel::Normal => return budget,
            mllm_core::MemoryPressureLevel::Warning => Some(0.5_f64),
            mllm_core::MemoryPressureLevel::Critical => Some(0.0_f64),
        };
        if let Some(frac) = evict_target {
            let freed = match self {
                Self::Dense { session, .. } => {
                    let target = (session.cache.stats().max_bytes as f64 * frac) as usize;
                    session.cache.evict_to_bytes(target)
                }
                Self::Qwen35 { session, .. } => {
                    let target = (session.cache.stats().max_bytes as f64 * frac) as usize;
                    session.cache.evict_to_bytes(target)
                }
                Self::Gemma4 { session, .. } => {
                    let target = (session.cache.stats().max_bytes as f64 * frac) as usize;
                    session.cache.evict_to_bytes(target)
                }
            };
            if freed > 0 {
                eprintln!(
                    "[mllm-serve] memory pressure {:?} ({:.1}% Metal working set) — evicted {:.1} MB from prefix cache",
                    budget.pressure,
                    budget.metal_utilization_pct(),
                    freed as f64 / (1024.0 * 1024.0)
                );
            }
        }
        budget
    }

    /// Snapshots the active working session into the prefix cache when `--prefix-cache-dir`
    /// is enabled so restarts resume warm with zero race conditions.
    fn persist_active_session_if_disk_backed(&mut self) {
        match self {
            Self::Dense { session, .. } => {
                if session.cache.is_disk_backed()
                    && !session.tokens.is_empty()
                    && !session.cache.contains_exact(&session.tokens)
                    && let Some(ref st) = session.state
                {
                    let snap = st.snapshot();
                    let toks = session.tokens.clone();
                    session.cache.insert(toks, snap);
                }
            }
            Self::Gemma4 { session, .. } => {
                if session.cache.is_disk_backed()
                    && !session.tokens.is_empty()
                    && !session.cache.contains_exact(&session.tokens)
                    && let Some(ref st) = session.state
                {
                    let snap = st.snapshot();
                    let toks = session.tokens.clone();
                    session.cache.insert(toks, snap);
                }
            }
            Self::Qwen35 { session, .. } => {
                if session.cache.is_disk_backed()
                    && !session.tokens.is_empty()
                    && !session.cache.contains_exact(&session.tokens)
                    && let Some(ref st) = session.state
                {
                    let snap = st.snapshot();
                    let toks = session.tokens.clone();
                    session.cache.insert(toks, snap);
                }
            }
        }
    }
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

pub(crate) struct AppState {
    pub(crate) active_model: Arc<std::sync::RwLock<(String, String)>>,
    pub(crate) last_memory: Arc<std::sync::RwLock<Option<mllm_core::MemoryBudgetSnapshot>>>,
    pub(crate) job_tx: mpsc::UnboundedSender<EngineJob>,
}

impl AppState {
    pub(crate) fn active_model_info(&self) -> (String, String) {
        self.active_model
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| ("mllm-local".to_string(), String::new()))
    }
}

pub struct ServerConfig {
    pub model_dir: PathBuf,
    pub draft_dir: Option<PathBuf>,
    pub ngram: bool,
    pub draft_k: usize,
    pub host: String,
    pub port: u16,
    pub prefix_cache_mb: usize,
    pub prefix_cache_dir: Option<PathBuf>,
}

pub(crate) fn unix_timestamp() -> u64 {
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
    prefix_cache_dir: Option<&PathBuf>,
) -> std::result::Result<(LoadedServerModel, BpeTokenizer, Vec<u32>, String, String), String> {
    let t0 = Instant::now();
    let tokenizer = BpeTokenizer::from_dir(model_dir).map_err(|e| e.to_string())?;
    let config = ModelConfig::from_dir(model_dir).map_err(|e| e.to_string())?;
    let backend = MetalBackend::for_config(&config);
    let model_key = format!(
        "{}_{}_L{}_H{}",
        model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model"),
        config.model_type,
        config.num_hidden_layers,
        config.hidden_size
    );
    let cache_desc = if prefix_cache_bytes > 0 {
        if let Some(dir) = prefix_cache_dir {
            format!("{} MB LRU + SSD({})", prefix_cache_bytes / (1024 * 1024), dir.display())
        } else {
            format!("{} MB LRU", prefix_cache_bytes / (1024 * 1024))
        }
    } else {
        "off".to_string()
    };
    match backend.load(model_dir).map_err(|e| e.to_string())? {
        MetalModel::Gemma(model) => {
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
                    session: WorkingSession::new(prefix_cache_bytes, prefix_cache_dir, &model_key),
                },
                tokenizer,
                eos_ids,
                model_type,
                summary,
            ))
        }
        MetalModel::Qwen(model) => {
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
                    session: WorkingSession::new(prefix_cache_bytes, prefix_cache_dir, &model_key),
                },
                tokenizer,
                eos_ids,
                model_type,
                summary,
            ))
        }
        MetalModel::Dense(model) => {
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
                    session: WorkingSession::new(prefix_cache_bytes, prefix_cache_dir, &model_key),
                    paged_pool: None,
                },
                tokenizer,
                eos_ids,
                model_type,
                summary,
            ))
        }
    }
}

fn validate_output(
    job: &EngineJob,
    raw: &str,
    model_type: &str,
    initial_in_thought: bool,
    json_output: bool,
) -> Result<(), String> {
    if let Some(schema) = &job.schema {
        let value: serde_json::Value = serde_json::from_str(raw)
            .map_err(|err| format!("model did not return complete JSON: {err}"))?;
        if !schema.is_valid(&value) {
            return Err("model output does not match the requested JSON schema".to_owned());
        }
    }
    if !matches!(job.tool_choice, ToolChoice::Auto) {
        let parsed = parse_completion(model_type, raw, 0, initial_in_thought, json_output);
        job.tool_choice.validate(&parsed.tool_calls, &job.tools)?;
    }
    Ok(())
}

/// Iteration-level continuous batching scheduler for Dense Metal models with a shared
/// Paged / Radix KV pool (`KV_BLOCK_SIZE = 16`). Admits newly arriving requests between
/// decode steps, shares common prompt prefixes zero-copy across concurrent streams, and
/// steps up to `MAX_BATCH = 8` active sequences in a single GPU command buffer per token.
#[allow(clippy::too_many_arguments)]
fn run_continuous_batch_dense<'t>(
    model: &mut MetalTransformerModel,
    paged_pool_slot: &mut Option<MetalPagedKvPool>,
    tokenizer: &'t BpeTokenizer,
    model_type: &str,
    eos_ids: &[u32],
    active_model_id: &str,
    first_job: EngineJob,
    job_rx: &mut mpsc::UnboundedReceiver<EngineJob>,
    deferred_jobs: &mut VecDeque<EngineJob>,
) {
    const MAX_BATCH: usize = 8;

    // Lazily allocate the shared Paged KV pool (~12.5% of GPU budget, clamped to [256 MiB, 4 GiB]).
    if paged_pool_slot.is_none() {
        let budget_bytes = ((model.recommended_max_working_set_gb() * 1024.0 * 1024.0 * 1024.0)
            as usize
            / 8)
            .clamp(256 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        match model.create_paged_kv_pool(budget_bytes) {
            Ok(pool) => {
                let st = pool.stats();
                eprintln!(
                    "[mllm-serve] continuous batching paged KV pool ready: {} blocks ({} tokens, {:.1} MB)",
                    st.num_blocks,
                    st.num_blocks * mllm_model::KV_BLOCK_SIZE,
                    st.total_bytes as f64 / (1024.0 * 1024.0),
                );
                *paged_pool_slot = Some(pool);
            }
            Err(e) => {
                let _ = first_job
                    .tx
                    .send(EngineEvent::Error(format!("failed to allocate paged KV pool: {e}")));
                return;
            }
        }
    }
    let pool = paged_pool_slot.as_mut().unwrap();

    struct ActiveSeq<'t> {
        job: EngineJob,
        decoder: StreamDecoder<'t>,
        json_grammar: Option<JsonGrammarState>,
        rng: ChaCha8Rng,
        block_table: Vec<u32>,
        all_tokens: Vec<u32>,
        pending_tok: u32,
        pos: usize,
        prompt_tokens: usize,
        cached_tokens: usize,
        prompt_ms: f64,
        decode_start: Instant,
        generated: usize,
        raw_generated: String,
        emitted_len: usize,
        buffered: String,
        buffer_output: bool,
        max_stop_len: usize,
    }

    let can_batch = |job: &EngineJob| -> bool {
        if !job.image_urls.is_empty() {
            return false;
        }
        if let Some(ref req_m) = job.requested_model {
            if req_m != active_model_id {
                return false;
            }
        }
        true
    };

    let finish_seq = |seq: ActiveSeq<'_>,
                      pool: &mut MetalPagedKvPool,
                      finish_reason: &'static str| {
        pool.allocator
            .register_full_blocks(&seq.all_tokens, &seq.block_table);
        pool.allocator.release_sequence(&seq.block_table);

        if seq.buffer_output {
            let json_output = seq
                .job
                .response_format
                .as_ref()
                .is_some_and(ResponseFormat::is_json);
            if let Err(err) = validate_output(&seq.job, &seq.buffered, model_type, false, json_output)
            {
                let _ = seq.job.tx.send(EngineEvent::Error(err));
                return;
            }
            if !seq.buffered.is_empty() {
                let _ = seq.job.tx.send(EngineEvent::Delta(seq.buffered));
            }
        }
        let decode_sec = seq.decode_start.elapsed().as_secs_f64();
        let decode_steps = seq.generated.saturating_sub(1);
        let uncached = seq.prompt_tokens.saturating_sub(seq.cached_tokens);
        let info = TimeInfo {
            prompt_tokens: seq.prompt_tokens,
            cached_tokens: seq.cached_tokens,
            prompt_ms: seq.prompt_ms,
            prefill_tok_per_sec: if seq.prompt_ms > 0.0 {
                uncached as f64 / (seq.prompt_ms / 1000.0)
            } else {
                0.0
            },
            completion_tokens: seq.generated,
            decode_ms: decode_sec * 1000.0,
            decode_tok_per_sec: if decode_sec > 0.0 && decode_steps > 0 {
                decode_steps as f64 / decode_sec
            } else {
                0.0
            },
            effective_bandwidth_gbps: 0.0,
            speculative_acceptance_rate: None,
            speculative_proposed: 0,
            speculative_accepted: 0,
        };
        let _ = seq.job.tx.send(EngineEvent::Done {
            info,
            finish_reason,
        });
    };

    let sample_next = |logits: &[f32],
                       temperature: f32,
                       top_p: f32,
                       rng: &mut ChaCha8Rng,
                       grammar: &mut Option<JsonGrammarState>|
     -> Option<u32> {
        if let Some(g) = grammar.as_mut() {
            if g.is_done() {
                return None;
            }
            let tok = pick_json_constrained_token(logits, g, eos_ids, |id| {
                tokenizer.decode_token_bytes(id, true)
            })?;
            if eos_ids.contains(&tok) {
                return None;
            }
            let piece = tokenizer.decode_token_bytes(tok, true);
            g.feed_bytes(&piece);
            Some(tok)
        } else {
            Some(mllm_core::cpu_ops::sample_token(logits, temperature, top_p, rng))
        }
    };

    let emit_token_piece = |seq: &mut ActiveSeq<'_>, tok: u32| -> Option<&'static str> {
        let piece = seq.decoder.push(tok);
        if !piece.is_empty() {
            seq.raw_generated.push_str(&piece);
            if seq.max_stop_len == 0 {
                if seq.buffer_output {
                    seq.buffered.push_str(&piece);
                } else {
                    let _ = seq.job.tx.send(EngineEvent::Delta(piece));
                }
                seq.emitted_len = seq.raw_generated.len();
            } else if let Some(stop_idx) = find_stop_sequence(&seq.raw_generated, &seq.job.stops) {
                if stop_idx > seq.emitted_len {
                    let tail = &seq.raw_generated[seq.emitted_len..stop_idx];
                    if seq.buffer_output {
                        seq.buffered.push_str(tail);
                    } else {
                        let _ = seq.job.tx.send(EngineEvent::Delta(tail.to_owned()));
                    }
                    seq.emitted_len = stop_idx;
                }
                return Some("stop");
            } else {
                let safe_end = floor_char_boundary(
                    &seq.raw_generated,
                    seq.raw_generated
                        .len()
                        .saturating_sub(seq.max_stop_len.saturating_sub(1)),
                );
                if safe_end > seq.emitted_len {
                    let chunk = &seq.raw_generated[seq.emitted_len..safe_end];
                    if seq.buffer_output {
                        seq.buffered.push_str(chunk);
                    } else {
                        let _ = seq.job.tx.send(EngineEvent::Delta(chunk.to_owned()));
                    }
                    seq.emitted_len = safe_end;
                }
            }
        }
        None
    };

    let mut active: Vec<ActiveSeq<'t>> = Vec::with_capacity(MAX_BATCH);

    let admit_job = |job: EngineJob,
                     model: &mut MetalTransformerModel,
                     pool: &mut MetalPagedKvPool,
                     active: &mut Vec<ActiveSeq<'t>>| {
        let use_json_grammar = job
            .response_format
            .as_ref()
            .is_some_and(ResponseFormat::is_json);
        let effective_thinking = !use_json_grammar && job.enable_thinking;
        let prompt = if tokenizer.token_to_id("<|im_start|>").is_some() {
            let (s, _) = format_qwen_chat(
                &model.config.model_type,
                &job.messages,
                &job.tools,
                effective_thinking,
                job.response_format.as_ref(),
            );
            s
        } else {
            let mut msg_refs = Vec::with_capacity(job.messages.len());
            msg_refs.extend(
                job.messages
                    .iter()
                    .map(|m| (m.role.as_str(), m.content.as_str())),
            );
            tokenizer.format_messages(&model.config.model_type, &msg_refs)
        };
        let prompt_tokens = tokenizer.encode(&prompt);
        if prompt_tokens.is_empty() {
            let _ = job.tx.send(EngineEvent::Error("empty prompt".to_owned()));
            return;
        }

        let t_pre = Instant::now();
        let (mut block_table, matched_tokens) = pool.allocator.match_prefix(&prompt_tokens);
        if let Err(e) = pool
            .allocator
            .ensure_blocks_for_tokens(&mut block_table, prompt_tokens.len() + 1)
        {
            pool.allocator.release_sequence(&block_table);
            let _ = job.tx.send(EngineEvent::Error(format!("KV pool error: {e}")));
            return;
        }

        let logits = match model.forward_prefill_paged(
            &prompt_tokens[matched_tokens..],
            matched_tokens,
            &block_table,
            pool,
        ) {
            Ok(l) => l,
            Err(e) => {
                pool.allocator.release_sequence(&block_table);
                let _ = job.tx.send(EngineEvent::Error(format!("prefill error: {e}")));
                return;
            }
        };
        let prompt_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        // Register full prefix blocks immediately so concurrent arrivals share them zero-copy!
        pool.allocator
            .register_full_blocks(&prompt_tokens, &block_table);

        let mut rng = ChaCha8Rng::seed_from_u64(job.seed);
        let mut json_grammar = if use_json_grammar {
            Some(JsonGrammarState::new_object())
        } else {
            None
        };
        let first_tok_opt = sample_next(
            &logits,
            job.temperature,
            job.top_p,
            &mut rng,
            &mut json_grammar,
        );

        let buffer_output = job.schema.is_some() || !matches!(job.tool_choice, ToolChoice::Auto);
        let max_stop_len = job.stops.iter().map(String::len).max().unwrap_or(0);
        let mut seq = ActiveSeq {
            job,
            decoder: StreamDecoder::new_preserving_markers(tokenizer),
            json_grammar,
            rng,
            block_table,
            all_tokens: prompt_tokens.clone(),
            pending_tok: 0,
            pos: prompt_tokens.len(),
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: matched_tokens,
            prompt_ms,
            decode_start: Instant::now(),
            generated: 0,
            raw_generated: String::new(),
            emitted_len: 0,
            buffered: String::new(),
            buffer_output,
            max_stop_len,
        };

        let Some(tok0) = first_tok_opt else {
            finish_seq(seq, pool, "stop");
            return;
        };
        if seq.job.max_tokens == 0 {
            finish_seq(seq, pool, "length");
            return;
        }
        if eos_ids.contains(&tok0) {
            finish_seq(seq, pool, "stop");
            return;
        }
        seq.generated = 1;
        if let Some(reason) = emit_token_piece(&mut seq, tok0) {
            finish_seq(seq, pool, reason);
            return;
        }
        if seq.generated >= seq.job.max_tokens || seq.job.tx.is_closed() {
            if seq.raw_generated.len() > seq.emitted_len {
                let tail = seq.raw_generated[seq.emitted_len..].to_owned();
                if seq.buffer_output {
                    seq.buffered.push_str(&tail);
                } else {
                    let _ = seq.job.tx.send(EngineEvent::Delta(tail));
                }
            }
            let reason = if seq.generated >= seq.job.max_tokens {
                "length"
            } else {
                "stop"
            };
            finish_seq(seq, pool, reason);
            return;
        }
        seq.pending_tok = tok0;
        active.push(seq);
    };

    // Admit first job + any jobs already waiting in the channel!
    admit_job(first_job, model, pool, &mut active);
    while active.len() < MAX_BATCH {
        match job_rx.try_recv() {
            Ok(j) if can_batch(&j) => admit_job(j, model, pool, &mut active),
            Ok(j) => {
                deferred_jobs.push_back(j);
                break;
            }
            Err(_) => break,
        }
    }

    // Iteration-level continuous batching decode loop!
    while !active.is_empty() {
        // Admit any new arrivals before stepping the GPU batch.
        while active.len() < MAX_BATCH {
            match job_rx.try_recv() {
                Ok(j) if can_batch(&j) => admit_job(j, model, pool, &mut active),
                Ok(j) => {
                    deferred_jobs.push_back(j);
                    break;
                }
                Err(_) => break,
            }
        }
        if active.is_empty() {
            break;
        }

        // Ensure every active sequence has a physical KV block for `seq.pos`.
        let mut alloc_failed_idx = Vec::new();
        for (idx, seq) in active.iter_mut().enumerate() {
            if let Err(e) = pool
                .allocator
                .ensure_blocks_for_tokens(&mut seq.block_table, seq.pos + 1)
            {
                let _ = seq.job.tx.send(EngineEvent::Error(format!("KV pool error: {e}")));
                alloc_failed_idx.push(idx);
            }
        }
        for idx in alloc_failed_idx.into_iter().rev() {
            let seq = active.swap_remove(idx);
            pool.allocator.release_sequence(&seq.block_table);
        }
        if active.is_empty() {
            break;
        }

        let token_ids: Vec<u32> = active.iter().map(|s| s.pending_tok).collect();
        let positions: Vec<usize> = active.iter().map(|s| s.pos).collect();
        let bt_slices: Vec<&[u32]> = active.iter().map(|s| s.block_table.as_slice()).collect();

        let logits_batch = match model.forward_decode_batch_paged(
            &token_ids,
            &positions,
            &bt_slices,
            pool,
        ) {
            Ok(lb) => lb,
            Err(e) => {
                for seq in active.drain(..) {
                    pool.allocator.release_sequence(&seq.block_table);
                    let _ = seq
                        .job
                        .tx
                        .send(EngineEvent::Error(format!("batched decode error: {e}")));
                }
                break;
            }
        };

        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        for (idx, seq) in active.iter_mut().enumerate() {
            seq.all_tokens.push(seq.pending_tok);
            seq.pos += 1;

            let next_opt = sample_next(
                &logits_batch[idx],
                seq.job.temperature,
                seq.job.top_p,
                &mut seq.rng,
                &mut seq.json_grammar,
            );
            let Some(next_tok) = next_opt else {
                finished.push((idx, "stop"));
                continue;
            };
            if eos_ids.contains(&next_tok) {
                finished.push((idx, "stop"));
                continue;
            }
            seq.generated += 1;
            if let Some(reason) = emit_token_piece(seq, next_tok) {
                finished.push((idx, reason));
                continue;
            }
            if seq.generated >= seq.job.max_tokens {
                finished.push((idx, "length"));
                continue;
            }
            if seq.job.tx.is_closed() {
                finished.push((idx, "stop"));
                continue;
            }
            seq.pending_tok = next_tok;
        }

        // Remove finished sequences in reverse index order and flush any held stop-window tail.
        for (idx, reason) in finished.into_iter().rev() {
            let mut seq = active.swap_remove(idx);
            if reason != "stop" || find_stop_sequence(&seq.raw_generated, &seq.job.stops).is_none()
            {
                if seq.raw_generated.len() > seq.emitted_len {
                    let tail = seq.raw_generated[seq.emitted_len..].to_owned();
                    if seq.buffer_output {
                        seq.buffered.push_str(&tail);
                    } else {
                        let _ = seq.job.tx.send(EngineEvent::Delta(tail));
                    }
                    seq.emitted_len = seq.raw_generated.len();
                }
            }
            let flush = seq.decoder.flush();
            if !flush.is_empty() {
                if seq.buffer_output {
                    seq.buffered.push_str(&flush);
                } else {
                    let _ = seq.job.tx.send(EngineEvent::Delta(flush));
                }
            }
            finish_seq(seq, pool, reason);
        }
    }
}

fn execute_engine_job(
    loaded: &mut LoadedServerModel,
    tokenizer: &BpeTokenizer,
    model_type: &str,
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
    // Hold constrained completions until validation so SSE cannot emit invalid content.
    let mut buffered = String::new();
    let buffer_output = job.schema.is_some() || !matches!(job.tool_choice, ToolChoice::Auto);
    let mut emit_delta = |text: &str| {
        if buffer_output {
            buffered.push_str(text);
        } else {
            let _ = job.tx.send(EngineEvent::Delta(text.to_owned()));
        }
    };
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
                emit_delta(&piece);
            } else {
                accumulated.push_str(&piece);
                if let Some(stop_pos) = find_stop_sequence(&accumulated, &stops) {
                    if stop_pos > emitted_len {
                        emit_delta(&accumulated[emitted_len..stop_pos]);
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
                    emit_delta(&accumulated[emitted_len..safe_end]);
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
            session,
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
            let mut prompt = format_gemma4_chat(
                &job.messages,
                &job.tools,
                effective_thinking,
                job.response_format.as_ref(),
            );
            if !pre_imgs.is_empty() {
                let mut parts = image_prompt_parts(&prompt, pre_imgs.len())?;
                let mut expanded = String::from(parts.next().unwrap_or_default());
                for (image, suffix) in pre_imgs.iter().zip(parts) {
                    expanded.push_str("<|image>");
                    for _ in 0..image.num_soft_tokens {
                        expanded.push_str("<|image|>");
                    }
                    expanded.push_str("<image|>");
                    expanded.push_str(suffix);
                }
                prompt = expanded;
            }
            let prompt_tokens = tokenizer.encode(&prompt);
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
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
            session,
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
                let (prompt, _) = format_qwen_chat(
                    &model.config.model_type,
                    &job.messages,
                    &job.tools,
                    effective_thinking,
                    job.response_format.as_ref(),
                );
                let mut parts = image_prompt_parts(&prompt, pre_imgs.len())?;
                let mut tokens = tokenizer.encode(parts.next().unwrap_or_default());
                let config = &model.config;
                for (image, suffix) in pre_imgs.iter().zip(parts) {
                    tokens.push(config.vision_start_token_id.unwrap_or(248053));
                    tokens.resize(
                        tokens.len() + image.num_merged_tokens,
                        config.image_token_id.unwrap_or(248056),
                    );
                    tokens.push(config.vision_end_token_id.unwrap_or(248054));
                    tokens.extend(tokenizer.encode(suffix));
                }
                (tokens, Vec::new())
            };
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    &checkpoint_lens,
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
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
            session,
            ..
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
                let mut instruction = job
                    .response_format
                    .as_ref()
                    .and_then(ResponseFormat::system_instruction)
                    .unwrap_or_default();
                if !job.tools.is_empty() {
                    let tools = serde_json::to_string(&job.tools).map_err(|err| err.to_string())?;
                    instruction.push_str("\nAvailable tools: ");
                    instruction.push_str(&tools);
                    instruction.push_str(
                        "\nTo call a tool, use <tool_call>{\"name\":\"tool_name\",\"arguments\":{}}</tool_call>.",
                    );
                }
                let mut msg_refs = Vec::with_capacity(job.messages.len() + 1);
                if !instruction.is_empty() {
                    msg_refs.push(("system", instruction.as_str()));
                }
                msg_refs.extend(
                    job.messages
                        .iter()
                        .map(|m| (m.role.as_str(), m.content.as_str())),
                );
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
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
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
                emit_delta(&tail);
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
                emit_delta(&accumulated[emitted_len..end_pos]);
            }
        }
    }

    match res {
        Ok(info) => {
            if buffer_output {
                let initial_in_thought = model_type.starts_with("qwen4") && effective_thinking;
                let validation = validate_output(
                    &job,
                    &buffered,
                    model_type,
                    initial_in_thought,
                    use_json_grammar,
                );
                if let Err(error) = validation {
                    let _ = job.tx.send(EngineEvent::Error(error));
                    return;
                }
                if !buffered.is_empty() {
                    let _ = job.tx.send(EngineEvent::Delta(buffered));
                }
            }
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
            loaded.persist_active_session_if_disk_backed();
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
    let (mut loaded, tokenizer, eos_ids, model_type, summary) = load_server_model(
        &cfg.model_dir,
        None,
        false,
        5,
        prefix_cache_bytes,
        cfg.prefix_cache_dir.as_ref(),
    )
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
        let job = match build_engine_job(req, None, tx) {
            Ok(job) => job,
            Err(error) => {
                writeln!(
                    stdout,
                    "{}",
                    serde_json::json!({ "ok": false, "error": error })
                )?;
                stdout.flush()?;
                continue;
            }
        };
        let json_output = job
            .response_format
            .as_ref()
            .is_some_and(ResponseFormat::is_json);
        let initial_in_thought = model_type.starts_with("qwen4")
            && !job
                .response_format
                .as_ref()
                .is_some_and(ResponseFormat::is_json)
            && job.enable_thinking;
        execute_engine_job(
            &mut loaded,
            &tokenizer,
            &model_type,
            &eos_ids,
            false,
            5,
            job,
        );

        let mut raw_text = String::new();
        let mut resp_json = None;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineEvent::ModelSwitched(_) => {}
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    mut finish_reason,
                } => {
                    let parsed = parse_completion(
                        &model_type,
                        &raw_text,
                        req_num,
                        initial_in_thought,
                        json_output,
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
    let prefix_cache_dir = cfg.prefix_cache_dir.clone();
    let active_model_shared = Arc::new(std::sync::RwLock::new((model_id.clone(), String::new())));
    let active_model_worker = Arc::clone(&active_model_shared);
    let last_memory_shared: Arc<std::sync::RwLock<Option<mllm_core::MemoryBudgetSnapshot>>> =
        Arc::new(std::sync::RwLock::new(None));
    let last_memory_worker = Arc::clone(&last_memory_shared);

    // Dedicated Metal GPU worker thread (keeps !Send Metal handles owned cleanly on one thread).
    std::thread::spawn(move || {
        let init = load_server_model(
            &model_dir,
            draft_dir.as_ref(),
            ngram,
            draft_k,
            prefix_cache_bytes,
            prefix_cache_dir.as_ref(),
        );

        let (loaded_init, mut tokenizer, mut eos_ids, mut model_type, summary) = match init {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let mut loaded = Some(loaded_init);
        let mut active_dir = std::fs::canonicalize(&model_dir).unwrap_or_else(|_| model_dir.clone());
        let mut active_id = model_id.clone();
        if let Ok(mut guard) = active_model_worker.write() {
            *guard = (active_id.clone(), model_type.clone());
        }
        if let Some(ref l) = loaded
            && let Ok(mut mguard) = last_memory_worker.write()
        {
            *mguard = Some(l.memory_budget());
        }
        let _ = ready_tx.send(Ok((model_type.clone(), summary)));

        let mut deferred_jobs: VecDeque<EngineJob> = VecDeque::new();
        loop {
            let Some(job) = deferred_jobs.pop_front().or_else(|| job_rx.blocking_recv()) else {
                break;
            };
            let err_tx = job.tx.clone();

            // Lazy multi-model routing / hot-swap: if the request explicitly names a different
            // locally cached model (by alias, repo id, or local path), release the current GPU
            // model first and load the requested model on the Metal worker thread.
            if let Some(ref req_model) = job.requested_model
                && req_model != &active_id
                && let Ok(target_dir) = crate::registry::resolve_model_path(req_model, false)
            {
                let target_canon =
                    std::fs::canonicalize(&target_dir).unwrap_or_else(|_| target_dir.clone());
                if target_canon != active_dir {
                    eprintln!(
                        "[mllm-serve] hot-swapping model: {} -> {} ({})",
                        active_id,
                        req_model,
                        target_dir.display()
                    );
                    // Persist current session to SSD (if enabled) before freeing GPU memory.
                    if let Some(ref mut prev) = loaded {
                        prev.persist_active_session_if_disk_backed();
                    }
                    // Drop the previous model first to free unified GPU memory before loading.
                    loaded = None;
                    match load_server_model(
                        &target_dir,
                        None,
                        ngram,
                        draft_k,
                        prefix_cache_bytes,
                        prefix_cache_dir.as_ref(),
                    ) {
                        Ok((new_loaded, new_tok, new_eos, new_type, new_summary)) => {
                            eprintln!("[mllm-serve] hot-swap ready: {new_summary}");
                            loaded = Some(new_loaded);
                            tokenizer = new_tok;
                            eos_ids = new_eos;
                            model_type = new_type;
                            active_dir = target_canon;
                            active_id = req_model.clone();
                            if let Ok(mut guard) = active_model_worker.write() {
                                *guard = (active_id.clone(), model_type.clone());
                            }
                            let _ = job.tx.send(EngineEvent::ModelSwitched(model_type.clone()));
                        }
                        Err(e) => {
                            eprintln!("[mllm-serve] hot-swap failed: {e}");
                            let _ = err_tx.send(EngineEvent::Error(format!(
                                "failed to hot-swap to model '{req_model}': {e}"
                            )));
                            // Reload previous model so subsequent requests keep working.
                            if let Ok((old_loaded, old_tok, old_eos, old_type, _)) =
                                load_server_model(
                                    &active_dir,
                                    None,
                                    ngram,
                                    draft_k,
                                    prefix_cache_bytes,
                                    prefix_cache_dir.as_ref(),
                                )
                            {
                                loaded = Some(old_loaded);
                                tokenizer = old_tok;
                                eos_ids = old_eos;
                                model_type = old_type;
                            }
                            continue;
                        }
                    }
                }
            }

            let Some(ref mut active_loaded) = loaded else {
                let _ = err_tx.send(EngineEvent::Error("no model loaded in worker".to_string()));
                continue;
            };

            let mem_snap = active_loaded.enforce_memory_pressure();
            if let Ok(mut mguard) = last_memory_worker.write() {
                *mguard = Some(mem_snap);
            }

            let use_continuous_batch = matches!(
                active_loaded,
                LoadedServerModel::Dense { draft: None, .. }
            ) && !ngram
                && job.image_urls.is_empty();

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if use_continuous_batch {
                    if let LoadedServerModel::Dense {
                        model, paged_pool, ..
                    } = active_loaded
                    {
                        run_continuous_batch_dense(
                            model,
                            paged_pool,
                            &tokenizer,
                            &model_type,
                            &eos_ids,
                            &active_id,
                            job,
                            &mut job_rx,
                            &mut deferred_jobs,
                        );
                    }
                } else {
                    execute_engine_job(
                        active_loaded,
                        &tokenizer,
                        &model_type,
                        &eos_ids,
                        ngram,
                        draft_k,
                        job,
                    );
                }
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
                if let Some(ref mut l) = loaded {
                    match l {
                        LoadedServerModel::Dense { session, .. } => session.reset(),
                        LoadedServerModel::Qwen35 { session, .. } => session.reset(),
                        LoadedServerModel::Gemma4 { session, .. } => session.reset(),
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
        let (_model_type, summary) = ready_rx
            .await
            .map_err(|_| "engine worker exited before ready")?
            .map_err(|e| format!("failed to load model: {e}"))?;

        let state = Arc::new(AppState {
            active_model: active_model_shared,
            last_memory: last_memory_shared,
            job_tx,
        });

        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/v1/models", get(models_handler))
            .route("/v1/chat/completions", post(chat_completions_handler))
            .route("/v1/messages", post(crate::anthropic::messages_handler))
            .route("/v1/responses", post(crate::responses::responses_handler))
            .with_state(state);

        let addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        let (active_id, _) = {
            // Read initial model id for startup banner.
            (cfg.model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mllm-local")
                .to_string(), ())
        };
        eprintln!("[mllm-serve] {summary}");
        eprintln!("[mllm-serve] listening on http://{addr} (model: {active_id})");
        eprintln!("[mllm-serve] endpoints: POST /v1/chat/completions | POST /v1/messages | POST /v1/responses | GET /v1/models | GET /health");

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
    let mem = state.last_memory.read().ok().and_then(|g| *g);
    if let Some(m) = mem {
        let pressure = match m.pressure {
            mllm_core::MemoryPressureLevel::Normal => "normal",
            mllm_core::MemoryPressureLevel::Warning => "warning",
            mllm_core::MemoryPressureLevel::Critical => "critical",
        };
        return Json(serde_json::json!({
            "status": "ok",
            "memory": {
                "pressure": pressure,
                "metal_allocated_gb": (m.metal_allocated_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "metal_recommended_max_gb": (m.metal_recommended_max_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "metal_utilization_pct": m.metal_utilization_pct(),
                "proc_available_mb": (m.proc_available_bytes as f64) / (1024.0 * 1024.0),
            }
        }))
        .into_response();
    }
    Json(serde_json::json!({ "status": "ok" })).into_response()
}

async fn models_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let (active_id, _) = state.active_model_info();
    let created = unix_timestamp();
    let mut data = vec![serde_json::json!({
        "id": active_id,
        "object": "model",
        "created": created,
        "owned_by": "mllm-local",
        "active": true
    })];
    for local in crate::registry::list_local_models() {
        if local.repo_id != active_id {
            data.push(serde_json::json!({
                "id": local.repo_id,
                "object": "model",
                "created": created,
                "owned_by": "mllm-local",
                "active": false
            }));
        }
    }
    Json(serde_json::json!({
        "object": "list",
        "data": data
    }))
}

pub(crate) enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoice {
    fn parse(value: Option<serde_json::Value>) -> Result<Self, String> {
        match value.as_ref() {
            None => Ok(Self::Auto),
            Some(value) => match value.as_str() {
                Some("auto") => Ok(Self::Auto),
                Some("none") => Ok(Self::None),
                Some("required") => Ok(Self::Required),
                _ if value.get("type").and_then(serde_json::Value::as_str) == Some("function") => {
                    value
                        .pointer("/function/name")
                        .and_then(serde_json::Value::as_str)
                        .filter(|name| !name.is_empty())
                        .map(|name| Self::Named(name.to_owned()))
                        .ok_or_else(|| "tool_choice requires a function name".to_owned())
                }
                _ => Err("invalid tool_choice".to_owned()),
            },
        }
    }

    fn prepare(&self, tools: &mut Vec<ToolDefinition>) -> Result<(), String> {
        match self {
            Self::Auto => {}
            Self::None => tools.clear(),
            Self::Required if tools.is_empty() => {
                return Err("tool_choice required needs at least one tool".to_owned());
            }
            Self::Required => {}
            Self::Named(name) => {
                tools.retain(|tool| tool.function.name == *name);
                if tools.is_empty() {
                    return Err(format!("tool_choice refers to an undefined tool: {name}"));
                }
            }
        }
        Ok(())
    }

    fn validate(&self, calls: &[ToolCall], tools: &[ToolDefinition]) -> Result<(), String> {
        match self {
            Self::Auto => Ok(()),
            Self::None if calls.is_empty() => Ok(()),
            Self::None => Err("model returned a tool call with tool_choice none".to_owned()),
            Self::Required | Self::Named(_)
                if !calls.is_empty()
                    && calls.iter().all(|call| {
                        tools
                            .iter()
                            .any(|tool| call.function.name == tool.function.name)
                    }) =>
            {
                Ok(())
            }
            Self::Required | Self::Named(_) => {
                Err("model did not satisfy the requested tool_choice".to_owned())
            }
        }
    }
}

pub(crate) fn parse_completion(
    model_type: &str,
    raw: &str,
    request_id: u64,
    initial_in_thought: bool,
    json_output: bool,
) -> ParsedCompletion {
    if json_output {
        ParsedCompletion {
            content: Some(raw.to_owned()),
            ..ParsedCompletion::default()
        }
    } else {
        parse_model_output_with_thinking(model_type, raw, request_id, initial_in_thought)
    }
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

const IMAGE_PLACEHOLDER: &str = "<|mllm_image_slot|>";

fn image_prompt_parts(
    prompt: &str,
    image_count: usize,
) -> Result<std::str::Split<'_, &str>, String> {
    let parts = prompt.split(IMAGE_PLACEHOLDER);
    if parts.clone().count() != image_count + 1 {
        return Err("image slots do not match the formatted chat prompt".to_owned());
    }
    Ok(parts)
}

pub(crate) fn build_engine_job(
    req: ChatCompletionRequest,
    requested_model: Option<String>,
    tx: mpsc::UnboundedSender<EngineEvent>,
) -> Result<EngineJob, String> {
    let tool_choice = ToolChoice::parse(req.tool_choice)?;
    let mut tools = req.tools;
    tool_choice.prepare(&mut tools)?;
    let json_output = req
        .response_format
        .as_ref()
        .is_some_and(ResponseFormat::is_json);
    if json_output && matches!(tool_choice, ToolChoice::Required | ToolChoice::Named(_)) {
        return Err("required tool calls cannot be combined with JSON response_format".to_owned());
    }
    let schema = match &req.response_format {
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            let schema = json_schema
                .schema
                .as_ref()
                .ok_or_else(|| "json_schema.schema is required".to_owned())?;
            Some(
                jsonschema::validator_for(schema)
                    .map_err(|err| format!("invalid JSON schema: {err}"))?,
            )
        }
        _ => None,
    };
    let mut messages = Vec::with_capacity(req.messages.len());
    let mut image_urls = Vec::new();
    for m in req.messages {
        let content_text = match m.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s,
            Some(MessageContent::Parts(parts)) => {
                let mut text_buf = String::new();
                let mut previous_text = false;
                for part in parts {
                    match part {
                        ContentPart::Text { text } => {
                            if previous_text {
                                text_buf.push('\n');
                            }
                            text_buf.push_str(&text);
                            previous_text = !text_buf.is_empty();
                        }
                        ContentPart::ImageUrl { image_url } => {
                            text_buf.push_str(IMAGE_PLACEHOLDER);
                            image_urls.push(image_url.url);
                            previous_text = false;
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
    if matches!(tool_choice, ToolChoice::Required | ToolChoice::Named(_)) {
        let instruction = "You must call one of the supplied tools in your response.";
        match messages.first_mut() {
            Some(message) if matches!(message.role.as_str(), "system" | "developer") => {
                message.content.push('\n');
                message.content.push_str(instruction);
            }
            _ => messages.insert(
                0,
                ChatMsg {
                    role: "system".to_owned(),
                    content: instruction.to_owned(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                },
            ),
        }
    }
    let stops = req.stop.map(StopSpec::into_vec).unwrap_or_default();
    let max_tokens = req.max_completion_tokens.unwrap_or(req.max_tokens);

    Ok(EngineJob {
        requested_model,
        messages,
        image_urls,
        tools,
        tool_choice,
        schema,
        response_format: req.response_format,
        stops,
        enable_thinking,
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        tx,
    })
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-mllm-{req_num}");
    let created = unix_timestamp();
    let requested_model = req.model.clone();
    let (active_id, active_type) = state.active_model_info();
    let model_name = requested_model.clone().unwrap_or(active_id);
    let stream = req.stream;
    let enqueued_at = Instant::now();

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = match build_engine_job(req, requested_model, tx) {
        Ok(job) => job,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": { "message": error } })),
            )
                .into_response();
        }
    };
    let json_output = job
        .response_format
        .as_ref()
        .is_some_and(ResponseFormat::is_json);
    let enable_thinking = job.enable_thinking;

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
            let mut model_type = active_type;
            let mut initial_in_thought =
                model_type.starts_with("qwen4") && !json_output && enable_thinking;
            let mut parser =
                StreamOutputParser::new_with_thinking(&model_type, req_num, initial_in_thought);
            let mut sent_role = false;
            let mut finished = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::ModelSwitched(new_type) => {
                        model_type = new_type;
                        initial_in_thought =
                            model_type.starts_with("qwen4") && !json_output && enable_thinking;
                        parser = StreamOutputParser::new_with_thinking(
                            &model_type,
                            req_num,
                            initial_in_thought,
                        );
                    }
                    EngineEvent::Delta(piece) => {
                        let mut alive = true;
                        let events = if json_output {
                            vec![StreamEvent::Content(piece)]
                        } else {
                            parser.push(&piece)
                        };
                        for sev in events {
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
        let mut model_type = active_type;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::ModelSwitched(new_type) => {
                    model_type = new_type;
                }
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    mut finish_reason,
                } => {
                    let initial_in_thought =
                        model_type.starts_with("qwen4") && !json_output && enable_thinking;
                    let parsed = parse_completion(
                        &model_type,
                        &raw_text,
                        req_num,
                        initial_in_thought,
                        json_output,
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn job(request: Value) -> Result<EngineJob, String> {
        let (tx, _) = mpsc::unbounded_channel();
        build_engine_job(serde_json::from_value(request).unwrap(), None, tx)
    }

    #[test]
    fn structured_output_rejects_missing_or_invalid_properties() {
        let job = job(json!({
            "messages": [],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "result",
                    "schema": {
                        "type": "object",
                        "required": ["count"],
                        "properties": {"count": {"type": "integer"}}
                    }
                }
            }
        }))
        .unwrap();
        let validate = |raw| validate_output(&job, raw, "qwen4_moe", false, true);
        assert!(validate(r#"{"count": 1}"#).is_ok());
        assert!(validate(r#"{"count":"one"}"#).is_err());
        assert!(validate("{}").is_err());
        assert!(validate(r#"{"count":1"#).is_err());
    }

    #[test]
    fn required_and_named_tool_choices_validate_the_completion() {
        let mut request = json!({
            "messages": [],
            "tools": [
                {"type":"function", "function":{"name":"first"}},
                {"type":"function", "function":{"name":"second"}}
            ],
            "tool_choice": "required"
        });
        let required = job(request.clone()).unwrap();
        let first = r#"<tool_call>{"name":"first","arguments":{}}</tool_call>"#;
        let second = r#"<tool_call>{"name":"second","arguments":{}}</tool_call>"#;
        let validate = |job, raw| validate_output(job, raw, "qwen3_5", false, false);
        assert!(validate(&required, "A plain answer.").is_err());
        assert!(validate(&required, first).is_ok());

        request["tool_choice"] = json!({"type":"function", "function":{"name":"second"}});
        let named = job(request).unwrap();
        assert_eq!(named.tools.len(), 1);
        assert!(validate(&named, first).is_err());
        assert!(validate(&named, second).is_ok());
    }

    #[test]
    fn vision_slots_preserve_chat_roles_and_part_order() {
        let job = job(json!({
            "messages": [
                {"role":"user","content":[
                    {"type":"text","text":"before first"},
                    {"type":"image_url","image_url":{"url":"first"}},
                    {"type":"text","text":"after first"}
                ]},
                {"role":"assistant","content":"prior answer"},
                {"role":"user","content":[
                    {"type":"text","text":"before second"},
                    {"type":"image_url","image_url":{"url":"second"}}
                ]}
            ]
        }))
        .unwrap();
        assert_eq!(job.image_urls, ["first", "second"]);
        let gemma = format_gemma4_chat(&job.messages, &[], false, None);
        let (qwen, _) = format_qwen_chat("qwen4_moe", &job.messages, &[], false, None);
        for prompt in [gemma, qwen] {
            let parts: Vec<_> = image_prompt_parts(&prompt, 2).unwrap().collect();
            assert!(parts[0].ends_with("before first"));
            assert!(parts[1].starts_with("after first"));
            assert!(parts[1].contains("prior answer"));
            assert!(parts[1].ends_with("before second"));
        }
    }
}
