pub mod types;
pub use types::*;

use std::cell::Cell;
use std::collections::VecDeque;
use std::convert::Infallible;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{MetalBackend, MetalModel};

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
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
    StreamEvent, StreamOutputParser, TimeInfo, find_stop_sequence, format_gemma4_chat,
    format_qwen_chat, format_qwen_chat_with_checkpoints, generate_speculative,
    parse_model_output_with_thinking, pick_json_constrained_token, preprocess_gemma4_image_bytes,
    preprocess_gemma4_image_path, preprocess_image_bytes, preprocess_image_path,
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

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
    Cluster(Box<crate::cluster::ClusterPipeline>),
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
            Self::Cluster(pipe) => pipe.local_model.memory_budget(),
            Self::Qwen35 { model, .. } => model.memory_budget(),
            Self::Gemma4 { model, .. } => model.memory_budget(),
        }
    }

    fn cluster_topology(&self) -> Option<(usize, serde_json::Value)> {
        match self {
            Self::Cluster(pipe) => Some((pipe.node_count(), pipe.topology_json())),
            _ => None,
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
                Self::Cluster(_) => 0,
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
            Self::Cluster(_) => {}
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

pub(crate) fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn load_server_model(
    model_dir: &std::path::Path,
    draft_dir: Option<&PathBuf>,
    ngram: bool,
    draft_k: usize,
    prefix_cache_bytes: usize,
    prefix_cache_dir: Option<&PathBuf>,
    kv_quant: mllm_core::metal::KvQuantMode,
    cluster_peers: &[String],
) -> std::result::Result<(LoadedServerModel, BpeTokenizer, Vec<u32>, String, String), String> {
    let t0 = Instant::now();
    let tokenizer = BpeTokenizer::from_dir(model_dir).map_err(|e| e.to_string())?;
    let config = ModelConfig::from_dir(model_dir).map_err(|e| e.to_string())?;
    if !cluster_peers.is_empty() {
        let pipe = crate::cluster::ClusterPipeline::connect(model_dir, cluster_peers, 8192)
            .map_err(|e| e.to_string())?;
        let eos_ids = collect_eos_ids(&pipe.local_model.config, &tokenizer);
        let model_type = pipe.local_model.config.model_type.clone();
        let summary = format!(
            "{} via {} loaded in {:.1} ms",
            model_type,
            pipe.summary(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        return Ok((
            LoadedServerModel::Cluster(Box::new(pipe)),
            tokenizer,
            eos_ids,
            model_type,
            summary,
        ));
    }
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
        MetalModel::Dense(mut model) => {
            model.set_kv_quant(kv_quant);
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

pub(crate) fn validate_output(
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
        LoadedServerModel::Cluster(pipe) => (|| -> std::result::Result<_, String> {
            let (prompt_str, _) = format_qwen_chat(
                model_type,
                &job.messages,
                &job.tools,
                effective_thinking,
                job.response_format.as_ref(),
            );
            let prompt_tokens = tokenizer.encode(&prompt_str);
            if prompt_tokens.is_empty() {
                return Err("encoded prompt is empty".into());
            }
            pipe.generate(
                &prompt_tokens,
                job.max_tokens,
                job.temperature,
                job.top_p,
                job.seed,
                eos_ids,
                &mut on_tok,
            )
            .map_err(|e| e.to_string())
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
        cfg.kv_quant,
        &cfg.cluster_peers,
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
    let kv_quant = cfg.kv_quant;
    let cluster_peers = cfg.cluster_peers.clone();
    let active_model_shared = Arc::new(std::sync::RwLock::new((model_id.clone(), String::new())));
    let active_model_worker = Arc::clone(&active_model_shared);
    let last_memory_shared: Arc<std::sync::RwLock<Option<mllm_core::MemoryBudgetSnapshot>>> =
        Arc::new(std::sync::RwLock::new(None));
    let last_memory_worker = Arc::clone(&last_memory_shared);
    let cluster_topology_shared: Arc<std::sync::RwLock<Option<serde_json::Value>>> =
        Arc::new(std::sync::RwLock::new(None));
    let cluster_topology_worker = Arc::clone(&cluster_topology_shared);
    let metrics_shared = Arc::new(ServerMetrics::default());
    let metrics_worker = Arc::clone(&metrics_shared);

    // Dedicated Metal GPU worker thread (keeps !Send Metal handles owned cleanly on one thread).
    std::thread::spawn(move || {
        let init = load_server_model(
            &model_dir,
            draft_dir.as_ref(),
            ngram,
            draft_k,
            prefix_cache_bytes,
            prefix_cache_dir.as_ref(),
            kv_quant,
            &cluster_peers,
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
        if let Some(ref l) = loaded {
            if let Ok(mut mguard) = last_memory_worker.write() {
                *mguard = Some(l.memory_budget());
            }
            if let Some((nodes, topo)) = l.cluster_topology() {
                metrics_worker.cluster_nodes.store(nodes as u64, Ordering::Relaxed);
                if let Ok(mut tguard) = cluster_topology_worker.write() {
                    *tguard = Some(topo);
                }
            } else {
                metrics_worker.cluster_nodes.store(1, Ordering::Relaxed);
            }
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
                        kv_quant,
                        &cluster_peers,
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
                                    kv_quant,
                                    &cluster_peers,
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

            if let Some(embed_job) = job.embed {
                match active_loaded {
                    LoadedServerModel::Dense { model, .. } => {
                        let seqs: Vec<Vec<u32>> = if let Some(texts) = embed_job.texts {
                            texts.iter().map(|t| tokenizer.encode(t)).collect()
                        } else {
                            embed_job.token_batches.unwrap_or_default()
                        };
                        let total_tokens: usize = seqs.iter().map(Vec::len).sum();
                        let pooling = embed_job.pooling.unwrap_or_else(|| {
                            mllm_model::EmbeddingPooling::default_for(&model.config)
                        });
                        let res = model
                            .embed_batch(&seqs, pooling, embed_job.dimensions)
                            .map(|vecs| (vecs, total_tokens))
                            .map_err(|e| e.to_string());
                        let _ = embed_job.reply_tx.send(res);
                    }
                    _ => {
                        let _ = embed_job.reply_tx.send(Err(
                            "POST /v1/embeddings currently requires a dense transformer model"
                                .to_owned(),
                        ));
                    }
                }
                continue;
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
                        crate::scheduler::run_continuous_batch_dense(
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
                        LoadedServerModel::Cluster(_) => {}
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
            cluster_topology: cluster_topology_shared,
            api_key: cfg.api_key.clone(),
            request_timeout_secs: cfg.request_timeout_secs,
            metrics: metrics_shared,
            job_tx,
        });

        let protected = Router::new()
            .route("/v1/models", get(models_handler))
            .route("/v1/chat/completions", post(chat_completions_handler))
            .route("/v1/embeddings", post(crate::embeddings::embeddings_handler))
            .route("/v1/messages", post(crate::anthropic::messages_handler))
            .route("/v1/responses", post(crate::responses::responses_handler))
            .layer(middleware::from_fn_with_state(
                Arc::clone(&state),
                auth_middleware,
            ));

        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/metrics", get(metrics_handler))
            .merge(protected)
            .with_state(state);

        let addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        let (active_id, _) = {
            (cfg.model_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mllm-local")
                .to_string(), ())
        };
        let auth_note = if cfg.api_key.is_some() { " | auth: api-key" } else { "" };
        eprintln!("[mllm-serve] {summary}");
        eprintln!("[mllm-serve] listening on http://{addr} (model: {active_id}{auth_note})");
        eprintln!("[mllm-serve] endpoints: POST /v1/chat/completions | POST /v1/embeddings | POST /v1/messages | POST /v1/responses | GET /v1/models | GET /health | GET /metrics");

        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok::<(), Box<dyn std::error::Error>>(())
    })
}

async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref expected) = state.api_key {
        let bearer_ok = req
            .headers()
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            .is_some_and(|tok| tok == expected);
        let x_api_ok = req
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|tok| tok == expected);
        if !bearer_ok && !x_api_ok {
            return (
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({
                    "error": {
                        "message": "invalid or missing API key",
                        "type": "authentication_error",
                        "code": "invalid_api_key"
                    }
                })),
            )
                .into_response();
        }
    }
    next.run(req).await
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mem = state.last_memory.read().ok().and_then(|g| *g);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.metrics.render_prometheus(mem),
    )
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
    let cluster = state.cluster_topology.read().ok().and_then(|g| g.clone());
    let mut body = serde_json::json!({ "status": "ok" });
    if let Some(m) = mem {
        let pressure = match m.pressure {
            mllm_core::MemoryPressureLevel::Normal => "normal",
            mllm_core::MemoryPressureLevel::Warning => "warning",
            mllm_core::MemoryPressureLevel::Critical => "critical",
        };
        body["memory"] = serde_json::json!({
            "pressure": pressure,
            "metal_allocated_gb": (m.metal_allocated_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            "metal_recommended_max_gb": (m.metal_recommended_max_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            "metal_utilization_pct": m.metal_utilization_pct(),
            "proc_available_mb": (m.proc_available_bytes as f64) / (1024.0 * 1024.0),
        });
    }
    if let Some(c) = cluster {
        body["cluster"] = c;
    }
    Json(body).into_response()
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
        embed: None,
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
        state.metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": { "message": "engine worker unavailable" } })),
        )
            .into_response();
    }
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.requests_in_flight.fetch_add(1, Ordering::Relaxed);
    let metrics = Arc::clone(&state.metrics);
    let timeout_secs = state.request_timeout_secs;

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
                        metrics.prompt_tokens_total.fetch_add(info.prompt_tokens as u64, Ordering::Relaxed);
                        metrics.completion_tokens_total.fetch_add(info.completion_tokens as u64, Ordering::Relaxed);
                        metrics.cached_tokens_total.fetch_add(info.cached_tokens as u64, Ordering::Relaxed);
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
                        metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                        let err_chunk = serde_json::json!({ "error": { "message": msg } });
                        let _ = sse_tx.send(Ok(Event::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        finished = true;
                        break;
                    }
                }
            }
            metrics.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
            if !finished {
                metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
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
        let deadline = if timeout_secs > 0 {
            Some(tokio::time::Instant::now() + std::time::Duration::from_secs(timeout_secs))
        } else {
            None
        };
        loop {
            let next_ev = match deadline {
                Some(dl) => match tokio::time::timeout_at(dl, rx.recv()).await {
                    Ok(v) => v,
                    Err(_) => {
                        metrics.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
                        metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                        return (
                            StatusCode::GATEWAY_TIMEOUT,
                            Json(serde_json::json!({
                                "error": { "message": format!("request timed out after {timeout_secs}s") }
                            })),
                        )
                            .into_response();
                    }
                },
                None => rx.recv().await,
            };
            let Some(ev) = next_ev else {
                break;
            };
            match ev {
                EngineEvent::ModelSwitched(new_type) => {
                    model_type = new_type;
                }
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    mut finish_reason,
                } => {
                    metrics.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
                    metrics.prompt_tokens_total.fetch_add(info.prompt_tokens as u64, Ordering::Relaxed);
                    metrics.completion_tokens_total.fetch_add(info.completion_tokens as u64, Ordering::Relaxed);
                    metrics.cached_tokens_total.fetch_add(info.cached_tokens as u64, Ordering::Relaxed);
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
                    metrics.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
                    metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(serde_json::json!({ "error": { "message": msg } })),
                    )
                        .into_response();
                }
            }
        }
        metrics.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
        metrics.requests_failed_total.fetch_add(1, Ordering::Relaxed);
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
