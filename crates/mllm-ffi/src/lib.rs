//! C-ABI FFI surface for embedding `mllm` inside macOS, iOS, and iPadOS apps
//! via SwiftPM `MLLMKit` (`XCFramework`).

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use mllm_core::{MemoryBudgetSnapshot, MemoryPressureLevel};
use mllm_model::{
    BpeTokenizer, ChatMsg, DenseKvSnapshot, Gemma4KvSnapshot, Gemma4MetalModel, Gemma4MetalState,
    MetalKvCache, MetalTransformerModel, ModelConfig, PrefixCache, Qwen35MetalModel,
    Qwen35MetalState, Qwen35StateSnapshot, StreamDecoder, TimeInfo, ToolDefinition,
    format_gemma4_chat, format_qwen_chat, format_qwen_chat_with_checkpoints,
    parse_model_output_with_thinking, preprocess_gemma4_image_path, preprocess_image_path,
};
use serde::Deserialize;
use serde_json::json;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

pub type MllmTokenCallback = Option<extern "C" fn(*const c_char, *mut c_void) -> bool>;

#[derive(Debug, Deserialize)]
struct FfiChatMsg {
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<mllm_model::ToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfiGenerateRequest {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    messages: Vec<FfiChatMsg>,
    #[serde(default)]
    images: Vec<String>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "default_top_p")]
    top_p: f32,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    enable_thinking: bool,
}

fn default_max_tokens() -> usize {
    256
}
fn default_top_p() -> f32 {
    0.9
}
fn default_seed() -> u64 {
    42
}

struct SendCallback {
    cb: MllmTokenCallback,
    user_data: usize,
}

impl SendCallback {
    fn invoke(&self, piece: &str) -> bool {
        let Some(f) = self.cb else {
            return true;
        };
        let Ok(cstr) = CString::new(piece) else {
            // Strip any embedded NUL bytes defensively.
            let clean = piece.replace('\0', "");
            if let Ok(c2) = CString::new(clean) {
                return f(c2.as_ptr(), self.user_data as *mut c_void);
            }
            return true;
        };
        f(cstr.as_ptr(), self.user_data as *mut c_void)
    }
}

enum WorkerCmd {
    Generate {
        req: FfiGenerateRequest,
        cb: SendCallback,
        reply: mpsc::SyncSender<Result<String, String>>,
    },
    ClearPrefixCache {
        reply: mpsc::SyncSender<()>,
    },
    MemoryInfo {
        reply: mpsc::SyncSender<MemoryBudgetSnapshot>,
    },
    Shutdown,
}

struct WorkingSession<State, Snap: mllm_model::PrefixSnapshot> {
    state: Option<State>,
    tokens: Vec<u32>,
    cache: PrefixCache<Snap>,
}

impl<State, Snap: mllm_model::PrefixSnapshot> WorkingSession<State, Snap> {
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
}

enum LoadedFfiModel {
    Dense {
        model: MetalTransformerModel,
        session: WorkingSession<MetalKvCache, DenseKvSnapshot>,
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

impl LoadedFfiModel {
    fn memory_budget(&self) -> MemoryBudgetSnapshot {
        match self {
            Self::Dense { model, .. } => model.memory_budget(),
            Self::Qwen35 { model, .. } => model.memory_budget(),
            Self::Gemma4 { model, .. } => model.memory_budget(),
        }
    }

    fn clear_cache(&mut self) {
        match self {
            Self::Dense { session, .. } => {
                session.cache.clear();
                session.state = None;
                session.tokens.clear();
            }
            Self::Qwen35 { session, .. } => {
                session.cache.clear();
                session.state = None;
                session.tokens.clear();
            }
            Self::Gemma4 { session, .. } => {
                session.cache.clear();
                session.state = None;
                session.tokens.clear();
            }
        }
    }
}

/// Thread-safe handle owning a dedicated Metal GPU worker thread.
pub struct MllmEngine {
    tx: Mutex<Option<mpsc::Sender<WorkerCmd>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    model_info_json: String,
    gpu_paused: Arc<AtomicBool>,
}

fn collect_eos_ids(cfg: &ModelConfig, tokenizer: &BpeTokenizer) -> Vec<u32> {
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

fn execute_ffi_generate(
    loaded: &mut LoadedFfiModel,
    tokenizer: &BpeTokenizer,
    model_type: &str,
    eos_ids: &[u32],
    req: FfiGenerateRequest,
    cb: SendCallback,
) -> Result<String, String> {
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut messages: Vec<ChatMsg> = req
        .messages
        .into_iter()
        .map(|m| ChatMsg {
            role: m.role,
            content: m.content,
            tool_calls: m.tool_calls,
            tool_call_id: m.tool_call_id,
            name: m.name,
        })
        .collect();
    if messages.is_empty() {
        if let Some(sys) = req.system
            && !sys.is_empty()
        {
            messages.push(ChatMsg {
                role: "system".to_string(),
                content: sys,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            });
        }
        let prompt = req.prompt.unwrap_or_default();
        if prompt.is_empty() {
            return Err("request must provide `prompt` or non-empty `messages`".to_string());
        }
        messages.push(ChatMsg {
            role: "user".to_string(),
            content: prompt,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        });
    }

    let mut decoder = StreamDecoder::new_preserving_markers(tokenizer);
    let mut raw_text = String::new();
    let mut on_tok = |tok: u32| -> bool {
        let piece = decoder.push(tok);
        if !piece.is_empty() {
            raw_text.push_str(&piece);
            if !cb.invoke(&piece) {
                return false;
            }
        }
        true
    };

    let info: TimeInfo = match loaded {
        LoadedFfiModel::Dense { model, session } => {
            if !req.images.is_empty() {
                return Err("dense model does not support vision image inputs".to_string());
            }
            let prompt_str = if tokenizer.token_to_id("<|im_start|>").is_some() {
                format_qwen_chat(
                    &model.config.model_type,
                    &messages,
                    &req.tools,
                    req.enable_thinking,
                    None,
                )
                .0
            } else {
                let refs: Vec<(&str, &str)> = messages
                    .iter()
                    .map(|m| (m.role.as_str(), m.content.as_str()))
                    .collect();
                tokenizer.format_messages(&model.config.model_type, &refs)
            };
            let prompt_tokens = tokenizer.encode(&prompt_str);
            model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
                    req.max_tokens,
                    req.temperature,
                    req.top_p,
                    req.seed,
                    eos_ids,
                    None,
                    &mut on_tok,
                )
                .map_err(|e| e.to_string())?
        }
        LoadedFfiModel::Qwen35 { model, session } => {
            let mut pre_imgs = Vec::with_capacity(req.images.len());
            if !req.images.is_empty() {
                let vcfg = model
                    .config
                    .vision_config
                    .as_ref()
                    .ok_or_else(|| "model has no vision_config".to_string())?;
                let pp = model.config.preprocessor.clone().unwrap_or_default();
                for path in &req.images {
                    pre_imgs.push(
                        preprocess_image_path(std::path::Path::new(path), vcfg, &pp)
                            .map_err(|e| e.to_string())?,
                    );
                }
            }
            let (prompt_str, cp_strs) = format_qwen_chat_with_checkpoints(
                &model.config.model_type,
                &messages,
                &req.tools,
                req.enable_thinking,
                None,
            );
            let prompt_tokens = tokenizer.encode(&prompt_str);
            let mut cps = Vec::with_capacity(cp_strs.len());
            for cp_s in cp_strs {
                let cp_toks = tokenizer.encode(&cp_s);
                if !cp_toks.is_empty() && prompt_tokens.starts_with(&cp_toks) {
                    cps.push(cp_toks.len());
                }
            }
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    &cps,
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
                    req.max_tokens,
                    req.temperature,
                    req.top_p,
                    req.seed,
                    eos_ids,
                    None,
                    &mut on_tok,
                )
                .map_err(|e| e.to_string())?;
            info
        }
        LoadedFfiModel::Gemma4 { model, session } => {
            let mut pre_imgs = Vec::with_capacity(req.images.len());
            if !req.images.is_empty() {
                let vcfg = model
                    .config
                    .gemma4_vision_config
                    .as_ref()
                    .ok_or_else(|| "model has no gemma4 vision_config".to_string())?;
                for path in &req.images {
                    pre_imgs.push(
                        preprocess_gemma4_image_path(std::path::Path::new(path), vcfg)
                            .map_err(|e| e.to_string())?,
                    );
                }
            }
            let prompt_str =
                format_gemma4_chat(&messages, &req.tools, req.enable_thinking, None);
            let prompt_tokens = tokenizer.encode(&prompt_str);
            let (info, _) = model
                .generate_with_prefix_cache_controlled(
                    &prompt_tokens,
                    &pre_imgs,
                    &mut session.state,
                    &mut session.tokens,
                    &mut session.cache,
                    req.max_tokens,
                    req.temperature,
                    req.top_p,
                    req.seed,
                    eos_ids,
                    None,
                    &mut on_tok,
                )
                .map_err(|e| e.to_string())?;
            info
        }
    };

    let tail = decoder.flush();
    if !tail.is_empty() {
        raw_text.push_str(&tail);
        let _ = cb.invoke(&tail);
    }

    let initial_in_thought = model_type.starts_with("qwen4") && req.enable_thinking;
    let parsed = parse_model_output_with_thinking(model_type, &raw_text, req_num, initial_in_thought);

    Ok(json!({
        "content": parsed.content.unwrap_or_default(),
        "reasoning_content": parsed.reasoning_content,
        "tool_calls": parsed.tool_calls,
        "usage": {
            "prompt_tokens": info.prompt_tokens,
            "cached_tokens": info.cached_tokens,
            "completion_tokens": info.completion_tokens,
        },
        "time_info": {
            "prompt_ms": info.prompt_ms,
            "decode_ms": info.decode_ms,
            "prefill_tok_per_sec": info.prefill_tok_per_sec,
            "decode_tok_per_sec": info.decode_tok_per_sec,
            "effective_bandwidth_gbps": info.effective_bandwidth_gbps,
        }
    })
    .to_string())
}

fn write_err(err_out: *mut *mut c_char, msg: impl Into<String>) {
    if !err_out.is_null() {
        let s = msg.into().replace('\0', "");
        if let Ok(c) = CString::new(s) {
            unsafe {
                *err_out = c.into_raw();
            }
        }
    }
}

fn into_c_string(s: String) -> *mut c_char {
    CString::new(s.replace('\0', ""))
        .map(CString::into_raw)
        .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_load(
    model_dir: *const c_char,
    prefix_cache_mb: usize,
    prefix_cache_dir: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut MllmEngine {
    let res = std::panic::catch_unwind(|| {
        if model_dir.is_null() {
            return Err("model_dir pointer is NULL".to_string());
        }
        let dir_str = unsafe { CStr::from_ptr(model_dir) }
            .to_str()
            .map_err(|_| "model_dir is not valid UTF-8".to_string())?;
        let model_path = PathBuf::from(dir_str);
        let disk_dir = if !prefix_cache_dir.is_null() {
            let s = unsafe { CStr::from_ptr(prefix_cache_dir) }
                .to_str()
                .map_err(|_| "prefix_cache_dir is not valid UTF-8".to_string())?;
            if s.is_empty() { None } else { Some(PathBuf::from(s)) }
        } else {
            None
        };

        let (tx, rx) = mpsc::channel::<WorkerCmd>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<String, String>>(1);
        let cache_bytes = prefix_cache_mb.saturating_mul(1024 * 1024);

        let handle = std::thread::spawn(move || {
            let init = (|| -> Result<(LoadedFfiModel, BpeTokenizer, Vec<u32>, String, String), String> {
                let t0 = Instant::now();
                let tokenizer = BpeTokenizer::from_dir(&model_path).map_err(|e| e.to_string())?;
                let cfg = ModelConfig::from_dir(&model_path).map_err(|e| e.to_string())?;
                let model_key = format!(
                    "{}_{}_L{}_H{}",
                    model_path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                    cfg.model_type,
                    cfg.num_hidden_layers,
                    cfg.hidden_size
                );
                let (loaded, device_name, active_mb, has_vision, has_mtp) = if cfg.is_gemma4() {
                    let m = Gemma4MetalModel::load_from_dir(&model_path).map_err(|e| e.to_string())?;
                    let dn = m.device_name();
                    let mb = m.active_weight_bytes() as f64 / (1024.0 * 1024.0);
                    let vis = m.has_vision();
                    (
                        LoadedFfiModel::Gemma4 {
                            model: m,
                            session: WorkingSession::new(cache_bytes, disk_dir.as_ref(), &model_key),
                        },
                        dn,
                        mb,
                        vis,
                        false,
                    )
                } else if cfg.is_qwen3_5() || cfg.is_qwen4() {
                    let m = Qwen35MetalModel::load_from_dir(&model_path).map_err(|e| e.to_string())?;
                    let dn = m.device_name();
                    let mb = m.active_weight_bytes() as f64 / (1024.0 * 1024.0);
                    let vis = m.has_vision();
                    let mtp = m.has_mtp();
                    (
                        LoadedFfiModel::Qwen35 {
                            model: m,
                            session: WorkingSession::new(cache_bytes, disk_dir.as_ref(), &model_key),
                        },
                        dn,
                        mb,
                        vis,
                        mtp,
                    )
                } else {
                    let m = MetalTransformerModel::load_from_dir(&model_path).map_err(|e| e.to_string())?;
                    let dn = m.device_name();
                    let mb = m.active_weight_bytes() as f64 / (1024.0 * 1024.0);
                    (
                        LoadedFfiModel::Dense {
                            model: m,
                            session: WorkingSession::new(cache_bytes, disk_dir.as_ref(), &model_key),
                        },
                        dn,
                        mb,
                        false,
                        false,
                    )
                };
                let eos = collect_eos_ids(&cfg, &tokenizer);
                let info_json = json!({
                    "model_type": cfg.model_type,
                    "device_name": device_name,
                    "active_weight_mb": active_mb,
                    "has_vision": has_vision,
                    "has_mtp": has_mtp,
                    "load_ms": t0.elapsed().as_secs_f64() * 1000.0,
                })
                .to_string();
                Ok((loaded, tokenizer, eos, cfg.model_type, info_json))
            })();

            let (mut loaded, tokenizer, eos_ids, model_type, info_json) = match init {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(info_json));

            while let Ok(cmd) = rx.recv() {
                match cmd {
                    WorkerCmd::Generate { req, cb, reply } => {
                        let out = execute_ffi_generate(
                            &mut loaded,
                            &tokenizer,
                            &model_type,
                            &eos_ids,
                            req,
                            cb,
                        );
                        let _ = reply.send(out);
                    }
                    WorkerCmd::ClearPrefixCache { reply } => {
                        loaded.clear_cache();
                        let _ = reply.send(());
                    }
                    WorkerCmd::MemoryInfo { reply } => {
                        let _ = reply.send(loaded.memory_budget());
                    }
                    WorkerCmd::Shutdown => break,
                }
            }
        });

        let model_info_json = ready_rx
            .recv()
            .map_err(|_| "mllm GPU worker terminated during load".to_string())??;

        Ok(Box::into_raw(Box::new(MllmEngine {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(handle)),
            model_info_json,
            gpu_paused: Arc::new(AtomicBool::new(false)),
        })))
    });

    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            write_err(err_out, msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic inside mllm_engine_load");
            ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_free(engine: *mut MllmEngine) {
    if engine.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let boxed = unsafe { Box::from_raw(engine) };
        if let Ok(mut guard) = boxed.tx.lock()
            && let Some(tx) = guard.take()
        {
            let _ = tx.send(WorkerCmd::Shutdown);
        }
        if let Ok(mut w) = boxed.worker.lock()
            && let Some(handle) = w.take()
        {
            let _ = handle.join();
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_model_info_json(engine: *const MllmEngine) -> *mut c_char {
    if engine.is_null() {
        return ptr::null_mut();
    }
    let eng = unsafe { &*engine };
    into_c_string(eng.model_info_json.clone())
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_memory_info_json(engine: *const MllmEngine) -> *mut c_char {
    if engine.is_null() {
        return ptr::null_mut();
    }
    let eng = unsafe { &*engine };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if let Ok(guard) = eng.tx.lock()
        && let Some(ref tx) = *guard
        && tx.send(WorkerCmd::MemoryInfo { reply: reply_tx }).is_ok()
        && let Ok(m) = reply_rx.recv()
    {
        let pressure = match m.pressure {
            MemoryPressureLevel::Normal => "normal",
            MemoryPressureLevel::Warning => "warning",
            MemoryPressureLevel::Critical => "critical",
        };
        return into_c_string(
            json!({
                "pressure": pressure,
                "metal_allocated_gb": m.metal_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                "metal_recommended_max_gb": m.metal_recommended_max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                "metal_utilization_pct": m.metal_utilization_pct(),
                "proc_available_mb": m.proc_available_bytes as f64 / (1024.0 * 1024.0),
            })
            .to_string(),
        );
    }
    ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_clear_prefix_cache(engine: *mut MllmEngine) {
    if engine.is_null() {
        return;
    }
    let eng = unsafe { &*engine };
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    if let Ok(guard) = eng.tx.lock()
        && let Some(ref tx) = *guard
        && tx.send(WorkerCmd::ClearPrefixCache { reply: reply_tx }).is_ok()
    {
        let _ = reply_rx.recv();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_pause_gpu(engine: *mut MllmEngine) {
    if !engine.is_null() {
        unsafe { &*engine }.gpu_paused.store(true, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_resume_gpu(engine: *mut MllmEngine) {
    if !engine.is_null() {
        unsafe { &*engine }.gpu_paused.store(false, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_is_gpu_paused(engine: *const MllmEngine) -> bool {
    if engine.is_null() {
        return false;
    }
    unsafe { &*engine }.gpu_paused.load(Ordering::SeqCst)
}

#[unsafe(no_mangle)]
pub extern "C" fn mllm_engine_generate_stream(
    engine: *mut MllmEngine,
    req_json: *const c_char,
    on_token: MllmTokenCallback,
    user_data: *mut c_void,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    let res = std::panic::catch_unwind(|| {
        if engine.is_null() {
            return Err("engine pointer is NULL".to_string());
        }
        if req_json.is_null() {
            return Err("req_json pointer is NULL".to_string());
        }
        let eng = unsafe { &*engine };
        if eng.gpu_paused.load(Ordering::SeqCst) {
            return Err("GPU execution is paused (app in background)".to_string());
        }
        let req_str = unsafe { CStr::from_ptr(req_json) }
            .to_str()
            .map_err(|_| "req_json is not valid UTF-8".to_string())?;
        let req: FfiGenerateRequest = serde_json::from_str(req_str)
            .map_err(|e| format!("invalid generate request JSON: {e}"))?;

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        {
            let guard = eng.tx.lock().map_err(|_| "engine mutex poisoned".to_string())?;
            let tx = guard
                .as_ref()
                .ok_or_else(|| "engine has been shut down".to_string())?;
            tx.send(WorkerCmd::Generate {
                req,
                cb: SendCallback {
                    cb: on_token,
                    user_data: user_data as usize,
                },
                reply: reply_tx,
            })
            .map_err(|_| "mllm GPU worker unavailable".to_string())?;
        }
        reply_rx
            .recv()
            .map_err(|_| "mllm GPU worker terminated during generation".to_string())?
    });

    match res {
        Ok(Ok(json_out)) => into_c_string(json_out),
        Ok(Err(msg)) => {
            write_err(err_out, msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err_out, "panic inside mllm_engine_generate_stream");
            ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version_and_null_safety() {
        let ver = unsafe { CStr::from_ptr(mllm_version()) }.to_str().unwrap();
        assert!(!ver.is_empty());

        let mut err: *mut c_char = ptr::null_mut();
        let eng = mllm_engine_load(ptr::null(), 0, ptr::null(), &mut err);
        assert!(eng.is_null());
        assert!(!err.is_null());
        let msg = unsafe { CStr::from_ptr(err) }.to_str().unwrap().to_string();
        assert!(msg.contains("NULL"));
        mllm_string_free(err);
    }
}
