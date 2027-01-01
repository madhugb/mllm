//! Wire types, configuration, metrics, and shared state for `mllm serve`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mllm_model::{ChatMsg, ResponseFormat, TimeInfo, ToolCall, ToolDefinition};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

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
    pub(crate) fn into_vec(self) -> Vec<String> {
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
pub(crate) struct TimeInfoJson {
    pub queue_time: f64,
    pub prompt_time: f64,
    pub completion_time: f64,
    pub total_time: f64,
    pub tokens_per_second: f64,
    pub effective_bandwidth_gbps: f64,
    pub cached_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative_acceptance_rate: Option<f64>,
}

impl TimeInfoJson {
    pub(crate) fn from_info(queue_sec: f64, info: &TimeInfo) -> Self {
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
pub(crate) struct PromptTokensDetailsJson {
    pub cached_tokens: usize,
}

#[derive(Debug, Serialize)]
pub(crate) struct UsageJson {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetailsJson,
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
    pub(crate) embed: Option<crate::embeddings::EmbedJob>,
    pub(crate) tx: mpsc::UnboundedSender<EngineEvent>,
}

pub(crate) enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoice {
    pub(crate) fn parse(value: Option<serde_json::Value>) -> Result<Self, String> {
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

    pub(crate) fn prepare(&self, tools: &mut Vec<ToolDefinition>) -> Result<(), String> {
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

    pub(crate) fn validate(&self, calls: &[ToolCall], tools: &[ToolDefinition]) -> Result<(), String> {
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

/// Lock-free Prometheus telemetry counters for `GET /metrics`.
#[derive(Default)]
pub(crate) struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub requests_in_flight: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub cached_tokens_total: AtomicU64,
    pub cluster_nodes: AtomicU64,
}

impl ServerMetrics {
    pub(crate) fn render_prometheus(
        &self,
        mem: Option<mllm_core::MemoryBudgetSnapshot>,
    ) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("# HELP mllm_requests_total Total inference requests handled.\n");
        out.push_str("# TYPE mllm_requests_total counter\n");
        out.push_str(&format!(
            "mllm_requests_total {}\n",
            self.requests_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_requests_failed_total Total failed inference requests.\n");
        out.push_str("# TYPE mllm_requests_failed_total counter\n");
        out.push_str(&format!(
            "mllm_requests_failed_total {}\n",
            self.requests_failed_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_requests_in_flight Currently active inference requests.\n");
        out.push_str("# TYPE mllm_requests_in_flight gauge\n");
        out.push_str(&format!(
            "mllm_requests_in_flight {}\n",
            self.requests_in_flight.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_prompt_tokens_total Total prompt tokens processed.\n");
        out.push_str("# TYPE mllm_prompt_tokens_total counter\n");
        out.push_str(&format!(
            "mllm_prompt_tokens_total {}\n",
            self.prompt_tokens_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_completion_tokens_total Total completion tokens generated.\n");
        out.push_str("# TYPE mllm_completion_tokens_total counter\n");
        out.push_str(&format!(
            "mllm_completion_tokens_total {}\n",
            self.completion_tokens_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_cached_tokens_total Total prompt tokens served from prefix cache.\n");
        out.push_str("# TYPE mllm_cached_tokens_total counter\n");
        out.push_str(&format!(
            "mllm_cached_tokens_total {}\n",
            self.cached_tokens_total.load(Ordering::Relaxed)
        ));
        out.push_str("# HELP mllm_cluster_nodes Active pipeline-parallel nodes (1 = local).\n");
        out.push_str("# TYPE mllm_cluster_nodes gauge\n");
        out.push_str(&format!(
            "mllm_cluster_nodes {}\n",
            self.cluster_nodes.load(Ordering::Relaxed).max(1)
        ));
        if let Some(m) = mem {
            out.push_str("# HELP mllm_metal_allocated_bytes Current Metal GPU allocated bytes.\n");
            out.push_str("# TYPE mllm_metal_allocated_bytes gauge\n");
            out.push_str(&format!(
                "mllm_metal_allocated_bytes {}\n",
                m.metal_allocated_bytes
            ));
            out.push_str("# HELP mllm_metal_utilization_pct Metal working-set utilization percent.\n");
            out.push_str("# TYPE mllm_metal_utilization_pct gauge\n");
            out.push_str(&format!(
                "mllm_metal_utilization_pct {:.2}\n",
                m.metal_utilization_pct()
            ));
        }
        out
    }
}

pub(crate) struct AppState {
    pub(crate) active_model: Arc<std::sync::RwLock<(String, String)>>,
    pub(crate) last_memory: Arc<std::sync::RwLock<Option<mllm_core::MemoryBudgetSnapshot>>>,
    pub(crate) cluster_topology: Arc<std::sync::RwLock<Option<serde_json::Value>>>,
    pub(crate) api_key: Option<String>,
    pub(crate) request_timeout_secs: u64,
    pub(crate) metrics: Arc<ServerMetrics>,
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
    pub kv_quant: mllm_core::metal::KvQuantMode,
    pub cluster_peers: Vec<String>,
    pub api_key: Option<String>,
    pub request_timeout_secs: u64,
}
