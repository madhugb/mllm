use std::collections::HashMap;
use std::fs;
use std::path::Path;

use mllm_core::cpu_ops::RopeScaling;
use serde::Deserialize;

use crate::error::{ModelError, Result};

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn as_vec(&self) -> Vec<u32> {
        match self {
            EosTokenId::Single(id) => vec![*id],
            EosTokenId::Multiple(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    #[serde(default = "default_bits")]
    pub bits: u32,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl QuantizationConfig {
    /// Resolve `(bits, group_size)` for a specific weight prefix, honoring
    /// per-layer quantization overrides (e.g. 8-bit routers in 4-bit Gemma 4 MoE).
    pub fn for_prefix(&self, prefix: &str) -> (u32, usize) {
        if let Some(obj) = self.extra.get(prefix).and_then(|v| v.as_object()) {
            let bits = obj
                .get("bits")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(self.bits);
            let gs = obj
                .get("group_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(self.group_size);
            return (bits, gs);
        }
        (self.bits, self.group_size)
    }
}

fn default_bits() -> u32 {
    4
}
fn default_group_size() -> usize {
    64
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_max_pos() -> usize {
    4096
}
fn default_true() -> bool {
    true
}
fn default_full_attn_interval() -> usize {
    4
}
fn default_linear_conv_kernel_dim() -> usize {
    4
}
fn default_ngram_seed() -> u64 {
    1234
}
fn default_partial_rotary_factor() -> f32 {
    1.0
}
fn default_mrope_section() -> Vec<usize> {
    vec![11, 11, 10]
}
fn default_vision_in_channels() -> usize {
    3
}
fn default_vision_patch_size() -> usize {
    16
}
fn default_vision_spatial_merge_size() -> usize {
    2
}
fn default_vision_temporal_patch_size() -> usize {
    2
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScalingConfig {
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub factor: Option<f32>,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParametersConfig {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
    #[serde(default)]
    pub mrope_interleaved: bool,
    pub rope_type: Option<String>,
    #[serde(default = "default_rope_factor")]
    pub factor: f32,
    pub full_attention: Option<Box<RopeParametersConfig>>,
    pub sliding_attention: Option<Box<RopeParametersConfig>>,
}

fn default_rope_factor() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct Gemma4VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_gemma4_pooling_kernel")]
    pub pooling_kernel_size: usize,
    #[serde(default = "default_gemma4_output_length")]
    pub default_output_length: usize,
    #[serde(default = "default_gemma4_pos_embed_size")]
    pub position_embedding_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    pub rope_parameters: Option<RopeParametersConfig>,
    #[serde(default)]
    pub standardize: bool,
    #[serde(default)]
    pub use_clipped_linears: bool,
}

fn default_gemma4_pooling_kernel() -> usize {
    3
}
fn default_gemma4_output_length() -> usize {
    280
}
fn default_gemma4_pos_embed_size() -> usize {
    10240
}

impl Gemma4VisionConfig {
    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(100.0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    #[serde(default = "default_vision_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_vision_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_vision_temporal_patch_size")]
    pub temporal_patch_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessorSize {
    #[serde(default = "default_shortest_edge")]
    pub shortest_edge: usize,
    #[serde(default = "default_longest_edge")]
    pub longest_edge: usize,
}

fn default_shortest_edge() -> usize {
    65536
}
fn default_longest_edge() -> usize {
    1_048_576
}
fn default_image_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_image_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessorConfig {
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_vision_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_vision_spatial_merge_size")]
    pub merge_size: usize,
    #[serde(default = "default_image_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_image_std")]
    pub image_std: [f32; 3],
    pub size: Option<PreprocessorSize>,
}

impl Default for PreprocessorConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            size: Some(PreprocessorSize {
                shortest_edge: 65536,
                longest_edge: 1_048_576,
            }),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub hidden_size: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<EosTokenId>,
    pub quantization: Option<QuantizationConfig>,
    pub quantization_config: Option<QuantizationConfig>,
    pub rope_scaling: Option<RopeScalingConfig>,
    pub rope_parameters: Option<RopeParametersConfig>,

    // Qwen 3.5 hybrid linear-attention + MoE + multimodal fields
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub attn_output_gate: bool,
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default)]
    pub linear_key_head_dim: usize,
    #[serde(default)]
    pub linear_num_key_heads: usize,
    #[serde(default)]
    pub linear_num_value_heads: usize,
    #[serde(default)]
    pub linear_value_head_dim: usize,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // Qwen 4 hybrid hyper-connections + N-gram PLE + QSA sparse attention fields
    #[serde(default)]
    pub hc_count: usize,
    #[serde(default)]
    pub hc_lowrank: usize,
    pub output_gate_type: Option<String>,
    #[serde(default)]
    pub indexer_n_heads: usize,
    #[serde(default)]
    pub indexer_kv_heads: usize,
    #[serde(default)]
    pub indexer_head_dim: usize,
    #[serde(default)]
    pub indexer_budget: usize,
    #[serde(default)]
    pub indexer_compress_ratio: usize,
    #[serde(default)]
    pub ngram_size: usize,
    #[serde(default)]
    pub heads_per_ngram: usize,
    #[serde(default)]
    pub ngram_vocab_size_base: usize,
    #[serde(default)]
    pub ple_embed_dim: usize,
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub ple_conv_kernel_size: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ngram_seed")]
    pub seed: u64,
    #[serde(skip)]
    pub text_eos_token_id: Option<u32>,

    // Gemma 4 hybrid sliding/full attention, MoE, PLE, and KV-sharing fields
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub enable_moe_block: bool,
    pub final_logit_softcapping: Option<f32>,
    pub global_head_dim: Option<usize>,
    pub num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub vocab_size_per_layer_input: usize,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub top_k_experts: usize,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    pub use_bidirectional_attention: Option<String>,
    pub hidden_activation: Option<String>,

    // Multimodal / Vision fields
    pub vision_config: Option<VisionConfig>,
    #[serde(skip)]
    pub gemma4_vision_config: Option<Gemma4VisionConfig>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub boi_token_id: Option<u32>,
    pub eoi_token_id: Option<u32>,
    pub vision_soft_tokens_per_image: Option<usize>,

    #[serde(skip)]
    pub preprocessor: Option<PreprocessorConfig>,
}

impl ModelConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return crate::gguf::GgufStore::open(model_dir)?.to_model_config();
        }
        let path = model_dir.join("config.json");
        let text = fs::read_to_string(&path).map_err(|e| {
            ModelError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        let raw: serde_json::Value = serde_json::from_str(&text)?;

        let mut cfg: Self = if let Some(text_cfg) = raw.get("text_config") {
            let mut inner: Self = serde_json::from_value(text_cfg.clone())?;
            inner.text_eos_token_id = inner
                .eos_token_id
                .as_ref()
                .and_then(|e| e.as_vec().into_iter().next());
            if let Some(mt) = raw.get("model_type").and_then(|v| v.as_str()) {
                inner.model_type = mt.to_string();
            }
            if let Some(q) = raw.get("quantization").or_else(|| raw.get("quantization_config")) {
                if inner.quantization.is_none() {
                    inner.quantization = serde_json::from_value(q.clone()).ok();
                }
            }
            if let Some(eos) = raw.get("eos_token_id") {
                if let Ok(parsed_eos) = serde_json::from_value::<EosTokenId>(eos.clone()) {
                    inner.eos_token_id = Some(parsed_eos);
                }
            }
            if let Some(tie) = raw.get("tie_word_embeddings").and_then(|v| v.as_bool()) {
                inner.tie_word_embeddings = tie;
            }
            if let Some(vc) = raw.get("vision_config") {
                if inner.model_type.starts_with("gemma4")
                    || vc.get("model_type").and_then(|v| v.as_str()) == Some("gemma4_vision")
                {
                    inner.gemma4_vision_config = serde_json::from_value(vc.clone()).ok();
                } else {
                    inner.vision_config = serde_json::from_value(vc.clone()).ok();
                }
            }
            inner.image_token_id = raw
                .get("image_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.video_token_id = raw
                .get("video_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.vision_start_token_id = raw
                .get("vision_start_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.vision_end_token_id = raw
                .get("vision_end_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.boi_token_id = raw
                .get("boi_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.eoi_token_id = raw
                .get("eoi_token_id")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            inner.vision_soft_tokens_per_image = raw
                .get("vision_soft_tokens_per_image")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            inner
        } else {
            serde_json::from_value(raw)?
        };

        if cfg.quantization.is_none() {
            cfg.quantization = cfg.quantization_config.take();
        }
        if let Some(rp) = &cfg.rope_parameters {
            cfg.rope_theta = rp.rope_theta;
        }

        let pp_path = model_dir.join("preprocessor_config.json");
        if pp_path.exists() {
            if let Ok(pp_text) = fs::read_to_string(&pp_path) {
                cfg.preprocessor = serde_json::from_str(&pp_text).ok();
            }
        }

        if cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0 {
            return Err(ModelError::InvalidConfig(
                "hidden_size, num_hidden_layers, and num_attention_heads must be > 0".into(),
            ));
        }
        Ok(cfg)
    }

    pub fn is_gemma4(&self) -> bool {
        self.model_type.starts_with("gemma4")
    }

    pub fn is_qwen4(&self) -> bool {
        self.model_type.starts_with("qwen4") || self.hc_count > 0
    }

    pub fn is_qwen3_5(&self) -> bool {
        !self.is_qwen4()
            && (self.model_type.starts_with("qwen3_5")
                || (!self.is_gemma4() && self.layer_types.iter().any(|lt| lt == "linear_attention")))
    }

    pub fn qwen4_ngram_eos_id(&self) -> u32 {
        self.text_eos_token_id
            .or_else(|| self.eos_token_ids().into_iter().next())
            .unwrap_or(248044)
    }

    pub fn qwen4_uses_sigmoid_gate(&self) -> bool {
        self.output_gate_type.as_deref() == Some("sigmoid")
    }

    pub fn gemma4_is_sliding_layer(&self, layer_idx: usize) -> bool {
        if let Some(lt) = self.layer_types.get(layer_idx) {
            lt == "sliding_attention"
        } else {
            (layer_idx + 1) % 6 != 0
        }
    }

    pub fn gemma4_layer_head_dim(&self, layer_idx: usize) -> usize {
        if !self.gemma4_is_sliding_layer(layer_idx) {
            self.global_head_dim.unwrap_or_else(|| self.head_dim())
        } else {
            self.head_dim()
        }
    }

    pub fn gemma4_layer_k_eq_v(&self, layer_idx: usize) -> bool {
        self.attention_k_eq_v && !self.gemma4_is_sliding_layer(layer_idx)
    }

    pub fn gemma4_layer_kv_heads(&self, layer_idx: usize) -> usize {
        if self.gemma4_layer_k_eq_v(layer_idx) {
            self.num_global_key_value_heads
                .unwrap_or_else(|| self.num_kv_heads())
        } else {
            self.num_kv_heads()
        }
    }

    pub fn gemma4_rope_params(&self, is_sliding: bool) -> (f32, f32, f32, bool) {
        // Returns (rope_theta, partial_rotary_factor, factor, is_proportional)
        if let Some(rp) = &self.rope_parameters {
            let sub = if is_sliding {
                rp.sliding_attention.as_deref()
            } else {
                rp.full_attention.as_deref()
            };
            if let Some(s) = sub {
                let is_prop = s.rope_type.as_deref() == Some("proportional");
                return (s.rope_theta, s.partial_rotary_factor, s.factor, is_prop);
            }
        }
        if is_sliding {
            (10000.0, 1.0, 1.0, false)
        } else {
            (1_000_000.0, 0.25, 1.0, true)
        }
    }

    pub fn gemma4_top_k_experts(&self) -> usize {
        if self.top_k_experts > 0 {
            self.top_k_experts
        } else {
            self.num_experts_per_tok
        }
    }

    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        if let Some(lt) = self.layer_types.get(layer_idx) {
            lt == "linear_attention"
        } else if self.is_qwen3_5() || self.is_qwen4() {
            (layer_idx + 1) % self.full_attention_interval.max(1) != 0
        } else {
            false
        }
    }

    pub fn rotary_dim(&self) -> usize {
        let hd = self.head_dim();
        if let Some(rp) = &self.rope_parameters {
            ((hd as f32) * rp.partial_rotary_factor).round() as usize
        } else {
            hd
        }
    }

    pub fn mrope_section(&self) -> [usize; 3] {
        if let Some(rp) = &self.rope_parameters {
            if rp.mrope_section.len() >= 3 {
                return [rp.mrope_section[0], rp.mrope_section[1], rp.mrope_section[2]];
            }
        }
        [11, 11, 10]
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_id
            .as_ref()
            .map_or_else(Vec::new, EosTokenId::as_vec)
    }

    pub fn rope_scaling_spec(&self) -> Option<RopeScaling> {
        let rs = self.rope_scaling.as_ref()?;
        let kind = rs.rope_type.as_deref().unwrap_or("");
        match kind {
            "llama3" => Some(RopeScaling::Llama3 {
                factor: rs.factor.unwrap_or(8.0),
                low_freq_factor: rs.low_freq_factor.unwrap_or(1.0),
                high_freq_factor: rs.high_freq_factor.unwrap_or(4.0),
                original_max_position_embeddings: rs
                    .original_max_position_embeddings
                    .unwrap_or(8192),
            }),
            "linear" => Some(RopeScaling::Linear {
                factor: rs.factor.unwrap_or(1.0),
            }),
            _ => None,
        }
    }
}
