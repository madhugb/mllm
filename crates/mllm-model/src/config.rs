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
pub struct ModelConfig {
    #[serde(default)]
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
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
    #[serde(alias = "quantization_config")]
    pub quantization: Option<QuantizationConfig>,
    pub rope_scaling: Option<RopeScalingConfig>,
}

impl ModelConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = fs::read_to_string(&path).map_err(|e| {
            ModelError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        let cfg: Self = serde_json::from_str(&text)?;
        if cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0 {
            return Err(ModelError::InvalidConfig(
                "hidden_size, num_hidden_layers, and num_attention_heads must be > 0".into(),
            ));
        }
        Ok(cfg)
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
