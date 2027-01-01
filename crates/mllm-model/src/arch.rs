use crate::config::ModelConfig;

/// High-level architecture family classification for Day-0 model routing and capability discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchFamily {
    /// Standard dense GQA/MHA transformer (Llama 3, Mistral, Qwen 2.5, Qwen 3, Qwen3-Embedding).
    DenseTransformer,
    /// Hybrid Gated-DeltaNet + MoE + optional MTP/PLE (Qwen 3.5, Qwen 4).
    HybridDeltaNetMoe,
    /// Sliding-window + Global attention + GeGLU + Vision (Gemma 4).
    Gemma4Multimodal,
}

/// Capabilities supported by a model architecture in `mllm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchCapabilities {
    pub family: ArchFamily,
    pub chat: bool,
    pub tools: bool,
    pub embeddings: bool,
    pub continuous_batching: bool,
    pub gguf_zero_copy: bool,
    pub vision: bool,
    pub mtp_speculative: bool,
}

/// Pooling strategy for extracting fixed-size dense embeddings from hidden states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingPooling {
    /// Mean-pool all non-padding token hidden states (standard for BGE, GTE, Nomic, general models).
    Mean,
    /// Use the final token's hidden state (standard for Qwen3-Embedding, E5-Mistral, causal embedders).
    LastToken,
}

impl EmbeddingPooling {
    /// Selects the idiomatic default pooling strategy for a given model config.
    pub fn default_for(cfg: &ModelConfig) -> Self {
        let mt = cfg.model_type.to_ascii_lowercase();
        if mt.contains("embed") || mt.contains("qwen3") {
            Self::LastToken
        } else {
            Self::Mean
        }
    }
}

/// Classifies a `ModelConfig` into its `ArchFamily` and supported runtime capabilities.
pub fn describe_architecture(cfg: &ModelConfig) -> ArchCapabilities {
    let mt = cfg.model_type.to_ascii_lowercase();
    if mt.starts_with("gemma4") || mt.starts_with("gemma_4") {
        ArchCapabilities {
            family: ArchFamily::Gemma4Multimodal,
            chat: true,
            tools: true,
            embeddings: false,
            continuous_batching: false,
            gguf_zero_copy: false,
            vision: cfg.gemma4_vision_config.is_some(),
            mtp_speculative: false,
        }
    } else if mt.starts_with("qwen3_5")
        || mt.starts_with("qwen3.5")
        || mt.starts_with("qwen4")
        || cfg.num_experts > 0
    {
        ArchCapabilities {
            family: ArchFamily::HybridDeltaNetMoe,
            chat: true,
            tools: true,
            embeddings: false,
            continuous_batching: false,
            gguf_zero_copy: false,
            vision: cfg.vision_config.is_some(),
            mtp_speculative: mt.starts_with("qwen4"),
        }
    } else {
        ArchCapabilities {
            family: ArchFamily::DenseTransformer,
            chat: true,
            tools: true,
            embeddings: true,
            continuous_batching: true,
            gguf_zero_copy: true,
            vision: false,
            mtp_speculative: false,
        }
    }
}

/// Applies pooling, optional Matryoshka dimension truncation, and L2 normalization
/// to a `[seq_len, hidden_size]` FP32 hidden-state matrix.
pub fn pool_and_normalize_hidden(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: EmbeddingPooling,
    dimensions: Option<usize>,
) -> Vec<f32> {
    if seq_len == 0 || hidden_size == 0 || hidden.len() < seq_len * hidden_size {
        return Vec::new();
    }
    let out_dim = dimensions
        .map(|d| d.clamp(1, hidden_size))
        .unwrap_or(hidden_size);
    let mut vec = vec![0.0f32; out_dim];

    match pooling {
        EmbeddingPooling::LastToken => {
            let off = (seq_len - 1) * hidden_size;
            vec.copy_from_slice(&hidden[off..off + out_dim]);
        }
        EmbeddingPooling::Mean => {
            let inv = 1.0f32 / (seq_len as f32);
            for t in 0..seq_len {
                let row = &hidden[t * hidden_size..t * hidden_size + out_dim];
                for (dst, &v) in vec.iter_mut().zip(row) {
                    *dst += v * inv;
                }
            }
        }
    }

    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv_norm = norm_sq.sqrt().recip();
        for x in &mut vec {
            *x *= inv_norm;
        }
    }
    vec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_and_normalize_mean_last_and_matryoshka() {
        // 2 tokens x 4 dims
        let h = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0];
        let last = pool_and_normalize_hidden(&h, 2, 4, EmbeddingPooling::LastToken, None);
        assert_eq!(last.len(), 4);
        assert!((last[1] - 0.6).abs() < 1e-5);
        assert!((last[2] - 0.8).abs() < 1e-5);

        let mean = pool_and_normalize_hidden(&h, 2, 4, EmbeddingPooling::Mean, Some(2));
        assert_eq!(mean.len(), 2);
        let norm: f32 = mean.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(mean[1] > mean[0]);
    }
}
