use std::path::Path;
use std::time::Instant;

use mllm_core::WeightMatrix;
use mllm_core::cpu_ops::{
    add_inplace, compute_rope_inv_freq, embedding_lookup, linear, rms_norm, rms_norm_inplace,
    rope_inplace, sample_token, sdpa_causal, swiglu_inplace,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::ModelConfig;
use crate::error::Result;
use crate::kv_cache::KvCache;
use crate::safetensors::SafetensorsStore;

struct TransformerLayer {
    input_layernorm: Vec<f32>,
    q_proj: WeightMatrix,
    q_bias: Option<Vec<f32>>,
    k_proj: WeightMatrix,
    k_bias: Option<Vec<f32>>,
    v_proj: WeightMatrix,
    v_bias: Option<Vec<f32>>,
    o_proj: WeightMatrix,
    o_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attention_layernorm: Vec<f32>,
    gate_proj: WeightMatrix,
    up_proj: WeightMatrix,
    down_proj: WeightMatrix,
}

/// Reusable scratch buffers to avoid allocations during autoregressive decode.
struct ScratchPad {
    hidden: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
}

impl ScratchPad {
    fn new(cfg: &ModelConfig) -> Self {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_kv_heads() * cfg.head_dim();
        let ff = cfg.intermediate_size;
        Self {
            hidden: vec![0.0; h],
            normed: vec![0.0; h],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            proj_out: vec![0.0; h],
            gate: vec![0.0; ff],
            up: vec![0.0; ff],
            logits: vec![0.0; cfg.vocab_size],
        }
    }

    fn resize_for_seq(&mut self, cfg: &ModelConfig, seq_len: usize) {
        let h = seq_len * cfg.hidden_size;
        let q_dim = seq_len * cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = seq_len * cfg.num_kv_heads() * cfg.head_dim();
        let ff = seq_len * cfg.intermediate_size;
        self.hidden.resize(h, 0.0);
        self.normed.resize(h, 0.0);
        self.q.resize(q_dim, 0.0);
        self.k.resize(kv_dim, 0.0);
        self.v.resize(kv_dim, 0.0);
        self.attn_out.resize(q_dim, 0.0);
        self.proj_out.resize(h, 0.0);
        self.gate.resize(ff, 0.0);
        self.up.resize(ff, 0.0);
    }
}

#[derive(Debug, Clone)]
pub struct TimeInfo {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub completion_tokens: usize,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub effective_bandwidth_gbps: f64,
    pub speculative_acceptance_rate: Option<f64>,
    pub speculative_proposed: usize,
    pub speculative_accepted: usize,
}

/// Unified Llama 3 / Qwen 2.5 / Qwen 3 decoder-only Transformer.
pub struct TransformerModel {
    pub config: ModelConfig,
    embed_tokens: WeightMatrix,
    layers: Vec<TransformerLayer>,
    final_norm: Vec<f32>,
    lm_head: Option<WeightMatrix>, // None when tied to embed_tokens
    inv_freq: Vec<f32>,
    active_weight_bytes: usize,
    scratch: ScratchPad,
}

impl TransformerModel {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let config = ModelConfig::from_dir(model_dir)?;
        let store = SafetensorsStore::open_dir(model_dir)?;
        Self::from_store(config, &store)
    }

    pub fn from_store(config: ModelConfig, store: &SafetensorsStore) -> Result<Self> {
        let (default_bits, default_group) = config
            .quantization
            .as_ref()
            .map_or((4, 64), |q| (q.bits, q.group_size));

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim();
        let ff = config.intermediate_size;

        let embed_tokens =
            store.load_weight_matrix("model.embed_tokens", h, default_bits, default_group)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut active_weight_bytes = 0usize;

        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let input_layernorm = store.load_f32_vec(&format!("{p}.input_layernorm.weight"))?;
            let q_proj = store.load_weight_matrix(
                &format!("{p}.self_attn.q_proj"),
                h,
                default_bits,
                default_group,
            )?;
            let q_bias = load_optional_vec(store, &format!("{p}.self_attn.q_proj.bias"))?;

            let k_proj = store.load_weight_matrix(
                &format!("{p}.self_attn.k_proj"),
                h,
                default_bits,
                default_group,
            )?;
            let k_bias = load_optional_vec(store, &format!("{p}.self_attn.k_proj.bias"))?;

            let v_proj = store.load_weight_matrix(
                &format!("{p}.self_attn.v_proj"),
                h,
                default_bits,
                default_group,
            )?;
            let v_bias = load_optional_vec(store, &format!("{p}.self_attn.v_proj.bias"))?;

            let o_proj = store.load_weight_matrix(
                &format!("{p}.self_attn.o_proj"),
                q_dim,
                default_bits,
                default_group,
            )?;
            let o_bias = load_optional_vec(store, &format!("{p}.self_attn.o_proj.bias"))?;

            let q_norm = load_optional_vec(store, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = load_optional_vec(store, &format!("{p}.self_attn.k_norm.weight"))?;

            let post_attention_layernorm =
                store.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?;

            let gate_proj = store.load_weight_matrix(
                &format!("{p}.mlp.gate_proj"),
                h,
                default_bits,
                default_group,
            )?;
            let up_proj = store.load_weight_matrix(
                &format!("{p}.mlp.up_proj"),
                h,
                default_bits,
                default_group,
            )?;
            let down_proj = store.load_weight_matrix(
                &format!("{p}.mlp.down_proj"),
                ff,
                default_bits,
                default_group,
            )?;

            active_weight_bytes += q_proj.byte_len()
                + k_proj.byte_len()
                + v_proj.byte_len()
                + o_proj.byte_len()
                + gate_proj.byte_len()
                + up_proj.byte_len()
                + down_proj.byte_len();

            layers.push(TransformerLayer {
                input_layernorm,
                q_proj,
                q_bias,
                k_proj,
                k_bias,
                v_proj,
                v_bias,
                o_proj,
                o_bias,
                q_norm,
                k_norm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let final_norm = store.load_f32_vec("model.norm.weight")?;
        let lm_head = if store.contains("lm_head.weight") {
            let w = store.load_weight_matrix("lm_head", h, default_bits, default_group)?;
            active_weight_bytes += w.byte_len();
            Some(w)
        } else {
            active_weight_bytes += embed_tokens.byte_len();
            None
        };

        let inv_freq = compute_rope_inv_freq(
            config.head_dim(),
            config.rope_theta,
            config.rope_scaling_spec().as_ref(),
        );
        let scratch = ScratchPad::new(&config);

        Ok(Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            inv_freq,
            active_weight_bytes,
            scratch,
        })
    }

    pub fn active_weight_bytes(&self) -> usize {
        self.active_weight_bytes
    }

    pub fn create_kv_cache(&self, max_seq_len: usize) -> KvCache {
        KvCache::new(
            self.config.num_hidden_layers,
            self.config.num_kv_heads(),
            max_seq_len,
            self.config.head_dim(),
        )
    }

    /// Runs a forward pass over `tokens` (prefill if len > 1, decode if len == 1)
    /// and returns a slice of logits `[vocab_size]` for the **last** token in `tokens`.
    pub fn forward(&mut self, tokens: &[u32], kv_cache: &mut KvCache) -> Result<&[f32]> {
        let seq_len = tokens.len();
        let start_pos = kv_cache.seq_len();
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;
        let max_seq_len = kv_cache.max_seq_len();

        self.scratch.resize_for_seq(&self.config, seq_len);

        // 1. Token embedding lookup
        embedding_lookup(&self.embed_tokens, tokens, &mut self.scratch.hidden)?;

        // 2. Transformer layers
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // Pre-Attention RMSNorm
            rms_norm(
                &self.scratch.hidden,
                &layer.input_layernorm,
                eps,
                &mut self.scratch.normed,
            )?;

            // Q, K, V projections
            linear(
                &self.scratch.normed,
                seq_len,
                &layer.q_proj,
                layer.q_bias.as_deref(),
                &mut self.scratch.q,
            )?;
            linear(
                &self.scratch.normed,
                seq_len,
                &layer.k_proj,
                layer.k_bias.as_deref(),
                &mut self.scratch.k,
            )?;
            linear(
                &self.scratch.normed,
                seq_len,
                &layer.v_proj,
                layer.v_bias.as_deref(),
                &mut self.scratch.v,
            )?;

            // Optional Qwen 3 per-head QK-Norm
            if let Some(qn) = layer.q_norm.as_deref() {
                rms_norm_inplace(&mut self.scratch.q, qn, eps)?;
            }
            if let Some(kn) = layer.k_norm.as_deref() {
                rms_norm_inplace(&mut self.scratch.k, kn, eps)?;
            }

            // RoPE on Q and K
            rope_inplace(
                &mut self.scratch.q,
                n_heads,
                head_dim,
                start_pos,
                seq_len,
                &self.inv_freq,
            )?;
            rope_inplace(
                &mut self.scratch.k,
                n_kv_heads,
                head_dim,
                start_pos,
                seq_len,
                &self.inv_freq,
            )?;

            // Write K, V to cache
            kv_cache.append_layer(l_idx, start_pos, seq_len, &self.scratch.k, &self.scratch.v)?;

            // Causal GQA attention
            let layer_kv = kv_cache.layer(l_idx);
            sdpa_causal(
                &self.scratch.q,
                &layer_kv.k,
                &layer_kv.v,
                n_heads,
                n_kv_heads,
                head_dim,
                start_pos,
                seq_len,
                max_seq_len,
                &mut self.scratch.attn_out,
            )?;

            // Output projection + Residual
            linear(
                &self.scratch.attn_out,
                seq_len,
                &layer.o_proj,
                layer.o_bias.as_deref(),
                &mut self.scratch.proj_out,
            )?;
            add_inplace(&mut self.scratch.hidden, &self.scratch.proj_out)?;

            // Pre-MLP RMSNorm
            rms_norm(
                &self.scratch.hidden,
                &layer.post_attention_layernorm,
                eps,
                &mut self.scratch.normed,
            )?;

            // SwiGLU MLP: down(silu(gate(x)) * up(x)) + Residual
            linear(
                &self.scratch.normed,
                seq_len,
                &layer.gate_proj,
                None,
                &mut self.scratch.gate,
            )?;
            linear(
                &self.scratch.normed,
                seq_len,
                &layer.up_proj,
                None,
                &mut self.scratch.up,
            )?;
            swiglu_inplace(&mut self.scratch.gate, &self.scratch.up)?;
            linear(
                &self.scratch.gate,
                seq_len,
                &layer.down_proj,
                None,
                &mut self.scratch.proj_out,
            )?;
            add_inplace(&mut self.scratch.hidden, &self.scratch.proj_out)?;
        }

        kv_cache.advance(seq_len);

        // 3. Final RMSNorm & LM Head on the LAST token only
        let last_hidden = &self.scratch.hidden[(seq_len - 1) * h..seq_len * h];
        let last_normed = &mut self.scratch.normed[0..h];
        rms_norm(last_hidden, &self.final_norm, eps, last_normed)?;

        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        linear(last_normed, 1, lm_weight, None, &mut self.scratch.logits)?;

        Ok(&self.scratch.logits)
    }

    /// Runs full prefill + autoregressive decode, invoking `on_token` for every emitted token ID.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<TimeInfo>
    where
        F: FnMut(u32),
    {
        let max_seq = (prompt_tokens.len() + max_new_tokens + 16)
            .min(self.config.max_position_embeddings);
        let mut kv_cache = self.create_kv_cache(max_seq);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        // Prefill
        let t_prefill = Instant::now();
        let logits = self.forward(prompt_tokens, &mut kv_cache)?;
        let mut next_tok = sample_token(logits, temperature, top_p, &mut rng);
        let prompt_sec = t_prefill.elapsed().as_secs_f64();

        let mut generated = 0usize;
        let mut total_decode_bytes = 0usize;
        let t_decode = Instant::now();

        while generated < max_new_tokens {
            if eos_ids.contains(&next_tok) {
                break;
            }
            on_token(next_tok);
            generated += 1;

            if generated >= max_new_tokens || kv_cache.seq_len() >= max_seq {
                break;
            }

            total_decode_bytes +=
                self.active_weight_bytes + kv_cache.bytes_per_decode_step(kv_cache.seq_len());
            let logits = self.forward(&[next_tok], &mut kv_cache)?;
            next_tok = sample_token(logits, temperature, top_p, &mut rng);
        }

        let decode_sec = t_decode.elapsed().as_secs_f64();
        let decode_steps = generated.saturating_sub(1);

        let prefill_tok_per_sec = if prompt_sec > 0.0 {
            prompt_tokens.len() as f64 / prompt_sec
        } else {
            0.0
        };
        let decode_tok_per_sec = if decode_sec > 0.0 && decode_steps > 0 {
            decode_steps as f64 / decode_sec
        } else {
            0.0
        };
        let effective_bandwidth_gbps = if decode_sec > 0.0 && total_decode_bytes > 0 {
            (total_decode_bytes as f64 / 1e9) / decode_sec
        } else {
            0.0
        };

        Ok(TimeInfo {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: 0,
            prompt_ms: prompt_sec * 1000.0,
            prefill_tok_per_sec,
            completion_tokens: generated,
            decode_ms: decode_sec * 1000.0,
            decode_tok_per_sec,
            effective_bandwidth_gbps,
            speculative_acceptance_rate: None,
            speculative_proposed: 0,
            speculative_accepted: 0,
        })
    }
}

fn load_optional_vec(store: &SafetensorsStore, name: &str) -> Result<Option<Vec<f32>>> {
    if store.contains(name) {
        Ok(Some(store.load_f32_vec(name)?))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mllm_core::Tensor;

    fn make_tiny_model(with_qk_norm: bool) -> TransformerModel {
        let h = 16;
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 4;
        let ff = 32;
        let vocab = 24;

        let cfg = ModelConfig {
            model_type: "qwen3".to_string(),
            hidden_size: h,
            intermediate_size: ff,
            num_hidden_layers: 2,
            num_attention_heads: n_heads,
            num_key_value_heads: Some(n_kv_heads),
            head_dim: Some(head_dim),
            vocab_size: vocab,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: true,
            bos_token_id: Some(1),
            eos_token_id: None,
            quantization: None,
            rope_scaling: None,
            ..Default::default()
        };

        let det_matrix = |rows: usize, cols: usize, seed: f32| -> WeightMatrix {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i as f32) * 0.17 + seed).sin()) * 0.1)
                .collect();
            WeightMatrix::Dense(Tensor::from_f32(&data, vec![rows, cols]).unwrap())
        };

        let embed_tokens = det_matrix(vocab, h, 0.3);
        let mut layers = Vec::new();
        for l in 0..cfg.num_hidden_layers {
            let s = (l + 1) as f32;
            layers.push(TransformerLayer {
                input_layernorm: vec![1.0; h],
                q_proj: det_matrix(n_heads * head_dim, h, s * 1.1),
                q_bias: Some(vec![0.01; n_heads * head_dim]),
                k_proj: det_matrix(n_kv_heads * head_dim, h, s * 2.2),
                k_bias: Some(vec![-0.01; n_kv_heads * head_dim]),
                v_proj: det_matrix(n_kv_heads * head_dim, h, s * 3.3),
                v_bias: None,
                o_proj: det_matrix(h, n_heads * head_dim, s * 4.4),
                o_bias: None,
                q_norm: if with_qk_norm { Some(vec![1.0; head_dim]) } else { None },
                k_norm: if with_qk_norm { Some(vec![1.0; head_dim]) } else { None },
                post_attention_layernorm: vec![1.0; h],
                gate_proj: det_matrix(ff, h, s * 5.5),
                up_proj: det_matrix(ff, h, s * 6.6),
                down_proj: det_matrix(h, ff, s * 7.7),
            });
        }

        let inv_freq = compute_rope_inv_freq(head_dim, cfg.rope_theta, None);
        let scratch = ScratchPad::new(&cfg);
        TransformerModel {
            config: cfg,
            embed_tokens,
            layers,
            final_norm: vec![1.0; h],
            lm_head: None,
            inv_freq,
            active_weight_bytes: 0,
            scratch,
        }
    }

    #[test]
    fn test_prefill_vs_incremental_kv_cache_equivalence() {
        let mut model = make_tiny_model(true);
        let tokens = [2u32, 5, 9, 13, 4];

        // 1. Single full prefill pass over all 5 tokens
        let mut kv_full = model.create_kv_cache(32);
        let logits_full = model.forward(&tokens, &mut kv_full).unwrap().to_vec();

        // 2. Prefill first 2 tokens, then decode tokens 3, 4, 5 one by one
        let mut kv_inc = model.create_kv_cache(32);
        let _ = model.forward(&tokens[0..2], &mut kv_inc).unwrap();
        let _ = model.forward(&tokens[2..3], &mut kv_inc).unwrap();
        let _ = model.forward(&tokens[3..4], &mut kv_inc).unwrap();
        let logits_inc = model.forward(&tokens[4..5], &mut kv_inc).unwrap().to_vec();

        assert_eq!(logits_full.len(), logits_inc.len());
        for (i, (a, b)) in logits_full.iter().zip(logits_inc.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "logit mismatch at {i}: full={a}, inc={b}"
            );
        }
    }
}
