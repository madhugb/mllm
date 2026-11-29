use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mllm_core::cpu_ops::{compute_rope_inv_freq, sample_token};
use mllm_core::metal::{InFlightCmd, MetalBuffer, MetalContext, MetalWeightMatrix};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::safetensors::SafetensorsStore;
use crate::transformer::TimeInfo;

struct MetalLayer {
    input_layernorm: MetalBuffer,
    q_proj: MetalWeightMatrix,
    q_bias: Option<MetalBuffer>,
    k_proj: MetalWeightMatrix,
    k_bias: Option<MetalBuffer>,
    v_proj: MetalWeightMatrix,
    v_bias: Option<MetalBuffer>,
    o_proj: MetalWeightMatrix,
    o_bias: Option<MetalBuffer>,
    q_norm: Option<MetalBuffer>,
    k_norm: Option<MetalBuffer>,
    post_attention_layernorm: MetalBuffer,
    gate_proj: MetalWeightMatrix,
    up_proj: MetalWeightMatrix,
    down_proj: MetalWeightMatrix,
}

struct MetalLayerKv {
    k: MetalBuffer, // F16 [n_kv_heads, max_seq_len, head_dim]
    v: MetalBuffer, // F16 [n_kv_heads, max_seq_len, head_dim]
}

pub struct MetalKvCache {
    layers: Vec<MetalLayerKv>,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    seq_len: usize,
}

impl MetalKvCache {
    pub fn new(
        ctx: &MetalContext,
        n_layers: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let elems_per_layer = n_kv_heads * max_seq_len * head_dim;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(MetalLayerKv {
                k: ctx.alloc_f16(elems_per_layer)?,
                v: ctx.alloc_f16(elems_per_layer)?,
            });
        }
        Ok(Self {
            layers,
            n_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
        })
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Rewinds KV cache length (O(1), zero copy) after speculative verification rejects tail draft tokens.
    pub fn truncate(&mut self, new_seq_len: usize) {
        self.seq_len = new_seq_len.min(self.seq_len);
    }

    /// Bytes read from F16 KV cache per decode token at sequence length `pos`.
    pub fn bytes_per_decode_step(&self, pos: usize) -> usize {
        self.layers.len() * 2 * self.n_kv_heads * pos * self.head_dim * 2
    }
}

/// Static pre-allocated Metal activation arena (0 allocations per decode token).
struct MetalScratchPad {
    capacity_seq: usize,
    logits_rows_cap: usize,
    token_ids: MetalBuffer,
    hidden: MetalBuffer,
    normed: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    attn_out: MetalBuffer,
    proj_out: MetalBuffer,
    gate: MetalBuffer,
    up: MetalBuffer,
    logits: MetalBuffer,
    sdpa_m: MetalBuffer,
    sdpa_l: MetalBuffer,
    sdpa_o: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,
    dequant_scratch: Option<MetalBuffer>,
}

impl MetalScratchPad {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, seq_cap: usize) -> Result<Self> {
        let cap = seq_cap.max(1);
        let logits_cap = 16usize; // supports speculative verification up to K=15 with zero realloc
        let max_splits = 32usize;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_kv_heads() * cfg.head_dim();
        let ff = cfg.intermediate_size;
        Ok(Self {
            capacity_seq: cap,
            logits_rows_cap: logits_cap,
            token_ids: ctx.alloc_u32(cap)?,
            hidden: ctx.alloc_f16(cap * h)?,
            normed: ctx.alloc_f16(cap * h)?,
            q: ctx.alloc_f16(cap * q_dim)?,
            k: ctx.alloc_f16(cap * kv_dim)?,
            v: ctx.alloc_f16(cap * kv_dim)?,
            attn_out: ctx.alloc_f16(cap * q_dim)?,
            proj_out: ctx.alloc_f16(cap * h)?,
            gate: ctx.alloc_f16(cap * ff)?,
            up: ctx.alloc_f16(cap * ff)?,
            logits: ctx.alloc_f32(logits_cap * cfg.vocab_size)?,
            sdpa_m: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_l: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_o: ctx.alloc_f32(cfg.num_attention_heads * max_splits * cfg.head_dim())?,
            argmax_vals: ctx.alloc_f32(logits_cap * 256)?,
            argmax_idxs: ctx.alloc_u32(logits_cap * 256)?,
            argmax_out: ctx.alloc_u32(logits_cap)?,
            dequant_scratch: None,
        })
    }

    fn ensure_dequant_scratch(&mut self, ctx: &MetalContext, cfg: &ModelConfig) -> Result<()> {
        if self.dequant_scratch.is_some() {
            return Ok(());
        }
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let ff = cfg.intermediate_size;
        let max_elems = (ff * h).max(q_dim * h);
        // Cap scratchpad at 6M FP16 elems (12 MB) so every dequantized strip stays
        // 100% resident in Apple Silicon L2 cache with zero DRAM round-trips!
        let target_elems = max_elems.min(6 * 1024 * 1024);
        self.dequant_scratch = Some(ctx.alloc_f16(target_elems)?);
        Ok(())
    }

    fn ensure_logits_capacity(&mut self, ctx: &MetalContext, cfg: &ModelConfig, rows: usize) -> Result<()> {
        if rows <= self.logits_rows_cap {
            return Ok(());
        }
        let cap = rows.next_power_of_two();
        self.logits = ctx.alloc_f32(cap * cfg.vocab_size)?;
        self.argmax_vals = ctx.alloc_f32(cap * 256)?;
        self.argmax_idxs = ctx.alloc_u32(cap * 256)?;
        self.argmax_out = ctx.alloc_u32(cap)?;
        self.logits_rows_cap = cap;
        Ok(())
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, cfg: &ModelConfig, seq_len: usize) -> Result<()> {
        if seq_len <= self.capacity_seq {
            return Ok(());
        }
        let cap = seq_len.next_power_of_two();
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_kv_heads() * cfg.head_dim();
        let ff = cfg.intermediate_size;
        self.token_ids = ctx.alloc_u32(cap)?;
        self.hidden = ctx.alloc_f16(cap * h)?;
        self.normed = ctx.alloc_f16(cap * h)?;
        self.q = ctx.alloc_f16(cap * q_dim)?;
        self.k = ctx.alloc_f16(cap * kv_dim)?;
        self.v = ctx.alloc_f16(cap * kv_dim)?;
        self.attn_out = ctx.alloc_f16(cap * q_dim)?;
        self.proj_out = ctx.alloc_f16(cap * h)?;
        self.gate = ctx.alloc_f16(cap * ff)?;
        self.up = ctx.alloc_f16(cap * ff)?;
        self.capacity_seq = cap;
        Ok(())
    }
}

/// Apple Silicon Metal-accelerated Transformer (Llama 3 / Qwen 2.5 / Qwen 3).
pub struct MetalTransformerModel {
    ctx: MetalContext,
    pub config: ModelConfig,
    embed_tokens: MetalWeightMatrix,
    layers: Vec<MetalLayer>,
    final_norm: MetalBuffer,
    lm_head: Option<MetalWeightMatrix>,
    inv_freq: MetalBuffer,
    active_weight_bytes: usize,
    scratch: MetalScratchPad,
}

impl MetalTransformerModel {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let config = ModelConfig::from_dir(model_dir)?;
        let store = SafetensorsStore::open_dir(model_dir)?;
        Self::from_store(ctx, config, &store)
    }

    pub fn from_store(
        ctx: MetalContext,
        config: ModelConfig,
        store: &SafetensorsStore,
    ) -> Result<Self> {
        let (default_bits, default_group) = config
            .quantization
            .as_ref()
            .map_or((4, 64), |q| (q.bits, q.group_size));

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim();
        let ff = config.intermediate_size;

        let mut shard_cache: HashMap<usize, MetalBuffer> = HashMap::new();

        let embed_wm =
            store.load_weight_matrix("model.embed_tokens", h, default_bits, default_group)?;
        let embed_tokens = ctx.bind_weight_matrix(&embed_wm, &mut shard_cache)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut active_weight_bytes = 0usize;

        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let input_layernorm =
                ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.input_layernorm.weight"))?)?;

            let q_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.self_attn.q_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let q_bias = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.q_proj.bias"))?;

            let k_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.self_attn.k_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let k_bias = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.k_proj.bias"))?;

            let v_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.self_attn.v_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let v_bias = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.v_proj.bias"))?;

            let o_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.self_attn.o_proj"), q_dim, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let o_bias = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.o_proj.bias"))?;

            let q_norm = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = load_optional_metal_vec(&ctx, store, &format!("{p}.self_attn.k_norm.weight"))?;

            let post_attention_layernorm = ctx.from_f32_slice(
                &store.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?,
            )?;

            let gate_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.mlp.gate_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let up_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.mlp.up_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let down_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{p}.mlp.down_proj"), ff, default_bits, default_group)?,
                &mut shard_cache,
            )?;

            active_weight_bytes += q_proj.byte_len()
                + k_proj.byte_len()
                + v_proj.byte_len()
                + o_proj.byte_len()
                + gate_proj.byte_len()
                + up_proj.byte_len()
                + down_proj.byte_len();

            layers.push(MetalLayer {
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

        let final_norm = ctx.from_f32_slice(&store.load_f32_vec("model.norm.weight")?)?;
        let lm_head = if store.contains("lm_head.weight") {
            let wm = store.load_weight_matrix("lm_head", h, default_bits, default_group)?;
            let m_wm = ctx.bind_weight_matrix(&wm, &mut shard_cache)?;
            active_weight_bytes += m_wm.byte_len();
            Some(m_wm)
        } else {
            active_weight_bytes += embed_tokens.byte_len();
            None
        };

        let inv_freq_cpu = compute_rope_inv_freq(
            config.head_dim(),
            config.rope_theta,
            config.rope_scaling_spec().as_ref(),
        );
        let inv_freq = ctx.from_f32_slice(&inv_freq_cpu)?;
        let scratch = MetalScratchPad::new(&ctx, &config, 512)?;

        Ok(Self {
            ctx,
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

    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    pub fn recommended_max_working_set_gb(&self) -> f64 {
        self.ctx.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn active_weight_bytes(&self) -> usize {
        self.active_weight_bytes
    }

    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<MetalKvCache> {
        MetalKvCache::new(
            &self.ctx,
            self.config.num_hidden_layers,
            self.config.num_kv_heads(),
            max_seq_len,
            self.config.head_dim(),
        )
    }

    /// Core single-command-buffer forward pass encoder.
    /// - When `gpu_in_slot` is `Some(slot)`, reads the single decode token directly from
    ///   `scratch.argmax_out[slot]` on GPU (zero CPU round-trip for async pipelining!).
    /// - When `gpu_in_slot` is `None`, reads `tokens` uploaded into `scratch.token_ids`.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_submit(
        &mut self,
        tokens: &[u32],
        gpu_in_slot: Option<usize>,
        gpu_out_slot: usize,
        kv_cache: &mut MetalKvCache,
        all_logits: bool,
        run_gpu_argmax: bool,
        pipelined: bool,
        wait_prev_event: bool,
    ) -> Result<(usize, Option<InFlightCmd>)> {
        let seq_len = if gpu_in_slot.is_some() { 1 } else { tokens.len() };
        let start_pos = kv_cache.seq_len();
        if start_pos + seq_len > kv_cache.max_seq_len() {
            return Err(ModelError::InvalidConfig(format!(
                "KV cache overflow: {} > max_seq_len {}",
                start_pos + seq_len,
                kv_cache.max_seq_len()
            )));
        }

        let logits_rows = if all_logits { seq_len } else { 1 };
        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        self.scratch
            .ensure_logits_capacity(&self.ctx, &self.config, logits_rows)?;
        if seq_len >= 128 {
            self.scratch.ensure_dequant_scratch(&self.ctx, &self.config)?;
        }
        let dq_scratch = if seq_len >= 128 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };
        if gpu_in_slot.is_none() {
            self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(tokens);
        }

        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;
        let max_seq_len = kv_cache.max_seq_len();

        let batch = self.ctx.begin_batch_with_event(wait_prev_event)?;

        // 1. Embedding lookup (reads either host token_ids or previous GPU argmax slot!)
        if let Some(in_slot) = gpu_in_slot {
            batch.encode_embedding_at_offset(
                &self.embed_tokens,
                &self.scratch.argmax_out,
                in_slot * 4,
                1,
                &self.scratch.hidden,
            );
        } else {
            batch.encode_embedding(
                &self.embed_tokens,
                &self.scratch.token_ids,
                seq_len,
                &self.scratch.hidden,
            );
        }
        batch.barrier();

        // 2. Transformer layers (all encoded into this single command buffer)
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // Pre-Attention RMSNorm (fused with previous layer's MLP residual add for l > 0)
            if l_idx == 0 {
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    0,
                    &layer.input_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            } else {
                batch.encode_rms_norm_residual(
                    &self.scratch.hidden,
                    &self.scratch.proj_out,
                    &layer.input_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            }
            batch.barrier();

            // Q, K, V projections: fused single-dispatch QKV on decode (seq_len == 1)!
            if !(seq_len == 1
                && batch.try_encode_qmv_qkv(
                    &self.scratch.normed,
                    &layer.q_proj,
                    layer.q_bias.as_ref(),
                    &layer.k_proj,
                    layer.k_bias.as_ref(),
                    &layer.v_proj,
                    layer.v_bias.as_ref(),
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                ))
            {
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.q_proj,
                    layer.q_bias.as_ref(),
                    &self.scratch.q,
                    dq_scratch,
                );
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.k_proj,
                    layer.k_bias.as_ref(),
                    &self.scratch.k,
                    dq_scratch,
                );
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.v_proj,
                    layer.v_bias.as_ref(),
                    &self.scratch.v,
                    dq_scratch,
                );
            }
            batch.barrier();

            // Optional Qwen 3 per-head QK-Norm
            if layer.q_norm.is_some() || layer.k_norm.is_some() {
                if let Some(qn) = &layer.q_norm {
                    batch.encode_rms_norm_inplace(
                        &self.scratch.q,
                        qn,
                        seq_len * n_heads,
                        head_dim,
                        eps,
                    );
                }
                if let Some(kn) = &layer.k_norm {
                    batch.encode_rms_norm_inplace(
                        &self.scratch.k,
                        kn,
                        seq_len * n_kv_heads,
                        head_dim,
                        eps,
                    );
                }
                batch.barrier();
            }

            // RoPE(Q) and Fused RoPE(K) + F16 KV Cache Write (independent!)
            batch.encode_rope_inplace(
                &self.scratch.q,
                &self.inv_freq,
                n_heads,
                head_dim,
                start_pos,
                seq_len,
            );
            let kv_layer = &kv_cache.layers[l_idx];
            batch.encode_rope_k_and_kv_write(
                &self.scratch.k,
                &self.scratch.v,
                &kv_layer.k,
                &kv_layer.v,
                &self.inv_freq,
                n_kv_heads,
                head_dim,
                start_pos,
                seq_len,
                max_seq_len,
            );
            batch.barrier();

            // Causal GQA Attention: Multi-Threadgroup Split-KV FlashDecoding on decode when ctx > 64!
            if seq_len == 1 && start_pos + 1 > 64 {
                batch.encode_sdpa_decode_splitkv(
                    &self.scratch.q,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.scratch.sdpa_m,
                    &self.scratch.sdpa_l,
                    &self.scratch.sdpa_o,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    start_pos,
                    max_seq_len,
                );
            } else {
                batch.encode_sdpa_causal(
                    &self.scratch.q,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    start_pos,
                    seq_len,
                    max_seq_len,
                );
            }
            batch.barrier();

            // Attention output projection
            batch.encode_linear_with_scratch(
                &self.scratch.attn_out,
                seq_len,
                &layer.o_proj,
                layer.o_bias.as_ref(),
                &self.scratch.proj_out,
                dq_scratch,
            );
            batch.barrier();

            // Fused Residual Add + Pre-MLP RMSNorm
            batch.encode_rms_norm_residual(
                &self.scratch.hidden,
                &self.scratch.proj_out,
                &layer.post_attention_layernorm,
                &self.scratch.normed,
                seq_len,
                h,
                eps,
            );
            batch.barrier();

            // SwiGLU MLP: fused single-dispatch gate+up+silu on decode (seq_len == 1)
            if seq_len == 1
                && batch.try_encode_qmv_swiglu(
                    &self.scratch.normed,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &self.scratch.gate,
                )
            {
                batch.barrier();
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.gate_proj,
                    None,
                    &self.scratch.gate,
                    dq_scratch,
                );
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.up_proj,
                    None,
                    &self.scratch.up,
                    dq_scratch,
                );
                batch.barrier();

                batch.encode_swiglu_inplace(
                    &self.scratch.gate,
                    &self.scratch.up,
                    seq_len * self.config.intermediate_size,
                );
                batch.barrier();
            }

            // Down projection (residual add fused into next layer's RMSNorm or final norm)
            batch.encode_linear_with_scratch(
                &self.scratch.gate,
                seq_len,
                &layer.down_proj,
                None,
                &self.scratch.proj_out,
                dq_scratch,
            );
            batch.barrier();
        }

        // 3. Final Residual Add + Final RMSNorm (F16 hidden -> 2 bytes per element)
        if all_logits || seq_len == 1 {
            batch.encode_rms_norm_residual(
                &self.scratch.hidden,
                &self.scratch.proj_out,
                &self.final_norm,
                &self.scratch.normed,
                seq_len,
                h,
                eps,
            );
        } else {
            batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
            batch.barrier();
            let last_token_byte_offset = (seq_len - 1) * h * 2;
            batch.encode_rms_norm(
                &self.scratch.hidden,
                last_token_byte_offset,
                &self.final_norm,
                &self.scratch.normed,
                1,
                h,
                eps,
            );
        }
        batch.barrier();

        // 4. LM Head (F16 normed -> F32 logits for exact sampling & argmax)
        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        batch.encode_linear_f32out(
            &self.scratch.normed,
            logits_rows,
            lm_weight,
            None,
            &self.scratch.logits,
        );

        if run_gpu_argmax {
            batch.barrier();
            batch.encode_argmax_at_offset(
                &self.scratch.logits,
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                gpu_out_slot * 4,
                logits_rows,
                self.config.vocab_size,
            );
        }

        kv_cache.seq_len += seq_len;
        if pipelined {
            let cmd = batch.commit_pipelined();
            Ok((logits_rows, Some(cmd)))
        } else {
            batch.commit_and_wait();
            Ok((logits_rows, None))
        }
    }

    fn forward_step_internal(
        &mut self,
        tokens: &[u32],
        kv_cache: &mut MetalKvCache,
        all_logits: bool,
        run_gpu_argmax: bool,
    ) -> Result<usize> {
        let (rows, _) = self.encode_and_submit(
            tokens,
            None,
            0,
            kv_cache,
            all_logits,
            run_gpu_argmax,
            false,
            false,
        )?;
        Ok(rows)
    }

    /// Runs a forward pass and returns the unified-memory logits slice `[vocab_size]` for the last token.
    pub fn forward(&mut self, tokens: &[u32], kv_cache: &mut MetalKvCache) -> Result<&[f32]> {
        self.forward_step_internal(tokens, kv_cache, false, false)?;
        Ok(&self.scratch.logits.as_f32_slice()[..self.config.vocab_size])
    }

    /// Runs a forward pass and returns the on-GPU greedy argmax token ID for the last token.
    pub fn forward_greedy(&mut self, tokens: &[u32], kv_cache: &mut MetalKvCache) -> Result<u32> {
        self.forward_step_internal(tokens, kv_cache, false, true)?;
        Ok(self.scratch.argmax_out.as_u32_slice()[0])
    }

    /// Runs a parallel verification forward pass and returns logits `[tokens.len() * vocab_size]`
    /// for EVERY position in `tokens`.
    pub fn forward_all_logits(
        &mut self,
        tokens: &[u32],
        kv_cache: &mut MetalKvCache,
    ) -> Result<&[f32]> {
        let rows = self.forward_step_internal(tokens, kv_cache, true, false)?;
        Ok(&self.scratch.logits.as_f32_slice()[..rows * self.config.vocab_size])
    }

    /// Runs a parallel greedy verification forward pass on GPU and returns `tokens.len()` argmax IDs.
    pub fn forward_verify_greedy(
        &mut self,
        tokens: &[u32],
        kv_cache: &mut MetalKvCache,
    ) -> Result<&[u32]> {
        let rows = self.forward_step_internal(tokens, kv_cache, true, true)?;
        Ok(&self.scratch.argmax_out.as_u32_slice()[..rows])
    }

    /// Runs prefill + zero-allocation Metal autoregressive decode.
    /// In greedy mode (`temperature <= 0.0`), uses double-buffered async GPU pipelining
    /// (`MTLEvent` + GPU-to-GPU token handoff) to eliminate inter-token CPU-GPU idle bubbles!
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
        let mut kv_cache = self.create_kv_cache(max_seq)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let greedy = temperature <= 0.0;

        // Prefill
        let t_prefill = Instant::now();
        let first_tok = if greedy {
            self.forward_greedy(prompt_tokens, &mut kv_cache)?
        } else {
            let logits = self.forward(prompt_tokens, &mut kv_cache)?;
            sample_token(logits, temperature, top_p, &mut rng)
        };
        let prompt_sec = t_prefill.elapsed().as_secs_f64();

        let mut generated = 0usize;
        let mut total_decode_bytes = 0usize;
        let t_decode = Instant::now();

        if greedy {
            // Zero-bubble double-buffered async GPU pipelined decode!
            // `first_tok` is already resident in `scratch.argmax_out[0]` on GPU.
            if max_new_tokens > 0 && !eos_ids.contains(&first_tok) {
                on_token(first_tok);
                generated += 1;

                if generated < max_new_tokens && kv_cache.seq_len() < max_seq {
                    // Launch step 1 asynchronously: reads argmax_out[0], writes argmax_out[1]
                    total_decode_bytes += self.active_weight_bytes
                        + kv_cache.bytes_per_decode_step(kv_cache.seq_len());
                    let (_, mut cur_cmd) = self.encode_and_submit(
                        &[],
                        Some(0),
                        1,
                        &mut kv_cache,
                        false,
                        true,
                        true,
                        false,
                    )?;
                    let mut cur_out_slot = 1usize;

                    while let Some(cmd) = cur_cmd.take() {
                        // Queue the NEXT token on GPU *before* waiting on the current one!
                        let mut next_cmd = None;
                        let next_out_slot = 1 - cur_out_slot;
                        if generated + 1 < max_new_tokens && kv_cache.seq_len() < max_seq {
                            let (_, nc) = self.encode_and_submit(
                                &[],
                                Some(cur_out_slot),
                                next_out_slot,
                                &mut kv_cache,
                                false,
                                true,
                                true,
                                true,
                            )?;
                            next_cmd = nc;
                        }

                        // Wait ONLY for the current command buffer while GPU immediately starts `next_cmd`!
                        cmd.wait();
                        let tok = self.scratch.argmax_out.as_u32_slice()[cur_out_slot];

                        if eos_ids.contains(&tok) {
                            // Cleanly drain the 1 speculative lookahead buffer if submitted
                            if let Some(nc) = next_cmd {
                                nc.wait();
                            }
                            break;
                        }

                        on_token(tok);
                        generated += 1;
                        if next_cmd.is_some() {
                            total_decode_bytes += self.active_weight_bytes
                                + kv_cache.bytes_per_decode_step(kv_cache.seq_len().saturating_sub(1));
                        }
                        cur_cmd = next_cmd;
                        cur_out_slot = next_out_slot;
                    }
                }
            }
        } else {
            let mut next_tok = first_tok;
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

fn load_optional_metal_vec(
    ctx: &MetalContext,
    store: &SafetensorsStore,
    name: &str,
) -> Result<Option<MetalBuffer>> {
    if store.contains(name) {
        Ok(Some(ctx.from_f32_slice(&store.load_f32_vec(name)?)?))
    } else {
        Ok(None)
    }
}
