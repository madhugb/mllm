use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mllm_core::cpu_ops::{compute_rope_inv_freq, sample_token};
use mllm_core::metal::{InFlightCmd, MetalBuffer, MetalContext, MetalStackedMoeWeights, MetalWeightMatrix};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::prefix_cache::{PrefixCache, PrefixSnapshot, pack_kv_f16, unpack_kv_f16};
use crate::safetensors::SafetensorsStore;
use crate::tokenizer::BpeTokenizer;
use crate::transformer::TimeInfo;
use crate::vision::{
    MetalVisionTower, PreprocessedImage, build_mrope_interleaved_selector, compute_mrope_positions,
};

// ============================================================================
// Hybrid State: Full-Attention KV Cache + Linear-Attention Conv1d & SSM State
// ============================================================================

struct FullAttnKvSlot {
    k: MetalBuffer,
    v: MetalBuffer,
}

struct LinearAttnSlot {
    conv_state: MetalBuffer, // F16 [(kernel_size - 1) * conv_dim]
    ssm_state: MetalBuffer,  // F32 [Hv * Dv * Dk]
}

/// Compact packed hybrid snapshot (Full Attention KV + Gated DeltaNet conv1d/SSM state)
/// for [`Qwen35MetalModel`] exact-prefix caching.
pub struct Qwen35StateSnapshot {
    full_kv: Vec<Option<(Vec<u16>, Vec<u16>)>>,
    linear_state: Vec<Option<(Vec<u16>, Vec<f32>)>>,
    seq_len: usize,
    rope_delta: i32,
    bytes: usize,
}

impl PrefixSnapshot for Qwen35StateSnapshot {
    fn byte_len(&self) -> usize {
        self.bytes
    }
}

pub struct Qwen35MetalState {
    full_kv: Vec<Option<FullAttnKvSlot>>,
    linear_state: Vec<Option<LinearAttnSlot>>,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    seq_len: usize,
    rope_delta: i32,
}

impl Qwen35MetalState {
    pub fn new(ctx: &MetalContext, cfg: &ModelConfig, max_seq_len: usize) -> Result<Self> {
        let mut full_kv = Vec::with_capacity(cfg.num_hidden_layers);
        let mut linear_state = Vec::with_capacity(cfg.num_hidden_layers);

        let n_kv = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_hist = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let ssm_elems = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;

        for l in 0..cfg.num_hidden_layers {
            if cfg.is_linear_layer(l) {
                let mut conv = ctx.alloc_f16(conv_hist * conv_dim)?;
                conv.zero_fill();
                let mut ssm = ctx.alloc_f32(ssm_elems)?;
                ssm.zero_fill();
                full_kv.push(None);
                linear_state.push(Some(LinearAttnSlot {
                    conv_state: conv,
                    ssm_state: ssm,
                }));
            } else {
                let kv_elems = n_kv * max_seq_len * head_dim;
                full_kv.push(Some(FullAttnKvSlot {
                    k: ctx.alloc_f16(kv_elems)?,
                    v: ctx.alloc_f16(kv_elems)?,
                }));
                linear_state.push(None);
            }
        }

        Ok(Self {
            full_kv,
            linear_state,
            n_kv_heads: n_kv,
            head_dim,
            max_seq_len,
            seq_len: 0,
            rope_delta: 0,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.rope_delta = 0;
        for slot in self.linear_state.iter_mut().flatten() {
            slot.conv_state.zero_fill();
            slot.ssm_state.zero_fill();
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Captures a complete packed snapshot of Full Attention KV + Gated DeltaNet states.
    pub fn snapshot(&self) -> Qwen35StateSnapshot {
        let len = self.seq_len;
        let mut bytes = 0usize;
        let mut full_kv = Vec::with_capacity(self.full_kv.len());
        for slot in &self.full_kv {
            if let Some(s) = slot {
                let k = pack_kv_f16(
                    s.k.as_u16_slice(),
                    self.n_kv_heads,
                    self.max_seq_len,
                    self.head_dim,
                    len,
                );
                let v = pack_kv_f16(
                    s.v.as_u16_slice(),
                    self.n_kv_heads,
                    self.max_seq_len,
                    self.head_dim,
                    len,
                );
                bytes += (k.len() + v.len()) * 2;
                full_kv.push(Some((k, v)));
            } else {
                full_kv.push(None);
            }
        }
        let mut linear_state = Vec::with_capacity(self.linear_state.len());
        for slot in &self.linear_state {
            if let Some(s) = slot {
                let conv = s.conv_state.as_u16_slice().to_vec();
                let ssm = s.ssm_state.as_f32_slice().to_vec();
                bytes += conv.len() * 2 + ssm.len() * 4;
                linear_state.push(Some((conv, ssm)));
            } else {
                linear_state.push(None);
            }
        }
        Qwen35StateSnapshot {
            full_kv,
            linear_state,
            seq_len: len,
            rope_delta: self.rope_delta,
            bytes,
        }
    }

    /// Restores an exact Full Attention KV + Gated DeltaNet snapshot into this live Metal state.
    pub fn restore(&mut self, snap: &Qwen35StateSnapshot) {
        let copy_len = snap.seq_len.min(self.max_seq_len);
        for (dst_opt, src_opt) in self.full_kv.iter_mut().zip(snap.full_kv.iter()) {
            if let (Some(dst), Some((src_k, src_v))) = (dst_opt, src_opt) {
                unpack_kv_f16(
                    src_k,
                    snap.seq_len,
                    dst.k.as_u16_slice_mut(),
                    self.n_kv_heads,
                    self.max_seq_len,
                    self.head_dim,
                    copy_len,
                );
                unpack_kv_f16(
                    src_v,
                    snap.seq_len,
                    dst.v.as_u16_slice_mut(),
                    self.n_kv_heads,
                    self.max_seq_len,
                    self.head_dim,
                    copy_len,
                );
            }
        }
        for (dst_opt, src_opt) in self.linear_state.iter_mut().zip(snap.linear_state.iter()) {
            if let (Some(dst), Some((src_conv, src_ssm))) = (dst_opt, src_opt) {
                dst.conv_state.as_u16_slice_mut().copy_from_slice(src_conv);
                dst.ssm_state.as_f32_slice_mut().copy_from_slice(src_ssm);
            }
        }
        self.seq_len = copy_len;
        self.rope_delta = snap.rope_delta;
    }
}

// ============================================================================
// Layer Definitions
// ============================================================================

struct LinearAttnLayer {
    in_proj_qkv: MetalWeightMatrix,
    in_proj_z: MetalWeightMatrix,
    in_proj_a: MetalWeightMatrix,
    in_proj_b: MetalWeightMatrix,
    conv_weight: MetalBuffer, // F32 [conv_dim * 4]
    a_log: MetalBuffer,       // F32 [Hv]
    dt_bias: MetalBuffer,     // F32 [Hv]
    norm_weight: MetalBuffer, // F32 [Dv]
    out_proj: MetalWeightMatrix,
}

struct FullAttnLayer {
    q_proj: MetalWeightMatrix, // [H * D * 2, hidden] when attn_output_gate else [H * D, hidden]
    k_proj: MetalWeightMatrix,
    v_proj: MetalWeightMatrix,
    o_proj: MetalWeightMatrix,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
}

enum AttnBranch {
    Linear(LinearAttnLayer),
    Full(FullAttnLayer),
}

struct SparseMoeLayer {
    router_gate: MetalWeightMatrix, // [num_experts, hidden]
    switch_gate: MetalStackedMoeWeights,
    switch_up: MetalStackedMoeWeights,
    switch_down: MetalStackedMoeWeights,
    shared_gate: MetalWeightMatrix,
    shared_up: MetalWeightMatrix,
    shared_down: MetalWeightMatrix,
    shared_expert_gate: MetalWeightMatrix, // [1, hidden]
}

struct DenseMlpLayer {
    gate_proj: MetalWeightMatrix,
    up_proj: MetalWeightMatrix,
    down_proj: MetalWeightMatrix,
}

enum MlpBranch {
    Moe(SparseMoeLayer),
    Dense(DenseMlpLayer),
}

struct Qwen35Layer {
    input_layernorm: MetalBuffer,
    attn: AttnBranch,
    post_attention_layernorm: MetalBuffer,
    mlp: MlpBranch,
}

// ============================================================================
// Scratchpad Arena
// ============================================================================

struct Qwen35Scratch {
    capacity_seq: usize,
    token_ids: MetalBuffer,
    position_ids: MetalBuffer,     // i32 [3 * seq]
    position_ids_dec: MetalBuffer, // i32 [8]: double-buffered [slot0: 0..3, slot1: 4..7] for async decode
    hidden: MetalBuffer,
    normed: MetalBuffer,
    proj_out: MetalBuffer,

    // Full attention scratch
    q_and_gate: MetalBuffer,
    q_full: MetalBuffer,
    attn_gate: MetalBuffer,
    k_full: MetalBuffer,
    v_full: MetalBuffer,
    attn_out: MetalBuffer,
    sdpa_m: MetalBuffer,
    sdpa_l: MetalBuffer,
    sdpa_o: MetalBuffer,

    // Linear attention (DeltaNet) scratch
    lin_qkv: MetalBuffer,
    lin_z: MetalBuffer,
    lin_a: MetalBuffer,
    lin_b: MetalBuffer,
    lin_q: MetalBuffer,
    lin_k: MetalBuffer,
    lin_v: MetalBuffer,
    lin_y: MetalBuffer,
    lin_normed: MetalBuffer,

    // MoE + Shared Expert scratch
    router_logits: MetalBuffer, // f32 [seq * num_experts]
    topk_ids: MetalBuffer,      // u32 [seq * top_k]
    topk_weights: MetalBuffer,  // f32 [seq * top_k]
    moe_hidden: MetalBuffer,    // f16 [seq * top_k * moe_inter]
    moe_sorted_pairs: MetalBuffer, // u32 [seq * top_k]
    moe_tile_exp_len: MetalBuffer, // u32 [num_experts + seq * top_k / 32 + 16]
    moe_tile_start: MetalBuffer,   // u32 [num_experts + seq * top_k / 32 + 16]
    moe_total_tiles: MetalBuffer,  // u32 [4]
    moe_down_slots: Option<MetalBuffer>, // f16 [seq * top_k * h] (lazy for prefill)
    moe_down_slots_cap: usize,
    shared_gate_f32: MetalBuffer, // f32 [seq]
    shared_mid: MetalBuffer,    // f16 [seq * shared_inter]
    shared_up: MetalBuffer,     // f16 [seq * shared_inter]
    shared_out: MetalBuffer,    // f16 [seq * hidden]

    // Output logits & GPU argmax
    logits: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,

    // Lazy 12 MB L2-resident FP16 scratchpad for long-prefill two-stage GEMM
    dequant_scratch: Option<MetalBuffer>,
}

impl Qwen35Scratch {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, seq_cap: usize) -> Result<Self> {
        let cap = seq_cap.max(1);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_kv_heads() * cfg.head_dim();
        let q_proj_dim = if cfg.attn_output_gate { q_dim * 2 } else { q_dim };
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + val_dim;
        let num_experts = cfg.num_experts.max(1);
        let top_k = cfg.num_experts_per_tok.max(1);
        let moe_inter = cfg.moe_intermediate_size.max(1);
        let shared_inter = cfg
            .shared_expert_intermediate_size
            .max(cfg.intermediate_size)
            .max(1);
        let max_splits = 32usize;

        Ok(Self {
            capacity_seq: cap,
            token_ids: ctx.alloc_u32(cap)?,
            position_ids: ctx.alloc_i32(cap * 3)?,
            position_ids_dec: ctx.alloc_i32(8)?,
            hidden: ctx.alloc_f16(cap * h)?,
            normed: ctx.alloc_f16(cap * h)?,
            proj_out: ctx.alloc_f16(cap * h)?,
            q_and_gate: ctx.alloc_f16(cap * q_proj_dim)?,
            q_full: ctx.alloc_f16(cap * q_dim)?,
            attn_gate: ctx.alloc_f16(cap * q_dim)?,
            k_full: ctx.alloc_f16(cap * kv_dim)?,
            v_full: ctx.alloc_f16(cap * kv_dim)?,
            attn_out: ctx.alloc_f16(cap * q_dim)?,
            sdpa_m: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_l: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_o: ctx.alloc_f32(cfg.num_attention_heads * max_splits * cfg.head_dim())?,
            lin_qkv: ctx.alloc_f16(cap * conv_dim.max(1))?,
            lin_z: ctx.alloc_f16(cap * val_dim.max(1))?,
            lin_a: ctx.alloc_f16(cap * cfg.linear_num_value_heads.max(1))?,
            lin_b: ctx.alloc_f16(cap * cfg.linear_num_value_heads.max(1))?,
            lin_q: ctx.alloc_f16(cap * key_dim.max(1))?,
            lin_k: ctx.alloc_f16(cap * key_dim.max(1))?,
            lin_v: ctx.alloc_f16(cap * val_dim.max(1))?,
            lin_y: ctx.alloc_f16(cap * val_dim.max(1))?,
            lin_normed: ctx.alloc_f16(cap * val_dim.max(1))?,
            router_logits: ctx.alloc_f32(cap * num_experts)?,
            topk_ids: ctx.alloc_u32(cap * top_k)?,
            topk_weights: ctx.alloc_f32(cap * top_k)?,
            moe_hidden: ctx.alloc_f16(cap * top_k * moe_inter)?,
            moe_sorted_pairs: ctx.alloc_u32(cap * top_k)?,
            moe_tile_exp_len: ctx.alloc_u32(num_experts + (cap * top_k).div_ceil(16) + 16)?,
            moe_tile_start: ctx.alloc_u32(num_experts + (cap * top_k).div_ceil(16) + 16)?,
            moe_total_tiles: ctx.alloc_u32(4)?,
            moe_down_slots: None,
            moe_down_slots_cap: 0,
            shared_gate_f32: ctx.alloc_f32(cap)?,
            shared_mid: ctx.alloc_f16(cap * shared_inter)?,
            shared_up: ctx.alloc_f16(cap * shared_inter)?,
            shared_out: ctx.alloc_f16(cap * h)?,
            logits: ctx.alloc_f32(cfg.vocab_size)?,
            argmax_vals: ctx.alloc_f32(256)?,
            argmax_idxs: ctx.alloc_u32(256)?,
            argmax_out: ctx.alloc_u32(4)?,
            dequant_scratch: None,
        })
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, cfg: &ModelConfig, seq_len: usize) -> Result<()> {
        if seq_len <= self.capacity_seq {
            return Ok(());
        }
        let new_cap = seq_len.next_power_of_two();
        let dq = self.dequant_scratch.take();
        *self = Self::new(ctx, cfg, new_cap)?;
        self.dequant_scratch = dq;
        Ok(())
    }

    fn ensure_dequant_scratch(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.dequant_scratch.is_none() {
            // 40 MB (20M FP16 elems) for double-buffered One-Shot INT8 Metal 4 Neural Accelerator QMM
            self.dequant_scratch = Some(ctx.alloc_f16(20 * 1024 * 1024)?);
        }
        Ok(())
    }

    fn ensure_moe_down_slots(&mut self, ctx: &MetalContext, needed_elems: usize) -> Result<()> {
        if self.moe_down_slots.is_none() || self.moe_down_slots_cap < needed_elems {
            self.moe_down_slots = Some(ctx.alloc_f16(needed_elems)?);
            self.moe_down_slots_cap = needed_elems;
        }
        Ok(())
    }
}

// ============================================================================
// Qwen35MetalModel
// ============================================================================

pub struct Qwen35MetalModel {
    pub ctx: MetalContext,
    pub config: ModelConfig,
    embed_tokens: MetalWeightMatrix,
    layers: Vec<Qwen35Layer>,
    final_norm: MetalBuffer,
    lm_head: Option<MetalWeightMatrix>,
    vision_tower: Option<MetalVisionTower>,
    inv_freq: MetalBuffer,
    mrope_selector: MetalBuffer,
    active_weight_bytes: usize,
    total_weight_bytes: usize,
    scratch: Qwen35Scratch,
}

impl Qwen35MetalModel {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let config = ModelConfig::from_dir(model_dir)?;
        let store = SafetensorsStore::open_dir(model_dir)?;
        Self::load(config, &store)
    }

    pub fn load(config: ModelConfig, store: &SafetensorsStore) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let mut shard_cache: HashMap<usize, MetalBuffer> = HashMap::new();
        // Overlap Qwen 3.5 Metal pipeline compilation with parallel aligned shard pre-copying.
        ctx.prewarm_aligned_shards(store.shards(), &mut shard_cache, true)?;
        let default_bits = config.quantization.as_ref().map_or(4, |q| q.bits);
        let default_group = config.quantization.as_ref().map_or(64, |q| q.group_size);

        let (lm_prefix, lm_head_prefix) = if store.contains("language_model.model.embed_tokens.weight") {
            ("language_model.model", "language_model.lm_head")
        } else if store.contains("model.language_model.embed_tokens.weight") {
            ("model.language_model", "lm_head")
        } else {
            ("model", "lm_head")
        };

        // Detect whether RMSNorm weights still need the +1.0 Gemma/Qwen3.5 offset
        // (MLX-sanitized checkpoints starting with `language_model.` already have +1.0 baked in).
        let needs_norm_offset = !store.contains("language_model.model.norm.weight");
        let load_norm = |name: &str| -> Result<MetalBuffer> {
            let mut v = store.load_f32_vec(name)?;
            if needs_norm_offset {
                for x in &mut v {
                    *x += 1.0;
                }
            }
            Ok(ctx.from_f32_slice(&v)?)
        };

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim();
        let key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
        let val_dim = config.linear_num_value_heads * config.linear_value_head_dim;

        let embed_wm = store.load_weight_matrix(
            &format!("{lm_prefix}.embed_tokens"),
            h,
            default_bits,
            default_group,
        )?;
        let embed_tokens = ctx.bind_weight_matrix(&embed_wm, &mut shard_cache)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut active_weight_bytes = 0usize;
        let mut total_weight_bytes = embed_tokens.byte_len();

        for l in 0..config.num_hidden_layers {
            let p = format!("{lm_prefix}.layers.{l}");
            let input_layernorm = load_norm(&format!("{p}.input_layernorm.weight"))?;

            let attn = if config.is_linear_layer(l) {
                let in_proj_qkv = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.linear_attn.in_proj_qkv"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let in_proj_z = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.linear_attn.in_proj_z"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let in_proj_a = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.linear_attn.in_proj_a"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let in_proj_b = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.linear_attn.in_proj_b"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let out_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.linear_attn.out_proj"), val_dim, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let conv_weight = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.linear_attn.conv1d.weight"))?)?;
                let a_log = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.linear_attn.A_log"))?)?;
                let dt_bias = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.linear_attn.dt_bias"))?)?;
                // Note: linear_attn.norm is standard RMSNorm (NOT +1.0 offset)
                let norm_weight = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.linear_attn.norm.weight"))?)?;

                let bytes = in_proj_qkv.byte_len()
                    + in_proj_z.byte_len()
                    + in_proj_a.byte_len()
                    + in_proj_b.byte_len()
                    + out_proj.byte_len();
                active_weight_bytes += bytes;
                total_weight_bytes += bytes;

                AttnBranch::Linear(LinearAttnLayer {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv_weight,
                    a_log,
                    dt_bias,
                    norm_weight,
                    out_proj,
                })
            } else {
                let q_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.self_attn.q_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let k_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.self_attn.k_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let v_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.self_attn.v_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let o_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.self_attn.o_proj"), q_dim, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let q_norm = load_norm(&format!("{p}.self_attn.q_norm.weight"))?;
                let k_norm = load_norm(&format!("{p}.self_attn.k_norm.weight"))?;

                let bytes = q_proj.byte_len() + k_proj.byte_len() + v_proj.byte_len() + o_proj.byte_len();
                active_weight_bytes += bytes;
                total_weight_bytes += bytes;

                AttnBranch::Full(FullAttnLayer {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                })
            };

            let post_attention_layernorm = load_norm(&format!("{p}.post_attention_layernorm.weight"))?;

            let mlp = if config.num_experts > 0 && store.contains(&format!("{p}.mlp.switch_mlp.gate_proj.weight")) {
                let ne = config.num_experts;
                let moe_inter = config.moe_intermediate_size;
                let shared_inter = config.shared_expert_intermediate_size;

                let router_gate = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.mlp.gate"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let (gw, gs, gb, _, ggs) = store.load_stacked_q4_tensors(
                    &format!("{p}.mlp.switch_mlp.gate_proj"),
                    ne,
                    moe_inter,
                    h,
                )?;
                let switch_gate = ctx.bind_stacked_q4_weights(&gw, &gs, &gb, ne, moe_inter, h, ggs, &mut shard_cache)?;
                let (uw, us, ub, _, ugs) = store.load_stacked_q4_tensors(
                    &format!("{p}.mlp.switch_mlp.up_proj"),
                    ne,
                    moe_inter,
                    h,
                )?;
                let switch_up = ctx.bind_stacked_q4_weights(&uw, &us, &ub, ne, moe_inter, h, ugs, &mut shard_cache)?;
                let (dw, ds, db, _, dgs) = store.load_stacked_q4_tensors(
                    &format!("{p}.mlp.switch_mlp.down_proj"),
                    ne,
                    h,
                    moe_inter,
                )?;
                let switch_down = ctx.bind_stacked_q4_weights(&dw, &ds, &db, ne, h, moe_inter, dgs, &mut shard_cache)?;

                let shared_gate = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.mlp.shared_expert.gate_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let shared_up = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.mlp.shared_expert.up_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let shared_down = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.mlp.shared_expert.down_proj"), shared_inter, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let shared_expert_gate = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{p}.mlp.shared_expert_gate"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;

                let stacked_bytes = switch_gate.byte_len + switch_up.byte_len + switch_down.byte_len;
                let shared_bytes = router_gate.byte_len()
                    + shared_gate.byte_len()
                    + shared_up.byte_len()
                    + shared_down.byte_len()
                    + shared_expert_gate.byte_len();
                active_weight_bytes += shared_bytes + (stacked_bytes * config.num_experts_per_tok) / ne.max(1);
                total_weight_bytes += shared_bytes + stacked_bytes;

                MlpBranch::Moe(SparseMoeLayer {
                    router_gate,
                    switch_gate,
                    switch_up,
                    switch_down,
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_expert_gate,
                })
            } else {
                let ff = config.intermediate_size;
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
                let bytes = gate_proj.byte_len() + up_proj.byte_len() + down_proj.byte_len();
                active_weight_bytes += bytes;
                total_weight_bytes += bytes;
                MlpBranch::Dense(DenseMlpLayer {
                    gate_proj,
                    up_proj,
                    down_proj,
                })
            };

            layers.push(Qwen35Layer {
                input_layernorm,
                attn,
                post_attention_layernorm,
                mlp,
            });
        }

        let final_norm = load_norm(&format!("{lm_prefix}.norm.weight"))?;
        let lm_head = if store.contains(&format!("{lm_head_prefix}.weight")) {
            let wm = store.load_weight_matrix(lm_head_prefix, h, default_bits, default_group)?;
            let m_wm = ctx.bind_weight_matrix(&wm, &mut shard_cache)?;
            active_weight_bytes += m_wm.byte_len();
            total_weight_bytes += m_wm.byte_len();
            Some(m_wm)
        } else {
            active_weight_bytes += embed_tokens.byte_len();
            None
        };

        let vision_tower = if let Some(vcfg) = &config.vision_config {
            if store.contains("vision_tower.patch_embed.proj.weight")
                || store.contains("visual.patch_embed.proj.weight")
                || store.contains("model.visual.patch_embed.proj.weight")
            {
                Some(MetalVisionTower::load(&ctx, store, vcfg, &mut shard_cache)?)
            } else {
                None
            }
        } else {
            None
        };

        let rotary_dim = config.rotary_dim();
        let inv_freq_cpu = compute_rope_inv_freq(rotary_dim, config.rope_theta, None);
        let inv_freq = ctx.from_f32_slice(&inv_freq_cpu)?;
        let selector_cpu = build_mrope_interleaved_selector(config.mrope_section(), rotary_dim / 2);
        let mrope_selector = ctx.from_u32_slice(&selector_cpu)?;

        let _ = key_dim;
        let scratch = Qwen35Scratch::new(&ctx, &config, 512)?;

        Ok(Self {
            ctx,
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            vision_tower,
            inv_freq,
            mrope_selector,
            active_weight_bytes,
            total_weight_bytes,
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

    pub fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some()
    }

    pub fn create_state(&self, max_seq_len: usize) -> Result<Qwen35MetalState> {
        Qwen35MetalState::new(&self.ctx, &self.config, max_seq_len)
    }

    /// Builds chat token IDs for Qwen3.5 with zero or more preprocessed images inserted cleanly.
    pub fn build_prompt_tokens(
        &self,
        tokenizer: &BpeTokenizer,
        system: Option<&str>,
        user_text: &str,
        images: &[PreprocessedImage],
        enable_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<[usize; 3]>)> {
        let vision_start = self.config.vision_start_token_id.unwrap_or(248053);
        let vision_end = self.config.vision_end_token_id.unwrap_or(248054);
        let image_pad = self.config.image_token_id.unwrap_or(248056);

        let mut tokens = Vec::new();
        if let Some(sys) = system {
            let s = format!("<|im_start|>system\n{sys}<|im_end|>\n");
            tokens.extend(tokenizer.encode(&s));
        }
        tokens.extend(tokenizer.encode("<|im_start|>user\n"));

        let mut grids = Vec::with_capacity(images.len());
        for img in images {
            tokens.push(vision_start);
            tokens.resize(tokens.len() + img.num_merged_tokens, image_pad);
            tokens.push(vision_end);
            grids.push(img.grid_thw);
        }

        let tail = if enable_thinking {
            format!("{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        } else {
            format!("{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        };
        tokens.extend(tokenizer.encode(&tail));
        Ok((tokens, grids))
    }

    /// Encodes and submits a single command-buffer forward pass (prefill or decode).
    /// Supports zero-bubble double-buffered async GPU pipelining (`gpu_in_slot` / `gpu_out_slot`).
    #[allow(clippy::too_many_arguments)]
    fn encode_and_submit(
        &mut self,
        tokens: &[u32],
        position_ids: &[i32], // [3 * seq_len]
        vis_splice: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        state: &mut Qwen35MetalState,
        run_gpu_argmax: bool,
        gpu_in_slot: Option<usize>,
        gpu_out_slot: usize,
        pipelined: bool,
        wait_prev_event: bool,
    ) -> Result<Option<InFlightCmd>> {
        let seq_len = if gpu_in_slot.is_some() { 1 } else { tokens.len() };
        let start_pos = state.seq_len;
        if start_pos + seq_len > state.max_seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "KV cache overflow: {} > max_seq_len {}",
                start_pos + seq_len,
                state.max_seq_len
            )));
        }

        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        if seq_len >= 128 {
            self.scratch.ensure_dequant_scratch(&self.ctx)?;
        }
        if seq_len >= 8 && self.config.num_experts > 0 {
            let needed = seq_len * self.config.num_experts_per_tok.max(1) * self.config.hidden_size;
            self.scratch.ensure_moe_down_slots(&self.ctx, needed)?;
        }
        let dq_scratch = if seq_len >= 128 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };

        let (pos_buf_is_dec, pos_byte_offset) = if gpu_in_slot.is_some() {
            let slot_off = gpu_out_slot * 4; // 4 i32s (16 bytes) per slot
            self.scratch.position_ids_dec.as_i32_slice_mut()[slot_off..slot_off + 3]
                .copy_from_slice(&position_ids[..3]);
            (true, slot_off * 4)
        } else {
            self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(tokens);
            self.scratch.position_ids.as_i32_slice_mut()[..3 * seq_len].copy_from_slice(position_ids);
            (false, 0usize)
        };

        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let rotary_dim = self.config.rotary_dim();
        let eps = self.config.rms_norm_eps;
        let max_seq_len = state.max_seq_len;

        let hk = self.config.linear_num_key_heads;
        let dk = self.config.linear_key_head_dim;
        let hv = self.config.linear_num_value_heads;
        let dv = self.config.linear_value_head_dim;
        let key_dim = hk * dk;
        let val_dim = hv * dv;
        let conv_dim = key_dim * 2 + val_dim;
        let conv_k = self.config.linear_conv_kernel_dim;
        let num_experts = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok;

        let batch = self.ctx.begin_batch_with_event(wait_prev_event)?;

        // 1. Token embeddings (GPU-to-GPU argmax handoff on pipelined decode!)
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

        // 1b. Optional multimodal vision feature splice at <|image_pad|> positions
        if let Some((vis_embeds, dst_positions, count)) = vis_splice {
            if count > 0 {
                batch.encode_splice_vision_embeds(
                    &self.scratch.hidden,
                    vis_embeds,
                    dst_positions,
                    count,
                    h,
                );
                batch.barrier();
            }
        }

        // 2. 40 Hybrid Transformer Layers
        // `pending_residual` tracks whether `scratch.proj_out` still needs to be added into `scratch.hidden`.
        // During decode (`seq_len == 1`), MoE down fuses `hidden += out` in-place, and DeltaNet Quad /
        // FullAttn QKV / Final LM-Head fuse RMSNorm directly into SRAM (-41 full GPU barriers/token!).
        let mut pending_residual = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // 2a. Pre-Attention RMSNorm + Attention branch: Gated DeltaNet OR Gated Full Attention
            match &layer.attn {
                AttnBranch::Linear(lin) => {
                    let lin_slot = state.linear_state[l_idx].as_ref().unwrap();
                    if seq_len == 1
                        && !pending_residual
                        && batch.try_encode_qmv_quad_rms(
                            &self.scratch.hidden,
                            &layer.input_layernorm,
                            eps,
                            &lin.in_proj_qkv,
                            &lin.in_proj_z,
                            &lin.in_proj_a,
                            &lin.in_proj_b,
                            &self.scratch.lin_qkv,
                            &self.scratch.lin_z,
                            &self.scratch.lin_a,
                            &self.scratch.lin_b,
                        )
                    {
                        // Fused RMSNorm + 4-way DeltaNet QMV in ONE dispatch!
                    } else {
                        if !pending_residual {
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

                        if !(seq_len == 1
                            && batch.try_encode_qmv_quad(
                                &self.scratch.normed,
                                &lin.in_proj_qkv,
                                &lin.in_proj_z,
                                &lin.in_proj_a,
                                &lin.in_proj_b,
                                &self.scratch.lin_qkv,
                                &self.scratch.lin_z,
                                &self.scratch.lin_a,
                                &self.scratch.lin_b,
                            ))
                        {
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_qkv,
                                None,
                                &self.scratch.lin_qkv,
                                dq_scratch,
                            );
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_z,
                                None,
                                &self.scratch.lin_z,
                                dq_scratch,
                            );
                            batch.encode_linear(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_a,
                                None,
                                &self.scratch.lin_a,
                            );
                            batch.encode_linear(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_b,
                                None,
                                &self.scratch.lin_b,
                            );
                        }
                    }
                    batch.barrier();

                    batch.encode_causal_conv1d_silu_split(
                        &self.scratch.lin_qkv,
                        &lin_slot.conv_state,
                        &lin.conv_weight,
                        &self.scratch.lin_q,
                        &self.scratch.lin_k,
                        &self.scratch.lin_v,
                        seq_len,
                        conv_dim,
                        key_dim,
                        val_dim,
                        conv_k,
                    );
                    batch.barrier();

                    if seq_len == 1 && dk == 128 && dv == 128 {
                        batch.encode_gated_delta_decode_fused(
                            &self.scratch.lin_q,
                            &self.scratch.lin_k,
                            &self.scratch.lin_v,
                            &self.scratch.lin_z,
                            &self.scratch.lin_a,
                            &self.scratch.lin_b,
                            &lin.a_log,
                            &lin.dt_bias,
                            &lin.norm_weight,
                            &lin_slot.ssm_state,
                            &self.scratch.lin_normed,
                            hk,
                            hv,
                            dk,
                            eps,
                        );
                        batch.barrier();
                    } else {
                        batch.encode_l2_norm_qk_deltanet(
                            &self.scratch.lin_q,
                            &self.scratch.lin_k,
                            seq_len,
                            hk,
                            dk,
                        );
                        batch.barrier();

                        batch.encode_gated_delta_recurrence(
                            &self.scratch.lin_q,
                            &self.scratch.lin_k,
                            &self.scratch.lin_v,
                            &self.scratch.lin_a,
                            &self.scratch.lin_b,
                            &lin.a_log,
                            &lin.dt_bias,
                            &lin_slot.ssm_state,
                            &self.scratch.lin_y,
                            seq_len,
                            hk,
                            hv,
                            dk,
                            dv,
                        );
                        batch.barrier();

                        batch.encode_rms_norm_gated_silu(
                            &self.scratch.lin_y,
                            &self.scratch.lin_z,
                            &lin.norm_weight,
                            &self.scratch.lin_normed,
                            seq_len,
                            hv,
                            dv,
                            eps,
                        );
                        batch.barrier();
                    }

                    batch.encode_linear_with_scratch(
                        &self.scratch.lin_normed,
                        seq_len,
                        &lin.out_proj,
                        None,
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    batch.barrier();
                }
                AttnBranch::Full(fa) => {
                    let kv_slot = state.full_kv[l_idx].as_ref().unwrap();
                    let q_target = if self.config.attn_output_gate {
                        &self.scratch.q_and_gate
                    } else {
                        &self.scratch.q_full
                    };
                    if seq_len == 1
                        && !pending_residual
                        && batch.try_encode_qmv_qkv_rms(
                            &self.scratch.hidden,
                            &layer.input_layernorm,
                            eps,
                            &fa.q_proj,
                            None,
                            &fa.k_proj,
                            None,
                            &fa.v_proj,
                            None,
                            q_target,
                            &self.scratch.k_full,
                            &self.scratch.v_full,
                        )
                    {
                        // Fused RMSNorm + FullAttn QKV in ONE dispatch!
                    } else {
                        if !pending_residual {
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

                        if !(seq_len == 1
                            && batch.try_encode_qmv_qkv(
                                &self.scratch.normed,
                                &fa.q_proj,
                                None,
                                &fa.k_proj,
                                None,
                                &fa.v_proj,
                                None,
                                q_target,
                                &self.scratch.k_full,
                                &self.scratch.v_full,
                            ))
                        {
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &fa.q_proj,
                                None,
                                q_target,
                                dq_scratch,
                            );
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &fa.k_proj,
                                None,
                                &self.scratch.k_full,
                                dq_scratch,
                            );
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &fa.v_proj,
                                None,
                                &self.scratch.v_full,
                                dq_scratch,
                            );
                        }
                    }
                    batch.barrier();

                    let pos_buf = if pos_buf_is_dec {
                        &self.scratch.position_ids_dec
                    } else {
                        &self.scratch.position_ids
                    };

                    if self.config.attn_output_gate && head_dim <= 256 {
                        // Fused Split(Q,Gate)+RMSNorm(Q)+M-RoPE(Q) and RMSNorm(K)+M-RoPE(K)+KVWrite
                        // in parallel before ONE single barrier (eliminates 3 dispatches + 2 barriers per full layer!)
                        batch.encode_q_split_norm_mrope(
                            &self.scratch.q_and_gate,
                            &fa.q_norm,
                            pos_buf,
                            pos_byte_offset,
                            &self.mrope_selector,
                            &self.inv_freq,
                            &self.scratch.q_full,
                            &self.scratch.attn_gate,
                            n_heads,
                            head_dim,
                            rotary_dim,
                            seq_len,
                            eps,
                        );
                        batch.encode_k_norm_mrope_kv_write(
                            &self.scratch.k_full,
                            &self.scratch.v_full,
                            &fa.k_norm,
                            pos_buf,
                            pos_byte_offset,
                            &self.mrope_selector,
                            &self.inv_freq,
                            &kv_slot.k,
                            &kv_slot.v,
                            n_kv,
                            head_dim,
                            rotary_dim,
                            start_pos,
                            seq_len,
                            max_seq_len,
                            eps,
                        );
                        batch.barrier();
                    } else {
                        if self.config.attn_output_gate {
                            batch.encode_split_q_and_gate(
                                &self.scratch.q_and_gate,
                                &self.scratch.q_full,
                                &self.scratch.attn_gate,
                                seq_len,
                                n_heads,
                                head_dim,
                            );
                            batch.barrier();
                        }

                        // Per-head QK RMSNorm
                        batch.encode_rms_norm_inplace(
                            &self.scratch.q_full,
                            &fa.q_norm,
                            seq_len * n_heads,
                            head_dim,
                            eps,
                        );
                        batch.encode_rms_norm_inplace(
                            &self.scratch.k_full,
                            &fa.k_norm,
                            seq_len * n_kv,
                            head_dim,
                            eps,
                        );
                        batch.barrier();

                        // Partial Interleaved M-RoPE on Q and Fused M-RoPE(K) + KV Cache Write
                        batch.encode_mrope_partial_inplace(
                            &self.scratch.q_full,
                            pos_buf,
                            &self.mrope_selector,
                            &self.inv_freq,
                            n_heads,
                            head_dim,
                            rotary_dim,
                            seq_len,
                        );
                        batch.encode_mrope_k_and_kv_write(
                            &self.scratch.k_full,
                            &self.scratch.v_full,
                            &kv_slot.k,
                            &kv_slot.v,
                            pos_buf,
                            &self.mrope_selector,
                            &self.inv_freq,
                            n_kv,
                            head_dim,
                            rotary_dim,
                            start_pos,
                            seq_len,
                            max_seq_len,
                        );
                        batch.barrier();
                    }

                    // Causal GQA Attention (head_dim=256 supported in both FlashAttn-2 & Split-KV!)
                    if seq_len == 1 && start_pos + 1 > 64 {
                        batch.encode_sdpa_decode_splitkv(
                            &self.scratch.q_full,
                            &kv_slot.k,
                            &kv_slot.v,
                            &self.scratch.sdpa_m,
                            &self.scratch.sdpa_l,
                            &self.scratch.sdpa_o,
                            &self.scratch.attn_out,
                            n_heads,
                            n_kv,
                            head_dim,
                            start_pos,
                            max_seq_len,
                        );
                    } else {
                        batch.encode_sdpa_causal(
                            &self.scratch.q_full,
                            &kv_slot.k,
                            &kv_slot.v,
                            &self.scratch.attn_out,
                            n_heads,
                            n_kv,
                            head_dim,
                            start_pos,
                            seq_len,
                            max_seq_len,
                        );
                    }
                    batch.barrier();

                    if self.config.attn_output_gate {
                        batch.encode_mul_sigmoid_inplace(
                            &self.scratch.attn_out,
                            &self.scratch.attn_gate,
                            seq_len * n_heads * head_dim,
                        );
                        batch.barrier();
                    }

                    batch.encode_linear_with_scratch(
                        &self.scratch.attn_out,
                        seq_len,
                        &fa.o_proj,
                        None,
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    batch.barrier();
                }
            }

            // 2b. Fused Residual Add + Post-Attention RMSNorm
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

            // 2c. MLP Branch: 256-Expert Sparse MoE + Shared Expert OR Dense SwiGLU
            match &layer.mlp {
                MlpBranch::Moe(moe) => {
                    // Router logits (FP32) + shared expert gate scalar (FP32)
                    batch.encode_linear_f32out(
                        &self.scratch.normed,
                        seq_len,
                        &moe.router_gate,
                        None,
                        &self.scratch.router_logits,
                    );
                    batch.encode_linear_f32out(
                        &self.scratch.normed,
                        seq_len,
                        &moe.shared_expert_gate,
                        None,
                        &self.scratch.shared_gate_f32,
                    );
                    // Shared expert gate+up+silu (can overlap with router!)
                    let shared_inter = self.config.shared_expert_intermediate_size;
                    if seq_len == 1
                        && batch.try_encode_qmv_swiglu(
                            &self.scratch.normed,
                            &moe.shared_gate,
                            &moe.shared_up,
                            &self.scratch.shared_mid,
                        )
                    {
                        batch.barrier();
                    } else {
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &moe.shared_gate,
                            None,
                            &self.scratch.shared_mid,
                            dq_scratch,
                        );
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &moe.shared_up,
                            None,
                            &self.scratch.shared_up,
                            dq_scratch,
                        );
                        batch.barrier();
                        batch.encode_swiglu_inplace(
                            &self.scratch.shared_mid,
                            &self.scratch.shared_up,
                            seq_len * shared_inter,
                        );
                        batch.barrier();
                    }

                    // Softmax + Top-8 routing (tiny 1-TG kernel -> finishes in ~1 us!)
                    batch.encode_moe_router_topk(
                        &self.scratch.router_logits,
                        &self.scratch.topk_ids,
                        &self.scratch.topk_weights,
                        seq_len,
                        num_experts,
                        top_k,
                        self.config.norm_topk_prob,
                    );
                    // On decode (seq_len < 8), overlap shared_down with moe_q4_gate_up_swiglu
                    // so routed experts start IMMEDIATELY after the 1 us router_topk!
                    if seq_len >= 8 {
                        batch.encode_linear_with_scratch(
                            &self.scratch.shared_mid,
                            seq_len,
                            &moe.shared_down,
                            None,
                            &self.scratch.shared_out,
                            dq_scratch,
                        );
                    }
                    batch.barrier();

                    // Active top-8 routed experts:
                    // For prefill (seq_len >= 8), use Expert-Bucketed Metal 4 gather_qmm + fused shared add!
                    let used_gather = if seq_len >= 8 {
                        if let Some(down_slots) = self.scratch.moe_down_slots.as_ref() {
                            batch.try_encode_moe_prefill_gather(
                                &self.scratch.normed,
                                &self.scratch.topk_ids,
                                &self.scratch.topk_weights,
                                &self.scratch.moe_sorted_pairs,
                                &self.scratch.moe_tile_exp_len,
                                &self.scratch.moe_tile_start,
                                &self.scratch.moe_total_tiles,
                                &moe.switch_gate,
                                &moe.switch_up,
                                &moe.switch_down,
                                &self.scratch.moe_hidden,
                                down_slots,
                                &self.scratch.shared_out,
                                &self.scratch.shared_gate_f32,
                                &self.scratch.proj_out,
                                seq_len,
                                num_experts,
                                top_k,
                            )
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if used_gather {
                        pending_residual = true;
                        batch.barrier();
                    } else {
                        batch.encode_moe_q4_gate_up_swiglu(
                            &self.scratch.normed,
                            &self.scratch.topk_ids,
                            &moe.switch_gate,
                            &moe.switch_up,
                            &self.scratch.moe_hidden,
                            seq_len,
                            top_k,
                        );
                        if seq_len < 8 {
                            batch.encode_linear_with_scratch(
                                &self.scratch.shared_mid,
                                seq_len,
                                &moe.shared_down,
                                None,
                                &self.scratch.shared_out,
                                dq_scratch,
                            );
                        }
                        batch.barrier();

                        // Fused MoE down projection + weighted top-k sum + sigmoid-gated shared expert add
                        // (+ in-place residual add into `hidden` on decode so next layer fuses RMSNorm!)
                        if seq_len == 1
                            && batch.try_encode_moe_q4_down_weighted_add_shared_res(
                                &self.scratch.moe_hidden,
                                &self.scratch.topk_ids,
                                &self.scratch.topk_weights,
                                &moe.switch_down,
                                &self.scratch.shared_out,
                                &self.scratch.shared_gate_f32,
                                &self.scratch.hidden,
                                top_k,
                            )
                        {
                            pending_residual = false;
                        } else {
                            batch.encode_moe_q4_down_weighted_add_shared(
                                &self.scratch.moe_hidden,
                                &self.scratch.topk_ids,
                                &self.scratch.topk_weights,
                                &moe.switch_down,
                                &self.scratch.shared_out,
                                &self.scratch.shared_gate_f32,
                                &self.scratch.proj_out,
                                seq_len,
                                top_k,
                            );
                            pending_residual = true;
                        }
                        batch.barrier();
                    }
                }
                MlpBranch::Dense(mlp) => {
                    if seq_len == 1
                        && batch.try_encode_qmv_swiglu(
                            &self.scratch.normed,
                            &mlp.gate_proj,
                            &mlp.up_proj,
                            &self.scratch.shared_mid,
                        )
                    {
                        batch.barrier();
                    } else {
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &mlp.gate_proj,
                            None,
                            &self.scratch.shared_mid,
                            dq_scratch,
                        );
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &mlp.up_proj,
                            None,
                            &self.scratch.shared_up,
                            dq_scratch,
                        );
                        batch.barrier();
                        batch.encode_swiglu_inplace(
                            &self.scratch.shared_mid,
                            &self.scratch.shared_up,
                            seq_len * self.config.intermediate_size,
                        );
                        batch.barrier();
                    }
                    batch.encode_linear_with_scratch(
                        &self.scratch.shared_mid,
                        seq_len,
                        &mlp.down_proj,
                        None,
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    pending_residual = true;
                    batch.barrier();
                }
            }
        }

        // 3 & 4. Final RMSNorm + LM Head: fused persistent RMSNorm + LM-Head + Argmax on decode!
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        if seq_len == 1
            && !pending_residual
            && run_gpu_argmax
            && batch.try_encode_qmv_lm_head_argmax_rms(
                &self.scratch.hidden,
                &self.final_norm,
                eps,
                head,
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                gpu_out_slot * 4,
            )
        {
            // Fused Final RMSNorm + LM-Head + Argmax wrote winning token directly!
        } else {
            if seq_len == 1 {
                if pending_residual {
                    batch.encode_rms_norm_residual(
                        &self.scratch.hidden,
                        &self.scratch.proj_out,
                        &self.final_norm,
                        &self.scratch.normed,
                        1,
                        h,
                        eps,
                    );
                } else {
                    batch.encode_rms_norm(
                        &self.scratch.hidden,
                        0,
                        &self.final_norm,
                        &self.scratch.normed,
                        1,
                        h,
                        eps,
                    );
                }
            } else {
                if pending_residual {
                    batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
                    batch.barrier();
                }
                let last_offset = (seq_len - 1) * h * 2;
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    last_offset,
                    &self.final_norm,
                    &self.scratch.normed,
                    1,
                    h,
                    eps,
                );
            }
            batch.barrier();

            if run_gpu_argmax
                && batch.try_encode_qmv_lm_head_argmax(
                    &self.scratch.normed,
                    head,
                    &self.scratch.argmax_vals,
                    &self.scratch.argmax_idxs,
                    &self.scratch.argmax_out,
                    gpu_out_slot * 4,
                )
            {
                // Fused LM-Head + Argmax wrote winning token directly into argmax_out[gpu_out_slot]!
            } else {
                batch.encode_linear_f32out(&self.scratch.normed, 1, head, None, &self.scratch.logits);

                if run_gpu_argmax {
                    batch.barrier();
                    batch.encode_argmax_at_offset(
                        &self.scratch.logits,
                        &self.scratch.argmax_vals,
                        &self.scratch.argmax_idxs,
                        &self.scratch.argmax_out,
                        gpu_out_slot * 4,
                        1,
                        self.config.vocab_size,
                    );
                }
            }
        }

        state.seq_len += seq_len;
        if pipelined {
            Ok(Some(batch.commit_pipelined()))
        } else {
            batch.commit_and_wait();
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &mut self,
        tokens: &[u32],
        position_ids: &[i32],
        vis_splice: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        state: &mut Qwen35MetalState,
        run_gpu_argmax: bool,
    ) -> Result<u32> {
        self.encode_and_submit(
            tokens,
            position_ids,
            vis_splice,
            state,
            run_gpu_argmax,
            None,
            0,
            false,
            false,
        )?;
        if run_gpu_argmax {
            Ok(self.scratch.argmax_out.as_u32_slice()[0])
        } else {
            Ok(0)
        }
    }

    /// Generates tokens for a text or multimodal (image + text) prompt on Metal GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[PreprocessedImage],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<(TimeInfo, f64)>
    where
        F: FnMut(u32),
    {
        self.generate_multimodal_controlled(
            prompt_tokens,
            images,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            None,
            |tok| {
                on_token(tok);
                true
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal_controlled<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[PreprocessedImage],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        logit_picker: Option<&mut dyn FnMut(&[f32]) -> Option<u32>>,
        on_token: F,
    ) -> Result<(TimeInfo, f64)>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidConfig("prompt_tokens cannot be empty".into()));
        }

        let t_total_start = Instant::now();

        // 1. Encode all images through the 27-layer Metal Vision Tower (counted in vision_ms)
        let t_vis = Instant::now();
        let mut image_grids = Vec::with_capacity(images.len());
        let mut vis_concat_f32: Vec<f32> = Vec::new();
        if !images.is_empty() {
            let vt = self.vision_tower.as_ref().ok_or_else(|| {
                ModelError::InvalidConfig("model does not have a vision_tower for image prompts".into())
            })?;
            for img in images {
                let vis_buf = vt.encode_image(&self.ctx, img)?;
                vis_concat_f32.extend(vis_buf.to_f32_vec_from_f16());
                image_grids.push(img.grid_thw);
            }
        }
        let vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

        let image_token_id = self.config.image_token_id.unwrap_or(248056);
        let dst_positions: Vec<u32> = prompt_tokens
            .iter()
            .enumerate()
            .filter_map(|(idx, &tok)| (tok == image_token_id).then_some(idx as u32))
            .collect();

        let vis_bufs = if !dst_positions.is_empty() {
            let expected_elems = dst_positions.len() * self.config.hidden_size;
            if vis_concat_f32.len() != expected_elems {
                return Err(ModelError::InvalidConfig(format!(
                    "image token count mismatch: {} tokens vs {} encoded visual embeddings",
                    dst_positions.len(),
                    vis_concat_f32.len() / self.config.hidden_size.max(1)
                )));
            }
            let v_emb = self.ctx.from_f16_of_f32_slice(&vis_concat_f32)?;
            let v_pos = self.ctx.from_u32_slice(&dst_positions)?;
            Some((v_emb, v_pos, dst_positions.len()))
        } else {
            None
        };

        let (position_ids, rope_delta) = compute_mrope_positions(prompt_tokens, &image_grids, &self.config);
        let max_seq = (prompt_tokens.len() + max_new_tokens + 16).min(self.config.max_position_embeddings);
        let mut state = self.create_state(max_seq)?;
        state.rope_delta = rope_delta;

        let (info, _) = self.generate_with_state(
            prompt_tokens,
            0,
            &position_ids,
            vis_bufs.as_ref().map(|(e, p, n)| (e, p, *n)),
            &mut state,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )?;
        let _ = t_total_start;
        Ok((info, vision_ms))
    }

    /// Generates tokens reusing an active [`Qwen35MetalState`] + exact-prefix LRU
    /// [`PrefixCache<Qwen35StateSnapshot>`] (Full Attention KV + Gated DeltaNet conv1d/SSM state).
    ///
    /// When `checkpoint_prefix_len` is provided (e.g. the token length of a shared system prompt),
    /// Qwen 3.5 checkpoints the hybrid KV + DeltaNet state at that boundary on the first miss so
    /// subsequent conversations sharing the same system prompt reuse it cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[PreprocessedImage],
        checkpoint_prefix_len: Option<usize>,
        working_state: &mut Option<Qwen35MetalState>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<Qwen35StateSnapshot>,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<(TimeInfo, f64)>
    where
        F: FnMut(u32),
    {
        self.generate_with_prefix_cache_controlled(
            prompt_tokens,
            images,
            checkpoint_prefix_len,
            working_state,
            working_tokens,
            prefix_cache,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            None,
            |tok| {
                on_token(tok);
                true
            },
        )
    }

    /// Controlled Qwen 3.5 generation with prefix caching, optional custom logit picker,
    /// and early-stop support (`on_token` returning `false` halts generation immediately).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache_controlled<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[PreprocessedImage],
        checkpoint_prefix_len: Option<usize>,
        working_state: &mut Option<Qwen35MetalState>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<Qwen35StateSnapshot>,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        logit_picker: Option<&mut dyn FnMut(&[f32]) -> Option<u32>>,
        on_token: F,
    ) -> Result<(TimeInfo, f64)>
    where
        F: FnMut(u32) -> bool,
    {
        if !images.is_empty() {
            return self.generate_multimodal_controlled(
                prompt_tokens,
                images,
                max_new_tokens,
                temperature,
                top_p,
                seed,
                eos_ids,
                logit_picker,
                on_token,
            );
        }
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidConfig("prompt_tokens cannot be empty".into()));
        }

        let needed = (prompt_tokens.len() + max_new_tokens + 16)
            .min(self.config.max_position_embeddings);
        let needs_alloc = working_state
            .as_ref()
            .is_none_or(|st| st.max_seq_len() < needed);
        if needs_alloc {
            if let Some(old_st) = working_state.as_ref()
                && !working_tokens.is_empty()
                && prefix_cache.is_enabled()
                && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), old_st.snapshot());
            }
            let cap = needed
                .max(4096)
                .next_power_of_two()
                .min(self.config.max_position_embeddings);
            *working_state = Some(self.create_state(cap)?);
            working_tokens.clear();
        }

        let state = working_state.as_mut().unwrap();
        // Recurrent DeltaNet state can ONLY be extended from an exact strict prefix!
        let live_exact = if prefix_cache.is_enabled()
            && !working_tokens.is_empty()
            && working_tokens.len() < prompt_tokens.len()
            && prompt_tokens.starts_with(working_tokens.as_slice())
        {
            working_tokens.len()
        } else {
            0
        };
        let cache_exact = if prefix_cache.is_enabled() {
            prefix_cache
                .lookup_exact_prefix(prompt_tokens)
                .map_or(0, |(_, l)| l)
        } else {
            0
        };

        let mut reuse_len = if live_exact > 0 && live_exact >= cache_exact {
            // Zero-copy live continuation!
            prefix_cache.record_hit(live_exact);
            live_exact
        } else if cache_exact > 0 {
            if !working_tokens.is_empty() && working_tokens.len() >= 16 {
                prefix_cache.insert(working_tokens.clone(), state.snapshot());
            }
            if let Some((snap, l)) = prefix_cache.lookup_exact_prefix(prompt_tokens) {
                state.restore(snap);
                prefix_cache.record_hit(l);
                l
            } else {
                state.reset();
                prefix_cache.record_miss();
                0
            }
        } else {
            if !working_tokens.is_empty() && prefix_cache.is_enabled() && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), state.snapshot());
            }
            state.reset();
            prefix_cache.record_miss();
            0
        };

        // Optional system-prompt checkpoint so future requests sharing the same system prompt
        // get an exact DeltaNet + KV hit even when the user question changes!
        let mut checkpoint_ms = 0.0f64;
        if let Some(cp_len) = checkpoint_prefix_len
            && prefix_cache.is_enabled()
            && cp_len >= 32
            && cp_len > reuse_len
            && cp_len < prompt_tokens.len()
            && !prefix_cache.contains_exact(&prompt_tokens[..cp_len])
        {
            let t_cp = Instant::now();
            let cp_slice = &prompt_tokens[reuse_len..cp_len];
            let cp_pos = build_text_mrope_positions(reuse_len, cp_slice.len());
            let _ = self.forward_step(cp_slice, &cp_pos, None, state, false)?;
            prefix_cache.insert(prompt_tokens[..cp_len].to_vec(), state.snapshot());
            checkpoint_ms = t_cp.elapsed().as_secs_f64() * 1000.0;
            reuse_len = cp_len;
        }

        let reported_cached = if checkpoint_ms > 0.0 {
            // Only count tokens that were already cached BEFORE this request
            reuse_len.saturating_sub(checkpoint_prefix_len.unwrap_or(0).saturating_sub(live_exact.max(cache_exact)))
        } else {
            reuse_len
        };

        let suffix_len = prompt_tokens.len() - reuse_len;
        let suffix_pos = build_text_mrope_positions(reuse_len, suffix_len);
        let (mut info, final_tokens) = self.generate_with_state(
            prompt_tokens,
            reuse_len,
            &suffix_pos,
            None,
            state,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )?;
        info.prompt_ms += checkpoint_ms;
        info.cached_tokens = reported_cached;
        let uncached = prompt_tokens.len().saturating_sub(reported_cached);
        if info.prompt_ms > 0.0 {
            info.prefill_tok_per_sec = uncached as f64 / (info.prompt_ms / 1000.0);
        }
        *working_tokens = final_tokens;
        Ok((info, 0.0))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_with_state<F>(
        &mut self,
        prompt_tokens: &[u32],
        cached_prefix_len: usize,
        suffix_position_ids: &[i32],
        vis_ref: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        state: &mut Qwen35MetalState,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        mut logit_picker: Option<&mut dyn FnMut(&[f32]) -> Option<u32>>,
        mut on_token: F,
    ) -> Result<(TimeInfo, Vec<u32>)>
    where
        F: FnMut(u32) -> bool,
    {
        let max_seq = state.max_seq_len();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let greedy = temperature <= 1e-6 && logit_picker.is_none();
        let suffix = &prompt_tokens[cached_prefix_len..];
        let mut state_tokens: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        state_tokens.extend_from_slice(prompt_tokens);

        // 2. Prompt prefill (uncached suffix only)
        let t_prefill = Instant::now();
        let raw_tok = self.forward_step(suffix, suffix_position_ids, vis_ref, state, greedy)?;
        let mut next_tok_opt = if greedy {
            Some(raw_tok)
        } else {
            let logits = &self.scratch.logits.as_f32_slice()[..self.config.vocab_size];
            if let Some(picker) = logit_picker.as_deref_mut() {
                picker(logits)
            } else {
                Some(sample_token(logits, temperature, top_p, &mut rng))
            }
        };
        let prompt_time_s = t_prefill.elapsed().as_secs_f64();

        let mut generated = 0usize;
        let t_decode = Instant::now();
        if greedy {
            let next_tok = next_tok_opt.unwrap();
            // Zero-bubble double-buffered async GPU pipelined decode!
            // `next_tok` is already resident in `scratch.argmax_out[0]` on GPU.
            if max_new_tokens > 0 && !eos_ids.contains(&next_tok) {
                let keep_going = on_token(next_tok);
                generated += 1;

                if keep_going && generated < max_new_tokens && state.seq_len < max_seq {
                    let pos = state.seq_len as i32 + state.rope_delta;
                    let dec_pos = [pos, pos, pos];
                    let mut cur_cmd = self.encode_and_submit(
                        &[],
                        &dec_pos,
                        None,
                        state,
                        true,
                        Some(0),
                        1,
                        true,
                        false,
                    )?;
                    state_tokens.push(next_tok);
                    let mut cur_out_slot = 1usize;

                    while let Some(cmd) = cur_cmd.take() {
                        let mut next_cmd = None;
                        let next_out_slot = 1 - cur_out_slot;
                        if generated + 1 < max_new_tokens && state.seq_len < max_seq {
                            let npos = state.seq_len as i32 + state.rope_delta;
                            let ndec_pos = [npos, npos, npos];
                            next_cmd = self.encode_and_submit(
                                &[],
                                &ndec_pos,
                                None,
                                state,
                                true,
                                Some(cur_out_slot),
                                next_out_slot,
                                true,
                                true,
                            )?;
                        }

                        cmd.wait();
                        let tok = self.scratch.argmax_out.as_u32_slice()[cur_out_slot];
                        if eos_ids.contains(&tok) {
                            if let Some(nc) = next_cmd {
                                nc.wait();
                                state_tokens.push(tok);
                            }
                            break;
                        }

                        let keep_going = on_token(tok);
                        generated += 1;
                        if !keep_going {
                            if let Some(nc) = next_cmd {
                                nc.wait();
                                state_tokens.push(tok);
                            }
                            break;
                        }

                        if next_cmd.is_some() {
                            state_tokens.push(tok);
                        }
                        cur_cmd = next_cmd;
                        cur_out_slot = next_out_slot;
                    }
                }
            }
        } else {
            while let Some(next_tok) = next_tok_opt {
                if generated >= max_new_tokens || eos_ids.contains(&next_tok) {
                    break;
                }
                let keep_going = on_token(next_tok);
                generated += 1;
                if !keep_going || generated >= max_new_tokens || state.seq_len >= max_seq {
                    break;
                }

                let pos = state.seq_len as i32 + state.rope_delta;
                let dec_pos = [pos, pos, pos];
                let _ = self.forward_step(&[next_tok], &dec_pos, None, state, false)?;
                state_tokens.push(next_tok);
                let logits = &self.scratch.logits.as_f32_slice()[..self.config.vocab_size];
                next_tok_opt = if let Some(picker) = logit_picker.as_deref_mut() {
                    picker(logits)
                } else {
                    Some(sample_token(logits, temperature, top_p, &mut rng))
                };
            }
        }

        debug_assert_eq!(state_tokens.len(), state.seq_len());

        let decode_s = t_decode.elapsed().as_secs_f64();
        let prompt_ms = prompt_time_s * 1000.0;
        let decode_ms = decode_s * 1000.0;
        let uncached = prompt_tokens.len().saturating_sub(cached_prefix_len);
        let prefill_tok_per_sec = if prompt_time_s > 0.0 {
            uncached as f64 / prompt_time_s
        } else {
            0.0
        };
        let decode_steps = generated.saturating_sub(1);
        let decode_tok_per_sec = if decode_s > 0.0 && decode_steps > 0 {
            decode_steps as f64 / decode_s
        } else {
            0.0
        };
        let bytes_per_step = self.active_weight_bytes as f64;
        let effective_bandwidth_gbps = if decode_s > 0.0 && decode_steps > 0 {
            (decode_steps as f64 * bytes_per_step) / (decode_s * 1e9)
        } else {
            0.0
        };

        Ok((
            TimeInfo {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: cached_prefix_len,
                prompt_ms,
                prefill_tok_per_sec,
                completion_tokens: generated,
                decode_ms,
                decode_tok_per_sec,
                effective_bandwidth_gbps,
                speculative_acceptance_rate: None,
                speculative_proposed: 0,
                speculative_accepted: 0,
            },
            state_tokens,
        ))
    }
}

fn build_text_mrope_positions(start_pos: usize, len: usize) -> Vec<i32> {
    let mut pos = Vec::with_capacity(3 * len);
    for _ in 0..3 {
        for i in 0..len {
            pos.push((start_pos + i) as i32);
        }
    }
    pos
}
