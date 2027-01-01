use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mllm_core::cpu_ops::{compute_rope_inv_freq, sample_token};
use mllm_core::metal::{
    InFlightCmd, MetalBuffer, MetalContext, MetalWeightMatrix, packed_q4_g64_row_bytes,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::prefix_cache::{
    PrefixCache, PrefixSnapshot, common_prefix_len, pack_kv_f16, unpack_kv_f16,
};
use crate::safetensors::SafetensorsStore;
use crate::transformer::TimeInfo;

struct PackedLayerDecode {
    qkv: MetalBuffer,
    qkv_bias: Option<MetalBuffer>,
    o: MetalBuffer,
    swiglu: MetalBuffer,
    down: MetalBuffer,
}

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
    packed: Option<PackedLayerDecode>,
}

enum MetalLayerKvQuant {
    Q8 {
        k_q: MetalBuffer,      // i8 [n_kv_heads, max_seq_len, head_dim]
        k_scales: MetalBuffer, // f16 [n_kv_heads, max_seq_len, head_dim/32]
        v_q: MetalBuffer,
        v_scales: MetalBuffer,
    },
    Q4 {
        k_q: MetalBuffer,      // u8 [n_kv_heads, max_seq_len, head_dim/2]
        k_scales: MetalBuffer, // f16 [n_kv_heads, max_seq_len, head_dim/32]
        k_biases: MetalBuffer, // f16 [n_kv_heads, max_seq_len, head_dim/32]
        v_q: MetalBuffer,
        v_scales: MetalBuffer,
        v_biases: MetalBuffer,
    },
}

struct MetalLayerKv {
    k: MetalBuffer, // F16 [n_kv_heads, max_seq_len, head_dim] (empty dummy when quant != F16)
    v: MetalBuffer, // F16 [n_kv_heads, max_seq_len, head_dim]
    quant: Option<MetalLayerKvQuant>,
}

pub struct MetalKvCache {
    layers: Vec<MetalLayerKv>,
    /// Shared single-layer F16 staging buffers used when `kv_quant != F16`.
    staging_k: Option<MetalBuffer>,
    staging_v: Option<MetalBuffer>,
    kv_quant: mllm_core::metal::KvQuantMode,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    seq_len: usize,
    total_bytes: usize,
}

impl MetalKvCache {
    pub fn new(
        ctx: &MetalContext,
        n_layers: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Self::new_with_quant(
            ctx,
            n_layers,
            n_kv_heads,
            max_seq_len,
            head_dim,
            mllm_core::metal::KvQuantMode::F16,
        )
    }

    pub fn new_with_quant(
        ctx: &MetalContext,
        n_layers: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        kv_quant: mllm_core::metal::KvQuantMode,
    ) -> Result<Self> {
        let effective_quant = if head_dim.is_multiple_of(32) && head_dim <= 512 {
            kv_quant
        } else {
            mllm_core::metal::KvQuantMode::F16
        };
        let elems_per_layer = n_kv_heads * max_seq_len * head_dim;
        let groups_per_layer = n_kv_heads * max_seq_len * (head_dim / 32).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        let mut total_bytes = 0usize;

        match effective_quant {
            mllm_core::metal::KvQuantMode::F16 => {
                for _ in 0..n_layers {
                    let k = ctx.alloc_f16(elems_per_layer)?;
                    let v = ctx.alloc_f16(elems_per_layer)?;
                    total_bytes += k.byte_len() + v.byte_len();
                    layers.push(MetalLayerKv { k, v, quant: None });
                }
                Ok(Self {
                    layers,
                    staging_k: None,
                    staging_v: None,
                    kv_quant: effective_quant,
                    n_kv_heads,
                    max_seq_len,
                    head_dim,
                    seq_len: 0,
                    total_bytes,
                })
            }
            mllm_core::metal::KvQuantMode::Q8 => {
                let staging_k = ctx.alloc_f16(elems_per_layer)?;
                let staging_v = ctx.alloc_f16(elems_per_layer)?;
                total_bytes += staging_k.byte_len() + staging_v.byte_len();
                for _ in 0..n_layers {
                    let k_q = ctx.alloc_bytes(elems_per_layer)?;
                    let k_scales = ctx.alloc_f16(groups_per_layer)?;
                    let v_q = ctx.alloc_bytes(elems_per_layer)?;
                    let v_scales = ctx.alloc_f16(groups_per_layer)?;
                    total_bytes += k_q.byte_len()
                        + k_scales.byte_len()
                        + v_q.byte_len()
                        + v_scales.byte_len();
                    layers.push(MetalLayerKv {
                        k: ctx.alloc_bytes(4)?,
                        v: ctx.alloc_bytes(4)?,
                        quant: Some(MetalLayerKvQuant::Q8 {
                            k_q,
                            k_scales,
                            v_q,
                            v_scales,
                        }),
                    });
                }
                Ok(Self {
                    layers,
                    staging_k: Some(staging_k),
                    staging_v: Some(staging_v),
                    kv_quant: effective_quant,
                    n_kv_heads,
                    max_seq_len,
                    head_dim,
                    seq_len: 0,
                    total_bytes,
                })
            }
            mllm_core::metal::KvQuantMode::Q4 => {
                let staging_k = ctx.alloc_f16(elems_per_layer)?;
                let staging_v = ctx.alloc_f16(elems_per_layer)?;
                total_bytes += staging_k.byte_len() + staging_v.byte_len();
                for _ in 0..n_layers {
                    let k_q = ctx.alloc_bytes(elems_per_layer / 2)?;
                    let k_scales = ctx.alloc_f16(groups_per_layer)?;
                    let k_biases = ctx.alloc_f16(groups_per_layer)?;
                    let v_q = ctx.alloc_bytes(elems_per_layer / 2)?;
                    let v_scales = ctx.alloc_f16(groups_per_layer)?;
                    let v_biases = ctx.alloc_f16(groups_per_layer)?;
                    total_bytes += k_q.byte_len()
                        + k_scales.byte_len()
                        + k_biases.byte_len()
                        + v_q.byte_len()
                        + v_scales.byte_len()
                        + v_biases.byte_len();
                    layers.push(MetalLayerKv {
                        k: ctx.alloc_bytes(4)?,
                        v: ctx.alloc_bytes(4)?,
                        quant: Some(MetalLayerKvQuant::Q4 {
                            k_q,
                            k_scales,
                            k_biases,
                            v_q,
                            v_scales,
                            v_biases,
                        }),
                    });
                }
                Ok(Self {
                    layers,
                    staging_k: Some(staging_k),
                    staging_v: Some(staging_v),
                    kv_quant: effective_quant,
                    n_kv_heads,
                    max_seq_len,
                    head_dim,
                    seq_len: 0,
                    total_bytes,
                })
            }
        }
    }

    #[inline]
    pub fn kv_quant(&self) -> mllm_core::metal::KvQuantMode {
        self.kv_quant
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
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

    /// Bytes read from KV cache per decode token at sequence length `pos`.
    pub fn bytes_per_decode_step(&self, pos: usize) -> usize {
        let f16_bytes = self.layers.len() * 2 * self.n_kv_heads * pos * self.head_dim * 2;
        match self.kv_quant {
            mllm_core::metal::KvQuantMode::F16 => f16_bytes,
            mllm_core::metal::KvQuantMode::Q8 => f16_bytes * 17 / 32,
            mllm_core::metal::KvQuantMode::Q4 => f16_bytes * 10 / 32,
        }
    }

    /// Captures a compact packed KV snapshot of the current `0..self.seq_len` prefix.
    /// Returns an empty snapshot when using quantized KV (`Q8`/`Q4`), as quantized
    /// caches are already compact in-place and reuse live KV prefixes directly.
    pub fn snapshot(&self) -> DenseKvSnapshot {
        if self.kv_quant != mllm_core::metal::KvQuantMode::F16 {
            return DenseKvSnapshot {
                layers: Vec::new(),
                seq_len: 0,
                n_kv_heads: self.n_kv_heads,
                head_dim: self.head_dim,
            };
        }
        let len = self.seq_len;
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let k = pack_kv_f16(
                l.k.as_u16_slice(),
                self.n_kv_heads,
                self.max_seq_len,
                self.head_dim,
                len,
            );
            let v = pack_kv_f16(
                l.v.as_u16_slice(),
                self.n_kv_heads,
                self.max_seq_len,
                self.head_dim,
                len,
            );
            layers.push((k, v));
        }
        DenseKvSnapshot {
            layers,
            seq_len: len,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
        }
    }

    /// Restores the first `copy_len` tokens from `snap` into this live Metal KV cache.
    pub fn restore_prefix(&mut self, snap: &DenseKvSnapshot, copy_len: usize) {
        if self.kv_quant != mllm_core::metal::KvQuantMode::F16 || snap.layers.is_empty() {
            self.seq_len = 0;
            return;
        }
        let copy_len = copy_len.min(snap.seq_len).min(self.max_seq_len);
        for (dst_layer, (src_k, src_v)) in self.layers.iter_mut().zip(snap.layers.iter()) {
            unpack_kv_f16(
                src_k,
                snap.seq_len,
                dst_layer.k.as_u16_slice_mut(),
                self.n_kv_heads,
                self.max_seq_len,
                self.head_dim,
                copy_len,
            );
            unpack_kv_f16(
                src_v,
                snap.seq_len,
                dst_layer.v.as_u16_slice_mut(),
                self.n_kv_heads,
                self.max_seq_len,
                self.head_dim,
                copy_len,
            );
        }
        self.seq_len = copy_len;
    }
}

/// Compact packed F16 KV snapshot for [`MetalTransformerModel`] prefix caching.
pub struct DenseKvSnapshot {
    layers: Vec<(Vec<u16>, Vec<u16>)>,
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl PrefixSnapshot for DenseKvSnapshot {
    fn byte_len(&self) -> usize {
        self.layers.len() * 2 * self.n_kv_heads * self.seq_len * self.head_dim * 2
    }

    fn write_snapshot(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        use crate::prefix_cache::{write_u16_slice, write_usize};
        write_usize(w, self.seq_len)?;
        write_usize(w, self.n_kv_heads)?;
        write_usize(w, self.head_dim)?;
        write_usize(w, self.layers.len())?;
        for (k, v) in &self.layers {
            write_u16_slice(w, k)?;
            write_u16_slice(w, v)?;
        }
        Ok(())
    }

    fn read_snapshot(data: &[u8]) -> std::io::Result<Self> {
        let mut r = crate::prefix_cache::BinReader::new(data);
        let seq_len = r.read_usize()?;
        let n_kv_heads = r.read_usize()?;
        let head_dim = r.read_usize()?;
        let n_layers = r.read_usize()?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let k = r.read_u16_vec()?;
            let v = r.read_u16_vec()?;
            layers.push((k, v));
        }
        Ok(Self {
            layers,
            seq_len,
            n_kv_heads,
            head_dim,
        })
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
    rope_cs: MetalBuffer, // 2 slots x (head_dim/2) float2s for double-buffered async decode
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,
    paged_positions: MetalBuffer,
    paged_slots: MetalBuffer,
    paged_ctx_lens: MetalBuffer,
    paged_block_tables: MetalBuffer,
    paged_bt_cap: usize,
    dequant_scratch: Option<MetalBuffer>,
}

impl MetalScratchPad {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, seq_cap: usize) -> Result<Self> {
        let cap = seq_cap.max(1);
        let logits_cap = 16usize; // supports speculative verification up to K=15 with zero realloc
        let paged_bt_cap = 2048usize; // e.g. 8 seqs x 256 blocks (4K ctx each) with zero realloc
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
            rope_cs: ctx.alloc_f32(2 * cfg.head_dim())?,
            argmax_vals: ctx.alloc_f32(logits_cap * 256)?,
            argmax_idxs: ctx.alloc_u32(logits_cap * 256)?,
            argmax_out: ctx.alloc_u32(logits_cap)?,
            paged_positions: ctx.alloc_u32(cap)?,
            paged_slots: ctx.alloc_u32(cap)?,
            paged_ctx_lens: ctx.alloc_u32(logits_cap)?,
            paged_block_tables: ctx.alloc_u32(paged_bt_cap)?,
            paged_bt_cap,
            dequant_scratch: None,
        })
    }

    fn ensure_paged_bt_capacity(&mut self, ctx: &MetalContext, elems: usize) -> Result<()> {
        if elems <= self.paged_bt_cap {
            return Ok(());
        }
        let cap = elems.next_power_of_two();
        self.paged_block_tables = ctx.alloc_u32(cap)?;
        self.paged_bt_cap = cap;
        Ok(())
    }

    fn ensure_dequant_scratch(&mut self, ctx: &MetalContext, _cfg: &ModelConfig) -> Result<()> {
        crate::metal_common::ensure_dequant_scratch(&mut self.dequant_scratch, ctx)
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
        self.paged_positions = ctx.alloc_u32(cap)?;
        self.paged_slots = ctx.alloc_u32(cap)?;
        self.capacity_seq = cap;
        Ok(())
    }
}

/// Describes a contiguous subset of transformer layers assigned to one Mac in a
/// pipeline-parallel cluster (`start_layer..end_layer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerShardSpec {
    pub start_layer: usize,
    pub end_layer: usize,
    pub has_embed: bool,
    pub has_head: bool,
}

impl LayerShardSpec {
    pub fn full(num_layers: usize) -> Self {
        Self {
            start_layer: 0,
            end_layer: num_layers,
            has_embed: true,
            has_head: true,
        }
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
    packed_lm_head: Option<MetalBuffer>,
    inv_freq: MetalBuffer,
    inv_freq_cpu: Vec<f32>,
    active_weight_bytes: usize,
    kv_quant: mllm_core::metal::KvQuantMode,
    scratch: MetalScratchPad,
}

impl MetalTransformerModel {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        Self::load_from_dir_sharded(model_dir, None)
    }

    /// Loads either the full model (`shard = None`) or a contiguous layer shard
    /// (`shard = Some(LayerShardSpec)`) for multi-Mac pipeline-parallel inference.
    pub fn load_from_dir_sharded(
        model_dir: &Path,
        shard: Option<LayerShardSpec>,
    ) -> Result<Self> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Self::load_from_gguf_sharded(model_dir, shard);
        }
        let config = ModelConfig::from_dir(model_dir)?;
        let spec = shard.unwrap_or_else(|| LayerShardSpec::full(config.num_hidden_layers));
        let store = SafetensorsStore::open_dir(model_dir)?;
        let mut shard_cache: HashMap<usize, MetalBuffer> = HashMap::new();
        let ctx = if shard.is_none() {
            MetalContext::new_with_prewarm(store.shards(), &mut shard_cache)?
        } else {
            MetalContext::new()?
        };
        Self::from_store_with_cache_sharded(ctx, config, &store, shard_cache, spec)
    }

    /// Loads a zero-copy `mmap` GGUF v2/v3 checkpoint (`Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F32`)
    /// directly onto Apple Silicon Metal unified memory.
    pub fn load_from_gguf(gguf_path: &Path) -> Result<Self> {
        Self::load_from_gguf_sharded(gguf_path, None)
    }

    fn load_from_gguf_sharded(gguf_path: &Path, shard: Option<LayerShardSpec>) -> Result<Self> {
        let store = crate::gguf::GgufStore::open(gguf_path)?;
        let config = store.to_model_config()?;
        let spec = shard.unwrap_or_else(|| LayerShardSpec::full(config.num_hidden_layers));
        if spec.start_layer > spec.end_layer || spec.end_layer > config.num_hidden_layers {
            return Err(ModelError::InvalidConfig(format!(
                "invalid layer shard {}..{} for {}-layer model",
                spec.start_layer, spec.end_layer, config.num_hidden_layers
            )));
        }
        let ctx = MetalContext::new()?;
        let mut shard_cache: HashMap<usize, MetalBuffer> = HashMap::new();

        let embed_tokens = store.bind_metal_weight(&ctx, "token_embd.weight", &mut shard_cache)?;
        let mut active_weight_bytes = 0usize;

        let mut layers = Vec::with_capacity(spec.end_layer - spec.start_layer);
        for i in spec.start_layer..spec.end_layer {
            let p = format!("blk.{i}");
            let input_layernorm = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.attn_norm.weight"))?)?;
            let q_proj = store.bind_metal_weight(&ctx, &format!("{p}.attn_q.weight"), &mut shard_cache)?;
            let k_proj = store.bind_metal_weight(&ctx, &format!("{p}.attn_k.weight"), &mut shard_cache)?;
            let v_proj = store.bind_metal_weight(&ctx, &format!("{p}.attn_v.weight"), &mut shard_cache)?;
            let o_proj = store.bind_metal_weight(&ctx, &format!("{p}.attn_output.weight"), &mut shard_cache)?;

            let load_opt = |name: String| -> Result<Option<MetalBuffer>> {
                if store.contains(&name) {
                    Ok(Some(ctx.from_f32_slice(&store.load_f32_vec(&name)?)?))
                } else {
                    Ok(None)
                }
            };
            let q_bias = load_opt(format!("{p}.attn_q.bias"))?;
            let k_bias = load_opt(format!("{p}.attn_k.bias"))?;
            let v_bias = load_opt(format!("{p}.attn_v.bias"))?;
            let o_bias = load_opt(format!("{p}.attn_output.bias"))?;
            let q_norm = load_opt(format!("{p}.attn_q_norm.weight"))?;
            let k_norm = load_opt(format!("{p}.attn_k_norm.weight"))?;

            let post_attention_layernorm = ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.ffn_norm.weight"))?)?;
            let gate_proj = store.bind_metal_weight(&ctx, &format!("{p}.ffn_gate.weight"), &mut shard_cache)?;
            let up_proj = store.bind_metal_weight(&ctx, &format!("{p}.ffn_up.weight"), &mut shard_cache)?;
            let down_proj = store.bind_metal_weight(&ctx, &format!("{p}.ffn_down.weight"), &mut shard_cache)?;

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
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                q_norm,
                k_norm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                packed: None,
            });
        }

        let final_norm = ctx.from_f32_slice(&store.load_f32_vec("output_norm.weight")?)?;
        let lm_head = if spec.has_head && !config.tie_word_embeddings && store.contains("output.weight") {
            let w = store.bind_metal_weight(&ctx, "output.weight", &mut shard_cache)?;
            active_weight_bytes += w.byte_len();
            Some(w)
        } else {
            if spec.has_head {
                active_weight_bytes += embed_tokens.byte_len();
            }
            None
        };

        let inv_freq_cpu = compute_rope_inv_freq(
            config.head_dim(),
            config.rope_theta,
            config.rope_scaling_spec().as_ref(),
        );
        let inv_freq = ctx.from_f32_slice(&inv_freq_cpu)?;
        let scratch = MetalScratchPad::new(&ctx, &config, 128)?;

        Ok(Self {
            ctx,
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            packed_lm_head: None,
            inv_freq,
            inv_freq_cpu,
            active_weight_bytes,
            kv_quant: mllm_core::metal::KvQuantMode::F16,
            scratch,
        })
    }

    pub fn from_store(
        ctx: MetalContext,
        config: ModelConfig,
        store: &SafetensorsStore,
    ) -> Result<Self> {
        let spec = LayerShardSpec::full(config.num_hidden_layers);
        Self::from_store_with_cache_sharded(ctx, config, store, HashMap::new(), spec)
    }

    fn from_store_with_cache_sharded(
        ctx: MetalContext,
        config: ModelConfig,
        store: &SafetensorsStore,
        mut shard_cache: HashMap<usize, MetalBuffer>,
        spec: LayerShardSpec,
    ) -> Result<Self> {
        if spec.start_layer > spec.end_layer || spec.end_layer > config.num_hidden_layers {
            return Err(ModelError::InvalidConfig(format!(
                "invalid layer shard {}..{} for {}-layer model",
                spec.start_layer, spec.end_layer, config.num_hidden_layers
            )));
        }
        let (default_bits, default_group) = config
            .quantization
            .as_ref()
            .map_or((4, 64), |q| (q.bits, q.group_size));

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim();
        let ff = config.intermediate_size;

        let embed_wm =
            store.load_weight_matrix("model.embed_tokens", h, default_bits, default_group)?;
        let embed_tokens = ctx.bind_weight_matrix(&embed_wm, &mut shard_cache)?;

        let mut layers = Vec::with_capacity(spec.end_layer - spec.start_layer);
        let mut active_weight_bytes = 0usize;

        for l in spec.start_layer..spec.end_layer {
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
                packed: None,
            });
        }

        let final_norm = ctx.from_f32_slice(&store.load_f32_vec("model.norm.weight")?)?;
        let lm_head = if spec.has_head && store.contains("lm_head.weight") {
            let wm = store.load_weight_matrix("lm_head", h, default_bits, default_group)?;
            let m_wm = ctx.bind_weight_matrix(&wm, &mut shard_cache)?;
            active_weight_bytes += m_wm.byte_len();
            Some(m_wm)
        } else {
            if spec.has_head {
                active_weight_bytes += embed_tokens.byte_len();
            }
            None
        };

        // One-time ~13ms GPU repack into single-stream row-packed decode arena for h == 2048 4-bit g=64 models
        // (e.g. Qwen2.5-3B: eliminates 6-buffer DRAM bank thrashing -> 265-287 GB/s on M5 Pro!).
        let kv_dim = config.num_kv_heads() * config.head_dim();
        let lm_ref = lm_head.as_ref().unwrap_or(&embed_tokens);
        let can_pack = spec.has_embed
            && spec.has_head
            && h == 2048
            && q_dim == 2048
            && ff.is_multiple_of(64)
            && kv_dim.is_multiple_of(2)
            && config.vocab_size.is_multiple_of(2)
            && lm_ref.is_packable_q4_g64_f16()
            && layers.iter().all(|l| {
                l.q_proj.is_packable_q4_g64_f16()
                    && l.k_proj.is_packable_q4_g64_f16()
                    && l.v_proj.is_packable_q4_g64_f16()
                    && l.o_proj.is_packable_q4_g64_f16()
                    && l.gate_proj.is_packable_q4_g64_f16()
                    && l.up_proj.is_packable_q4_g64_f16()
                    && l.down_proj.is_packable_q4_g64_f16()
            });

        let mut packed_lm_head = None;
        if can_pack {
            let align4k = |x: usize| (x + 4095) & !4095;
            let rb_h = packed_q4_g64_row_bytes(h);
            let rb_ff = packed_q4_g64_row_bytes(ff);
            let qkv_bytes = (q_dim + 2 * kv_dim) * rb_h;
            let o_bytes = h * rb_h;
            let swiglu_bytes = ff * (2 * rb_h);
            let down_bytes = h * rb_ff;
            let lm_bytes = config.vocab_size * rb_h;

            let per_layer_stride =
                align4k(qkv_bytes) + align4k(o_bytes) + align4k(swiglu_bytes) + align4k(down_bytes);
            let total_arena_bytes = layers.len() * per_layer_stride + align4k(lm_bytes);

            if (total_arena_bytes as u64) * 4 <= ctx.recommended_max_working_set_bytes() {
                let arena = ctx.alloc_bytes(total_arena_bytes)?;
                let batch = ctx.begin_batch()?;
                let mut cursor = 0usize;
                for layer in &mut layers {
                    let qkv_buf = arena.slice(cursor, qkv_bytes);
                    cursor += align4k(qkv_bytes);
                    let o_buf = arena.slice(cursor, o_bytes);
                    cursor += align4k(o_bytes);
                    let swiglu_buf = arena.slice(cursor, swiglu_bytes);
                    cursor += align4k(swiglu_bytes);
                    let down_buf = arena.slice(cursor, down_bytes);
                    cursor += align4k(down_bytes);

                    batch.encode_pack_q4_g64_row(&layer.q_proj, &qkv_buf, 0);
                    batch.encode_pack_q4_g64_row(&layer.k_proj, &qkv_buf, q_dim * rb_h);
                    batch.encode_pack_q4_g64_row(&layer.v_proj, &qkv_buf, (q_dim + kv_dim) * rb_h);
                    batch.encode_pack_q4_g64_row(&layer.o_proj, &o_buf, 0);
                    batch.encode_pack_q4_g64_swiglu(&layer.gate_proj, &layer.up_proj, &swiglu_buf);
                    batch.encode_pack_q4_g64_row(&layer.down_proj, &down_buf, 0);

                    let qkv_bias = if layer.q_bias.is_some()
                        || layer.k_bias.is_some()
                        || layer.v_bias.is_some()
                    {
                        let mut combined = vec![0.0f32; q_dim + 2 * kv_dim];
                        if let Some(qb) = &layer.q_bias {
                            combined[..q_dim].copy_from_slice(&qb.as_f32_slice()[..q_dim]);
                        }
                        if let Some(kb) = &layer.k_bias {
                            combined[q_dim..q_dim + kv_dim]
                                .copy_from_slice(&kb.as_f32_slice()[..kv_dim]);
                        }
                        if let Some(vb) = &layer.v_bias {
                            combined[q_dim + kv_dim..]
                                .copy_from_slice(&vb.as_f32_slice()[..kv_dim]);
                        }
                        Some(ctx.from_f32_slice(&combined)?)
                    } else {
                        None
                    };

                    layer.packed = Some(PackedLayerDecode {
                        qkv: qkv_buf,
                        qkv_bias,
                        o: o_buf,
                        swiglu: swiglu_buf,
                        down: down_buf,
                    });
                }
                let lm_buf = arena.slice(cursor, lm_bytes);
                batch.encode_pack_q4_g64_row(lm_ref, &lm_buf, 0);
                batch.commit_and_wait();
                packed_lm_head = Some(lm_buf);
            }
        }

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
            packed_lm_head,
            inv_freq,
            inv_freq_cpu,
            active_weight_bytes,
            kv_quant: mllm_core::metal::KvQuantMode::F16,
            scratch,
        })
    }

    pub fn device_name(&self) -> String {
        self.ctx.device_name()
    }

    pub fn recommended_max_working_set_gb(&self) -> f64 {
        crate::metal_common::recommended_max_working_set_gb(&self.ctx)
    }

    pub fn memory_budget(&self) -> mllm_core::MemoryBudgetSnapshot {
        self.ctx.memory_budget()
    }

    pub fn active_weight_bytes(&self) -> usize {
        self.active_weight_bytes
    }

    pub fn set_kv_quant(&mut self, mode: mllm_core::metal::KvQuantMode) {
        self.kv_quant = mode;
    }

    pub fn kv_quant(&self) -> mllm_core::metal::KvQuantMode {
        self.kv_quant
    }

    pub fn create_kv_cache(&self, max_seq_len: usize) -> Result<MetalKvCache> {
        MetalKvCache::new_with_quant(
            &self.ctx,
            self.layers.len(),
            self.config.num_kv_heads(),
            max_seq_len,
            self.config.head_dim(),
            self.kv_quant,
        )
    }

    pub fn num_loaded_layers(&self) -> usize {
        self.layers.len()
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
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx, &self.config)?;
        }
        let dq_scratch = if seq_len >= 16 {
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

        // Precompute RoPE (cos, sin) table ONCE per decode token on CPU (~0.3 us) into double-buffered slot,
        // eliminating 663,552 GPU cos/sin calls across 36 layers of Qwen2.5-3B!
        let rope_slot = gpu_out_slot & 1;
        let use_turbo_sdpa = seq_len == 1
            && head_dim == 128
            && n_heads <= 32
            && (n_heads / n_kv_heads) <= 8
            && start_pos + 1 >= 128;
        if use_turbo_sdpa {
            let half_d = head_dim / 2;
            let dst = &mut self.scratch.rope_cs.as_f32_slice_mut()[rope_slot * head_dim..(rope_slot + 1) * head_dim];
            let pos_f = start_pos as f32;
            for d in 0..half_d {
                let (s, c) = (pos_f * self.inv_freq_cpu[d]).sin_cos();
                dst[d * 2] = c;
                dst[d * 2 + 1] = s;
            }
        }

        let batch = if seq_len == 1 {
            self.ctx.begin_serial_batch_with_event(wait_prev_event)?
        } else {
            self.ctx.begin_batch_with_event(wait_prev_event)?
        };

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
        // `pending_residual` tracks whether `scratch.proj_out` still needs to be added into `scratch.hidden`.
        // During decode (`seq_len == 1`), `o_proj` & `down_proj` fuse `hidden += out` in-place,
        // and `QKV`, `SwiGLU`, & `LM-head` fuse RMSNorm directly into SRAM (-49/-73 barriers/token!).
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let mut pending_residual = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // Pre-Attention RMSNorm + Q, K, V projections
            if seq_len == 1 && !pending_residual && layer.packed.is_some() {
                let pk = layer.packed.as_ref().unwrap();
                batch.encode_qmv_packed_qkv_k2048_2r_rms(
                    &self.scratch.hidden,
                    &layer.input_layernorm,
                    &self.scratch.normed,
                    eps,
                    &pk.qkv,
                    pk.qkv_bias.as_ref(),
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    q_dim,
                    kv_dim,
                    kv_dim,
                );
            } else if seq_len == 1
                && !pending_residual
                && batch.try_encode_qmv_qkv_rms(
                    &self.scratch.hidden,
                    &layer.input_layernorm,
                    eps,
                    &layer.q_proj,
                    layer.q_bias.as_ref(),
                    &layer.k_proj,
                    layer.k_bias.as_ref(),
                    &layer.v_proj,
                    layer.v_bias.as_ref(),
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                )
            {
                // Fused RMSNorm + QKV ran in ONE dispatch!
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
                    && !(seq_len >= 128
                        && batch.try_encode_qmm_i8_qkv(
                            &self.scratch.normed,
                            seq_len,
                            &layer.q_proj,
                            layer.q_bias.as_ref(),
                            &layer.k_proj,
                            layer.k_bias.as_ref(),
                            &layer.v_proj,
                            layer.v_bias.as_ref(),
                            &self.scratch.q,
                            &self.scratch.k,
                            &self.scratch.v,
                            dq_scratch,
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
            }
            batch.barrier();

            // Optional Qwen 3 per-head QK-Norm
            let has_qk_norm = layer.q_norm.is_some() || layer.k_norm.is_some();
            let fused_qk_norm_rope = head_dim == 128 && layer.q_norm.is_some() && layer.k_norm.is_some();
            if has_qk_norm && !fused_qk_norm_rope {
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

            let kv_layer = &kv_cache.layers[l_idx];
            if let Some(ref kv_q) = kv_layer.quant {
                let st_k = kv_cache.staging_k.as_ref().unwrap();
                let st_v = kv_cache.staging_v.as_ref().unwrap();

                // Write new token(s) into single-layer F16 staging buffer (with QK-norm + RoPE)
                if fused_qk_norm_rope {
                    batch.encode_qk_norm_rope_kv_write_d128(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        layer.q_norm.as_ref().unwrap(),
                        layer.k_norm.as_ref().unwrap(),
                        st_k,
                        st_v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        start_pos,
                        seq_len,
                        max_seq_len,
                        eps,
                    );
                } else {
                    batch.encode_rope_qk_and_kv_write(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        st_k,
                        st_v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos,
                        seq_len,
                        max_seq_len,
                    );
                }
                batch.barrier();

                // Quantize newly written [start_pos..start_pos+seq_len] into compressed layer KV
                match kv_q {
                    MetalLayerKvQuant::Q8 {
                        k_q,
                        k_scales,
                        v_q,
                        v_scales,
                    } => {
                        batch.encode_kv_quantize_q8(
                            st_k, k_q, k_scales, n_kv_heads, max_seq_len, head_dim, start_pos, seq_len,
                        );
                        batch.encode_kv_quantize_q8(
                            st_v, v_q, v_scales, n_kv_heads, max_seq_len, head_dim, start_pos, seq_len,
                        );
                    }
                    MetalLayerKvQuant::Q4 {
                        k_q,
                        k_scales,
                        k_biases,
                        v_q,
                        v_scales,
                        v_biases,
                    } => {
                        batch.encode_kv_quantize_q4(
                            st_k, k_q, k_scales, k_biases, n_kv_heads, max_seq_len, head_dim, start_pos, seq_len,
                        );
                        batch.encode_kv_quantize_q4(
                            st_v, v_q, v_scales, v_biases, n_kv_heads, max_seq_len, head_dim, start_pos, seq_len,
                        );
                    }
                }
                batch.barrier();

                if seq_len == 1 {
                    // Direct fused quantized-KV decode SDPA (reads 1.88x / 3.20x fewer KV bytes!)
                    match kv_q {
                        MetalLayerKvQuant::Q8 {
                            k_q,
                            k_scales,
                            v_q,
                            v_scales,
                        } => {
                            batch.encode_sdpa_decode_kv_q8(
                                &self.scratch.q,
                                k_q,
                                k_scales,
                                v_q,
                                v_scales,
                                &self.scratch.attn_out,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                start_pos,
                                max_seq_len,
                            );
                        }
                        MetalLayerKvQuant::Q4 {
                            k_q,
                            k_scales,
                            k_biases,
                            v_q,
                            v_scales,
                            v_biases,
                        } => {
                            batch.encode_sdpa_decode_kv_q4(
                                &self.scratch.q,
                                k_q,
                                k_scales,
                                k_biases,
                                v_q,
                                v_scales,
                                v_biases,
                                &self.scratch.attn_out,
                                n_heads,
                                n_kv_heads,
                                head_dim,
                                start_pos,
                                max_seq_len,
                            );
                        }
                    }
                    batch.barrier();
                } else {
                    // Prefill chunk: dequantize prior history (0..start_pos) into staging if needed
                    if start_pos > 0 {
                        match kv_q {
                            MetalLayerKvQuant::Q8 {
                                k_q,
                                k_scales,
                                v_q,
                                v_scales,
                            } => {
                                batch.encode_kv_dequantize_q8(
                                    k_q, k_scales, st_k, n_kv_heads, max_seq_len, head_dim, 0, start_pos,
                                );
                                batch.encode_kv_dequantize_q8(
                                    v_q, v_scales, st_v, n_kv_heads, max_seq_len, head_dim, 0, start_pos,
                                );
                            }
                            MetalLayerKvQuant::Q4 {
                                k_q,
                                k_scales,
                                k_biases,
                                v_q,
                                v_scales,
                                v_biases,
                            } => {
                                batch.encode_kv_dequantize_q4(
                                    k_q, k_scales, k_biases, st_k, n_kv_heads, max_seq_len, head_dim, 0, start_pos,
                                );
                                batch.encode_kv_dequantize_q4(
                                    v_q, v_scales, v_biases, st_v, n_kv_heads, max_seq_len, head_dim, 0, start_pos,
                                );
                            }
                        }
                        batch.barrier();
                    }
                    batch.encode_sdpa_causal(
                        &self.scratch.q,
                        st_k,
                        st_v,
                        &self.scratch.attn_out,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos,
                        seq_len,
                        max_seq_len,
                    );
                    batch.barrier();
                }
            } else if use_turbo_sdpa && !has_qk_norm {
                batch.encode_sdpa_gqa_turbo_split(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.scratch.rope_cs,
                    rope_slot * head_dim * 4,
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
                batch.barrier();
            } else if seq_len == 1
                && !has_qk_norm
                && head_dim == 128
                && (n_heads / n_kv_heads) <= 8
                && start_pos + 1 >= 128
            {
                batch.encode_sdpa_decode_gqa_rope_split(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.inv_freq,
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
                batch.barrier();
            } else if seq_len == 1
                && !has_qk_norm
                && start_pos < 1024
                && head_dim <= 128
                && head_dim.is_multiple_of(4)
            {
                batch.encode_sdpa_decode_1pass_rope(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.inv_freq,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    start_pos,
                    max_seq_len,
                );
                batch.barrier();
            } else if seq_len == 1
                && fused_qk_norm_rope
                && start_pos < 1024
            {
                batch.encode_sdpa_decode_1pass_qk_norm_rope_d128(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    layer.q_norm.as_ref().unwrap(),
                    layer.k_norm.as_ref().unwrap(),
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.inv_freq,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    start_pos,
                    max_seq_len,
                    eps,
                );
                batch.barrier();
            } else {
                // Fused QK-Norm + RoPE + KV Write (Qwen3 d=128) OR Fused RoPE(Q) + RoPE(K) + F16 KV Cache Write!
                if fused_qk_norm_rope {
                    batch.encode_qk_norm_rope_kv_write_d128(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        layer.q_norm.as_ref().unwrap(),
                        layer.k_norm.as_ref().unwrap(),
                        &kv_layer.k,
                        &kv_layer.v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        start_pos,
                        seq_len,
                        max_seq_len,
                        eps,
                    );
                } else {
                    batch.encode_rope_qk_and_kv_write(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        &kv_layer.k,
                        &kv_layer.v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos,
                        seq_len,
                        max_seq_len,
                    );
                }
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
            }

            // Attention output projection (fused in-place residual add into `hidden` on decode!)
            if seq_len == 1 && layer.packed.is_some() {
                let pk = layer.packed.as_ref().unwrap();
                batch.encode_qmv_packed_k2048_2r_res(
                    &self.scratch.attn_out,
                    &pk.o,
                    layer.o_bias.as_ref(),
                    &self.scratch.hidden,
                    h,
                );
                pending_residual = false;
            } else if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.attn_out,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.attn_out,
                    seq_len,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();

            // Pre-MLP RMSNorm + SwiGLU MLP
            if seq_len == 1 && !pending_residual && layer.packed.is_some() {
                let pk = layer.packed.as_ref().unwrap();
                batch.encode_qmv_packed_swiglu_k2048_rms(
                    &self.scratch.hidden,
                    &layer.post_attention_layernorm,
                    &self.scratch.normed,
                    eps,
                    &pk.swiglu,
                    &self.scratch.gate,
                    self.config.intermediate_size,
                );
                batch.barrier();
            } else if seq_len == 1
                && !pending_residual
                && batch.try_encode_qmv_swiglu_rms(
                    &self.scratch.hidden,
                    &layer.post_attention_layernorm,
                    eps,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &self.scratch.gate,
                )
            {
                batch.barrier();
            } else {
                if pending_residual {
                    batch.encode_rms_norm_residual(
                        &self.scratch.hidden,
                        &self.scratch.proj_out,
                        &layer.post_attention_layernorm,
                        &self.scratch.normed,
                        seq_len,
                        h,
                        eps,
                    );
                } else {
                    batch.encode_rms_norm(
                        &self.scratch.hidden,
                        0,
                        &layer.post_attention_layernorm,
                        &self.scratch.normed,
                        seq_len,
                        h,
                        eps,
                    );
                }
                batch.barrier();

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
                    // Fused One-Shot INT8 gate+up (1 shared quant_x + overlapped/concurrent strips) or fallback
                    if !(seq_len >= 128
                        && batch.try_encode_qmm_i8_pair(
                            &self.scratch.normed,
                            seq_len,
                            &layer.gate_proj,
                            &self.scratch.gate,
                            &layer.up_proj,
                            &self.scratch.up,
                            dq_scratch,
                        ))
                    {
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
                    }
                    batch.barrier();

                    batch.encode_swiglu_inplace(
                        &self.scratch.gate,
                        &self.scratch.up,
                        seq_len * self.config.intermediate_size,
                    );
                    batch.barrier();
                }
            }

            // Down projection (fused in-place residual add into `hidden` on decode!)
            if seq_len == 1 && layer.packed.is_some() {
                let pk = layer.packed.as_ref().unwrap();
                batch.encode_qmv_packed_1r_u4_res(
                    &self.scratch.gate,
                    &pk.down,
                    None,
                    &self.scratch.hidden,
                    h,
                    self.config.intermediate_size,
                );
                pending_residual = false;
            } else if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.gate,
                    &layer.down_proj,
                    None,
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.gate,
                    seq_len,
                    &layer.down_proj,
                    None,
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();
        }

        // 3 & 4. Final RMSNorm + LM Head: fused single-stage persistent RMSNorm + LM-Head + Argmax on decode!
        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        if seq_len == 1
            && !pending_residual
            && run_gpu_argmax
            && logits_rows == 1
            && self.packed_lm_head.is_some()
        {
            batch.encode_qmv_packed_argmax_k2048_2r_rms(
                &self.scratch.hidden,
                &self.final_norm,
                eps,
                self.packed_lm_head.as_ref().unwrap(),
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                gpu_out_slot * 4,
                self.config.vocab_size,
            );
        } else if seq_len == 1
            && !pending_residual
            && run_gpu_argmax
            && logits_rows == 1
            && batch.try_encode_qmv_lm_head_argmax_rms(
                &self.scratch.hidden,
                &self.final_norm,
                eps,
                lm_weight,
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                gpu_out_slot * 4,
            )
        {
            // Fused Final RMSNorm + LM-Head + Argmax already wrote winning token ID!
        } else {
            if all_logits || seq_len == 1 {
                if pending_residual {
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
                    batch.encode_rms_norm(
                        &self.scratch.hidden,
                        0,
                        &self.final_norm,
                        &self.scratch.normed,
                        seq_len,
                        h,
                        eps,
                    );
                }
            } else {
                if pending_residual {
                    batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
                    batch.barrier();
                }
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

            if run_gpu_argmax
                && logits_rows == 1
                && batch.try_encode_qmv_lm_head_argmax(
                    &self.scratch.normed,
                    lm_weight,
                    &self.scratch.argmax_vals,
                    &self.scratch.argmax_idxs,
                    &self.scratch.argmax_out,
                    gpu_out_slot * 4,
                )
            {
                // Fused LM-Head + Argmax already wrote winning token ID into argmax_out[gpu_out_slot]!
            } else {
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
            }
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
        let (info, _) = self.generate_with_kv_cache(
            prompt_tokens,
            0,
            &mut kv_cache,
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
        )?;
        Ok(info)
    }

    /// Generates tokens reusing an active Metal KV cache + LRU [`PrefixCache<DenseKvSnapshot>`].
    /// On linear multi-turn conversations this reuses the live GPU KV cache with **zero bytes copied**!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache<F>(
        &mut self,
        prompt_tokens: &[u32],
        working_kv: &mut Option<MetalKvCache>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<DenseKvSnapshot>,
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
        self.generate_with_prefix_cache_controlled(
            prompt_tokens,
            working_kv,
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

    /// Controlled generation with prefix caching, optional custom logit picker (e.g. constrained JSON),
    /// and early-stop support (`on_token` returns `false` to halt generation immediately).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache_controlled<F>(
        &mut self,
        prompt_tokens: &[u32],
        working_kv: &mut Option<MetalKvCache>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<DenseKvSnapshot>,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        logit_picker: Option<&mut dyn FnMut(&[f32]) -> Option<u32>>,
        on_token: F,
    ) -> Result<TimeInfo>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidConfig("prompt_tokens cannot be empty".into()));
        }
        let needed = (prompt_tokens.len() + max_new_tokens + 16)
            .min(self.config.max_position_embeddings);
        let needs_alloc = working_kv
            .as_ref()
            .is_none_or(|kv| kv.max_seq_len() < needed);
        if needs_alloc {
            if let Some(old_kv) = working_kv.as_ref()
                && !working_tokens.is_empty()
                && prefix_cache.is_enabled()
                && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), old_kv.snapshot());
            }
            let cap = needed
                .max(4096)
                .next_power_of_two()
                .min(self.config.max_position_embeddings);
            *working_kv = Some(self.create_kv_cache(cap)?);
            working_tokens.clear();
        }

        let kv = working_kv.as_mut().unwrap();
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        let live_lcp = if prefix_cache.is_enabled() {
            common_prefix_len(working_tokens, prompt_tokens).min(max_reuse)
        } else {
            0
        };

        // Check LRU snapshot cache in case a different session has a longer match than live state.
        let cache_lcp = if prefix_cache.is_enabled() {
            prefix_cache
                .lookup_truncatable(prompt_tokens)
                .map_or(0, |(_, l)| l)
        } else {
            0
        };

        let reuse_len = if live_lcp > 0 && live_lcp >= cache_lcp {
            if live_lcp < working_tokens.len() && working_tokens.len() >= 16 {
                prefix_cache.insert(working_tokens.clone(), kv.snapshot());
            }
            kv.truncate(live_lcp);
            prefix_cache.record_hit(live_lcp);
            live_lcp
        } else if cache_lcp > 0 {
            let outgoing =
                (working_tokens.len() >= 16).then(|| (working_tokens.clone(), kv.snapshot()));
            if let Some(l) =
                prefix_cache.restore_truncatable(prompt_tokens, outgoing, |snapshot, len| {
                    kv.restore_prefix(snapshot, len)
                })
            {
                prefix_cache.record_hit(l);
                l
            } else {
                kv.reset();
                prefix_cache.record_miss();
                0
            }
        } else {
            if !working_tokens.is_empty() && prefix_cache.is_enabled() && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), kv.snapshot());
            }
            kv.reset();
            prefix_cache.record_miss();
            0
        };

        let (info, final_tokens) = self.generate_with_kv_cache(
            prompt_tokens,
            reuse_len,
            kv,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )?;
        *working_tokens = final_tokens;
        Ok(info)
    }

    /// Generates tokens while reusing a caller-owned live [`MetalKvCache`] and its
    /// corresponding `cached_tokens` history (used by interactive multi-turn `mllm chat`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_tokens_with_kv_state<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        kv_cache: &mut MetalKvCache,
        cached_tokens: &[u32],
        logit_picker: Option<&mut dyn FnMut(&[f32]) -> Option<u32>>,
        on_token: F,
    ) -> Result<(TimeInfo, Vec<u32>)>
    where
        F: FnMut(u32) -> bool,
    {
        let common = common_prefix_len(cached_tokens, prompt_tokens)
            .min(kv_cache.seq_len())
            .min(prompt_tokens.len().saturating_sub(1));
        kv_cache.truncate(common);
        self.generate_with_kv_cache(
            prompt_tokens,
            common,
            kv_cache,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_with_kv_cache<F>(
        &mut self,
        prompt_tokens: &[u32],
        cached_prefix_len: usize,
        kv_cache: &mut MetalKvCache,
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
        let max_seq = kv_cache.max_seq_len();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let greedy = temperature <= 0.0 && logit_picker.is_none();
        let suffix = &prompt_tokens[cached_prefix_len..];
        let mut state_tokens: Vec<u32> = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        state_tokens.extend_from_slice(prompt_tokens);

        // Prefill only the uncached prompt suffix!
        let t_prefill = Instant::now();
        let first_tok_opt = if greedy {
            Some(self.forward_greedy(suffix, kv_cache)?)
        } else {
            let logits = self.forward(suffix, kv_cache)?;
            if let Some(picker) = logit_picker.as_deref_mut() {
                picker(logits)
            } else {
                Some(sample_token(logits, temperature, top_p, &mut rng))
            }
        };
        let prompt_sec = t_prefill.elapsed().as_secs_f64();

        let mut generated = 0usize;
        let mut total_decode_bytes = 0usize;
        let t_decode = Instant::now();

        if greedy {
            let first_tok = first_tok_opt.unwrap();
            // Zero-bubble double-buffered async GPU pipelined decode!
            // `first_tok` is already resident in `scratch.argmax_out[0]` on GPU.
            if max_new_tokens > 0 && !eos_ids.contains(&first_tok) {
                let keep_going = on_token(first_tok);
                generated += 1;

                if keep_going && generated < max_new_tokens && kv_cache.seq_len() < max_seq {
                    // Launch step 1 asynchronously: reads argmax_out[0] (`first_tok`), writes argmax_out[1]
                    total_decode_bytes += self.active_weight_bytes
                        + kv_cache.bytes_per_decode_step(kv_cache.seq_len());
                    let (_, mut cur_cmd) = self.encode_and_submit(
                        &[],
                        Some(0),
                        1,
                        kv_cache,
                        false,
                        true,
                        true,
                        false,
                    )?;
                    state_tokens.push(first_tok);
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
                                kv_cache,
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
                            total_decode_bytes += self.active_weight_bytes
                                + kv_cache.bytes_per_decode_step(kv_cache.seq_len().saturating_sub(1));
                        }
                        cur_cmd = next_cmd;
                        cur_out_slot = next_out_slot;
                    }
                }
            }
        } else {
            let mut next_tok_opt = first_tok_opt;
            while let Some(next_tok) = next_tok_opt {
                if generated >= max_new_tokens || eos_ids.contains(&next_tok) {
                    break;
                }
                let keep_going = on_token(next_tok);
                generated += 1;

                if !keep_going || generated >= max_new_tokens || kv_cache.seq_len() >= max_seq {
                    break;
                }

                total_decode_bytes +=
                    self.active_weight_bytes + kv_cache.bytes_per_decode_step(kv_cache.seq_len());
                let logits = self.forward(&[next_tok], kv_cache)?;
                state_tokens.push(next_tok);
                next_tok_opt = if let Some(picker) = logit_picker.as_deref_mut() {
                    picker(logits)
                } else {
                    Some(sample_token(logits, temperature, top_p, &mut rng))
                };
            }
        }

        debug_assert_eq!(state_tokens.len(), kv_cache.seq_len());

        let decode_sec = t_decode.elapsed().as_secs_f64();
        let decode_steps = generated.saturating_sub(1);

        let uncached_tokens = prompt_tokens.len().saturating_sub(cached_prefix_len);
        let prefill_tok_per_sec = if prompt_sec > 0.0 {
            uncached_tokens as f64 / prompt_sec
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

        Ok((
            TimeInfo {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens: cached_prefix_len,
                prompt_ms: prompt_sec * 1000.0,
                prefill_tok_per_sec,
                completion_tokens: generated,
                decode_ms: decode_sec * 1000.0,
                decode_tok_per_sec,
                effective_bandwidth_gbps,
                speculative_acceptance_rate: None,
                speculative_proposed: 0,
                speculative_accepted: 0,
            },
            state_tokens,
        ))
    }

    /// Allocates a unified Metal Paged KV Pool with a shared Radix Prefix Tree for continuous batching.
    pub fn create_paged_kv_pool(&self, budget_bytes: usize) -> Result<MetalPagedKvPool> {
        MetalPagedKvPool::with_budget(
            &self.ctx,
            self.config.num_hidden_layers,
            self.config.num_kv_heads(),
            self.config.head_dim(),
            budget_bytes,
        )
    }

    /// Shared transformer layer loop for both paged prefill (`is_prefill = true`) and
    /// continuous-batching paged decode (`is_prefill = false`). When `seq_len == 1`, automatically
    /// uses fused QKV, SwiGLU, and in-place residual-add decode kernels!
    #[allow(clippy::too_many_arguments)]
    fn encode_paged_layers(
        &self,
        batch: &mllm_core::metal::MetalBatch<'_>,
        seq_len: usize,
        is_prefill: bool,
        prefill_start_pos: usize,
        max_blocks_per_seq: usize,
        pool: &MetalPagedKvPool,
        dq_scratch: Option<&MetalBuffer>,
    ) -> bool {
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        let mut pending_residual = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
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

            let kv_layer = &pool.layers[l_idx];
            batch.encode_paged_rope_qk_and_kv_write(
                &self.scratch.q,
                &self.scratch.k,
                &self.scratch.v,
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                &kv_layer.k,
                &kv_layer.v,
                &self.inv_freq,
                &self.scratch.paged_positions,
                &self.scratch.paged_slots,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len,
                eps,
            );
            batch.barrier();

            if is_prefill {
                batch.encode_sdpa_prefill_paged_causal(
                    &self.scratch.q,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.scratch.paged_block_tables,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    seq_len,
                    prefill_start_pos,
                );
            } else {
                batch.encode_sdpa_decode_paged_batch(
                    &self.scratch.q,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.scratch.paged_block_tables,
                    &self.scratch.paged_ctx_lens,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    seq_len,
                    max_blocks_per_seq,
                );
            }
            batch.barrier();

            if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.attn_out,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.attn_out,
                    seq_len,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();

            if pending_residual {
                batch.encode_rms_norm_residual(
                    &self.scratch.hidden,
                    &self.scratch.proj_out,
                    &layer.post_attention_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            } else {
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    0,
                    &layer.post_attention_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            }
            batch.barrier();

            if !(seq_len == 1
                && batch.try_encode_qmv_swiglu(
                    &self.scratch.normed,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &self.scratch.gate,
                ))
            {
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
            }
            batch.barrier();

            if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.gate,
                    &layer.down_proj,
                    None,
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.gate,
                    seq_len,
                    &layer.down_proj,
                    None,
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();
        }
        pending_residual
    }

    /// Prefills `tokens` of a single sequence starting at `start_pos` into `pool` using `block_table`,
    /// returning the final token's FP32 logits (`vocab_size`).
    pub fn forward_prefill_paged(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        block_table: &[u32],
        pool: &MetalPagedKvPool,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig(
                "forward_prefill_paged requires at least 1 token".to_owned(),
            ));
        }
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let vocab = self.config.vocab_size;

        self.scratch
            .ensure_paged_bt_capacity(&self.ctx, block_table.len())?;
        self.scratch.paged_block_tables.as_u32_slice_mut()[..block_table.len()]
            .copy_from_slice(block_table);

        let chunk_size = 512usize;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + chunk_size).min(tokens.len());
            let chunk = &tokens[offset..end];
            let seq_len = chunk.len();
            let chunk_start = start_pos + offset;
            let is_last = end == tokens.len();

            self.scratch
                .ensure_capacity(&self.ctx, &self.config, seq_len)?;
            if is_last {
                self.scratch
                    .ensure_logits_capacity(&self.ctx, &self.config, 1)?;
            }
            if seq_len >= 16 {
                self.scratch
                    .ensure_dequant_scratch(&self.ctx, &self.config)?;
            }
            let dq_scratch = if seq_len >= 16 {
                self.scratch.dequant_scratch.as_ref()
            } else {
                None
            };

            self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(chunk);
            {
                let pos_dst = self.scratch.paged_positions.as_u32_slice_mut();
                let slot_dst = self.scratch.paged_slots.as_u32_slice_mut();
                for i in 0..seq_len {
                    let p = chunk_start + i;
                    pos_dst[i] = p as u32;
                    slot_dst[i] = block_table[p / KV_BLOCK_SIZE] * (KV_BLOCK_SIZE as u32)
                        + (p % KV_BLOCK_SIZE) as u32;
                }
            }

            let batch = self.ctx.begin_batch()?;
            batch.encode_embedding(
                &self.embed_tokens,
                &self.scratch.token_ids,
                seq_len,
                &self.scratch.hidden,
            );
            batch.barrier();

            let pending_residual = self.encode_paged_layers(
                &batch,
                seq_len,
                true,
                chunk_start,
                0,
                pool,
                dq_scratch,
            );

            if is_last {
                if pending_residual {
                    batch.encode_add_inplace(
                        &self.scratch.hidden,
                        &self.scratch.proj_out,
                        seq_len * h,
                    );
                    batch.barrier();
                }
                let last_byte_off = (seq_len - 1) * h * 2;
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    last_byte_off,
                    &self.final_norm,
                    &self.scratch.normed,
                    1,
                    h,
                    eps,
                );
                batch.barrier();

                let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
                batch.encode_linear_f32out(
                    &self.scratch.normed,
                    1,
                    lm_weight,
                    None,
                    &self.scratch.logits,
                );
            }
            batch.commit_and_wait();
            offset = end;
        }

        Ok(self.scratch.logits.as_f32_slice()[..vocab].to_vec())
    }

    /// Fast single-sequence (`B == 1`) greedy paged decode step using fused QKV, SwiGLU,
    /// in-place residual add, and GPU LM-head argmax (zero 600 KB FP32 logits copy!).
    pub fn forward_decode_single_paged_argmax(
        &mut self,
        token_id: u32,
        pos: usize,
        block_table: &[u32],
        pool: &MetalPagedKvPool,
    ) -> Result<u32> {
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;

        self.scratch.ensure_capacity(&self.ctx, &self.config, 1)?;
        self.scratch
            .ensure_paged_bt_capacity(&self.ctx, block_table.len())?;

        self.scratch.token_ids.as_u32_slice_mut()[0] = token_id;
        self.scratch.paged_positions.as_u32_slice_mut()[0] = pos as u32;
        self.scratch.paged_slots.as_u32_slice_mut()[0] =
            block_table[pos / KV_BLOCK_SIZE] * (KV_BLOCK_SIZE as u32) + (pos % KV_BLOCK_SIZE) as u32;
        self.scratch.paged_ctx_lens.as_u32_slice_mut()[0] = (pos + 1) as u32;
        self.scratch.paged_block_tables.as_u32_slice_mut()[..block_table.len()]
            .copy_from_slice(block_table);

        let batch = self.ctx.begin_serial_batch_with_event(false)?;
        batch.encode_embedding(
            &self.embed_tokens,
            &self.scratch.token_ids,
            1,
            &self.scratch.hidden,
        );
        batch.barrier();

        let pending_residual =
            self.encode_paged_layers(&batch, 1, false, 0, block_table.len(), pool, None);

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
        batch.barrier();

        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        if !batch.try_encode_qmv_lm_head_argmax(
            &self.scratch.normed,
            lm_weight,
            &self.scratch.argmax_vals,
            &self.scratch.argmax_idxs,
            &self.scratch.argmax_out,
            0,
        ) {
            batch.encode_linear_f32out(
                &self.scratch.normed,
                1,
                lm_weight,
                None,
                &self.scratch.logits,
            );
            batch.barrier();
            batch.encode_argmax_at_offset(
                &self.scratch.logits,
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                0,
                1,
                self.config.vocab_size,
            );
        }
        batch.commit_and_wait();
        Ok(self.scratch.argmax_out.as_u32_slice()[0])
    }

    /// Runs 1 continuous-batching decode step across `B = token_ids.len()` active sequences
    /// in a single Metal command buffer, reading model weights ONCE across all `B` sequences
    /// with zero per-step Metal buffer allocations.
    pub fn forward_decode_batch_paged(
        &mut self,
        token_ids: &[u32],
        positions: &[usize],
        block_tables: &[&[u32]],
        pool: &MetalPagedKvPool,
    ) -> Result<Vec<Vec<f32>>> {
        let batch_size = token_ids.len();
        if batch_size == 0
            || positions.len() != batch_size
            || block_tables.len() != batch_size
        {
            return Err(ModelError::InvalidConfig(
                "forward_decode_batch_paged: mismatched batch inputs".to_owned(),
            ));
        }

        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let vocab = self.config.vocab_size;
        let max_blocks = block_tables.iter().map(|bt| bt.len()).max().unwrap_or(1).max(1);

        self.scratch
            .ensure_capacity(&self.ctx, &self.config, batch_size)?;
        self.scratch
            .ensure_logits_capacity(&self.ctx, &self.config, batch_size)?;
        self.scratch
            .ensure_paged_bt_capacity(&self.ctx, batch_size * max_blocks)?;

        self.scratch.token_ids.as_u32_slice_mut()[..batch_size].copy_from_slice(token_ids);
        {
            let pos_dst = self.scratch.paged_positions.as_u32_slice_mut();
            let slot_dst = self.scratch.paged_slots.as_u32_slice_mut();
            let ctx_dst = self.scratch.paged_ctx_lens.as_u32_slice_mut();
            let bt_dst = self.scratch.paged_block_tables.as_u32_slice_mut();
            for i in 0..batch_size {
                let p = positions[i];
                pos_dst[i] = p as u32;
                ctx_dst[i] = (p + 1) as u32;
                let bt = block_tables[i];
                bt_dst[i * max_blocks..i * max_blocks + bt.len()].copy_from_slice(bt);
                slot_dst[i] =
                    bt[p / KV_BLOCK_SIZE] * (KV_BLOCK_SIZE as u32) + (p % KV_BLOCK_SIZE) as u32;
            }
        }

        let batch = if batch_size == 1 {
            self.ctx.begin_serial_batch_with_event(false)?
        } else {
            self.ctx.begin_batch()?
        };
        batch.encode_embedding(
            &self.embed_tokens,
            &self.scratch.token_ids,
            batch_size,
            &self.scratch.hidden,
        );
        batch.barrier();

        let pending_residual =
            self.encode_paged_layers(&batch, batch_size, false, 0, max_blocks, pool, None);

        if pending_residual {
            batch.encode_rms_norm_residual(
                &self.scratch.hidden,
                &self.scratch.proj_out,
                &self.final_norm,
                &self.scratch.normed,
                batch_size,
                h,
                eps,
            );
        } else {
            batch.encode_rms_norm(
                &self.scratch.hidden,
                0,
                &self.final_norm,
                &self.scratch.normed,
                batch_size,
                h,
                eps,
            );
        }
        batch.barrier();

        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        batch.encode_linear_f32out(
            &self.scratch.normed,
            batch_size,
            lm_weight,
            None,
            &self.scratch.logits,
        );
        batch.commit_and_wait();

        let all = self.scratch.logits.as_f32_slice();
        let mut out = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            out.push(all[i * vocab..(i + 1) * vocab].to_vec());
        }
        Ok(out)
    }

    /// Extracts L2-normalized dense embeddings for a batch of token sequences without running
    /// the vocabulary `lm_head` projection or touching any active generation KV cache.
    pub fn embed_batch(
        &mut self,
        sequences: &[Vec<u32>],
        pooling: crate::arch::EmbeddingPooling,
        dimensions: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let max_len = sequences.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut kv_cache = self.create_kv_cache(max_len)?;
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;
        let max_seq_len = kv_cache.max_seq_len();

        let mut results = Vec::with_capacity(sequences.len());
        for tokens in sequences {
            if tokens.is_empty() {
                results.push(Vec::new());
                continue;
            }
            kv_cache.reset();
            let mut all_hidden = if pooling == crate::arch::EmbeddingPooling::Mean {
                Vec::with_capacity(tokens.len() * h)
            } else {
                Vec::new()
            };

            let chunk_size = 512usize;
            let mut offset = 0usize;
            while offset < tokens.len() {
                let end = (offset + chunk_size).min(tokens.len());
                let chunk = &tokens[offset..end];
                let seq_len = chunk.len();
                let start_pos = kv_cache.seq_len();
                let is_last = end == tokens.len();

                self.scratch
                    .ensure_capacity(&self.ctx, &self.config, seq_len)?;
                if seq_len >= 16 {
                    self.scratch
                        .ensure_dequant_scratch(&self.ctx, &self.config)?;
                }
                let dq_scratch = if seq_len >= 16 {
                    self.scratch.dequant_scratch.as_ref()
                } else {
                    None
                };
                self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(chunk);

                let batch = self.ctx.begin_batch()?;
                batch.encode_embedding(
                    &self.embed_tokens,
                    &self.scratch.token_ids,
                    seq_len,
                    &self.scratch.hidden,
                );
                batch.barrier();

                let mut pending_residual = false;
                for (l_idx, layer) in self.layers.iter().enumerate() {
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
                    batch.barrier();

                    let kv_layer = &kv_cache.layers[l_idx];
                    if head_dim == 128 && layer.q_norm.is_some() && layer.k_norm.is_some() {
                        batch.encode_qk_norm_rope_kv_write_d128(
                            &self.scratch.q,
                            &self.scratch.k,
                            &self.scratch.v,
                            layer.q_norm.as_ref().unwrap(),
                            layer.k_norm.as_ref().unwrap(),
                            &kv_layer.k,
                            &kv_layer.v,
                            &self.inv_freq,
                            n_heads,
                            n_kv_heads,
                            start_pos,
                            seq_len,
                            max_seq_len,
                            eps,
                        );
                    } else {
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
                        if layer.q_norm.is_some() || layer.k_norm.is_some() {
                            batch.barrier();
                        }
                        batch.encode_rope_qk_and_kv_write(
                            &self.scratch.q,
                            &self.scratch.k,
                            &self.scratch.v,
                            &kv_layer.k,
                            &kv_layer.v,
                            &self.inv_freq,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            start_pos,
                            seq_len,
                            max_seq_len,
                        );
                    }
                    batch.barrier();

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
                    batch.barrier();

                    batch.encode_linear_with_scratch(
                        &self.scratch.attn_out,
                        seq_len,
                        &layer.o_proj,
                        layer.o_bias.as_ref(),
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    batch.barrier();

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

                    batch.encode_linear_with_scratch(
                        &self.scratch.gate,
                        seq_len,
                        &layer.down_proj,
                        None,
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    batch.barrier();
                    pending_residual = true;
                }

                // Apply final RMSNorm for hidden-state extraction (skipping lm_head!).
                if pooling == crate::arch::EmbeddingPooling::Mean {
                    if pending_residual {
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
                        batch.encode_rms_norm(
                            &self.scratch.hidden,
                            0,
                            &self.final_norm,
                            &self.scratch.normed,
                            seq_len,
                            h,
                            eps,
                        );
                    }
                    batch.commit_and_wait();
                    let normed_f32 = self.scratch.normed.to_f32_vec_from_f16();
                    all_hidden.extend_from_slice(&normed_f32[..seq_len * h]);
                } else if is_last {
                    if pending_residual {
                        batch.encode_add_inplace(
                            &self.scratch.hidden,
                            &self.scratch.proj_out,
                            seq_len * h,
                        );
                        batch.barrier();
                    }
                    let last_off = (seq_len - 1) * h * 2;
                    batch.encode_rms_norm(
                        &self.scratch.hidden,
                        last_off,
                        &self.final_norm,
                        &self.scratch.normed,
                        1,
                        h,
                        eps,
                    );
                    batch.commit_and_wait();
                    let normed_f32 = self.scratch.normed.to_f32_vec_from_f16();
                    all_hidden.extend_from_slice(&normed_f32[..h]);
                } else {
                    batch.commit_and_wait();
                }

                kv_cache.seq_len += seq_len;
                offset = end;
            }

            let pooled_seq = if pooling == crate::arch::EmbeddingPooling::Mean {
                tokens.len()
            } else {
                1
            };
            let emb = crate::arch::pool_and_normalize_hidden(
                &all_hidden,
                pooled_seq,
                h,
                pooling,
                dimensions,
            );
            results.push(emb);
        }
        Ok(results)
    }

    /// Runs `self.layers` for a pipeline-parallel stage (shared by embed, middle, and head stages).
    #[allow(clippy::too_many_arguments)]
    fn encode_stage_layers(
        &self,
        batch: &mllm_core::metal::MetalBatch<'_>,
        seq_len: usize,
        start_pos: usize,
        max_seq_len: usize,
        kv_cache: &MetalKvCache,
        dq_scratch: Option<&MetalBuffer>,
    ) -> bool {
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let eps = self.config.rms_norm_eps;

        let mut pending_residual = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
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

            let kv_layer = &kv_cache.layers[l_idx];
            let has_qk_norm = layer.q_norm.is_some() || layer.k_norm.is_some();
            let fused_qk_norm =
                head_dim == 128 && layer.q_norm.is_some() && layer.k_norm.is_some();

            if seq_len == 1 && fused_qk_norm && start_pos < 1024 {
                batch.encode_sdpa_decode_1pass_qk_norm_rope_d128(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    layer.q_norm.as_ref().unwrap(),
                    layer.k_norm.as_ref().unwrap(),
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.inv_freq,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    start_pos,
                    max_seq_len,
                    eps,
                );
                batch.barrier();
            } else if seq_len == 1
                && !has_qk_norm
                && start_pos < 1024
                && head_dim <= 128
                && head_dim.is_multiple_of(4)
            {
                batch.encode_sdpa_decode_1pass_rope(
                    &self.scratch.q,
                    &self.scratch.k,
                    &self.scratch.v,
                    &kv_layer.k,
                    &kv_layer.v,
                    &self.inv_freq,
                    &self.scratch.attn_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    start_pos,
                    max_seq_len,
                );
                batch.barrier();
            } else {
                if fused_qk_norm {
                    batch.encode_qk_norm_rope_kv_write_d128(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        layer.q_norm.as_ref().unwrap(),
                        layer.k_norm.as_ref().unwrap(),
                        &kv_layer.k,
                        &kv_layer.v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        start_pos,
                        seq_len,
                        max_seq_len,
                        eps,
                    );
                } else {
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
                    if has_qk_norm {
                        batch.barrier();
                    }
                    batch.encode_rope_qk_and_kv_write(
                        &self.scratch.q,
                        &self.scratch.k,
                        &self.scratch.v,
                        &kv_layer.k,
                        &kv_layer.v,
                        &self.inv_freq,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos,
                        seq_len,
                        max_seq_len,
                    );
                }
                batch.barrier();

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
            }

            if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.attn_out,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.attn_out,
                    seq_len,
                    &layer.o_proj,
                    layer.o_bias.as_ref(),
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();

            if pending_residual {
                batch.encode_rms_norm_residual(
                    &self.scratch.hidden,
                    &self.scratch.proj_out,
                    &layer.post_attention_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            } else {
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    0,
                    &layer.post_attention_layernorm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
            }
            batch.barrier();

            if !(seq_len == 1
                && batch.try_encode_qmv_swiglu(
                    &self.scratch.normed,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &self.scratch.gate,
                ))
            {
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
            }
            batch.barrier();

            if seq_len == 1
                && batch.try_encode_linear_residual_add(
                    &self.scratch.gate,
                    &layer.down_proj,
                    None,
                    &self.scratch.hidden,
                )
            {
                pending_residual = false;
            } else {
                batch.encode_linear_with_scratch(
                    &self.scratch.gate,
                    seq_len,
                    &layer.down_proj,
                    None,
                    &self.scratch.proj_out,
                    dq_scratch,
                );
                pending_residual = true;
            }
            batch.barrier();
        }
        pending_residual
    }

    /// Pipeline Stage 0 (Coordinator): embeds `tokens`, runs layers `0..split`, and returns
    /// raw FP16 hidden activations `[seq_len * hidden_size]` ready to stream to Rank 1.
    pub fn forward_stage_embed(
        &mut self,
        tokens: &[u32],
        kv_cache: &mut MetalKvCache,
    ) -> Result<Vec<u16>> {
        let seq_len = tokens.len();
        let start_pos = kv_cache.seq_len();
        let max_seq_len = kv_cache.max_seq_len();
        if start_pos + seq_len > max_seq_len {
            return Err(ModelError::InvalidConfig("KV cache overflow in stage_embed".into()));
        }
        let h = self.config.hidden_size;
        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx, &self.config)?;
        }
        let dq_scratch = if seq_len >= 16 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };
        self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(tokens);

        let batch = if seq_len == 1 {
            self.ctx.begin_serial_batch_with_event(false)?
        } else {
            self.ctx.begin_batch()?
        };
        batch.encode_embedding(
            &self.embed_tokens,
            &self.scratch.token_ids,
            seq_len,
            &self.scratch.hidden,
        );
        batch.barrier();

        let pending_residual =
            self.encode_stage_layers(&batch, seq_len, start_pos, max_seq_len, kv_cache, dq_scratch);
        if pending_residual {
            batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
        }
        batch.commit_and_wait();
        kv_cache.seq_len += seq_len;
        Ok(self.scratch.hidden.as_u16_slice()[..seq_len * h].to_vec())
    }

    /// Pipeline Middle Stage: takes FP16 hidden activations from previous Mac, runs local layers,
    /// and returns FP16 hidden activations for the next Mac.
    pub fn forward_stage_middle(
        &mut self,
        hidden_f16: &[u16],
        seq_len: usize,
        kv_cache: &mut MetalKvCache,
    ) -> Result<Vec<u16>> {
        let h = self.config.hidden_size;
        if hidden_f16.len() != seq_len * h {
            return Err(ModelError::InvalidConfig("stage_middle hidden size mismatch".into()));
        }
        let start_pos = kv_cache.seq_len();
        let max_seq_len = kv_cache.max_seq_len();
        if start_pos + seq_len > max_seq_len {
            return Err(ModelError::InvalidConfig("KV cache overflow in stage_middle".into()));
        }
        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx, &self.config)?;
        }
        let dq_scratch = if seq_len >= 16 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };
        self.scratch.hidden.as_u16_slice_mut()[..seq_len * h].copy_from_slice(hidden_f16);

        let batch = if seq_len == 1 {
            self.ctx.begin_serial_batch_with_event(false)?
        } else {
            self.ctx.begin_batch()?
        };
        let pending_residual =
            self.encode_stage_layers(&batch, seq_len, start_pos, max_seq_len, kv_cache, dq_scratch);
        if pending_residual {
            batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
        }
        batch.commit_and_wait();
        kv_cache.seq_len += seq_len;
        Ok(self.scratch.hidden.as_u16_slice()[..seq_len * h].to_vec())
    }

    /// Pipeline Final Stage: takes FP16 hidden activations, runs final layers + `final_norm` + `lm_head`,
    /// and returns the last token's FP32 logits (or winning argmax token ID if `greedy_argmax == true`).
    pub fn forward_stage_head(
        &mut self,
        hidden_f16: &[u16],
        seq_len: usize,
        kv_cache: &mut MetalKvCache,
        greedy_argmax: bool,
    ) -> Result<(Option<u32>, Vec<f32>)> {
        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let vocab = self.config.vocab_size;
        if hidden_f16.len() != seq_len * h {
            return Err(ModelError::InvalidConfig("stage_head hidden size mismatch".into()));
        }
        let start_pos = kv_cache.seq_len();
        let max_seq_len = kv_cache.max_seq_len();
        if start_pos + seq_len > max_seq_len {
            return Err(ModelError::InvalidConfig("KV cache overflow in stage_head".into()));
        }
        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        self.scratch.ensure_logits_capacity(&self.ctx, &self.config, 1)?;
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx, &self.config)?;
        }
        let dq_scratch = if seq_len >= 16 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };
        self.scratch.hidden.as_u16_slice_mut()[..seq_len * h].copy_from_slice(hidden_f16);

        let batch = if seq_len == 1 {
            self.ctx.begin_serial_batch_with_event(false)?
        } else {
            self.ctx.begin_batch()?
        };
        let pending_residual =
            self.encode_stage_layers(&batch, seq_len, start_pos, max_seq_len, kv_cache, dq_scratch);

        if pending_residual {
            if seq_len == 1 {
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
                batch.encode_add_inplace(&self.scratch.hidden, &self.scratch.proj_out, seq_len * h);
                batch.barrier();
                let last_off = (seq_len - 1) * h * 2;
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    last_off,
                    &self.final_norm,
                    &self.scratch.normed,
                    1,
                    h,
                    eps,
                );
            }
        } else {
            let last_off = (seq_len - 1) * h * 2;
            batch.encode_rms_norm(
                &self.scratch.hidden,
                last_off,
                &self.final_norm,
                &self.scratch.normed,
                1,
                h,
                eps,
            );
        }
        batch.barrier();

        let lm_weight = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        if greedy_argmax {
            if !batch.try_encode_qmv_lm_head_argmax(
                &self.scratch.normed,
                lm_weight,
                &self.scratch.argmax_vals,
                &self.scratch.argmax_idxs,
                &self.scratch.argmax_out,
                0,
            ) {
                batch.encode_linear_f32out(
                    &self.scratch.normed,
                    1,
                    lm_weight,
                    None,
                    &self.scratch.logits,
                );
                batch.barrier();
                batch.encode_argmax_at_offset(
                    &self.scratch.logits,
                    &self.scratch.argmax_vals,
                    &self.scratch.argmax_idxs,
                    &self.scratch.argmax_out,
                    0,
                    1,
                    vocab,
                );
            }
            batch.commit_and_wait();
            kv_cache.seq_len += seq_len;
            Ok((Some(self.scratch.argmax_out.as_u32_slice()[0]), Vec::new()))
        } else {
            batch.encode_linear_f32out(
                &self.scratch.normed,
                1,
                lm_weight,
                None,
                &self.scratch.logits,
            );
            batch.commit_and_wait();
            kv_cache.seq_len += seq_len;
            Ok((None, self.scratch.logits.as_f32_slice()[..vocab].to_vec()))
        }
    }
}

use crate::metal_common::load_optional_metal_vec;
use crate::paged_kv::{KV_BLOCK_SIZE, MetalPagedKvPool};
