use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use image::imageops::FilterType;
use mllm_core::cpu_ops::sample_token;
use mllm_core::metal::{
    InFlightCmd, MetalBuffer, MetalContext, MetalStackedMoeWeights, MetalWeightMatrix,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::{Gemma4VisionConfig, ModelConfig};
use crate::error::{ModelError, Result};
use crate::prefix_cache::{
    PrefixCache, PrefixSnapshot, common_prefix_len, pack_kv_f16, unpack_kv_f16,
};
use crate::safetensors::SafetensorsStore;
use crate::tokenizer::BpeTokenizer;
use crate::transformer::TimeInfo;

// ============================================================================
// Gemma 4 Image Preprocessing & 27-Layer Metal 4 Vision Tower
// ============================================================================

#[derive(Debug, Clone)]
pub struct Gemma4PreprocessedImage {
    /// Patchified pixels normalized to `[-1, 1]` in `[num_patches, 3 * patch_size^2]` layout.
    pub patches_f32: Vec<f32>,
    /// 2D `(x, y)` integer patch coordinates `[num_patches * 2]`.
    pub positions_i32: Vec<i32>,
    pub patch_h: usize,
    pub patch_w: usize,
    pub num_soft_tokens: usize,
}

fn get_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> (usize, usize) {
    let target_px = (max_patches * patch_size * patch_size) as f64;
    let factor = (target_px / ((height * width).max(1) as f64)).sqrt();
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_h = ((factor * height as f64 / side_mult as f64).floor() as usize) * side_mult;
    let mut target_w = ((factor * width as f64 / side_mult as f64).floor() as usize) * side_mult;

    let max_side = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_h == 0 && target_w == 0 {
        return (side_mult, side_mult);
    }
    if target_h == 0 {
        target_h = side_mult;
        target_w = (((width as f64 / height.max(1) as f64).floor() as usize) * side_mult)
            .clamp(side_mult, max_side);
    } else if target_w == 0 {
        target_w = side_mult;
        target_h = (((height as f64 / width.max(1) as f64).floor() as usize) * side_mult)
            .clamp(side_mult, max_side);
    }
    (target_h, target_w)
}

fn preprocess_gemma4_dynamic_image(
    img: image::DynamicImage,
    vcfg: &Gemma4VisionConfig,
) -> Gemma4PreprocessedImage {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let patch_size = vcfg.patch_size;
    let pool_k = vcfg.pooling_kernel_size;
    let max_soft = vcfg.default_output_length;
    let max_patches = max_soft * pool_k * pool_k;

    let (target_h, target_w) =
        get_aspect_ratio_preserving_size(h as usize, w as usize, patch_size, max_patches, pool_k);
    let resized = if target_h as u32 == h && target_w as u32 == w {
        rgb
    } else {
        image::imageops::resize(&rgb, target_w as u32, target_h as u32, FilterType::CatmullRom)
    };

    let patch_h = target_h / patch_size;
    let patch_w = target_w / patch_size;
    let num_patches = patch_h * patch_w;
    let patch_dim = patch_size * patch_size * 3;
    let mut patches_f32 = vec![0.0f32; num_patches * patch_dim];
    let mut positions_i32 = Vec::with_capacity(num_patches * 2);

    let raw = resized.as_raw();
    for py in 0..patch_h {
        for px in 0..patch_w {
            let p_idx = py * patch_w + px;
            positions_i32.push(px as i32);
            positions_i32.push(py as i32);
            let dst = &mut patches_f32[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            let mut off = 0usize;
            for dy in 0..patch_size {
                let y = py * patch_size + dy;
                for dx in 0..patch_size {
                    let x = px * patch_size + dx;
                    let base = (y * target_w + x) * 3;
                    for c in 0..3 {
                        let v01 = (raw[base + c] as f32) / 255.0;
                        dst[off] = 2.0 * (v01 - 0.5);
                        off += 1;
                    }
                }
            }
        }
    }

    let num_soft_tokens = (patch_h / pool_k) * (patch_w / pool_k);
    Gemma4PreprocessedImage {
        patches_f32,
        positions_i32,
        patch_h,
        patch_w,
        num_soft_tokens,
    }
}

pub fn preprocess_gemma4_image_path(
    path: &Path,
    vcfg: &Gemma4VisionConfig,
) -> Result<Gemma4PreprocessedImage> {
    let img = image::open(path).map_err(|e| {
        ModelError::InvalidConfig(format!("failed to open image {}: {e}", path.display()))
    })?;
    Ok(preprocess_gemma4_dynamic_image(img, vcfg))
}

pub fn preprocess_gemma4_image_bytes(
    bytes: &[u8],
    vcfg: &Gemma4VisionConfig,
) -> Result<Gemma4PreprocessedImage> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| ModelError::InvalidConfig(format!("failed to decode image bytes: {e}")))?;
    Ok(preprocess_gemma4_dynamic_image(img, vcfg))
}

struct Gemma4VisionLayer {
    input_layernorm: MetalBuffer,
    q_proj: MetalBuffer, // BF16 [H*D, H_vis]
    k_proj: MetalBuffer,
    v_proj: MetalBuffer,
    o_proj: MetalBuffer,
    q_norm: MetalBuffer, // F32 [D]
    k_norm: MetalBuffer, // F32 [D]
    post_attention_layernorm: MetalBuffer,
    pre_feedforward_layernorm: MetalBuffer,
    gate_proj: MetalBuffer, // BF16 [inter, H_vis]
    up_proj: MetalBuffer,
    down_proj: MetalBuffer, // BF16 [H_vis, inter]
    post_feedforward_layernorm: MetalBuffer,
}

pub struct Gemma4MetalVisionTower {
    cfg: Gemma4VisionConfig,
    text_hidden_size: usize,
    input_proj: MetalBuffer,              // BF16 [H_vis, 3*p*p]
    position_embedding_table: MetalBuffer, // BF16 [2, pos_size, H_vis]
    layers: Vec<Gemma4VisionLayer>,
    std_bias: MetalBuffer,                // F32 [H_vis]
    std_scale: MetalBuffer,               // F32 [H_vis]
    embed_vision_proj: MetalWeightMatrix, // [text_hidden, H_vis]
}

impl Gemma4MetalVisionTower {
    fn load(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        vcfg: &Gemma4VisionConfig,
        text_hidden_size: usize,
        default_bits: u32,
        default_group: usize,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<Self> {
        let vt_prefix = if store.contains("vision_tower.patch_embedder.input_proj.weight") {
            "vision_tower"
        } else if store.contains("model.vision_tower.patch_embedder.input_proj.weight") {
            "model.vision_tower"
        } else {
            return Err(ModelError::InvalidSafetensors(
                "missing vision_tower.patch_embedder.input_proj.weight".into(),
            ));
        };
        let ev_prefix = if store.contains("embed_vision.embedding_projection.weight") {
            "embed_vision.embedding_projection"
        } else {
            "model.embed_vision.embedding_projection"
        };

        let bind_bf16 = |name: &str, sc: &mut HashMap<usize, MetalBuffer>| -> Result<MetalBuffer> {
            let t = store.load_tensor(name)?;
            Ok(ctx.bind_tensor(&t, sc)?)
        };
        let load_linear_bf16 =
            |base: &str, sc: &mut HashMap<usize, MetalBuffer>| -> Result<MetalBuffer> {
                let clipped = format!("{base}.linear.weight");
                if store.contains(&clipped) {
                    bind_bf16(&clipped, sc)
                } else {
                    bind_bf16(&format!("{base}.weight"), sc)
                }
            };

        let input_proj = bind_bf16(
            &format!("{vt_prefix}.patch_embedder.input_proj.weight"),
            shard_cache,
        )?;
        let position_embedding_table = bind_bf16(
            &format!("{vt_prefix}.patch_embedder.position_embedding_table"),
            shard_cache,
        )?;

        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("{vt_prefix}.encoder.layers.{l}");
            layers.push(Gemma4VisionLayer {
                input_layernorm: ctx
                    .from_f32_slice(&store.load_f32_vec(&format!("{p}.input_layernorm.weight"))?)?,
                q_proj: load_linear_bf16(&format!("{p}.self_attn.q_proj"), shard_cache)?,
                k_proj: load_linear_bf16(&format!("{p}.self_attn.k_proj"), shard_cache)?,
                v_proj: load_linear_bf16(&format!("{p}.self_attn.v_proj"), shard_cache)?,
                o_proj: load_linear_bf16(&format!("{p}.self_attn.o_proj"), shard_cache)?,
                q_norm: ctx
                    .from_f32_slice(&store.load_f32_vec(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: ctx
                    .from_f32_slice(&store.load_f32_vec(&format!("{p}.self_attn.k_norm.weight"))?)?,
                post_attention_layernorm: ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?,
                )?,
                pre_feedforward_layernorm: ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                )?,
                gate_proj: load_linear_bf16(&format!("{p}.mlp.gate_proj"), shard_cache)?,
                up_proj: load_linear_bf16(&format!("{p}.mlp.up_proj"), shard_cache)?,
                down_proj: load_linear_bf16(&format!("{p}.mlp.down_proj"), shard_cache)?,
                post_feedforward_layernorm: ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.post_feedforward_layernorm.weight"))?,
                )?,
            });
        }

        let std_bias = if vcfg.standardize && store.contains(&format!("{vt_prefix}.std_bias")) {
            ctx.from_f32_slice(&store.load_f32_vec(&format!("{vt_prefix}.std_bias"))?)?
        } else {
            ctx.from_f32_slice(&vec![0.0f32; vcfg.hidden_size])?
        };
        let std_scale = if vcfg.standardize && store.contains(&format!("{vt_prefix}.std_scale")) {
            ctx.from_f32_slice(&store.load_f32_vec(&format!("{vt_prefix}.std_scale"))?)?
        } else {
            ctx.from_f32_slice(&vec![1.0f32; vcfg.hidden_size])?
        };

        let ev_wm = store.load_weight_matrix(
            ev_prefix,
            vcfg.hidden_size,
            default_bits,
            default_group,
        )?;
        let embed_vision_proj = ctx.bind_weight_matrix(&ev_wm, shard_cache)?;

        Ok(Self {
            cfg: vcfg.clone(),
            text_hidden_size,
            input_proj,
            position_embedding_table,
            layers,
            std_bias,
            std_scale,
            embed_vision_proj,
        })
    }

    pub fn encode_image(
        &self,
        ctx: &MetalContext,
        img: &Gemma4PreprocessedImage,
    ) -> Result<MetalBuffer> {
        let num_patches = img.patch_h * img.patch_w;
        let h_vis = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim;
        let qkv_dim = n_heads * head_dim;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta();
        let patch_dim = self.cfg.patch_size * self.cfg.patch_size * 3;

        let patches_buf = ctx.from_f16_of_f32_slice(&img.patches_f32)?;
        let pos_buf = ctx.from_i32_slice(&img.positions_i32)?;
        let hidden = ctx.alloc_f16(num_patches * h_vis)?;
        let normed = ctx.alloc_f16(num_patches * h_vis)?;
        let q_buf = ctx.alloc_f16(num_patches * qkv_dim)?;
        let k_buf = ctx.alloc_f16(num_patches * qkv_dim)?;
        let v_buf = ctx.alloc_f16(num_patches * qkv_dim)?;
        let qkv_packed = ctx.alloc_f16(num_patches * 3 * qkv_dim)?;
        let attn_out = ctx.alloc_f16(num_patches * qkv_dim)?;
        let proj_out = ctx.alloc_f16(num_patches * h_vis)?;
        let gate_buf = ctx.alloc_f16(num_patches * inter)?;
        let up_buf = ctx.alloc_f16(num_patches * inter)?;
        let pooled = ctx.alloc_f16(img.num_soft_tokens * h_vis)?;
        let out_embeds = ctx.alloc_f16(img.num_soft_tokens * self.text_hidden_size)?;

        let batch = ctx.begin_serial_batch_with_event(false)?;

        // 1. Patch linear projection + 2D learned position embeddings
        batch.encode_linear_bf16(
            &patches_buf,
            &self.input_proj,
            None,
            &hidden,
            num_patches,
            h_vis,
            patch_dim,
        );
        batch.encode_gemma4_vision_add_pos_embed(
            &hidden,
            &self.position_embedding_table,
            &pos_buf,
            num_patches,
            h_vis,
            self.cfg.position_embedding_size,
        );

        // 2. 27 Vision Transformer layers
        for layer in &self.layers {
            batch.encode_rms_norm(&hidden, 0, &layer.input_layernorm, &normed, num_patches, h_vis, eps);
            batch.encode_linear_bf16(&normed, &layer.q_proj, None, &q_buf, num_patches, qkv_dim, h_vis);
            batch.encode_linear_bf16(&normed, &layer.k_proj, None, &k_buf, num_patches, qkv_dim, h_vis);
            batch.encode_linear_bf16(&normed, &layer.v_proj, None, &v_buf, num_patches, qkv_dim, h_vis);
            batch.encode_gemma4_vision_qkv_norm_rope_pack(
                &q_buf,
                &k_buf,
                &v_buf,
                &layer.q_norm,
                &layer.k_norm,
                &pos_buf,
                &qkv_packed,
                num_patches,
                n_heads,
                head_dim,
                eps,
                rope_theta,
            );
            batch.encode_vision_sdpa_bidirectional_with_scale(
                &qkv_packed,
                &attn_out,
                num_patches,
                n_heads,
                head_dim,
                1.0,
            );
            batch.encode_linear_bf16(&attn_out, &layer.o_proj, None, &proj_out, num_patches, h_vis, qkv_dim);
            batch.encode_gemma4_post_norm_add_scale(
                &proj_out,
                &layer.post_attention_layernorm,
                &hidden,
                num_patches,
                h_vis,
                eps,
                1.0,
            );

            batch.encode_rms_norm(
                &hidden,
                0,
                &layer.pre_feedforward_layernorm,
                &normed,
                num_patches,
                h_vis,
                eps,
            );
            batch.encode_linear_bf16(&normed, &layer.gate_proj, None, &gate_buf, num_patches, inter, h_vis);
            batch.encode_linear_bf16(&normed, &layer.up_proj, None, &up_buf, num_patches, inter, h_vis);
            batch.encode_geglu_f16_inplace(&gate_buf, &up_buf, num_patches * inter);
            batch.encode_linear_bf16(&gate_buf, &layer.down_proj, None, &proj_out, num_patches, h_vis, inter);
            batch.encode_gemma4_post_norm_add_scale(
                &proj_out,
                &layer.post_feedforward_layernorm,
                &hidden,
                num_patches,
                h_vis,
                eps,
                1.0,
            );
        }

        // 3. 3x3 spatial avg pooling * sqrt(H_vis) -> standardize -> pre-proj RMSNormNoScale -> embed_vision
        batch.encode_gemma4_vision_pool_std_norm(
            &hidden,
            &self.std_bias,
            &self.std_scale,
            &pooled,
            img.patch_h,
            img.patch_w,
            self.cfg.pooling_kernel_size,
            h_vis,
            self.cfg.standardize,
            eps,
        );
        batch.encode_linear(
            &pooled,
            img.num_soft_tokens,
            &self.embed_vision_proj,
            None,
            &out_embeds,
        );

        batch.commit_and_wait();
        Ok(out_embeds)
    }
}

// ============================================================================
// Gemma 4 KV Cache State (Supports Sliding + Full + Shared KV Layers)
// ============================================================================

struct Gemma4KvSlot {
    k: MetalBuffer,
    v: MetalBuffer,
    n_kv_heads: usize,
    head_dim: usize,
}

/// Compact packed F16 KV snapshot for [`Gemma4MetalModel`] prefix caching.
pub struct Gemma4KvSnapshot {
    layers: Vec<Option<(Vec<u16>, Vec<u16>, usize, usize)>>,
    seq_len: usize,
    bytes: usize,
}

impl PrefixSnapshot for Gemma4KvSnapshot {
    fn byte_len(&self) -> usize {
        self.bytes
    }

    fn write_snapshot(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        use crate::prefix_cache::{write_u16_slice, write_u8, write_usize};
        write_usize(w, self.seq_len)?;
        write_usize(w, self.bytes)?;
        write_usize(w, self.layers.len())?;
        for layer in &self.layers {
            match layer {
                Some((k, v, n_kv_heads, head_dim)) => {
                    write_u8(w, 1)?;
                    write_usize(w, *n_kv_heads)?;
                    write_usize(w, *head_dim)?;
                    write_u16_slice(w, k)?;
                    write_u16_slice(w, v)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        Ok(())
    }

    fn read_snapshot(data: &[u8]) -> std::io::Result<Self> {
        let mut r = crate::prefix_cache::BinReader::new(data);
        let seq_len = r.read_usize()?;
        let bytes = r.read_usize()?;
        let n_layers = r.read_usize()?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            if r.read_u8()? == 1 {
                let n_kv_heads = r.read_usize()?;
                let head_dim = r.read_usize()?;
                let k = r.read_u16_vec()?;
                let v = r.read_u16_vec()?;
                layers.push(Some((k, v, n_kv_heads, head_dim)));
            } else {
                layers.push(None);
            }
        }
        Ok(Self {
            layers,
            seq_len,
            bytes,
        })
    }
}

pub struct Gemma4MetalState {
    kv: Vec<Option<Gemma4KvSlot>>,
    max_seq_len: usize,
    seq_len: usize,
}

impl Gemma4MetalState {
    pub fn new(ctx: &MetalContext, cfg: &ModelConfig, max_seq_len: usize) -> Result<Self> {
        let first_shared = cfg.num_hidden_layers.saturating_sub(cfg.num_kv_shared_layers);
        let mut kv = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if l < first_shared {
                let n_kv = cfg.gemma4_layer_kv_heads(l);
                let hd = cfg.gemma4_layer_head_dim(l);
                let elems = n_kv * max_seq_len * hd;
                kv.push(Some(Gemma4KvSlot {
                    k: ctx.alloc_f16(elems)?,
                    v: ctx.alloc_f16(elems)?,
                    n_kv_heads: n_kv,
                    head_dim: hd,
                }));
            } else {
                kv.push(None);
            }
        }
        Ok(Self {
            kv,
            max_seq_len,
            seq_len: 0,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn truncate(&mut self, new_seq_len: usize) {
        self.seq_len = new_seq_len.min(self.seq_len);
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn snapshot(&self) -> Gemma4KvSnapshot {
        let len = self.seq_len;
        let mut layers = Vec::with_capacity(self.kv.len());
        let mut bytes = 0usize;
        for slot in &self.kv {
            if let Some(s) = slot {
                let k = pack_kv_f16(s.k.as_u16_slice(), s.n_kv_heads, self.max_seq_len, s.head_dim, len);
                let v = pack_kv_f16(s.v.as_u16_slice(), s.n_kv_heads, self.max_seq_len, s.head_dim, len);
                bytes += (k.len() + v.len()) * 2;
                layers.push(Some((k, v, s.n_kv_heads, s.head_dim)));
            } else {
                layers.push(None);
            }
        }
        Gemma4KvSnapshot {
            layers,
            seq_len: len,
            bytes,
        }
    }

    pub fn restore_prefix(&mut self, snap: &Gemma4KvSnapshot, copy_len: usize) {
        let copy_len = copy_len.min(snap.seq_len).min(self.max_seq_len);
        for (dst_opt, src_opt) in self.kv.iter_mut().zip(snap.layers.iter()) {
            if let (Some(dst), Some((src_k, src_v, _, _))) = (dst_opt, src_opt) {
                unpack_kv_f16(
                    src_k,
                    snap.seq_len,
                    dst.k.as_u16_slice_mut(),
                    dst.n_kv_heads,
                    self.max_seq_len,
                    dst.head_dim,
                    copy_len,
                );
                unpack_kv_f16(
                    src_v,
                    snap.seq_len,
                    dst.v.as_u16_slice_mut(),
                    dst.n_kv_heads,
                    self.max_seq_len,
                    dst.head_dim,
                    copy_len,
                );
            }
        }
        self.seq_len = copy_len;
    }
}

// ============================================================================
// Gemma 4 Decoder Layer Definitions
// ============================================================================

struct Gemma4DenseMlp {
    gate_proj: MetalWeightMatrix,
    up_proj: MetalWeightMatrix,
    down_proj: MetalWeightMatrix,
    intermediate_size: usize,
}

struct Gemma4MoeBlock {
    router_scale_norm: MetalBuffer, // F32 [H] = router.scale * hidden_size^-0.5
    router_proj: MetalWeightMatrix, // [num_experts, H] (8-bit in 4-bit checkpoints)
    per_expert_scale: MetalBuffer,  // F32 [num_experts]
    switch_gate: MetalStackedMoeWeights,
    switch_up: MetalStackedMoeWeights,
    switch_down: MetalStackedMoeWeights,
    pre_ffn_norm_2: MetalBuffer,
    post_ffn_norm_1: MetalBuffer,
    post_ffn_norm_2: MetalBuffer,
}

struct Gemma4PleLayer {
    gate: MetalWeightMatrix,       // [ple_dim, H]
    projection: MetalWeightMatrix, // [H, ple_dim]
    post_norm: MetalBuffer,        // F32 [H]
}

struct Gemma4Layer {
    is_sliding: bool,
    has_kv: bool,
    kv_source_layer: usize,
    k_eq_v: bool,
    head_dim: usize,
    n_kv_heads: usize,

    input_layernorm: MetalBuffer,
    q_proj: MetalWeightMatrix,
    k_proj: Option<MetalWeightMatrix>,
    v_proj: Option<MetalWeightMatrix>,
    o_proj: MetalWeightMatrix,
    q_norm: MetalBuffer,
    k_norm: Option<MetalBuffer>,
    post_attention_layernorm: MetalBuffer,

    pre_feedforward_layernorm: MetalBuffer,
    mlp: Gemma4DenseMlp,
    moe: Option<Gemma4MoeBlock>,
    post_feedforward_layernorm: MetalBuffer,

    ple: Option<Gemma4PleLayer>,
    layer_scalar: f32,
}

struct Gemma4PleModelWeights {
    embed_tokens_per_layer: MetalWeightMatrix,
    per_layer_model_projection: MetalWeightMatrix,
    per_layer_projection_norm: MetalBuffer, // F32 [ple_dim]
}

struct Gemma4Scratch {
    capacity_seq: usize,
    token_ids: MetalBuffer,
    hidden: MetalBuffer,
    normed: MetalBuffer,
    proj_out: MetalBuffer,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    attn_out: MetalBuffer,
    sdpa_m: MetalBuffer,
    sdpa_l: MetalBuffer,
    sdpa_o: MetalBuffer,
    mlp_gate: MetalBuffer,
    mlp_up: MetalBuffer,
    mlp_out: MetalBuffer,
    // MoE scratch
    router_logits: MetalBuffer,
    topk_ids: MetalBuffer,
    topk_weights: MetalBuffer,
    moe_hidden: MetalBuffer,
    moe_out: MetalBuffer,
    moe_sorted_pairs: MetalBuffer,
    moe_tile_exp_len: MetalBuffer,
    moe_tile_start: MetalBuffer,
    moe_total_tiles: MetalBuffer,
    moe_down_slots: Option<MetalBuffer>,
    moe_down_slots_cap: usize,
    // PLE scratch (only non-trivial when hidden_size_per_layer_input > 0)
    ple_all: Option<MetalBuffer>,
    ple_proj: Option<MetalBuffer>,
    ple_gate: Option<MetalBuffer>,
    // Output & argmax
    logits: MetalBuffer,
    argmax_vals: MetalBuffer,
    argmax_idxs: MetalBuffer,
    argmax_out: MetalBuffer,
    dequant_scratch: Option<MetalBuffer>,
}

impl Gemma4Scratch {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, seq_cap: usize) -> Result<Self> {
        let cap = seq_cap.max(1);
        let h = cfg.hidden_size;
        let max_hd = cfg.head_dim().max(cfg.global_head_dim.unwrap_or(0));
        let max_q_dim = cfg.num_attention_heads * max_hd;
        let max_kv_dim = cfg
            .num_kv_heads()
            .max(cfg.num_global_key_value_heads.unwrap_or(0))
            * max_hd;
        let max_inter = if cfg.use_double_wide_mlp && cfg.num_kv_shared_layers > 0 {
            cfg.intermediate_size * 2
        } else {
            cfg.intermediate_size
        }
        .max(1);
        let num_experts = cfg.num_experts.max(1);
        let top_k = cfg.gemma4_top_k_experts().max(1);
        let moe_inter = cfg.moe_intermediate_size.max(1);
        let max_splits = 32usize;

        let ple_dim = cfg.hidden_size_per_layer_input;
        let (ple_all, ple_proj, ple_gate) = if ple_dim > 0 {
            (
                Some(ctx.alloc_f16(cap * cfg.num_hidden_layers * ple_dim)?),
                Some(ctx.alloc_f16(cap * cfg.num_hidden_layers * ple_dim)?),
                Some(ctx.alloc_f16(cap * ple_dim)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            capacity_seq: cap,
            token_ids: ctx.alloc_u32(cap)?,
            hidden: ctx.alloc_f16(cap * h)?,
            normed: ctx.alloc_f16(cap * h)?,
            proj_out: ctx.alloc_f16(cap * h)?,
            q_buf: ctx.alloc_f16(cap * max_q_dim)?,
            k_buf: ctx.alloc_f16(cap * max_kv_dim)?,
            v_buf: ctx.alloc_f16(cap * max_kv_dim)?,
            attn_out: ctx.alloc_f16(cap * max_q_dim)?,
            sdpa_m: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_l: ctx.alloc_f32(cfg.num_attention_heads * max_splits)?,
            sdpa_o: ctx.alloc_f32(cfg.num_attention_heads * max_splits * max_hd)?,
            mlp_gate: ctx.alloc_f16(cap * max_inter)?,
            mlp_up: ctx.alloc_f16(cap * max_inter)?,
            mlp_out: ctx.alloc_f16(cap * h)?,
            router_logits: ctx.alloc_f32(cap * num_experts)?,
            topk_ids: ctx.alloc_u32(cap * top_k)?,
            topk_weights: ctx.alloc_f32(cap * top_k)?,
            moe_hidden: ctx.alloc_f16(cap * top_k * moe_inter)?,
            moe_out: ctx.alloc_f16(cap * h)?,
            moe_sorted_pairs: ctx.alloc_u32(cap * top_k)?,
            moe_tile_exp_len: ctx.alloc_u32(num_experts + (cap * top_k).div_ceil(16) + 16)?,
            moe_tile_start: ctx.alloc_u32(num_experts + (cap * top_k).div_ceil(16) + 16)?,
            moe_total_tiles: ctx.alloc_u32(4)?,
            moe_down_slots: None,
            moe_down_slots_cap: 0,
            ple_all,
            ple_proj,
            ple_gate,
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
        crate::metal_common::ensure_dequant_scratch(&mut self.dequant_scratch, ctx)
    }

    fn ensure_moe_down_slots(&mut self, ctx: &MetalContext, needed_elems: usize) -> Result<()> {
        crate::metal_common::ensure_moe_down_slots(
            &mut self.moe_down_slots,
            &mut self.moe_down_slots_cap,
            ctx,
            needed_elems,
        )
    }
}

fn build_gemma4_inv_freq(head_dim: usize, theta: f32, partial_rotary_factor: f32, factor: f32, is_proportional: bool) -> Vec<f32> {
    let half_d = head_dim / 2;
    let rotated_dims = if is_proportional {
        ((head_dim as f32) * partial_rotary_factor).round() as usize
    } else {
        head_dim
    };
    let rotated_pairs = (rotated_dims / 2).min(half_d);
    let mut inv_freq = vec![0.0f32; half_d];
    for (i, slot) in inv_freq.iter_mut().enumerate().take(rotated_pairs) {
        let exponent = (2 * i) as f32 / (head_dim as f32);
        *slot = 1.0f32 / (factor * theta.powf(exponent));
    }
    inv_freq
}

// ============================================================================
// Gemma4MetalModel
// ============================================================================

pub struct Gemma4MetalModel {
    pub ctx: MetalContext,
    pub config: ModelConfig,
    embed_tokens: MetalWeightMatrix,
    embed_scale: f32,
    layers: Vec<Gemma4Layer>,
    final_norm: MetalBuffer,
    lm_head: Option<MetalWeightMatrix>,
    ple_model: Option<Gemma4PleModelWeights>,
    vision_tower: Option<Gemma4MetalVisionTower>,
    inv_freq_sliding: MetalBuffer,
    inv_freq_full: MetalBuffer,
    active_weight_bytes: usize,
    total_weight_bytes: usize,
    scratch: Gemma4Scratch,
}

impl Gemma4MetalModel {
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let config = ModelConfig::from_dir(model_dir)?;
        let store = SafetensorsStore::open_dir(model_dir)?;
        Self::load(config, &store)
    }

    pub fn load(config: ModelConfig, store: &SafetensorsStore) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let mut shard_cache: HashMap<usize, MetalBuffer> = HashMap::new();
        ctx.prewarm_aligned_shards(store.shards(), &mut shard_cache, false)?;
        ctx.warm_gemma4_pipelines();

        let qcfg = config.quantization.as_ref();
        let default_bits = qcfg.map_or(4, |q| q.bits);
        let default_group = qcfg.map_or(64, |q| q.group_size);
        let resolve_q = |prefix: &str| -> (u32, usize) {
            qcfg.map_or((default_bits, default_group), |q| q.for_prefix(prefix))
        };

        let (lm_prefix, lm_head_prefix) = if store.contains("language_model.model.embed_tokens.weight") {
            ("language_model.model", "language_model.lm_head")
        } else if store.contains("model.language_model.embed_tokens.weight") {
            ("model.language_model", "lm_head")
        } else {
            ("model", "lm_head")
        };

        let h = config.hidden_size;
        let embed_prefix = format!("{lm_prefix}.embed_tokens");
        let (eb, eg) = resolve_q(&embed_prefix);
        let embed_wm = store.load_weight_matrix(&embed_prefix, h, eb, eg)?;
        let embed_tokens = ctx.bind_weight_matrix(&embed_wm, &mut shard_cache)?;

        let first_kv_shared = config
            .num_hidden_layers
            .saturating_sub(config.num_kv_shared_layers);
        let mut last_kv_by_sliding = [0usize; 2];

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut active_weight_bytes = 0usize;
        let mut total_weight_bytes = embed_tokens.byte_len();

        let num_experts = config.num_experts;
        let top_k = config.gemma4_top_k_experts();
        let moe_inter = config.moe_intermediate_size;
        let ple_dim = config.hidden_size_per_layer_input;

        for l in 0..config.num_hidden_layers {
            let p = format!("{lm_prefix}.layers.{l}");
            let is_sliding = config.gemma4_is_sliding_layer(l);
            let has_kv = l < first_kv_shared;
            let slot_kind = usize::from(is_sliding);
            if has_kv {
                last_kv_by_sliding[slot_kind] = l;
            }
            let kv_source_layer = if has_kv { l } else { last_kv_by_sliding[slot_kind] };
            let k_eq_v = config.gemma4_layer_k_eq_v(l);
            let hd = config.gemma4_layer_head_dim(l);
            let n_kv = config.gemma4_layer_kv_heads(l);
            let q_dim = config.num_attention_heads * hd;

            let input_layernorm =
                ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.input_layernorm.weight"))?)?;

            let q_name = format!("{p}.self_attn.q_proj");
            let (qb, qg) = resolve_q(&q_name);
            let q_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&q_name, h, qb, qg)?,
                &mut shard_cache,
            )?;

            let (k_proj, v_proj, k_norm) = if has_kv {
                let k_name = format!("{p}.self_attn.k_proj");
                let (kb, kg) = resolve_q(&k_name);
                let kp = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&k_name, h, kb, kg)?,
                    &mut shard_cache,
                )?;
                let vp = if k_eq_v {
                    None
                } else {
                    let v_name = format!("{p}.self_attn.v_proj");
                    let (vb, vg) = resolve_q(&v_name);
                    Some(ctx.bind_weight_matrix(
                        &store.load_weight_matrix(&v_name, h, vb, vg)?,
                        &mut shard_cache,
                    )?)
                };
                let kn = ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.self_attn.k_norm.weight"))?,
                )?;
                (Some(kp), vp, Some(kn))
            } else {
                (None, None, None)
            };

            let o_name = format!("{p}.self_attn.o_proj");
            let (ob, og) = resolve_q(&o_name);
            let o_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&o_name, q_dim, ob, og)?,
                &mut shard_cache,
            )?;

            let q_norm =
                ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.self_attn.q_norm.weight"))?)?;
            let post_attention_layernorm = ctx.from_f32_slice(
                &store.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"))?,
            )?;
            let pre_feedforward_layernorm = ctx.from_f32_slice(
                &store.load_f32_vec(&format!("{p}.pre_feedforward_layernorm.weight"))?,
            )?;
            let post_feedforward_layernorm = ctx.from_f32_slice(
                &store.load_f32_vec(&format!("{p}.post_feedforward_layernorm.weight"))?,
            )?;

            let is_kv_shared_layer = l >= first_kv_shared && first_kv_shared > 0;
            let inter = config.intermediate_size
                * if config.use_double_wide_mlp && is_kv_shared_layer {
                    2
                } else {
                    1
                };
            let mg_name = format!("{p}.mlp.gate_proj");
            let mu_name = format!("{p}.mlp.up_proj");
            let md_name = format!("{p}.mlp.down_proj");
            let (mgb, mgg) = resolve_q(&mg_name);
            let (mub, mug) = resolve_q(&mu_name);
            let (mdb, mdg) = resolve_q(&md_name);
            let mlp = Gemma4DenseMlp {
                gate_proj: ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&mg_name, h, mgb, mgg)?,
                    &mut shard_cache,
                )?,
                up_proj: ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&mu_name, h, mub, mug)?,
                    &mut shard_cache,
                )?,
                down_proj: ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&md_name, inter, mdb, mdg)?,
                    &mut shard_cache,
                )?,
                intermediate_size: inter,
            };

            let attn_bytes = q_proj.byte_len()
                + k_proj.as_ref().map_or(0, MetalWeightMatrix::byte_len)
                + v_proj.as_ref().map_or(0, MetalWeightMatrix::byte_len)
                + o_proj.byte_len();
            let mlp_bytes = mlp.gate_proj.byte_len()
                + mlp.up_proj.byte_len()
                + mlp.down_proj.byte_len();
            active_weight_bytes += attn_bytes + mlp_bytes;
            total_weight_bytes += attn_bytes + mlp_bytes;

            let moe = if config.enable_moe_block && num_experts > 0 {
                let mut r_scale = store.load_f32_vec(&format!("{p}.router.scale"))?;
                let inv_root = (h as f32).powf(-0.5);
                for x in &mut r_scale {
                    *x *= inv_root;
                }
                let router_scale_norm = ctx.from_f32_slice(&r_scale)?;
                let r_name = format!("{p}.router.proj");
                let (rb, rg) = resolve_q(&r_name);
                let router_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&r_name, h, rb, rg)?,
                    &mut shard_cache,
                )?;
                let per_expert_scale =
                    ctx.from_f32_slice(&store.load_f32_vec(&format!("{p}.router.per_expert_scale"))?)?;

                let (gw, gs, gb_t, _gbits, ggrp) = store.load_stacked_q4_tensors(
                    &format!("{p}.experts.switch_glu.gate_proj"),
                    num_experts,
                    moe_inter,
                    h,
                )?;
                let (uw, us, ub_t, _ubits, ugrp) = store.load_stacked_q4_tensors(
                    &format!("{p}.experts.switch_glu.up_proj"),
                    num_experts,
                    moe_inter,
                    h,
                )?;
                let (dw, ds, db_t, _dbits, dgrp) = store.load_stacked_q4_tensors(
                    &format!("{p}.experts.switch_glu.down_proj"),
                    num_experts,
                    h,
                    moe_inter,
                )?;
                let switch_gate = ctx.bind_stacked_q4_weights(
                    &gw, &gs, &gb_t, num_experts, moe_inter, h, ggrp, &mut shard_cache,
                )?;
                let switch_up = ctx.bind_stacked_q4_weights(
                    &uw, &us, &ub_t, num_experts, moe_inter, h, ugrp, &mut shard_cache,
                )?;
                let switch_down = ctx.bind_stacked_q4_weights(
                    &dw, &ds, &db_t, num_experts, h, moe_inter, dgrp, &mut shard_cache,
                )?;
                let pre_ffn_norm_2 = ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.pre_feedforward_layernorm_2.weight"))?,
                )?;
                let post_ffn_norm_1 = ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.post_feedforward_layernorm_1.weight"))?,
                )?;
                let post_ffn_norm_2 = ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.post_feedforward_layernorm_2.weight"))?,
                )?;

                let expert_total =
                    switch_gate.byte_len + switch_up.byte_len + switch_down.byte_len;
                let expert_active = (expert_total / num_experts.max(1)) * top_k;
                active_weight_bytes += router_proj.byte_len() + expert_active;
                total_weight_bytes += router_proj.byte_len() + expert_total;

                Some(Gemma4MoeBlock {
                    router_scale_norm,
                    router_proj,
                    per_expert_scale,
                    switch_gate,
                    switch_up,
                    switch_down,
                    pre_ffn_norm_2,
                    post_ffn_norm_1,
                    post_ffn_norm_2,
                })
            } else {
                None
            };

            let ple = if ple_dim > 0 {
                let g_name = format!("{p}.per_layer_input_gate");
                let pr_name = format!("{p}.per_layer_projection");
                let (gb_i, gg_i) = resolve_q(&g_name);
                let (pb_i, pg_i) = resolve_q(&pr_name);
                let gate = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&g_name, h, gb_i, gg_i)?,
                    &mut shard_cache,
                )?;
                let projection = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&pr_name, ple_dim, pb_i, pg_i)?,
                    &mut shard_cache,
                )?;
                let post_norm = ctx.from_f32_slice(
                    &store.load_f32_vec(&format!("{p}.post_per_layer_input_norm.weight"))?,
                )?;
                active_weight_bytes += gate.byte_len() + projection.byte_len();
                total_weight_bytes += gate.byte_len() + projection.byte_len();
                Some(Gemma4PleLayer {
                    gate,
                    projection,
                    post_norm,
                })
            } else {
                None
            };

            let layer_scalar = if store.contains(&format!("{p}.layer_scalar")) {
                store.load_f32_vec(&format!("{p}.layer_scalar"))?[0]
            } else {
                1.0
            };

            layers.push(Gemma4Layer {
                is_sliding,
                has_kv,
                kv_source_layer,
                k_eq_v,
                head_dim: hd,
                n_kv_heads: n_kv,
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                mlp,
                moe,
                post_feedforward_layernorm,
                ple,
                layer_scalar,
            });
        }

        let final_norm =
            ctx.from_f32_slice(&store.load_f32_vec(&format!("{lm_prefix}.norm.weight"))?)?;

        let lm_head = if !config.tie_word_embeddings && store.contains(&format!("{lm_head_prefix}.weight")) {
            let (lb, lg) = resolve_q(lm_head_prefix);
            let wm = store.load_weight_matrix(lm_head_prefix, h, lb, lg)?;
            let bound = ctx.bind_weight_matrix(&wm, &mut shard_cache)?;
            active_weight_bytes += bound.byte_len();
            total_weight_bytes += bound.byte_len();
            Some(bound)
        } else {
            active_weight_bytes += embed_tokens.byte_len();
            None
        };

        let ple_model = if ple_dim > 0 {
            let ep_name = format!("{lm_prefix}.embed_tokens_per_layer");
            let pp_name = format!("{lm_prefix}.per_layer_model_projection");
            let (epb, epg) = resolve_q(&ep_name);
            let (ppb, ppg) = resolve_q(&pp_name);
            let embed_tokens_per_layer = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&ep_name, config.num_hidden_layers * ple_dim, epb, epg)?,
                &mut shard_cache,
            )?;
            let per_layer_model_projection = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&pp_name, h, ppb, ppg)?,
                &mut shard_cache,
            )?;
            let per_layer_projection_norm = ctx.from_f32_slice(
                &store.load_f32_vec(&format!("{lm_prefix}.per_layer_projection_norm.weight"))?,
            )?;
            active_weight_bytes += per_layer_model_projection.byte_len();
            total_weight_bytes +=
                embed_tokens_per_layer.byte_len() + per_layer_model_projection.byte_len();
            Some(Gemma4PleModelWeights {
                embed_tokens_per_layer,
                per_layer_model_projection,
                per_layer_projection_norm,
            })
        } else {
            None
        };

        let vision_tower = if let Some(vcfg) = &config.gemma4_vision_config {
            if store.contains("vision_tower.patch_embedder.input_proj.weight")
                || store.contains("model.vision_tower.patch_embedder.input_proj.weight")
            {
                Some(Gemma4MetalVisionTower::load(
                    &ctx,
                    store,
                    vcfg,
                    h,
                    default_bits,
                    default_group,
                    &mut shard_cache,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let (sl_theta, sl_pf, sl_fac, sl_prop) = config.gemma4_rope_params(true);
        let (fl_theta, fl_pf, fl_fac, fl_prop) = config.gemma4_rope_params(false);
        let inv_freq_sliding = ctx.from_f32_slice(&build_gemma4_inv_freq(
            config.head_dim(),
            sl_theta,
            sl_pf,
            sl_fac,
            sl_prop,
        ))?;
        let inv_freq_full = ctx.from_f32_slice(&build_gemma4_inv_freq(
            config.global_head_dim.unwrap_or_else(|| config.head_dim()),
            fl_theta,
            fl_pf,
            fl_fac,
            fl_prop,
        ))?;

        let scratch = Gemma4Scratch::new(&ctx, &config, 16)?;
        let embed_scale = (h as f32).sqrt();

        Ok(Self {
            ctx,
            config,
            embed_tokens,
            embed_scale,
            layers,
            final_norm,
            lm_head,
            ple_model,
            vision_tower,
            inv_freq_sliding,
            inv_freq_full,
            active_weight_bytes,
            total_weight_bytes,
            scratch,
        })
    }

    pub fn active_weight_bytes(&self) -> usize {
        self.active_weight_bytes
    }

    pub fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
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

    pub fn has_vision(&self) -> bool {
        self.vision_tower.is_some()
    }

    pub fn create_state(&self, max_seq_len: usize) -> Result<Gemma4MetalState> {
        Gemma4MetalState::new(&self.ctx, &self.config, max_seq_len)
    }

    /// Builds Gemma 4 chat prompt tokens with optional `<|image>...<image|>` blocks and `<|think|>`.
    pub fn build_prompt_tokens(
        &self,
        tokenizer: &BpeTokenizer,
        system: Option<&str>,
        user_prompt: &str,
        images: &[Gemma4PreprocessedImage],
        think: bool,
    ) -> Result<Vec<u32>> {
        let mut user_content = String::new();
        for img in images {
            user_content.push_str("<|image>");
            for _ in 0..img.num_soft_tokens {
                user_content.push_str("<|image|>");
            }
            user_content.push_str("<image|>");
        }
        user_content.push_str(user_prompt.trim());

        let mut msgs: Vec<(&str, &str)> = Vec::new();
        if let Some(sys) = system {
            msgs.push(("system", sys));
        }
        msgs.push(("user", &user_content));
        let formatted = tokenizer.format_gemma4_messages(&msgs, think);
        Ok(tokenizer.encode(&formatted))
    }

    /// Builds Gemma 4 chat prompt tokens for an arbitrary multi-turn message list.
    pub fn build_messages_tokens(
        &self,
        tokenizer: &BpeTokenizer,
        messages: &[(String, String)],
        images: &[Gemma4PreprocessedImage],
        think: bool,
    ) -> Result<Vec<u32>> {
        let mut img_iter = images.iter();
        let expanded: Vec<(String, String)> = messages
            .iter()
            .map(|(role, content)| {
                let mut out = String::with_capacity(content.len());
                let mut rest = content.as_str();
                while let Some(pos) = rest.find("<|image|>") {
                    out.push_str(&rest[..pos]);
                    if let Some(img) = img_iter.next() {
                        out.push_str("<|image>");
                        for _ in 0..img.num_soft_tokens {
                            out.push_str("<|image|>");
                        }
                        out.push_str("<image|>");
                    } else {
                        out.push_str("<|image|>");
                    }
                    rest = &rest[pos + "<|image|>".len()..];
                }
                out.push_str(rest);
                (role.clone(), out)
            })
            .collect();
        let refs: Vec<(&str, &str)> = expanded
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect();
        let formatted = tokenizer.format_gemma4_messages(&refs, think);
        Ok(tokenizer.encode(&formatted))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_submit(
        &mut self,
        tokens: &[u32],
        vis_splice: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        vis_block_ids: Option<&MetalBuffer>,
        state: &mut Gemma4MetalState,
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
                "context length exceeded: {} > {}",
                start_pos + seq_len,
                state.max_seq_len
            )));
        }
        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx)?;
        }
        if self.config.enable_moe_block && seq_len >= 4 {
            let needed = seq_len * self.config.gemma4_top_k_experts() * self.config.hidden_size;
            self.scratch.ensure_moe_down_slots(&self.ctx, needed)?;
        }

        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let sliding_window = self.config.sliding_window.unwrap_or(1024);
        let num_experts = self.config.num_experts;
        let top_k = self.config.gemma4_top_k_experts();

        if gpu_in_slot.is_none() {
            self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(tokens);
        }

        let batch = self.ctx.begin_serial_batch_with_event(pipelined && wait_prev_event)?;
        let dq_scratch = if seq_len >= 16 {
            self.scratch.dequant_scratch.as_ref()
        } else {
            None
        };

        // 1. Token embeddings * sqrt(hidden_size)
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
        batch.encode_scale_f16_inplace(&self.scratch.hidden, seq_len * h, self.embed_scale);

        // Optional Vision soft-token splice (replaces `<|image|>` embeddings post-scaling)
        if let Some((vis_embeds, dst_positions, n_vis)) = vis_splice {
            batch.encode_splice_vision_embeds(&self.scratch.hidden, vis_embeds, dst_positions, n_vis, h);
        }

        // Optional Per-Layer Embeddings (PLE for E2B / E4B; skipped when hidden_size_per_layer_input == 0)
        let ple_dim = self.config.hidden_size_per_layer_input;
        let has_ple = ple_dim > 0 && self.ple_model.is_some();
        if has_ple {
            let pm = self.ple_model.as_ref().unwrap();
            let ple_all = self.scratch.ple_all.as_ref().unwrap();
            let ple_proj = self.scratch.ple_proj.as_ref().unwrap();
            let total_ple = self.config.num_hidden_layers * ple_dim;
            if let Some(in_slot) = gpu_in_slot {
                batch.encode_embedding_at_offset(
                    &pm.embed_tokens_per_layer,
                    &self.scratch.argmax_out,
                    in_slot * 4,
                    1,
                    ple_all,
                );
            } else {
                batch.encode_embedding(
                    &pm.embed_tokens_per_layer,
                    &self.scratch.token_ids,
                    seq_len,
                    ple_all,
                );
            }
            batch.encode_scale_f16_inplace(ple_all, seq_len * total_ple, (ple_dim as f32).sqrt());
            batch.encode_linear_with_scratch(
                &self.scratch.hidden,
                seq_len,
                &pm.per_layer_model_projection,
                None,
                ple_proj,
                dq_scratch,
            );
            batch.encode_scale_f16_inplace(ple_proj, seq_len * total_ple, (h as f32).powf(-0.5));
            batch.encode_rms_norm_inplace(
                ple_proj,
                &pm.per_layer_projection_norm,
                seq_len * self.config.num_hidden_layers,
                ple_dim,
                eps,
            );
            batch.encode_add_inplace(ple_all, ple_proj, seq_len * total_ple);
            batch.encode_scale_f16_inplace(ple_all, seq_len * total_ple, 2.0f32.powf(-0.5));
        }

        // 2. Transformer Decoder Layers
        for layer in &self.layers {
            let hd = layer.head_dim;
            let n_kv = layer.n_kv_heads;
            let kv_slot = state.kv[layer.kv_source_layer].as_ref().unwrap();
            let inv_freq = if layer.is_sliding {
                &self.inv_freq_sliding
            } else {
                &self.inv_freq_full
            };

            // 2a. Input RMSNorm + Q/K/V projections
            batch.encode_rms_norm(
                &self.scratch.hidden,
                0,
                &layer.input_layernorm,
                &self.scratch.normed,
                seq_len,
                h,
                eps,
            );

            if layer.has_kv {
                let k_proj = layer.k_proj.as_ref().unwrap();
                if let Some(v_proj) = layer.v_proj.as_ref() {
                    // Sliding layer: separate Q, K, V
                    let fused = if seq_len == 1 {
                        batch.try_encode_qmv_qkv(
                            &self.scratch.normed,
                            &layer.q_proj,
                            None,
                            k_proj,
                            None,
                            v_proj,
                            None,
                            &self.scratch.q_buf,
                            &self.scratch.k_buf,
                            &self.scratch.v_buf,
                        )
                    } else {
                        batch.try_encode_qmm_i8_qkv(
                            &self.scratch.normed,
                            seq_len,
                            &layer.q_proj,
                            None,
                            k_proj,
                            None,
                            v_proj,
                            None,
                            &self.scratch.q_buf,
                            &self.scratch.k_buf,
                            &self.scratch.v_buf,
                            dq_scratch,
                        )
                    };
                    if !fused {
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &layer.q_proj,
                            None,
                            &self.scratch.q_buf,
                            dq_scratch,
                        );
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            k_proj,
                            None,
                            &self.scratch.k_buf,
                            dq_scratch,
                        );
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            v_proj,
                            None,
                            &self.scratch.v_buf,
                            dq_scratch,
                        );
                    }
                } else {
                    // Full layer with k_eq_v = true: Q and K only!
                    let fused = seq_len > 1
                        && batch.try_encode_qmm_i8_pair(
                            &self.scratch.normed,
                            seq_len,
                            &layer.q_proj,
                            &self.scratch.q_buf,
                            k_proj,
                            &self.scratch.k_buf,
                            dq_scratch,
                        );
                    if !fused {
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &layer.q_proj,
                            None,
                            &self.scratch.q_buf,
                            dq_scratch,
                        );
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            k_proj,
                            None,
                            &self.scratch.k_buf,
                            dq_scratch,
                        );
                    }
                }
            } else {
                // KV-shared layer: Q only
                batch.encode_linear_with_scratch(
                    &self.scratch.normed,
                    seq_len,
                    &layer.q_proj,
                    None,
                    &self.scratch.q_buf,
                    dq_scratch,
                );
            }

            // 2b. Fused Q-norm + RoPE + K-norm + RoPE + K/V cache write + V-norm(no scale)
            let k_norm_buf = layer.k_norm.as_ref().unwrap_or(&layer.q_norm);
            batch.encode_gemma4_qkv_norm_rope_kv_write(
                &self.scratch.q_buf,
                &self.scratch.k_buf,
                &self.scratch.v_buf,
                &layer.q_norm,
                k_norm_buf,
                inv_freq,
                &kv_slot.k,
                &kv_slot.v,
                seq_len,
                n_heads,
                n_kv,
                hd,
                start_pos,
                state.max_seq_len,
                layer.has_kv,
                layer.k_eq_v,
                eps,
            );

            // 2c. Scaled Dot-Product Attention (scale = 1.0!)
            let layer_window = if layer.is_sliding { sliding_window } else { 0 };
            if seq_len == 1 {
                batch.encode_gemma4_sdpa_decode(
                    &self.scratch.q_buf,
                    &kv_slot.k,
                    &kv_slot.v,
                    &self.scratch.sdpa_m,
                    &self.scratch.sdpa_l,
                    &self.scratch.sdpa_o,
                    &self.scratch.attn_out,
                    start_pos,
                    state.max_seq_len,
                    n_heads,
                    n_kv,
                    hd,
                    1.0,
                    layer_window,
                    32,
                );
            } else {
                batch.encode_gemma4_sdpa_prefill(
                    &self.scratch.q_buf,
                    &kv_slot.k,
                    &kv_slot.v,
                    vis_block_ids,
                    &self.scratch.attn_out,
                    seq_len,
                    start_pos,
                    state.max_seq_len,
                    n_heads,
                    n_kv,
                    hd,
                    1.0,
                    layer_window,
                );
            }

            // 2d. Output projection + fused post_attention_layernorm + residual add
            batch.encode_linear_with_scratch(
                &self.scratch.attn_out,
                seq_len,
                &layer.o_proj,
                None,
                &self.scratch.proj_out,
                dq_scratch,
            );
            batch.encode_gemma4_post_norm_add_scale(
                &self.scratch.proj_out,
                &layer.post_attention_layernorm,
                &self.scratch.hidden,
                seq_len,
                h,
                eps,
                1.0,
            );

            // 2e. Dense MLP branch (fused Gate+Up+GeGLU on decode, INT8 paired GEMM on prefill)
            batch.encode_rms_norm(
                &self.scratch.hidden,
                0,
                &layer.pre_feedforward_layernorm,
                &self.scratch.normed,
                seq_len,
                h,
                eps,
            );
            let fused_geglu = seq_len == 1
                && batch.try_encode_qmv_geglu(
                    &self.scratch.normed,
                    &layer.mlp.gate_proj,
                    &layer.mlp.up_proj,
                    &self.scratch.mlp_gate,
                );
            if !fused_geglu {
                let paired_mlp = seq_len > 1
                    && batch.try_encode_qmm_i8_pair(
                        &self.scratch.normed,
                        seq_len,
                        &layer.mlp.gate_proj,
                        &self.scratch.mlp_gate,
                        &layer.mlp.up_proj,
                        &self.scratch.mlp_up,
                        dq_scratch,
                    );
                if !paired_mlp {
                    batch.encode_linear_with_scratch(
                        &self.scratch.normed,
                        seq_len,
                        &layer.mlp.gate_proj,
                        None,
                        &self.scratch.mlp_gate,
                        dq_scratch,
                    );
                    batch.encode_linear_with_scratch(
                        &self.scratch.normed,
                        seq_len,
                        &layer.mlp.up_proj,
                        None,
                        &self.scratch.mlp_up,
                        dq_scratch,
                    );
                }
                batch.encode_geglu_f16_inplace(
                    &self.scratch.mlp_gate,
                    &self.scratch.mlp_up,
                    seq_len * layer.mlp.intermediate_size,
                );
            }
            batch.encode_linear_with_scratch(
                &self.scratch.mlp_gate,
                seq_len,
                &layer.mlp.down_proj,
                None,
                &self.scratch.mlp_out,
                dq_scratch,
            );

            // 2f. Optional Sparse MoE branch + fused post-FFN combine + layer_scalar
            if let Some(moe) = layer.moe.as_ref() {
                // Router: rms_norm(hidden, router.scale * hidden^-0.5) -> router.proj -> top_k softmax * per_expert_scale
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    0,
                    &moe.router_scale_norm,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
                batch.encode_linear_f32out(
                    &self.scratch.normed,
                    seq_len,
                    &moe.router_proj,
                    None,
                    &self.scratch.router_logits,
                );
                batch.encode_gemma4_moe_router_topk(
                    &self.scratch.router_logits,
                    &moe.per_expert_scale,
                    &self.scratch.topk_ids,
                    &self.scratch.topk_weights,
                    seq_len,
                    num_experts,
                    top_k,
                );

                // Experts input: pre_feedforward_layernorm_2(hidden)
                batch.encode_rms_norm(
                    &self.scratch.hidden,
                    0,
                    &moe.pre_ffn_norm_2,
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );

                let used_gather = if seq_len >= 4 {
                    if let Some(down_slots) = self.scratch.moe_down_slots.as_ref() {
                        batch.try_encode_gemma4_moe_prefill_gather(
                            &self.scratch.normed,
                            &self.scratch.topk_ids,
                            &self.scratch.topk_weights,
                            &moe.switch_gate,
                            &moe.switch_up,
                            &moe.switch_down,
                            &self.scratch.moe_hidden,
                            down_slots,
                            &self.scratch.moe_sorted_pairs,
                            &self.scratch.moe_tile_exp_len,
                            &self.scratch.moe_tile_start,
                            &self.scratch.moe_total_tiles,
                            &self.scratch.moe_out,
                            seq_len,
                            top_k,
                            num_experts,
                        )
                    } else {
                        false
                    }
                } else {
                    false
                };

                if !used_gather {
                    batch.encode_moe_q4_gate_up_geglu(
                        &self.scratch.normed,
                        &self.scratch.topk_ids,
                        &moe.switch_gate,
                        &moe.switch_up,
                        &self.scratch.moe_hidden,
                        seq_len,
                        top_k,
                    );
                    batch.encode_gemma4_moe_q4_down_weighted(
                        &self.scratch.moe_hidden,
                        &self.scratch.topk_ids,
                        &self.scratch.topk_weights,
                        &moe.switch_down,
                        &self.scratch.moe_out,
                        seq_len,
                        top_k,
                    );
                }

                // Fused post_ffn_norm_1 + post_ffn_norm_2 + sum + post_ffn_norm + residual + * layer_scalar!
                batch.encode_gemma4_moe_post_combine(
                    &self.scratch.mlp_out,
                    &self.scratch.moe_out,
                    &moe.post_ffn_norm_1,
                    &moe.post_ffn_norm_2,
                    &layer.post_feedforward_layernorm,
                    &self.scratch.hidden,
                    seq_len,
                    h,
                    eps,
                    layer.layer_scalar,
                );
            } else {
                // Dense-only layer
                let post_scale = if layer.ple.is_some() { 1.0 } else { layer.layer_scalar };
                batch.encode_gemma4_post_norm_add_scale(
                    &self.scratch.mlp_out,
                    &layer.post_feedforward_layernorm,
                    &self.scratch.hidden,
                    seq_len,
                    h,
                    eps,
                    post_scale,
                );
                if let Some(ple_layer) = layer.ple.as_ref() {
                    let ple_gate_buf = self.scratch.ple_gate.as_ref().unwrap();
                    let ple_all = self.scratch.ple_all.as_ref().unwrap();
                    batch.encode_linear_with_scratch(
                        &self.scratch.hidden,
                        seq_len,
                        &ple_layer.gate,
                        None,
                        ple_gate_buf,
                        dq_scratch,
                    );
                    // Note: for single-layer PLE, gate = gelu_approx(gate) * ple_all[layer]
                    // (Full multi-token stride slicing for E2B/E4B can be wired when seq_len == 1)
                    batch.encode_geglu_f16_inplace(ple_gate_buf, ple_all, seq_len * ple_dim);
                    batch.encode_linear_with_scratch(
                        ple_gate_buf,
                        seq_len,
                        &ple_layer.projection,
                        None,
                        &self.scratch.proj_out,
                        dq_scratch,
                    );
                    batch.encode_gemma4_post_norm_add_scale(
                        &self.scratch.proj_out,
                        &ple_layer.post_norm,
                        &self.scratch.hidden,
                        seq_len,
                        h,
                        eps,
                        layer.layer_scalar,
                    );
                }
            }
        }

        // 3. Final RMSNorm + LM Head (+ Softcap when sampling)
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        // Note: logit softcapping `cap * tanh(x / cap)` is strictly monotonic, so greedy argmax
        // is identical without materializing logits!
        if seq_len == 1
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
                // Fused LM-Head + Argmax wrote winning token directly!
            } else {
                batch.encode_linear_f32out(&self.scratch.normed, 1, head, None, &self.scratch.logits);
                if let Some(cap) = self.config.final_logit_softcapping {
                    if cap > 0.0 && !run_gpu_argmax {
                        batch.encode_logit_softcap_f32_inplace(
                            &self.scratch.logits,
                            self.config.vocab_size,
                            cap,
                        );
                    }
                }
                if run_gpu_argmax {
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

    fn forward_step(
        &mut self,
        tokens: &[u32],
        vis_splice: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        vis_block_ids: Option<&MetalBuffer>,
        state: &mut Gemma4MetalState,
        run_gpu_argmax: bool,
    ) -> Result<u32> {
        self.encode_and_submit(
            tokens,
            vis_splice,
            vis_block_ids,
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

    /// Generates tokens for text or multimodal (image + text) prompts on Metal 4 GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Gemma4PreprocessedImage],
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
        images: &[Gemma4PreprocessedImage],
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

        // 1. Encode images via 27-layer Metal 4 Vision Tower
        let t_vis = Instant::now();
        let mut vis_concat_f32: Vec<f32> = Vec::new();
        if !images.is_empty() {
            let vt = self.vision_tower.as_ref().ok_or_else(|| {
                ModelError::InvalidConfig("model has no vision_tower for image prompts".into())
            })?;
            for img in images {
                let vis_buf = vt.encode_image(&self.ctx, img)?;
                vis_concat_f32.extend(vis_buf.to_f32_vec_from_f16());
            }
        }
        let vision_ms = t_vis.elapsed().as_secs_f64() * 1000.0;

        let image_token_id = self.config.image_token_id.unwrap_or(258880);
        let dst_positions: Vec<u32> = prompt_tokens
            .iter()
            .enumerate()
            .filter_map(|(idx, &tok)| (tok == image_token_id).then_some(idx as u32))
            .collect();

        let (vis_bufs, vis_block_buf) = if !dst_positions.is_empty() {
            let expected = dst_positions.len() * self.config.hidden_size;
            if vis_concat_f32.len() != expected {
                return Err(ModelError::InvalidConfig(format!(
                    "image token count mismatch: {} tokens vs {} encoded visual embeddings",
                    dst_positions.len(),
                    vis_concat_f32.len() / self.config.hidden_size.max(1)
                )));
            }
            let v_emb = self.ctx.from_f16_of_f32_slice(&vis_concat_f32)?;
            let v_pos = self.ctx.from_u32_slice(&dst_positions)?;

            // Build contiguous vision block IDs for bidirectional vision attention overlay
            let use_bidir = self.config.use_bidirectional_attention.as_deref() == Some("vision");
            let vb = if use_bidir {
                let mut blocks = vec![-1i32; prompt_tokens.len()];
                let mut cur_block = -1i32;
                let mut in_vis = false;
                for (i, &tok) in prompt_tokens.iter().enumerate() {
                    if tok == image_token_id {
                        if !in_vis {
                            cur_block += 1;
                            in_vis = true;
                        }
                        blocks[i] = cur_block;
                    } else {
                        in_vis = false;
                    }
                }
                Some(self.ctx.from_i32_slice(&blocks)?)
            } else {
                None
            };
            (Some((v_emb, v_pos, dst_positions.len())), vb)
        } else {
            (None, None)
        };

        let max_seq =
            (prompt_tokens.len() + max_new_tokens + 16).min(self.config.max_position_embeddings);
        let mut state = self.create_state(max_seq)?;
        let (info, _) = self.generate_with_state(
            prompt_tokens,
            0,
            vis_bufs.as_ref().map(|(e, p, n)| (e, p, *n)),
            vis_block_buf.as_ref(),
            &mut state,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )?;
        Ok((info, vision_ms))
    }

    /// Text generation reusing an active [`Gemma4MetalState`] + LRU [`PrefixCache<Gemma4KvSnapshot>`].
    /// Falls back cleanly to uncached multimodal generation when `images` is non-empty.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Gemma4PreprocessedImage],
        working_state: &mut Option<Gemma4MetalState>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<Gemma4KvSnapshot>,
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

    /// Controlled Gemma 4 generation with prefix caching, optional custom logit picker,
    /// and early-stop support (`on_token` returning `false` halts generation immediately).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_prefix_cache_controlled<F>(
        &mut self,
        prompt_tokens: &[u32],
        images: &[Gemma4PreprocessedImage],
        working_state: &mut Option<Gemma4MetalState>,
        working_tokens: &mut Vec<u32>,
        prefix_cache: &mut PrefixCache<Gemma4KvSnapshot>,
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
        let max_reuse = prompt_tokens.len().saturating_sub(1);
        let live_lcp = if prefix_cache.is_enabled() {
            common_prefix_len(working_tokens, prompt_tokens).min(max_reuse)
        } else {
            0
        };
        let cache_lcp = if prefix_cache.is_enabled() {
            prefix_cache
                .lookup_truncatable(prompt_tokens)
                .map_or(0, |(_, l)| l)
        } else {
            0
        };

        let reuse_len = if live_lcp > 0 && live_lcp >= cache_lcp {
            if live_lcp < working_tokens.len() && working_tokens.len() >= 16 {
                prefix_cache.insert(working_tokens.clone(), state.snapshot());
            }
            state.truncate(live_lcp);
            prefix_cache.record_hit(live_lcp);
            live_lcp
        } else if cache_lcp > 0 {
            let outgoing =
                (working_tokens.len() >= 16).then(|| (working_tokens.clone(), state.snapshot()));
            if let Some(l) =
                prefix_cache.restore_truncatable(prompt_tokens, outgoing, |snapshot, len| {
                    state.restore_prefix(snapshot, len)
                })
            {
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

        let (info, final_tokens) = self.generate_with_state(
            prompt_tokens,
            reuse_len,
            None,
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
        *working_tokens = final_tokens;
        Ok((info, 0.0))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_with_state<F>(
        &mut self,
        prompt_tokens: &[u32],
        cached_prefix_len: usize,
        vis_ref: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        vis_block_buf: Option<&MetalBuffer>,
        state: &mut Gemma4MetalState,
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

        // 2. Prompt prefill (uncached suffix only!)
        let t_prefill = Instant::now();
        let raw_tok = self.forward_step(
            suffix,
            vis_ref,
            vis_block_buf,
            state,
            greedy,
        )?;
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

        // 3. Autoregressive decode (double-buffered async GPU pipeline for greedy)
        let mut generated = 0usize;
        let t_decode = Instant::now();
        if greedy {
            let next_tok = next_tok_opt.unwrap();
            if max_new_tokens > 0 && !eos_ids.contains(&next_tok) {
                let keep_going = on_token(next_tok);
                generated += 1;

                if keep_going && generated < max_new_tokens && state.seq_len < max_seq {
                    let mut cur_cmd = self.encode_and_submit(
                        &[],
                        None,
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
                            next_cmd = self.encode_and_submit(
                                &[],
                                None,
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
                let _ = self.forward_step(&[next_tok], None, None, state, false)?;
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
        let uncached_tokens = prompt_tokens.len().saturating_sub(cached_prefix_len);
        let prefill_tok_per_sec = if prompt_time_s > 0.0 {
            uncached_tokens as f64 / prompt_time_s
        } else {
            0.0
        };
        let decode_steps = generated.saturating_sub(1);
        let decode_tok_per_sec = if decode_s > 0.0 && decode_steps > 0 {
            decode_steps as f64 / decode_s
        } else {
            0.0
        };
        let effective_bandwidth_gbps = if decode_s > 0.0 && decode_steps > 0 {
            (decode_steps as f64 * self.active_weight_bytes as f64) / (decode_s * 1e9)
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

    pub fn benchmark(&mut self, prompt_len: usize, gen_len: usize) -> Result<TimeInfo> {
        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| 1000 + (i as u32 % 5000))
            .collect();
        // Warmup run (tiny 4 -> 2) so Metal shader caches are hot
        let _ = self.generate_multimodal(&prompt[..prompt_len.min(8)], &[], 2, 0.0, 1.0, 42, &[], |_| {})?;
        let (info, _) = self.generate_multimodal(&prompt, &[], gen_len, 0.0, 1.0, 42, &[], |_| {})?;
        Ok(info)
    }
}
