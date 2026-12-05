use std::collections::HashMap;
use std::path::Path;

use image::imageops::FilterType;
use image::GenericImageView;
use mllm_core::metal::{MetalBuffer, MetalContext};

use crate::config::{ModelConfig, PreprocessorConfig, VisionConfig};
use crate::error::{ModelError, Result};
use crate::safetensors::SafetensorsStore;

/// Preprocessed image ready for Qwen3-VL / Qwen3.5 `VisionModel`.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Grid dimensions `[t=1, grid_h, grid_w]` in patch units (before spatial 2x2 merge).
    pub grid_thw: [usize; 3],
    /// Flattened patch tensor `[num_patches, temporal_patch_size * patch_size * patch_size * 3]`
    /// in `(bh, bw, mh, mw)` block order and `(t, kh, kw, c)` inner NDHWC layout matching MLX `Conv3d`.
    pub patches: Vec<f32>,
    /// Number of merged visual tokens injected into the LLM (`(grid_h / merge) * (grid_w / merge)`).
    pub num_merged_tokens: usize,
}

/// Exact Qwen2VL / Qwen3VL `smart_resize`: resizes `(height, width)` to multiples of `factor`
/// within `[min_pixels, max_pixels]` while preserving aspect ratio.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(ModelError::InvalidConfig("image dimensions must be > 0".into()));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > 200.0 {
        return Err(ModelError::InvalidConfig(format!(
            "image aspect ratio {ratio:.1} exceeds 200"
        )));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / f).round() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = (((height as f64 / beta / f).floor() as usize).max(1)) * factor;
        w_bar = (((width as f64 / beta / f).floor() as usize).max(1)) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (((height as f64 * beta / f).ceil() as usize).max(1)) * factor;
        w_bar = (((width as f64 * beta / f).ceil() as usize).max(1)) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Loads and preprocesses an image file on disk into Qwen3.5 ViT patches.
pub fn preprocess_image_path(
    path: &Path,
    vcfg: &VisionConfig,
    pp: &PreprocessorConfig,
) -> Result<PreprocessedImage> {
    let bytes = std::fs::read(path)?;
    preprocess_image_bytes(&bytes, vcfg, pp)
}

/// Decodes raw PNG/JPEG/WebP/BMP/GIF bytes and preprocesses into Qwen3.5 ViT patches.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    vcfg: &VisionConfig,
    pp: &PreprocessorConfig,
) -> Result<PreprocessedImage> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| ModelError::InvalidConfig(format!("failed to decode image: {e}")))?;
    let (orig_w, orig_h) = img.dimensions();

    let patch = vcfg.patch_size;
    let merge = vcfg.spatial_merge_size;
    let t_patch = vcfg.temporal_patch_size;
    let factor = patch * merge;

    let min_pixels = pp.size.as_ref().map_or(65536, |s| s.shortest_edge).max(factor * factor);
    // Cap max_pixels at 1,048,576 (1024x1024 -> 1024 LLM visual tokens) for crisp, fast inference
    let max_pixels = pp
        .size
        .as_ref()
        .map_or(1_048_576, |s| s.longest_edge)
        .min(1_048_576);

    let (new_h, new_w) = smart_resize(orig_h as usize, orig_w as usize, factor, min_pixels, max_pixels)?;
    let resized = img.resize_exact(new_w as u32, new_h as u32, FilterType::CatmullRom).to_rgb8();

    let grid_h = new_h / patch;
    let grid_w = new_w / patch;
    let merged_h = grid_h / merge;
    let merged_w = grid_w / merge;
    let num_patches = grid_h * grid_w;
    let patch_dim = t_patch * patch * patch * 3;
    let mut patches = vec![0.0f32; num_patches * patch_dim];

    let mean = pp.image_mean;
    let std = pp.image_std;

    // Order patches in (bh, bw, mh, mw) block order and inner (t, kh, kw, c) NDHWC order
    let mut p_idx = 0usize;
    for bh in 0..merged_h {
        for bw in 0..merged_w {
            for mh in 0..merge {
                for mw in 0..merge {
                    let py_base = (bh * merge + mh) * patch;
                    let px_base = (bw * merge + mw) * patch;
                    let dst_base = p_idx * patch_dim;
                    for t in 0..t_patch {
                        for kh in 0..patch {
                            let y = (py_base + kh) as u32;
                            for kw in 0..patch {
                                let x = (px_base + kw) as u32;
                                let rgb = resized.get_pixel(x, y).0;
                                let off = dst_base + ((t * patch + kh) * patch + kw) * 3;
                                patches[off] = (rgb[0] as f32 / 255.0 - mean[0]) / std[0];
                                patches[off + 1] = (rgb[1] as f32 / 255.0 - mean[1]) / std[1];
                                patches[off + 2] = (rgb[2] as f32 / 255.0 - mean[2]) / std[2];
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_thw: [1, grid_h, grid_w],
        patches,
        num_merged_tokens: merged_h * merged_w,
    })
}

/// Computes Qwen3.5 3D M-RoPE `position_ids` (`[3, seq_len]` flattened as `[t_ids..., h_ids..., w_ids...]`)
/// and `rope_delta` for autoregressive decode continuation.
pub fn compute_mrope_positions(
    tokens: &[u32],
    image_grids: &[[usize; 3]],
    cfg: &ModelConfig,
) -> (Vec<i32>, i32) {
    let seq_len = tokens.len();
    if image_grids.is_empty() {
        let mut pos = Vec::with_capacity(3 * seq_len);
        for _axis in 0..3 {
            for i in 0..seq_len {
                pos.push(i as i32);
            }
        }
        return (pos, 0);
    }

    let merge = cfg
        .vision_config
        .as_ref()
        .map_or(2, |v| v.spatial_merge_size);
    let image_token_id = cfg.image_token_id.unwrap_or(248056);

    let mut pos_t = Vec::with_capacity(seq_len);
    let mut pos_h = Vec::with_capacity(seq_len);
    let mut pos_w = Vec::with_capacity(seq_len);

    let mut st = 0usize;
    let mut max_pos: i32 = -1;

    for &[grid_t, grid_h, grid_w] in image_grids {
        let ed = tokens[st..]
            .iter()
            .position(|&tok| tok == image_token_id)
            .map(|rel| st + rel)
            .unwrap_or(seq_len);

        // Leading text tokens before this image
        let text_len = ed - st;
        let st_idx = if max_pos < 0 { 0 } else { max_pos + 1 };
        for i in 0..text_len {
            let p = st_idx + i as i32;
            pos_t.push(p);
            pos_h.push(p);
            pos_w.push(p);
            max_pos = max_pos.max(p);
        }

        // Image tokens: (t, h, w) coordinates offset by `st_idx + text_len`
        let llm_t = grid_t;
        let llm_h = grid_h / merge;
        let llm_w = grid_w / merge;
        let img_base = st_idx + text_len as i32;
        for ti in 0..llm_t {
            for hi in 0..llm_h {
                for wi in 0..llm_w {
                    let pt = img_base + ti as i32;
                    let ph = img_base + hi as i32;
                    let pw = img_base + wi as i32;
                    pos_t.push(pt);
                    pos_h.push(ph);
                    pos_w.push(pw);
                    max_pos = max_pos.max(pt).max(ph).max(pw);
                }
            }
        }

        st = ed + llm_t * llm_h * llm_w;
    }

    // Trailing text tokens after the last image
    if st < seq_len {
        let st_idx = if max_pos < 0 { 0 } else { max_pos + 1 };
        for i in 0..(seq_len - st) {
            let p = st_idx + i as i32;
            pos_t.push(p);
            pos_h.push(p);
            pos_w.push(p);
            max_pos = max_pos.max(p);
        }
    }

    let rope_delta = max_pos + 1 - seq_len as i32;
    let mut flat = Vec::with_capacity(3 * seq_len);
    flat.extend_from_slice(&pos_t);
    flat.extend_from_slice(&pos_h);
    flat.extend_from_slice(&pos_w);
    (flat, rope_delta)
}

/// Computes the Qwen3.5 interleaved M-RoPE axis selector `[0, 1, 2, 0, 1, 2, ...]`.
pub fn build_mrope_interleaved_selector(mrope_section: [usize; 3], freq_dim: usize) -> Vec<u32> {
    let mut selector = vec![0u32; freq_dim];
    for (dim, offset) in [(1usize, 1usize), (2usize, 2usize)] {
        let limit = (mrope_section[dim] * 3).min(freq_dim);
        let mut idx = offset;
        while idx < limit {
            selector[idx] = dim as u32;
            idx += 3;
        }
    }
    selector
}

// ============================================================================
// Metal Vision Tower (Qwen3-VL / Qwen3.5 27-layer ViT + Spatial PatchMerger)
// ============================================================================

struct MetalVisionBlock {
    norm1_w: MetalBuffer,
    norm1_b: MetalBuffer,
    qkv_w: MetalBuffer,
    qkv_b: MetalBuffer,
    proj_w: MetalBuffer,
    proj_b: MetalBuffer,
    norm2_w: MetalBuffer,
    norm2_b: MetalBuffer,
    fc1_w: MetalBuffer,
    fc1_b: MetalBuffer,
    fc2_w: MetalBuffer,
    fc2_b: MetalBuffer,
}

pub struct MetalVisionTower {
    pub config: VisionConfig,
    patch_proj_w: MetalBuffer, // BF16 [hidden_size, t*p*p*3]
    patch_proj_b: MetalBuffer, // F32 [hidden_size]
    pos_embed_cpu: Vec<f32>,   // [num_pos, hidden_size] for exact bilinear interpolation
    blocks: Vec<MetalVisionBlock>,
    merger_norm_w: MetalBuffer,
    merger_norm_b: MetalBuffer,
    merger_fc1_w: MetalBuffer,
    merger_fc1_b: MetalBuffer,
    merger_fc2_w: MetalBuffer,
    merger_fc2_b: MetalBuffer,
}

impl MetalVisionTower {
    pub fn load(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        vcfg: &VisionConfig,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<Self> {
        let vp = if store.contains("model.vision_tower.patch_embed.proj.weight") {
            "model.vision_tower"
        } else if store.contains("vision_tower.patch_embed.proj.weight") {
            "vision_tower"
        } else if store.contains("visual.patch_embed.proj.weight") {
            "visual"
        } else {
            "model.visual"
        };

        let patch_tensor = store.load_tensor(&format!("{vp}.patch_embed.proj.weight"))?;
        let is_cthw = patch_tensor.shape().len() == 2
            || (patch_tensor.shape().len() == 5
                && patch_tensor.shape()[1] == vcfg.in_channels
                && patch_tensor.shape()[4] == vcfg.patch_size);
        let patch_proj_w = if is_cthw {
            // Permute (O, C, T, H, W) -> (O, T, H, W, C) to match preprocess_image_bytes NDHWC layout
            let out_dim = vcfg.hidden_size;
            let c_dim = vcfg.in_channels;
            let t_dim = vcfg.temporal_patch_size;
            let p_dim = vcfg.patch_size;
            let in_dim = c_dim * t_dim * p_dim * p_dim;
            let src = patch_tensor.as_bytes();
            let elem_bytes = src.len() / (out_dim * in_dim);
            let mut dst = vec![0u8; out_dim * in_dim * elem_bytes];
            for o in 0..out_dim {
                let s_row = &src[o * in_dim * elem_bytes..(o + 1) * in_dim * elem_bytes];
                let d_row = &mut dst[o * in_dim * elem_bytes..(o + 1) * in_dim * elem_bytes];
                for c in 0..c_dim {
                    for ti in 0..t_dim {
                        for hi in 0..p_dim {
                            for wi in 0..p_dim {
                                let s_idx = ((c * t_dim + ti) * p_dim + hi) * p_dim + wi;
                                let d_idx = ((ti * p_dim + hi) * p_dim + wi) * c_dim + c;
                                d_row[d_idx * elem_bytes..(d_idx + 1) * elem_bytes]
                                    .copy_from_slice(&s_row[s_idx * elem_bytes..(s_idx + 1) * elem_bytes]);
                            }
                        }
                    }
                }
            }
            let permuted = mllm_core::tensor::Tensor::from_bytes(
                dst,
                vec![out_dim, in_dim],
                patch_tensor.dtype(),
            )?;
            ctx.bind_tensor(&permuted, shard_cache)?
        } else {
            ctx.bind_tensor(&patch_tensor, shard_cache)?
        };
        let patch_proj_b = ctx.from_f32_slice(&store.load_f32_vec(&format!("{vp}.patch_embed.proj.bias"))?)?;
        let pos_embed_cpu = store.load_f32_vec(&format!("{vp}.pos_embed.weight"))?;

        let mut blocks = Vec::with_capacity(vcfg.depth);
        for i in 0..vcfg.depth {
            let bp = format!("{vp}.blocks.{i}");
            blocks.push(MetalVisionBlock {
                norm1_w: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.norm1.weight"))?)?,
                norm1_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.norm1.bias"))?)?,
                qkv_w: ctx.bind_tensor(&store.load_tensor(&format!("{bp}.attn.qkv.weight"))?, shard_cache)?,
                qkv_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.attn.qkv.bias"))?)?,
                proj_w: ctx.bind_tensor(&store.load_tensor(&format!("{bp}.attn.proj.weight"))?, shard_cache)?,
                proj_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.attn.proj.bias"))?)?,
                norm2_w: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.norm2.weight"))?)?,
                norm2_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.norm2.bias"))?)?,
                fc1_w: ctx.bind_tensor(&store.load_tensor(&format!("{bp}.mlp.linear_fc1.weight"))?, shard_cache)?,
                fc1_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.mlp.linear_fc1.bias"))?)?,
                fc2_w: ctx.bind_tensor(&store.load_tensor(&format!("{bp}.mlp.linear_fc2.weight"))?, shard_cache)?,
                fc2_b: ctx.from_f32_slice(&store.load_f32_vec(&format!("{bp}.mlp.linear_fc2.bias"))?)?,
            });
        }

        let merger_norm_w = ctx.from_f32_slice(&store.load_f32_vec(&format!("{vp}.merger.norm.weight"))?)?;
        let merger_norm_b = ctx.from_f32_slice(&store.load_f32_vec(&format!("{vp}.merger.norm.bias"))?)?;
        let merger_fc1_w = ctx.bind_tensor(&store.load_tensor(&format!("{vp}.merger.linear_fc1.weight"))?, shard_cache)?;
        let merger_fc1_b = ctx.from_f32_slice(&store.load_f32_vec(&format!("{vp}.merger.linear_fc1.bias"))?)?;
        let merger_fc2_w = ctx.bind_tensor(&store.load_tensor(&format!("{vp}.merger.linear_fc2.weight"))?, shard_cache)?;
        let merger_fc2_b = ctx.from_f32_slice(&store.load_f32_vec(&format!("{vp}.merger.linear_fc2.bias"))?)?;

        Ok(Self {
            config: vcfg.clone(),
            patch_proj_w,
            patch_proj_b,
            pos_embed_cpu,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        })
    }

    /// Bilinear interpolation of learned 2D `pos_embed` permuted into `(bh, bw, mh, mw)` block order.
    fn interpolate_pos_embed(&self, grid_h: usize, grid_w: usize) -> Vec<f32> {
        let side = (self.config.num_position_embeddings as f64).sqrt().round() as usize;
        let dim = self.config.hidden_size;
        let merge = self.config.spatial_merge_size;
        let merged_h = grid_h / merge;
        let merged_w = grid_w / merge;

        let mut grid_emb = vec![0.0f32; grid_h * grid_w * dim];
        for r in 0..grid_h {
            let hf = if grid_h > 1 {
                (r as f32) * ((side - 1) as f32) / ((grid_h - 1) as f32)
            } else {
                0.0
            };
            let h0 = (hf.floor() as usize).min(side - 1);
            let h1 = (h0 + 1).min(side - 1);
            let dh = hf - h0 as f32;

            for c in 0..grid_w {
                let wf = if grid_w > 1 {
                    (c as f32) * ((side - 1) as f32) / ((grid_w - 1) as f32)
                } else {
                    0.0
                };
                let w0 = (wf.floor() as usize).min(side - 1);
                let w1 = (w0 + 1).min(side - 1);
                let dw = wf - w0 as f32;

                let w00 = (1.0 - dh) * (1.0 - dw);
                let w01 = (1.0 - dh) * dw;
                let w10 = dh * (1.0 - dw);
                let w11 = dh * dw;

                let e00 = &self.pos_embed_cpu[(h0 * side + w0) * dim..(h0 * side + w0 + 1) * dim];
                let e01 = &self.pos_embed_cpu[(h0 * side + w1) * dim..(h0 * side + w1 + 1) * dim];
                let e10 = &self.pos_embed_cpu[(h1 * side + w0) * dim..(h1 * side + w0 + 1) * dim];
                let e11 = &self.pos_embed_cpu[(h1 * side + w1) * dim..(h1 * side + w1 + 1) * dim];

                let dst = &mut grid_emb[(r * grid_w + c) * dim..(r * grid_w + c + 1) * dim];
                for d in 0..dim {
                    dst[d] = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
                }
            }
        }

        // Permute (grid_h, grid_w) -> (merged_h, merged_w, merge, merge)
        let mut out = vec![0.0f32; grid_h * grid_w * dim];
        let mut p = 0usize;
        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let r = bh * merge + mh;
                        let c = bw * merge + mw;
                        out[p * dim..(p + 1) * dim]
                            .copy_from_slice(&grid_emb[(r * grid_w + c) * dim..(r * grid_w + c + 1) * dim]);
                        p += 1;
                    }
                }
            }
        }
        out
    }

    /// Precomputes 2D Vision RoPE `(cos, sin)` tables `[num_patches, head_dim / 2]` in block order.
    fn compute_vision_rope(&self, grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        let half_d = head_dim / 2; // 36
        let quarter_d = half_d / 2; // 18
        let inv_freq: Vec<f32> = (0..quarter_d)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / half_d as f32))
            .collect();

        let merge = self.config.spatial_merge_size;
        let merged_h = grid_h / merge;
        let merged_w = grid_w / merge;
        let num_patches = grid_h * grid_w;
        let mut cos_tbl = Vec::with_capacity(num_patches * half_d);
        let mut sin_tbl = Vec::with_capacity(num_patches * half_d);

        for bh in 0..merged_h {
            for bw in 0..merged_w {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let r = (bh * merge + mh) as f32;
                        let c = (bw * merge + mw) as f32;
                        for &f in &inv_freq {
                            let a = r * f;
                            cos_tbl.push(a.cos());
                            sin_tbl.push(a.sin());
                        }
                        for &f in &inv_freq {
                            let a = c * f;
                            cos_tbl.push(a.cos());
                            sin_tbl.push(a.sin());
                        }
                    }
                }
            }
        }
        (cos_tbl, sin_tbl)
    }

    /// Runs the full 27-layer Metal ViT + Spatial PatchMerger on one preprocessed image,
    /// returning `[num_merged_tokens, out_hidden_size]` in FP16 on Metal GPU.
    pub fn encode_image(
        &self,
        ctx: &MetalContext,
        img: &PreprocessedImage,
    ) -> Result<MetalBuffer> {
        let [_, grid_h, grid_w] = img.grid_thw;
        let seq_len = grid_h * grid_w;
        let dim = self.config.hidden_size; // 1152
        let ff = self.config.intermediate_size; // 4304
        let n_heads = self.config.num_heads; // 16
        let head_dim = dim / n_heads; // 72
        let patch_dim = self.config.temporal_patch_size * self.config.patch_size * self.config.patch_size * self.config.in_channels;
        let merge_sq = self.config.spatial_merge_size * self.config.spatial_merge_size; // 4
        let merged_tokens = seq_len / merge_sq;
        let merged_dim = dim * merge_sq; // 4608
        let out_dim = self.config.out_hidden_size; // 2048

        let patches_buf = ctx.from_f16_of_f32_slice(&img.patches)?;
        let pos_emb_cpu = self.interpolate_pos_embed(grid_h, grid_w);
        let pos_emb_buf = ctx.from_f16_of_f32_slice(&pos_emb_cpu)?;
        let (cos_cpu, sin_cpu) = self.compute_vision_rope(grid_h, grid_w);
        let cos_buf = ctx.from_f32_slice(&cos_cpu)?;
        let sin_buf = ctx.from_f32_slice(&sin_cpu)?;

        let hidden = ctx.alloc_f16(seq_len * dim)?;
        let normed = ctx.alloc_f16(seq_len * dim)?;
        let qkv = ctx.alloc_f16(seq_len * dim * 3)?;
        let attn_out = ctx.alloc_f16(seq_len * dim)?;
        let proj_out = ctx.alloc_f16(seq_len * dim)?;
        let mlp_mid = ctx.alloc_f16(seq_len * ff)?;
        let merger_mid = ctx.alloc_f16(merged_tokens * merged_dim)?;
        let vis_out = ctx.alloc_f16(merged_tokens * out_dim)?;

        let batch = ctx.begin_batch()?;

        // 1. PatchEmbed Conv3d (equivalent to dense linear [seq_len, patch_dim] @ [dim, patch_dim]^T + bias)
        batch.encode_linear_bf16(
            &patches_buf,
            &self.patch_proj_w,
            Some(&self.patch_proj_b),
            &hidden,
            seq_len,
            dim,
            patch_dim,
        );
        batch.barrier();

        // 2. Add bilinear-interpolated positional embeddings
        batch.encode_add_inplace(&hidden, &pos_emb_buf, seq_len * dim);
        batch.barrier();

        // 3. 27 ViT transformer blocks (residual adds fused into subsequent LayerNorm!)
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            if b_idx == 0 {
                batch.encode_layer_norm(&hidden, &blk.norm1_w, &blk.norm1_b, &normed, seq_len, dim, 1e-6);
            } else {
                batch.encode_layer_norm_residual(
                    &hidden,
                    &proj_out,
                    &blk.norm1_w,
                    &blk.norm1_b,
                    &normed,
                    seq_len,
                    dim,
                    1e-6,
                );
            }
            batch.barrier();

            batch.encode_linear_bf16(&normed, &blk.qkv_w, Some(&blk.qkv_b), &qkv, seq_len, dim * 3, dim);
            batch.barrier();

            batch.encode_vision_qkv_rope_inplace(&qkv, &cos_buf, &sin_buf, seq_len, n_heads, head_dim);
            batch.barrier();

            batch.encode_vision_sdpa_bidirectional(&qkv, &attn_out, seq_len, n_heads, head_dim);
            batch.barrier();

            batch.encode_linear_bf16(&attn_out, &blk.proj_w, Some(&blk.proj_b), &proj_out, seq_len, dim, dim);
            batch.barrier();

            batch.encode_layer_norm_residual(
                &hidden,
                &proj_out,
                &blk.norm2_w,
                &blk.norm2_b,
                &normed,
                seq_len,
                dim,
                1e-6,
            );
            batch.barrier();

            batch.encode_linear_bf16(&normed, &blk.fc1_w, Some(&blk.fc1_b), &mlp_mid, seq_len, ff, dim);
            batch.barrier();

            batch.encode_gelu_tanh_inplace(&mlp_mid, seq_len * ff);
            batch.barrier();

            batch.encode_linear_bf16(&mlp_mid, &blk.fc2_w, Some(&blk.fc2_b), &proj_out, seq_len, dim, ff);
            batch.barrier();
        }

        // 4. Spatial PatchMerger: Fused final residual + LayerNorm(dim) -> fc1 -> GELU(exact) -> fc2
        batch.encode_layer_norm_residual(
            &hidden,
            &proj_out,
            &self.merger_norm_w,
            &self.merger_norm_b,
            &normed,
            seq_len,
            dim,
            1e-6,
        );
        batch.barrier();

        batch.encode_linear_bf16(
            &normed,
            &self.merger_fc1_w,
            Some(&self.merger_fc1_b),
            &merger_mid,
            merged_tokens,
            merged_dim,
            merged_dim,
        );
        batch.barrier();

        batch.encode_gelu_exact_inplace(&merger_mid, merged_tokens * merged_dim);
        batch.barrier();

        batch.encode_linear_bf16(
            &merger_mid,
            &self.merger_fc2_w,
            Some(&self.merger_fc2_b),
            &vis_out,
            merged_tokens,
            out_dim,
            merged_dim,
        );
        batch.commit_and_wait();

        Ok(vis_out)
    }
}
