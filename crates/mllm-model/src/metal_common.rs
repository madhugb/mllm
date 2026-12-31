//! Shared Metal model-engine plumbing used across `metal_transformer`,
//! `gemma4_metal`, and `qwen3_5_metal`.

use mllm_core::metal::{MetalBuffer, MetalContext};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::error::Result;
use crate::safetensors::SafetensorsStore;

/// 40 MB (20M FP16 elems) partitioned for double-buffered One-Shot INT8 Metal 4
/// Neural Accelerator QMM: `[0..8MB) xq`, `[8..9MB) scales`, `[9..24MB) wi0`, `[24..39MB) wi1`.
pub const DEQUANT_SCRATCH_F16_ELEMS: usize = 20 * 1024 * 1024;

#[inline]
pub fn ensure_dequant_scratch(slot: &mut Option<MetalBuffer>, ctx: &MetalContext) -> Result<()> {
    if slot.is_none() {
        *slot = Some(ctx.alloc_f16(DEQUANT_SCRATCH_F16_ELEMS)?);
    }
    Ok(())
}

#[inline]
pub fn ensure_moe_down_slots(
    slot: &mut Option<MetalBuffer>,
    cap: &mut usize,
    ctx: &MetalContext,
    needed_elems: usize,
) -> Result<()> {
    if slot.is_none() || *cap < needed_elems {
        *slot = Some(ctx.alloc_f16(needed_elems)?);
        *cap = needed_elems;
    }
    Ok(())
}

#[inline]
pub fn recommended_max_working_set_gb(ctx: &MetalContext) -> f64 {
    ctx.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
}

pub fn load_optional_metal_vec(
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

#[inline]
pub fn argmax_slice(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

pub fn logits_to_probs(logits: &[f32], temperature: f32, top_p: f32) -> Vec<f32> {
    let inv_t = 1.0f32 / temperature.max(1e-6);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - max_l) * inv_t).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut idx: Vec<(usize, f32)> = probs
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, p)| p > 1e-7)
            .collect();
        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut cum = 0.0f32;
        let mut keep = vec![false; probs.len()];
        for &(i, p) in &idx {
            keep[i] = true;
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        let mut kept_sum = 0.0f32;
        for (i, p) in probs.iter_mut().enumerate() {
            if !keep[i] {
                *p = 0.0;
            } else {
                kept_sum += *p;
            }
        }
        if kept_sum > 0.0 {
            let inv = 1.0 / kept_sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
    }
    probs
}

pub fn sample_from_probs(probs: &[f32], rng: &mut ChaCha8Rng) -> u32 {
    let r: f32 = rng.random();
    let mut cum = 0.0f32;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cum += p;
            if r < cum {
                return i as u32;
            }
        }
    }
    last_nz as u32
}
