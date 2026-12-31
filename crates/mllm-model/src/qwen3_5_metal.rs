use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use mllm_core::cpu_ops::{compute_rope_inv_freq, sample_token};
use mllm_core::metal::{InFlightCmd, MetalBuffer, MetalContext, MetalStackedMoeWeights, MetalWeightMatrix};
use mllm_core::{QuantizedTensor, Tensor, WeightMatrix};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::prefix_cache::{PrefixCache, PrefixSnapshot, pack_kv_f16, unpack_kv_f16};
use crate::qwen4_ple::NGramPleTable;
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
    idx_raw_k: Option<MetalBuffer>,   // Qwen4 QSA: F16 [max_seq_len * idx_hd]
    idx_block_k: Option<MetalBuffer>, // Qwen4 QSA: F16 [max_seq_len * idx_hd]
}

struct LinearAttnSlot {
    conv_state: MetalBuffer,             // F16 [(kernel_size - 1) * conv_dim]
    ssm_state: MetalBuffer,              // F32 [Hv * Dv * Dk]
    ple_conv_state: Option<MetalBuffer>, // Qwen4 PLE: F16 [(ple_k - 1) * ngram_size * hc * h]
    ple_prev_tokens: Vec<u32>,           // Qwen4 PLE: last (ngram_size - 1) tokens
}

/// Compact packed hybrid snapshot (Full Attention KV + Gated DeltaNet conv1d/SSM state
/// + optional Qwen4 QSA indexer & PLE state) for [`Qwen35MetalModel`] exact-prefix caching.
pub struct Qwen35StateSnapshot {
    full_kv: Vec<Option<(Vec<u16>, Vec<u16>)>>,
    idx_kv: Vec<Option<(Vec<u16>, Vec<u16>)>>,
    linear_state: Vec<Option<(Vec<u16>, Vec<f32>)>>,
    ple_state: Vec<Option<(Vec<u16>, Vec<u32>)>>,
    mtp_kv: Option<(Vec<u16>, Vec<u16>)>,
    mtp_idx_kv: Option<(Vec<u16>, Vec<u16>)>,
    mtp_seq_len: usize,
    last_trunk_hyper: Option<Vec<u16>>,
    seq_len: usize,
    rope_delta: i32,
    bytes: usize,
}

impl PrefixSnapshot for Qwen35StateSnapshot {
    fn byte_len(&self) -> usize {
        self.bytes
    }

    fn write_snapshot(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        use crate::prefix_cache::{
            write_f32_slice, write_i32, write_u16_slice, write_u32_slice, write_u8, write_usize,
        };
        write_usize(w, self.seq_len)?;
        write_i32(w, self.rope_delta)?;
        write_usize(w, self.mtp_seq_len)?;
        write_usize(w, self.bytes)?;

        write_usize(w, self.full_kv.len())?;
        for slot in &self.full_kv {
            match slot {
                Some((k, v)) => {
                    write_u8(w, 1)?;
                    write_u16_slice(w, k)?;
                    write_u16_slice(w, v)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        write_usize(w, self.idx_kv.len())?;
        for slot in &self.idx_kv {
            match slot {
                Some((k, v)) => {
                    write_u8(w, 1)?;
                    write_u16_slice(w, k)?;
                    write_u16_slice(w, v)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        write_usize(w, self.linear_state.len())?;
        for slot in &self.linear_state {
            match slot {
                Some((conv, ssm)) => {
                    write_u8(w, 1)?;
                    write_u16_slice(w, conv)?;
                    write_f32_slice(w, ssm)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        write_usize(w, self.ple_state.len())?;
        for slot in &self.ple_state {
            match slot {
                Some((conv, prev)) => {
                    write_u8(w, 1)?;
                    write_u16_slice(w, conv)?;
                    write_u32_slice(w, prev)?;
                }
                None => write_u8(w, 0)?,
            }
        }
        match &self.mtp_kv {
            Some((k, v)) => {
                write_u8(w, 1)?;
                write_u16_slice(w, k)?;
                write_u16_slice(w, v)?;
            }
            None => write_u8(w, 0)?,
        }
        match &self.mtp_idx_kv {
            Some((k, v)) => {
                write_u8(w, 1)?;
                write_u16_slice(w, k)?;
                write_u16_slice(w, v)?;
            }
            None => write_u8(w, 0)?,
        }
        match &self.last_trunk_hyper {
            Some(h) => {
                write_u8(w, 1)?;
                write_u16_slice(w, h)?;
            }
            None => write_u8(w, 0)?,
        }
        Ok(())
    }

    fn read_snapshot(data: &[u8]) -> std::io::Result<Self> {
        let mut r = crate::prefix_cache::BinReader::new(data);
        let seq_len = r.read_usize()?;
        let rope_delta = r.read_i32()?;
        let mtp_seq_len = r.read_usize()?;
        let bytes = r.read_usize()?;

        let n_full = r.read_usize()?;
        let mut full_kv = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            if r.read_u8()? == 1 {
                full_kv.push(Some((r.read_u16_vec()?, r.read_u16_vec()?)));
            } else {
                full_kv.push(None);
            }
        }
        let n_idx = r.read_usize()?;
        let mut idx_kv = Vec::with_capacity(n_idx);
        for _ in 0..n_idx {
            if r.read_u8()? == 1 {
                idx_kv.push(Some((r.read_u16_vec()?, r.read_u16_vec()?)));
            } else {
                idx_kv.push(None);
            }
        }
        let n_lin = r.read_usize()?;
        let mut linear_state = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            if r.read_u8()? == 1 {
                linear_state.push(Some((r.read_u16_vec()?, r.read_f32_vec()?)));
            } else {
                linear_state.push(None);
            }
        }
        let n_ple = r.read_usize()?;
        let mut ple_state = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            if r.read_u8()? == 1 {
                ple_state.push(Some((r.read_u16_vec()?, r.read_u32_vec()?)));
            } else {
                ple_state.push(None);
            }
        }
        let mtp_kv = if r.read_u8()? == 1 {
            Some((r.read_u16_vec()?, r.read_u16_vec()?))
        } else {
            None
        };
        let mtp_idx_kv = if r.read_u8()? == 1 {
            Some((r.read_u16_vec()?, r.read_u16_vec()?))
        } else {
            None
        };
        let last_trunk_hyper = if r.read_u8()? == 1 {
            Some(r.read_u16_vec()?)
        } else {
            None
        };
        Ok(Self {
            full_kv,
            idx_kv,
            linear_state,
            ple_state,
            mtp_kv,
            mtp_idx_kv,
            mtp_seq_len,
            last_trunk_hyper,
            seq_len,
            rope_delta,
            bytes,
        })
    }
}

pub struct Qwen35MetalState {
    full_kv: Vec<Option<FullAttnKvSlot>>,
    linear_state: Vec<Option<LinearAttnSlot>>,
    mtp_kv: Option<FullAttnKvSlot>,
    mtp_seq_len: usize,
    last_trunk_hyper: Option<MetalBuffer>, // Qwen4 MTP: F16 [hc * h] trunk residual before hc_mixer
    has_last_trunk_hyper: bool,
    mtp_last_hyper: Option<MetalBuffer>,   // Qwen4 MTP: F16 [hc * h] last MTP layer residual
    n_kv_heads: usize,
    head_dim: usize,
    idx_head_dim: usize,
    ple_eos_id: u32,
    ple_hist_len: usize,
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
        let idx_hd = cfg.indexer_head_dim;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_hist = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let ssm_elems = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
        let ple_eos_id = cfg.qwen4_ngram_eos_id();
        let ple_hist_len = cfg.ngram_size.saturating_sub(1);
        let ple_state_len = cfg.ple_conv_kernel_size.saturating_sub(1) * cfg.ngram_size;
        let hc_dim = cfg.hc_count * cfg.hidden_size;

        for l in 0..cfg.num_hidden_layers {
            let has_ple = cfg.is_qwen4() && cfg.ple_layer_ids.contains(&(l + 1));
            if cfg.is_linear_layer(l) {
                let mut conv = ctx.alloc_f16(conv_hist * conv_dim)?;
                conv.zero_fill();
                let mut ssm = ctx.alloc_f32(ssm_elems)?;
                ssm.zero_fill();
                let (ple_conv_state, ple_prev_tokens) = if has_ple {
                    let mut pcs = ctx.alloc_f16(ple_state_len * hc_dim)?;
                    pcs.zero_fill();
                    (Some(pcs), vec![ple_eos_id; ple_hist_len])
                } else {
                    (None, Vec::new())
                };
                full_kv.push(None);
                linear_state.push(Some(LinearAttnSlot {
                    conv_state: conv,
                    ssm_state: ssm,
                    ple_conv_state,
                    ple_prev_tokens,
                }));
            } else {
                let kv_elems = n_kv * max_seq_len * head_dim;
                let (idx_raw_k, idx_block_k) = if cfg.is_qwen4() && idx_hd > 0 {
                    let mut rk = ctx.alloc_f16(max_seq_len * idx_hd)?;
                    rk.zero_fill();
                    let mut bk = ctx.alloc_f16(max_seq_len * idx_hd)?;
                    bk.zero_fill();
                    (Some(rk), Some(bk))
                } else {
                    (None, None)
                };
                full_kv.push(Some(FullAttnKvSlot {
                    k: ctx.alloc_f16(kv_elems)?,
                    v: ctx.alloc_f16(kv_elems)?,
                    idx_raw_k,
                    idx_block_k,
                }));
                linear_state.push(None);
            }
        }

        let (mtp_kv, last_trunk_hyper, mtp_last_hyper) = if cfg.is_qwen4() {
            let kv_elems = n_kv * max_seq_len * head_dim;
            let (idx_raw_k, idx_block_k) = if idx_hd > 0 {
                let mut rk = ctx.alloc_f16(max_seq_len * idx_hd)?;
                rk.zero_fill();
                let mut bk = ctx.alloc_f16(max_seq_len * idx_hd)?;
                bk.zero_fill();
                (Some(rk), Some(bk))
            } else {
                (None, None)
            };
            let mut lth = ctx.alloc_f16(hc_dim)?;
            lth.zero_fill();
            let mut mlh = ctx.alloc_f16(hc_dim)?;
            mlh.zero_fill();
            (
                Some(FullAttnKvSlot {
                    k: ctx.alloc_f16(kv_elems)?,
                    v: ctx.alloc_f16(kv_elems)?,
                    idx_raw_k,
                    idx_block_k,
                }),
                Some(lth),
                Some(mlh),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            full_kv,
            linear_state,
            mtp_kv,
            mtp_seq_len: 0,
            last_trunk_hyper,
            has_last_trunk_hyper: false,
            mtp_last_hyper,
            n_kv_heads: n_kv,
            head_dim,
            idx_head_dim: idx_hd,
            ple_eos_id,
            ple_hist_len,
            max_seq_len,
            seq_len: 0,
            rope_delta: 0,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.mtp_seq_len = 0;
        self.has_last_trunk_hyper = false;
        self.rope_delta = 0;
        for slot in self.linear_state.iter_mut().flatten() {
            slot.conv_state.zero_fill();
            slot.ssm_state.zero_fill();
            if let Some(pcs) = &mut slot.ple_conv_state {
                pcs.zero_fill();
                slot.ple_prev_tokens.clear();
                slot.ple_prev_tokens.resize(self.ple_hist_len, self.ple_eos_id);
            }
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Captures a complete packed snapshot of Full Attention KV + Gated DeltaNet (+ Qwen4) states.
    pub fn snapshot(&self) -> Qwen35StateSnapshot {
        let len = self.seq_len;
        let mut bytes = 0usize;
        let mut full_kv = Vec::with_capacity(self.full_kv.len());
        let mut idx_kv = Vec::with_capacity(self.full_kv.len());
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
                if let (Some(rk), Some(bk)) = (&s.idx_raw_k, &s.idx_block_k) {
                    let n = len * self.idx_head_dim;
                    let rk_v = rk.as_u16_slice()[..n].to_vec();
                    let bk_v = bk.as_u16_slice()[..n].to_vec();
                    bytes += (rk_v.len() + bk_v.len()) * 2;
                    idx_kv.push(Some((rk_v, bk_v)));
                } else {
                    idx_kv.push(None);
                }
            } else {
                full_kv.push(None);
                idx_kv.push(None);
            }
        }
        let mut linear_state = Vec::with_capacity(self.linear_state.len());
        let mut ple_state = Vec::with_capacity(self.linear_state.len());
        for slot in &self.linear_state {
            if let Some(s) = slot {
                let conv = s.conv_state.as_u16_slice().to_vec();
                let ssm = s.ssm_state.as_f32_slice().to_vec();
                bytes += conv.len() * 2 + ssm.len() * 4;
                linear_state.push(Some((conv, ssm)));
                if let Some(pcs) = &s.ple_conv_state {
                    let pv = pcs.as_u16_slice().to_vec();
                    let pt = s.ple_prev_tokens.clone();
                    bytes += pv.len() * 2 + pt.len() * 4;
                    ple_state.push(Some((pv, pt)));
                } else {
                    ple_state.push(None);
                }
            } else {
                linear_state.push(None);
                ple_state.push(None);
            }
        }
        let mtp_len = self.mtp_seq_len;
        let (mtp_kv, mtp_idx_kv) = if let Some(s) = &self.mtp_kv && mtp_len > 0 {
            let k = pack_kv_f16(s.k.as_u16_slice(), self.n_kv_heads, self.max_seq_len, self.head_dim, mtp_len);
            let v = pack_kv_f16(s.v.as_u16_slice(), self.n_kv_heads, self.max_seq_len, self.head_dim, mtp_len);
            bytes += (k.len() + v.len()) * 2;
            let ikv = if let (Some(rk), Some(bk)) = (&s.idx_raw_k, &s.idx_block_k) {
                let n = mtp_len * self.idx_head_dim;
                let rkv = rk.as_u16_slice()[..n].to_vec();
                let bkv = bk.as_u16_slice()[..n].to_vec();
                bytes += (rkv.len() + bkv.len()) * 2;
                Some((rkv, bkv))
            } else {
                None
            };
            (Some((k, v)), ikv)
        } else {
            (None, None)
        };
        let last_trunk_hyper = if self.has_last_trunk_hyper {
            self.last_trunk_hyper.as_ref().map(|b| {
                let v = b.as_u16_slice().to_vec();
                bytes += v.len() * 2;
                v
            })
        } else {
            None
        };
        Qwen35StateSnapshot {
            full_kv,
            idx_kv,
            linear_state,
            ple_state,
            mtp_kv,
            mtp_idx_kv,
            mtp_seq_len: mtp_len,
            last_trunk_hyper,
            seq_len: len,
            rope_delta: self.rope_delta,
            bytes,
        }
    }

    /// Restores an exact Full Attention KV + Gated DeltaNet (+ Qwen4) snapshot into this live Metal state.
    pub fn restore(&mut self, snap: &Qwen35StateSnapshot) {
        let copy_len = snap.seq_len.min(self.max_seq_len);
        for ((dst_opt, src_opt), idx_opt) in self
            .full_kv
            .iter_mut()
            .zip(snap.full_kv.iter())
            .zip(snap.idx_kv.iter())
        {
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
                if let (Some(rk), Some(bk), Some((srk, sbk))) =
                    (&mut dst.idx_raw_k, &mut dst.idx_block_k, idx_opt)
                {
                    let n = copy_len * self.idx_head_dim;
                    rk.as_u16_slice_mut()[..n].copy_from_slice(&srk[..n]);
                    bk.as_u16_slice_mut()[..n].copy_from_slice(&sbk[..n]);
                }
            }
        }
        for ((dst_opt, src_opt), ple_opt) in self
            .linear_state
            .iter_mut()
            .zip(snap.linear_state.iter())
            .zip(snap.ple_state.iter())
        {
            if let (Some(dst), Some((src_conv, src_ssm))) = (dst_opt, src_opt) {
                dst.conv_state.as_u16_slice_mut().copy_from_slice(src_conv);
                dst.ssm_state.as_f32_slice_mut().copy_from_slice(src_ssm);
                if let (Some(pcs), Some((spv, spt))) = (&mut dst.ple_conv_state, ple_opt) {
                    pcs.as_u16_slice_mut().copy_from_slice(spv);
                    dst.ple_prev_tokens = spt.clone();
                }
            }
        }
        if let (Some(dst), Some((src_k, src_v))) = (&mut self.mtp_kv, &snap.mtp_kv) {
            let mlen = snap.mtp_seq_len.min(self.max_seq_len);
            unpack_kv_f16(src_k, snap.mtp_seq_len, dst.k.as_u16_slice_mut(), self.n_kv_heads, self.max_seq_len, self.head_dim, mlen);
            unpack_kv_f16(src_v, snap.mtp_seq_len, dst.v.as_u16_slice_mut(), self.n_kv_heads, self.max_seq_len, self.head_dim, mlen);
            if let (Some(rk), Some(bk), Some((srk, sbk))) = (&mut dst.idx_raw_k, &mut dst.idx_block_k, &snap.mtp_idx_kv) {
                let n = mlen * self.idx_head_dim;
                rk.as_u16_slice_mut()[..n].copy_from_slice(&srk[..n]);
                bk.as_u16_slice_mut()[..n].copy_from_slice(&sbk[..n]);
            }
            self.mtp_seq_len = mlen;
        } else {
            self.mtp_seq_len = 0;
        }
        if let (Some(dst), Some(src)) = (&mut self.last_trunk_hyper, &snap.last_trunk_hyper) {
            dst.as_u16_slice_mut().copy_from_slice(src);
            self.has_last_trunk_hyper = true;
        } else {
            self.has_last_trunk_hyper = false;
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

struct QsaIndexerWeights {
    index_qk_proj: MetalWeightMatrix, // [(idx_nh + 1) * idx_hd, hidden]
    q_layernorm: MetalBuffer,         // F32 [idx_hd]
    k_layernorm: MetalBuffer,         // F32 [idx_hd]
}

struct FullAttnLayer {
    q_proj: MetalWeightMatrix, // [H * D * 2, hidden] when attn_output_gate else [H * D, hidden]
    k_proj: MetalWeightMatrix,
    v_proj: MetalWeightMatrix,
    o_proj: MetalWeightMatrix,
    q_norm: MetalBuffer,
    k_norm: MetalBuffer,
    indexer: Option<QsaIndexerWeights>,
}

struct HyperConnWeights {
    hc_norm: MetalBuffer,          // F32 [hc * hidden]
    down: MetalWeightMatrix,       // [lowrank (+ hc), hc * hidden]
    up: MetalWeightMatrix,         // [hc * hidden, lowrank]
    use_combine: bool,
}

struct PleLayerWeights {
    ple_index: usize,
    ngram: NGramPleTable,
    key_proj: MetalWeightMatrix,   // [hc * hidden, ple_embed_dim]
    value_proj: MetalWeightMatrix, // [hidden, ple_embed_dim]
    norm_key: MetalBuffer,         // F32 [hc * hidden]
    norm_query: MetalBuffer,       // F32 [hc * hidden]
    norm_conv: MetalBuffer,        // F32 [hc * hidden]
    conv_weight: MetalBuffer,      // F32 [hc * hidden * k]
    k: usize,
    dilation: usize,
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
    input_layernorm: Option<MetalBuffer>,
    attn_hc: Option<HyperConnWeights>,
    ple: Option<PleLayerWeights>,
    attn: AttnBranch,
    post_attention_layernorm: Option<MetalBuffer>,
    mlp_hc: Option<HyperConnWeights>,
    mlp: MlpBranch,
}

struct Qwen4Scratch {
    hyper: MetalBuffer,         // F16 [cap * hc * h]
    hc_normed: MetalBuffer,     // F16 [cap * hc * h]
    hc_down: MetalBuffer,       // F16 [cap * (lowrank + hc)]
    hc_mid: MetalBuffer,        // F16 [cap * lowrank]
    hc_up: MetalBuffer,         // F16 [cap * hc * h]
    hc_inject: MetalBuffer,     // F32 [cap * hc]
    ple_embs: Vec<MetalBuffer>, // F16 [cap * ple_embed_dim] per PLE layer
    ple_key: MetalBuffer,       // F16 [cap * hc * h]
    ple_key_norm: MetalBuffer,  // F16 [cap * hc * h]
    ple_val: MetalBuffer,       // F16 [cap * h]
    ple_gated: MetalBuffer,     // F16 [cap * hc * h]
    qsa_qk: MetalBuffer,        // F16 [cap * (idx_nh + 1) * idx_hd]
    qsa_q_f32: MetalBuffer,     // F32 [cap * idx_nh * idx_hd]
    qsa_scores: Option<MetalBuffer>,
    qsa_scores_cap: usize,
    qsa_sel_blocks: Option<MetalBuffer>,
    qsa_sel_cap: usize,
    // Qwen 4 MTP + speculative verify scratch (allocated lazily when MTP is present)
    mtp_hyper_in: Option<MetalBuffer>,
    mtp_h_norm: Option<MetalBuffer>,
    mtp_e_proj: Option<MetalBuffer>,
    mtp_h_proj: Option<MetalBuffer>,
    mtp_cap_seq: usize,
    verify_logits: Option<MetalBuffer>,
    verify_argmax_vals: Option<MetalBuffer>,
    verify_argmax_idxs: Option<MetalBuffer>,
    verify_argmax_out: Option<MetalBuffer>,
    moe_coalesce_buf: Option<MetalBuffer>,
    verify_ssm_snaps: Vec<Option<MetalBuffer>>,
    verify_conv_snaps: Vec<Option<MetalBuffer>>,
    verify_ple_snaps: Vec<Option<MetalBuffer>>,
    verify_max_steps: usize,
}

impl Qwen4Scratch {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, cap: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc = cfg.hc_count.max(1);
        let hc_dim = hc * h;
        let lowrank = cfg.hc_lowrank.max(1);
        let ple_dim = cfg.ple_embed_dim.max(1);
        let n_ple = cfg.ple_layer_ids.len().max(1);
        let idx_nh = cfg.indexer_n_heads.max(1);
        let idx_kvh = cfg.indexer_kv_heads.max(1);
        let idx_hd = cfg.indexer_head_dim.max(1);
        let mut ple_embs = Vec::with_capacity(n_ple);
        for _ in 0..n_ple {
            ple_embs.push(ctx.alloc_f16(cap * ple_dim)?);
        }
        Ok(Self {
            hyper: ctx.alloc_f16(cap * hc_dim)?,
            hc_normed: ctx.alloc_f16(cap * hc_dim)?,
            hc_down: ctx.alloc_f16(cap * (lowrank + hc))?,
            hc_mid: ctx.alloc_f16(cap * lowrank)?,
            hc_up: ctx.alloc_f16(cap * hc_dim)?,
            hc_inject: ctx.alloc_f32(cap * hc)?,
            ple_embs,
            ple_key: ctx.alloc_f16(cap * hc_dim)?,
            ple_key_norm: ctx.alloc_f16(cap * hc_dim)?,
            ple_val: ctx.alloc_f16(cap * h)?,
            ple_gated: ctx.alloc_f16(cap * hc_dim)?,
            qsa_qk: ctx.alloc_f16(cap * (idx_nh + idx_kvh) * idx_hd)?,
            qsa_q_f32: ctx.alloc_f32(cap * idx_nh * idx_hd)?,
            qsa_scores: None,
            qsa_scores_cap: 0,
            qsa_sel_blocks: None,
            qsa_sel_cap: 0,
            mtp_hyper_in: None,
            mtp_h_norm: None,
            mtp_e_proj: None,
            mtp_h_proj: None,
            mtp_cap_seq: 0,
            verify_logits: None,
            verify_argmax_vals: None,
            verify_argmax_idxs: None,
            verify_argmax_out: None,
            moe_coalesce_buf: None,
            verify_ssm_snaps: Vec::new(),
            verify_conv_snaps: Vec::new(),
            verify_ple_snaps: Vec::new(),
            verify_max_steps: 0,
        })
    }

    fn ensure_mtp_scratch(&mut self, ctx: &MetalContext, cfg: &ModelConfig, seq: usize) -> Result<()> {
        if self.mtp_hyper_in.is_none() || self.mtp_cap_seq < seq {
            let cap = seq.max(16);
            let h = cfg.hidden_size;
            let hc_dim = cfg.hc_count.max(1) * h;
            self.mtp_hyper_in = Some(ctx.alloc_f16(cap * hc_dim)?);
            self.mtp_h_norm = Some(ctx.alloc_f16(cap * hc_dim)?);
            self.mtp_e_proj = Some(ctx.alloc_f16(cap * h)?);
            self.mtp_h_proj = Some(ctx.alloc_f16(cap * hc_dim)?);
            self.mtp_cap_seq = cap;
        }
        Ok(())
    }

    fn ensure_verify_scratch(&mut self, ctx: &MetalContext, cfg: &ModelConfig, max_steps: usize) -> Result<()> {
        if self.verify_logits.is_some() && self.verify_max_steps >= max_steps {
            return Ok(());
        }
        let snaps = max_steps.saturating_sub(1).max(1);
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_hist = cfg.linear_conv_kernel_dim.saturating_sub(1);
        let ssm_elems = cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim;
        let ple_state_len = cfg.ple_conv_kernel_size.saturating_sub(1) * cfg.ngram_size;
        let hc_dim = cfg.hc_count.max(1) * cfg.hidden_size;

        self.verify_logits = Some(ctx.alloc_f32(max_steps * cfg.vocab_size)?);
        self.verify_argmax_vals = Some(ctx.alloc_f32(max_steps * 256)?);
        self.verify_argmax_idxs = Some(ctx.alloc_u32(max_steps * 256)?);
        self.verify_argmax_out = Some(ctx.alloc_u32(max_steps.max(8))?);
        self.moe_coalesce_buf = Some(ctx.alloc_u32(641)?);
        self.verify_ssm_snaps.clear();
        self.verify_conv_snaps.clear();
        self.verify_ple_snaps.clear();
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_linear_layer(l) {
                self.verify_ssm_snaps.push(Some(ctx.alloc_f32(snaps * ssm_elems)?));
                self.verify_conv_snaps.push(Some(ctx.alloc_f16(snaps * conv_hist * conv_dim)?));
                if cfg.ple_layer_ids.contains(&(l + 1)) {
                    self.verify_ple_snaps.push(Some(ctx.alloc_f16(snaps * ple_state_len * hc_dim)?));
                } else {
                    self.verify_ple_snaps.push(None);
                }
            } else {
                self.verify_ssm_snaps.push(None);
                self.verify_conv_snaps.push(None);
                self.verify_ple_snaps.push(None);
            }
        }
        self.verify_max_steps = max_steps;
        Ok(())
    }

    fn ensure_qsa_select(
        &mut self,
        ctx: &MetalContext,
        scores_elems: usize,
        sel_elems: usize,
    ) -> Result<()> {
        if self.qsa_scores.is_none() || self.qsa_scores_cap < scores_elems {
            self.qsa_scores = Some(ctx.alloc_f32(scores_elems)?);
            self.qsa_scores_cap = scores_elems;
        }
        if self.qsa_sel_blocks.is_none() || self.qsa_sel_cap < sel_elems {
            self.qsa_sel_blocks = Some(ctx.alloc_u32(sel_elems)?);
            self.qsa_sel_cap = sel_elems;
        }
        Ok(())
    }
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

    // Lazy 3-Stage Metal 4 Chunked WY DeltaNet prefill scratch (head-major [Hv, seq, 128])
    wy_u: Option<MetalBuffer>,
    wy_w: Option<MetalBuffer>,
    wy_g: Option<MetalBuffer>,
    wy_cap_seq: usize,

    // Optional Qwen 4 scratchpad (Hyper-Connections + PLE + QSA Indexer)
    q4: Option<Qwen4Scratch>,
}

impl Qwen35Scratch {
    fn new(ctx: &MetalContext, cfg: &ModelConfig, seq_cap: usize) -> Result<Self> {
        let cap = seq_cap.max(1);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.num_kv_heads() * cfg.head_dim();
        let q_proj_dim = if cfg.attn_output_gate || cfg.is_qwen4() { q_dim * 2 } else { q_dim };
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
            wy_u: None,
            wy_w: None,
            wy_g: None,
            wy_cap_seq: 0,
            q4: if cfg.is_qwen4() {
                Some(Qwen4Scratch::new(ctx, cfg, cap)?)
            } else {
                None
            },
        })
    }

    fn ensure_capacity(&mut self, ctx: &MetalContext, cfg: &ModelConfig, seq_len: usize) -> Result<()> {
        if seq_len <= self.capacity_seq {
            return Ok(());
        }
        let new_cap = seq_len.next_power_of_two();
        let dq = self.dequant_scratch.take();
        let old_q4 = self.q4.take();
        *self = Self::new(ctx, cfg, new_cap)?;
        self.dequant_scratch = dq;
        // Preserve lazy MTP + speculative verify scratch across capacity growth so we neither
        // drop in-flight buffers nor re-allocate 300+ MB of verify snapshots!
        if let (Some(old), Some(new_q4)) = (old_q4, self.q4.as_mut()) {
            new_q4.mtp_hyper_in = old.mtp_hyper_in;
            new_q4.mtp_h_norm = old.mtp_h_norm;
            new_q4.mtp_e_proj = old.mtp_e_proj;
            new_q4.mtp_h_proj = old.mtp_h_proj;
            new_q4.mtp_cap_seq = old.mtp_cap_seq;
            new_q4.verify_logits = old.verify_logits;
            new_q4.verify_argmax_vals = old.verify_argmax_vals;
            new_q4.verify_argmax_idxs = old.verify_argmax_idxs;
            new_q4.verify_argmax_out = old.verify_argmax_out;
            new_q4.moe_coalesce_buf = old.moe_coalesce_buf;
            new_q4.verify_ssm_snaps = old.verify_ssm_snaps;
            new_q4.verify_conv_snaps = old.verify_conv_snaps;
            new_q4.verify_ple_snaps = old.verify_ple_snaps;
            new_q4.verify_max_steps = old.verify_max_steps;
        }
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

    fn ensure_wy_scratch(&mut self, ctx: &MetalContext, seq: usize, hv: usize, dk: usize, dv: usize) -> Result<()> {
        if self.wy_u.is_none() || self.wy_cap_seq < seq {
            self.wy_u = Some(ctx.alloc_f16(hv * seq * dv)?);
            self.wy_w = Some(ctx.alloc_f16(hv * seq * dk)?);
            self.wy_g = Some(ctx.alloc_f32(hv * seq)?);
            self.wy_cap_seq = seq;
        }
        Ok(())
    }
}

struct Qwen4MtpHead {
    pre_fc_norm_embedding: MetalBuffer, // F32 [h]
    pre_fc_norm_hidden: MetalBuffer,    // F32 [hc * h]
    fc_embedding: MetalWeightMatrix,    // [h, h]
    fc_hidden: MetalWeightMatrix,       // [h, h] (applied per HC stream)
    layer: Qwen35Layer,                 // 1 full-attention QSA + 256-expert MoE layer
    hc_mixer: HyperConnWeights,         // final mixer before shared lm_head
}

// ============================================================================
// Qwen35MetalModel
// ============================================================================

pub struct Qwen35MetalModel {
    pub ctx: MetalContext,
    pub config: ModelConfig,
    embed_tokens: MetalWeightMatrix,
    layers: Vec<Qwen35Layer>,
    final_norm: Option<MetalBuffer>,
    hc_mixer: Option<HyperConnWeights>,
    has_ple: bool,
    mtp: Option<Qwen4MtpHead>,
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
        let is_qwen4 = config.is_qwen4();
        // Overlap Qwen 3.5 Metal pipeline compilation with parallel aligned shard pre-copying.
        // For Qwen 4, skip global prewarm so pure N-gram PLE shards stay CPU mmap-backed (~11-17 GB saved).
        if !is_qwen4 {
            ctx.prewarm_aligned_shards(store.shards(), &mut shard_cache, true)?;
        }
        let default_bits = config.quantization.as_ref().map_or(4, |q| q.bits);
        let default_group = config.quantization.as_ref().map_or(64, |q| q.group_size);

        let (lm_prefix, lm_head_prefix) = if store.contains("language_model.model.embed_tokens.weight") {
            ("language_model.model", "language_model.lm_head")
        } else if store.contains("model.language_model.embed_tokens.weight") {
            ("model.language_model", "lm_head")
        } else {
            ("model", "lm_head")
        };

        // Detect whether RMSNorm weights still need the +1.0 Gemma/Qwen3.5 offset:
        // - Qwen3.5/3.6: MLX-sanitized checkpoints starting with `language_model.` already have +1.0 baked in.
        // - Qwen4: mlx-lm / mlx-community `model.` checkpoints with per-head `ngram_embedding.0` already hold 1+w;
        //   only raw HF (`model.language_model.`) or `shards.0` checkpoints need +1.0.
        let needs_norm_offset = if is_qwen4 {
            store.contains("model.language_model.embed_tokens.weight")
                || store.contains("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight")
        } else {
            !store.contains("language_model.model.norm.weight")
        };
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
        let hc = config.hc_count.max(1);
        let hc_dim = hc * h;
        let lowrank = config.hc_lowrank;
        let q_dim = config.num_attention_heads * config.head_dim();
        let key_dim = config.linear_num_key_heads * config.linear_key_head_dim;
        let val_dim = config.linear_num_value_heads * config.linear_value_head_dim;

        let load_hc = |prefix: &str, use_combine: bool, shard_cache: &mut HashMap<usize, MetalBuffer>| -> Result<(HyperConnWeights, usize)> {
            let hc_norm = load_norm(&format!("{prefix}.hc_norm.weight"))?;
            let down = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{prefix}.input_mix_weight_down"), hc_dim, default_bits, default_group)?,
                shard_cache,
            )?;
            let up = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{prefix}.input_mix_weight_up"), lowrank, default_bits, default_group)?,
                shard_cache,
            )?;
            let bytes = down.byte_len() + up.byte_len();
            Ok((HyperConnWeights { hc_norm, down, up, use_combine }, bytes))
        };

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
        let mut has_ple = false;

        for l in 0..config.num_hidden_layers {
            let p = format!("{lm_prefix}.layers.{l}");
            let (input_layernorm, attn_hc) = if is_qwen4 {
                let (hcw, bytes) = load_hc(&format!("{p}.attn_hyper_connection"), true, &mut shard_cache)?;
                active_weight_bytes += bytes;
                total_weight_bytes += bytes;
                (None, Some(hcw))
            } else {
                (Some(load_norm(&format!("{p}.input_layernorm.weight"))?), None)
            };

            let ple = if is_qwen4 {
                if let Some(ple_idx) = config.ple_layer_ids.iter().position(|&id| id == l + 1) {
                    has_ple = true;
                    let pp = format!("{p}.ple");
                    let ngram = NGramPleTable::load(store, &pp, &config, ple_idx, default_bits, default_group)?;
                    let key_proj = ctx.bind_weight_matrix(
                        &store.load_weight_matrix(&format!("{pp}.key_proj"), config.ple_embed_dim, default_bits, default_group)?,
                        &mut shard_cache,
                    )?;
                    let value_proj = ctx.bind_weight_matrix(
                        &store.load_weight_matrix(&format!("{pp}.value_proj"), config.ple_embed_dim, default_bits, default_group)?,
                        &mut shard_cache,
                    )?;
                    let norm_key = load_norm(&format!("{pp}.norm_key.weight"))?;
                    let norm_query = load_norm(&format!("{pp}.norm_query.weight"))?;
                    let norm_conv = load_norm(&format!("{pp}.norm_conv.weight"))?;
                    let conv_weight = ctx.from_f32_slice(&store.load_f32_vec(&format!("{pp}.conv1d.weight"))?)?;
                    let bytes = key_proj.byte_len() + value_proj.byte_len();
                    active_weight_bytes += bytes;
                    total_weight_bytes += bytes;
                    Some(PleLayerWeights {
                        ple_index: ple_idx,
                        ngram,
                        key_proj,
                        value_proj,
                        norm_key,
                        norm_query,
                        norm_conv,
                        conv_weight,
                        k: config.ple_conv_kernel_size,
                        dilation: config.ngram_size,
                    })
                } else {
                    None
                }
            } else {
                None
            };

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

                let indexer = if is_qwen4 && config.indexer_head_dim > 0 {
                    let ip = format!("{p}.self_attn.indexer");
                    let index_qk_proj = ctx.bind_weight_matrix(
                        &store.load_weight_matrix(&format!("{ip}.index_qk_proj"), h, default_bits, default_group)?,
                        &mut shard_cache,
                    )?;
                    let q_layernorm = load_norm(&format!("{ip}.q_layernorm.weight"))?;
                    let k_layernorm = load_norm(&format!("{ip}.k_layernorm.weight"))?;
                    active_weight_bytes += index_qk_proj.byte_len();
                    total_weight_bytes += index_qk_proj.byte_len();
                    Some(QsaIndexerWeights {
                        index_qk_proj,
                        q_layernorm,
                        k_layernorm,
                    })
                } else {
                    None
                };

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
                    indexer,
                })
            };

            let (post_attention_layernorm, mlp_hc) = if is_qwen4 {
                let (hcw, bytes) = load_hc(&format!("{p}.mlp_hyper_connection"), true, &mut shard_cache)?;
                active_weight_bytes += bytes;
                total_weight_bytes += bytes;
                (None, Some(hcw))
            } else {
                (Some(load_norm(&format!("{p}.post_attention_layernorm.weight"))?), None)
            };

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
                attn_hc,
                ple,
                attn,
                post_attention_layernorm,
                mlp_hc,
                mlp,
            });
        }

        let (final_norm, hc_mixer) = if is_qwen4 {
            let (hcw, bytes) = load_hc(&format!("{lm_prefix}.hyper_connection_mixer"), false, &mut shard_cache)?;
            active_weight_bytes += bytes;
            total_weight_bytes += bytes;
            (None, Some(hcw))
        } else {
            (Some(load_norm(&format!("{lm_prefix}.norm.weight"))?), None)
        };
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
            if store.contains("model.vision_tower.patch_embed.proj.weight")
                || store.contains("vision_tower.patch_embed.proj.weight")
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

        // Optional Qwen 4 Native MTP Head (auto-loaded from model shards or sidecar `mtp.safetensors`)
        let mtp = if is_qwen4 && store.contains("mtp.fc_embedding.weight") {
            let pre_emb_raw = store.load_f32_vec("mtp.pre_fc_norm_embedding.weight")?;
            let mtp_needs_norm_offset =
                (pre_emb_raw.iter().sum::<f32>() / pre_emb_raw.len().max(1) as f32) < 0.0;
            let load_mtp_norm = |name: &str| -> Result<MetalBuffer> {
                let mut v = store.load_f32_vec(name)?;
                if mtp_needs_norm_offset {
                    for x in &mut v {
                        *x += 1.0;
                    }
                }
                Ok(ctx.from_f32_slice(&v)?)
            };
            let concat_q_rows = |a: &WeightMatrix, b: &WeightMatrix| -> Result<WeightMatrix> {
                match (a, b) {
                    (WeightMatrix::Quantized(qa), WeightMatrix::Quantized(qb))
                        if qa.bits == qb.bits
                            && qa.group_size == qb.group_size
                            && qa.in_features == qb.in_features
                            && qa.scales.dtype() == qb.scales.dtype()
                            && qa.biases.dtype() == qb.biases.dtype() =>
                    {
                        let out_f = qa.out_features + qb.out_features;
                        let mut wb = Vec::with_capacity(qa.weight.byte_len() + qb.weight.byte_len());
                        wb.extend_from_slice(qa.weight.as_bytes());
                        wb.extend_from_slice(qb.weight.as_bytes());
                        let w_t = Tensor::from_bytes(wb, vec![out_f, qa.weight.shape()[1]], qa.weight.dtype())?;

                        let mut sb = Vec::with_capacity(qa.scales.byte_len() + qb.scales.byte_len());
                        sb.extend_from_slice(qa.scales.as_bytes());
                        sb.extend_from_slice(qb.scales.as_bytes());
                        let s_t = Tensor::from_bytes(sb, vec![out_f, qa.scales.shape()[1]], qa.scales.dtype())?;

                        let mut bb = Vec::with_capacity(qa.biases.byte_len() + qb.biases.byte_len());
                        bb.extend_from_slice(qa.biases.as_bytes());
                        bb.extend_from_slice(qb.biases.as_bytes());
                        let b_t = Tensor::from_bytes(bb, vec![out_f, qa.biases.shape()[1]], qa.biases.dtype())?;

                        Ok(WeightMatrix::Quantized(QuantizedTensor::new(w_t, s_t, b_t, qa.bits, qa.group_size)?))
                    }
                    _ => Err(ModelError::InvalidConfig(
                        "incompatible MTP input_mix_weight_down and block_inject_weight formats".into(),
                    )),
                }
            };
            let load_mtp_hc = |prefix: &str, use_combine: bool, sc: &mut HashMap<usize, MetalBuffer>| -> Result<(HyperConnWeights, usize)> {
                let hc_norm = load_mtp_norm(&format!("{prefix}.hc_norm.weight"))?;
                let down_wm = store.load_weight_matrix(&format!("{prefix}.input_mix_weight_down"), hc_dim, default_bits, default_group)?;
                let down_wm = if use_combine && store.contains(&format!("{prefix}.block_inject_weight.weight")) {
                    let inj_wm = store.load_weight_matrix(&format!("{prefix}.block_inject_weight"), hc_dim, default_bits, default_group)?;
                    concat_q_rows(&down_wm, &inj_wm)?
                } else {
                    down_wm
                };
                let down = ctx.bind_weight_matrix(&down_wm, sc)?;
                let up = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{prefix}.input_mix_weight_up"), lowrank, default_bits, default_group)?,
                    sc,
                )?;
                let bytes = down.byte_len() + up.byte_len();
                Ok((HyperConnWeights { hc_norm, down, up, use_combine }, bytes))
            };

            let pre_fc_norm_embedding = load_mtp_norm("mtp.pre_fc_norm_embedding.weight")?;
            let pre_fc_norm_hidden = load_mtp_norm("mtp.pre_fc_norm_hidden.weight")?;
            let fc_embedding = ctx.bind_weight_matrix(
                &store.load_weight_matrix("mtp.fc_embedding", h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let fc_hidden = ctx.bind_weight_matrix(
                &store.load_weight_matrix("mtp.fc_hidden", h, default_bits, default_group)?,
                &mut shard_cache,
            )?;

            let mp = "mtp.layers.0";
            let (attn_hc, b_ahc) = load_mtp_hc(&format!("{mp}.attn_hyper_connection"), true, &mut shard_cache)?;
            let q_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.self_attn.q_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let k_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.self_attn.k_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let v_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.self_attn.v_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let o_proj = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.self_attn.o_proj"), q_dim, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let q_norm = load_mtp_norm(&format!("{mp}.self_attn.q_norm.weight"))?;
            let k_norm = load_mtp_norm(&format!("{mp}.self_attn.k_norm.weight"))?;
            let indexer = if config.indexer_head_dim > 0 && store.contains(&format!("{mp}.self_attn.indexer.index_qk_proj.weight")) {
                let ip = format!("{mp}.self_attn.indexer");
                let index_qk_proj = ctx.bind_weight_matrix(
                    &store.load_weight_matrix(&format!("{ip}.index_qk_proj"), h, default_bits, default_group)?,
                    &mut shard_cache,
                )?;
                let q_layernorm = load_mtp_norm(&format!("{ip}.q_layernorm.weight"))?;
                let k_layernorm = load_mtp_norm(&format!("{ip}.k_layernorm.weight"))?;
                Some(QsaIndexerWeights { index_qk_proj, q_layernorm, k_layernorm })
            } else {
                None
            };
            let (mlp_hc, b_mhc) = load_mtp_hc(&format!("{mp}.mlp_hyper_connection"), true, &mut shard_cache)?;

            let ne = config.num_experts;
            let moe_inter = config.moe_intermediate_size;
            let shared_inter = config.shared_expert_intermediate_size;
            let router_gate = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.mlp.gate"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let (gw, gs, gb, _, ggs) = store.load_stacked_q4_tensors(&format!("{mp}.mlp.switch_mlp.gate_proj"), ne, moe_inter, h)?;
            let switch_gate = ctx.bind_stacked_q4_weights(&gw, &gs, &gb, ne, moe_inter, h, ggs, &mut shard_cache)?;
            let (uw, us, ub, _, ugs) = store.load_stacked_q4_tensors(&format!("{mp}.mlp.switch_mlp.up_proj"), ne, moe_inter, h)?;
            let switch_up = ctx.bind_stacked_q4_weights(&uw, &us, &ub, ne, moe_inter, h, ugs, &mut shard_cache)?;
            let (dw, ds, db, _, dgs) = store.load_stacked_q4_tensors(&format!("{mp}.mlp.switch_mlp.down_proj"), ne, h, moe_inter)?;
            let switch_down = ctx.bind_stacked_q4_weights(&dw, &ds, &db, ne, h, moe_inter, dgs, &mut shard_cache)?;
            let shared_gate = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.mlp.shared_expert.gate_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let shared_up = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.mlp.shared_expert.up_proj"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let shared_down = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.mlp.shared_expert.down_proj"), shared_inter, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let shared_expert_gate = ctx.bind_weight_matrix(
                &store.load_weight_matrix(&format!("{mp}.mlp.shared_expert_gate"), h, default_bits, default_group)?,
                &mut shard_cache,
            )?;
            let (mtp_hc_mixer, b_mix) = load_mtp_hc("mtp.hyper_connection_mixer", false, &mut shard_cache)?;

            let mtp_total = fc_embedding.byte_len()
                + fc_hidden.byte_len()
                + b_ahc
                + b_mhc
                + b_mix
                + q_proj.byte_len()
                + k_proj.byte_len()
                + v_proj.byte_len()
                + o_proj.byte_len()
                + indexer.as_ref().map_or(0, |ix| ix.index_qk_proj.byte_len())
                + router_gate.byte_len()
                + switch_gate.byte_len
                + switch_up.byte_len
                + switch_down.byte_len
                + shared_gate.byte_len()
                + shared_up.byte_len()
                + shared_down.byte_len()
                + shared_expert_gate.byte_len();
            total_weight_bytes += mtp_total;

            Some(Qwen4MtpHead {
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                fc_embedding,
                fc_hidden,
                layer: Qwen35Layer {
                    input_layernorm: None,
                    attn_hc: Some(attn_hc),
                    ple: None,
                    attn: AttnBranch::Full(FullAttnLayer {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        indexer,
                    }),
                    post_attention_layernorm: None,
                    mlp_hc: Some(mlp_hc),
                    mlp: MlpBranch::Moe(SparseMoeLayer {
                        router_gate,
                        switch_gate,
                        switch_up,
                        switch_down,
                        shared_gate,
                        shared_up,
                        shared_down,
                        shared_expert_gate,
                    }),
                },
                hc_mixer: mtp_hc_mixer,
            })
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
            hc_mixer,
            has_ple,
            mtp,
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
        crate::metal_common::recommended_max_working_set_gb(&self.ctx)
    }

    pub fn memory_budget(&self) -> mllm_core::MemoryBudgetSnapshot {
        self.ctx.memory_budget()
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

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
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

        let tail = if self.config.is_qwen4() {
            if enable_thinking {
                format!("{user_text}<|im_end|>\n<|im_start|>assistant\n<think>")
            } else {
                format!("{user_text}<|im_end|>\n<|im_start|>assistant\n<think></think>")
            }
        } else if enable_thinking {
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
        verify_mode: bool,
        compute_logits: bool,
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
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx)?;
        }
        if seq_len >= 2 && self.config.num_experts > 0 {
            let needed = seq_len * self.config.num_experts_per_tok.max(1) * self.config.hidden_size;
            self.scratch.ensure_moe_down_slots(&self.ctx, needed)?;
        }
        if seq_len >= 128
            && self.config.linear_num_value_heads > 0
            && self.config.linear_key_head_dim == 128
            && self.config.linear_value_head_dim == 128
        {
            self.scratch.ensure_wy_scratch(
                &self.ctx,
                seq_len,
                self.config.linear_num_value_heads,
                self.config.linear_key_head_dim,
                self.config.linear_value_head_dim,
            )?;
        }
        let is_qwen4 = self.config.is_qwen4();
        let kv_len_after = start_pos + seq_len;
        let use_qsa_sparse = is_qwen4
            && self.config.indexer_head_dim > 0
            && self.config.indexer_budget > 0
            && kv_len_after > self.config.indexer_budget;
        if use_qsa_sparse {
            let r = self.config.indexer_compress_ratio.max(1);
            let n_blocks = (kv_len_after / r).max(1);
            let block_topk = (self.config.indexer_budget / r).min(n_blocks);
            if let Some(q4s) = self.scratch.q4.as_mut() {
                q4s.ensure_qsa_select(&self.ctx, seq_len * n_blocks, seq_len * (block_topk + 1))?;
            }
        }
        if verify_mode {
            if let Some(q4s) = self.scratch.q4.as_mut() {
                q4s.ensure_verify_scratch(&self.ctx, &self.config, seq_len.max(8))?;
            }
        }
        // CPU/mmap N-gram PLE lookup (~5 us/tok) before GPU command buffer encoding
        if self.has_ple {
            let q4s = self.scratch.q4.as_mut().expect("q4 scratch missing");
            for (l_idx, layer) in self.layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    let lin_slot = state.linear_state[l_idx].as_mut().expect("PLE requires linear layer state");
                    let emb_buf = &mut q4s.ple_embs[ple.ple_index];
                    ple.ngram.lookup_f16(
                        tokens,
                        &mut lin_slot.ple_prev_tokens,
                        emb_buf.as_u16_slice_mut(),
                    )?;
                }
            }
        }
        let dq_scratch = if seq_len >= 16 {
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

        let hc = self.config.hc_count.max(1);
        let hc_lowrank = self.config.hc_lowrank;
        let attn_output_gate = self.config.attn_output_gate || is_qwen4;
        let use_sigmoid_delta_gate = self.config.qwen4_uses_sigmoid_gate();
        if is_qwen4 {
            let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
            batch.encode_q4_tile_streams(&self.scratch.hidden, &q4s.hyper, seq_len, hc, h);
            batch.barrier();
        }

        // 2. Hybrid Transformer Layers
        let mut pending_residual = false;
        let mut pending_q4_inject = false;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            // 2.0 Optional Qwen 4 Layer-1 N-gram PLE block
            if let Some(ple) = &layer.ple {
                let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                let lin_slot = state.linear_state[l_idx].as_ref().unwrap();
                let pcs = lin_slot.ple_conv_state.as_ref().expect("ple_conv_state");
                let ple_emb = &q4s.ple_embs[ple.ple_index];
                batch.encode_linear_with_scratch(ple_emb, seq_len, &ple.key_proj, None, &q4s.ple_key, dq_scratch);
                batch.encode_linear_with_scratch(ple_emb, seq_len, &ple.value_proj, None, &q4s.ple_val, dq_scratch);
                if pending_q4_inject {
                    batch.encode_q4_hc_inject_and_group_rms_norm_at_offset(
                        &q4s.hyper,
                        0,
                        &self.scratch.proj_out,
                        0,
                        &q4s.hc_inject,
                        0,
                        &ple.norm_query,
                        &q4s.hc_normed,
                        seq_len,
                        hc,
                        h,
                        eps,
                    );
                    pending_q4_inject = false;
                } else {
                    batch.encode_q4_group_rms_norm(&q4s.hyper, &ple.norm_query, &q4s.hc_normed, seq_len, hc, h, eps);
                }
                batch.barrier();
                batch.encode_q4_group_rms_norm(&q4s.ple_key, &ple.norm_key, &q4s.ple_key_norm, seq_len, hc, h, eps);
                batch.barrier();
                batch.encode_q4_ple_gate(&q4s.ple_key_norm, &q4s.hc_normed, &q4s.ple_val, &q4s.ple_gated, seq_len, hc, h);
                batch.barrier();
                batch.encode_q4_group_rms_norm(&q4s.ple_gated, &ple.norm_conv, &q4s.ple_key, seq_len, hc, h, eps);
                batch.barrier();
                if verify_mode && seq_len > 1 {
                    let ple_snap = q4s.verify_ple_snaps[l_idx].as_ref().expect("verify_ple_snap");
                    batch.encode_q4_ple_dilated_conv_silu_add_snap(
                        &q4s.ple_gated,
                        &q4s.ple_key,
                        pcs,
                        &ple.conv_weight,
                        &q4s.hyper,
                        ple_snap,
                        seq_len,
                        hc * h,
                        ple.k,
                        ple.dilation,
                    );
                } else {
                    batch.encode_q4_ple_dilated_conv_silu_add(
                        &q4s.ple_gated,
                        &q4s.ple_key,
                        pcs,
                        &ple.conv_weight,
                        &q4s.hyper,
                        seq_len,
                        hc * h,
                        ple.k,
                        ple.dilation,
                    );
                }
                batch.barrier();
            }

            // 2a. Pre-Attention Norm / Hyper-Connection + Attention branch
            if let Some(hcw) = &layer.attn_hc {
                let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                let inject_src = if pending_q4_inject {
                    pending_q4_inject = false;
                    Some((&self.scratch.proj_out, 0usize, &q4s.hc_inject, 0usize))
                } else {
                    None
                };
                encode_q4_hc_mix(&batch, &q4s.hyper, 0, inject_src, hcw, q4s, &self.scratch.normed, seq_len, hc, h, hc_lowrank, eps, dq_scratch);
            }
            match &layer.attn {
                AttnBranch::Linear(lin) => {
                    let lin_slot = state.linear_state[l_idx].as_ref().unwrap();
                    if !is_qwen4
                        && seq_len == 1
                        && !pending_residual
                        && batch.try_encode_qmv_quad_rms(
                            &self.scratch.hidden,
                            layer.input_layernorm.as_ref().unwrap(),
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
                        if !is_qwen4 {
                            let in_norm = layer.input_layernorm.as_ref().unwrap();
                            if !pending_residual {
                                batch.encode_rms_norm(
                                    &self.scratch.hidden,
                                    0,
                                    in_norm,
                                    &self.scratch.normed,
                                    seq_len,
                                    h,
                                    eps,
                                );
                            } else {
                                batch.encode_rms_norm_residual(
                                    &self.scratch.hidden,
                                    &self.scratch.proj_out,
                                    in_norm,
                                    &self.scratch.normed,
                                    seq_len,
                                    h,
                                    eps,
                                );
                            }
                            batch.barrier();
                        }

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
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_a,
                                None,
                                &self.scratch.lin_a,
                                dq_scratch,
                            );
                            batch.encode_linear_with_scratch(
                                &self.scratch.normed,
                                seq_len,
                                &lin.in_proj_b,
                                None,
                                &self.scratch.lin_b,
                                dq_scratch,
                            );
                        }
                    }
                    batch.barrier();

                    if verify_mode && seq_len > 1 {
                        let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                        let conv_snap = q4s.verify_conv_snaps[l_idx].as_ref().expect("verify_conv_snap");
                        batch.encode_causal_conv1d_silu_split_snap(
                            &self.scratch.lin_qkv,
                            &lin_slot.conv_state,
                            &lin.conv_weight,
                            &self.scratch.lin_q,
                            &self.scratch.lin_k,
                            &self.scratch.lin_v,
                            conv_snap,
                            seq_len,
                            conv_dim,
                            key_dim,
                            val_dim,
                            conv_k,
                        );
                    } else {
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
                    }
                    batch.barrier();

                    if seq_len == 1 && dk == 128 && dv == 128 {
                        if use_sigmoid_delta_gate {
                            batch.encode_gated_delta_decode_fused_sigmoid(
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
                        } else {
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
                        }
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

                        let used_wy = if !verify_mode && seq_len >= 128 {
                            if let (Some(wy_u), Some(wy_w), Some(wy_g)) = (
                                self.scratch.wy_u.as_ref(),
                                self.scratch.wy_w.as_ref(),
                                self.scratch.wy_g.as_ref(),
                            ) {
                                batch.try_encode_gated_delta_recurrence_wy(
                                    &self.scratch.lin_q,
                                    &self.scratch.lin_k,
                                    &self.scratch.lin_v,
                                    &self.scratch.lin_a,
                                    &self.scratch.lin_b,
                                    &lin.a_log,
                                    &lin.dt_bias,
                                    &lin_slot.ssm_state,
                                    &self.scratch.lin_y,
                                    wy_u,
                                    wy_w,
                                    wy_g,
                                    seq_len,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                )
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !used_wy {
                            if verify_mode && seq_len > 1 && dk == 128 && dv.is_multiple_of(8) {
                                let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                                let ssm_snap = q4s.verify_ssm_snaps[l_idx].as_ref().expect("verify_ssm_snap");
                                batch.encode_gated_delta_recurrence_snap(
                                    &self.scratch.lin_q,
                                    &self.scratch.lin_k,
                                    &self.scratch.lin_v,
                                    &self.scratch.lin_a,
                                    &self.scratch.lin_b,
                                    &lin.a_log,
                                    &lin.dt_bias,
                                    &lin_slot.ssm_state,
                                    &self.scratch.lin_y,
                                    ssm_snap,
                                    seq_len,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                );
                            } else {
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
                            }
                        }
                        batch.barrier();

                        if use_sigmoid_delta_gate {
                            batch.encode_rms_norm_gated_sigmoid(
                                &self.scratch.lin_y,
                                &self.scratch.lin_z,
                                &lin.norm_weight,
                                &self.scratch.lin_normed,
                                seq_len,
                                hv,
                                dv,
                                eps,
                            );
                        } else {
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
                        }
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
                    let q_target = if attn_output_gate {
                        &self.scratch.q_and_gate
                    } else {
                        &self.scratch.q_full
                    };
                    if !is_qwen4
                        && seq_len == 1
                        && !pending_residual
                        && batch.try_encode_qmv_qkv_rms(
                            &self.scratch.hidden,
                            layer.input_layernorm.as_ref().unwrap(),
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
                        if !is_qwen4 {
                            let in_norm = layer.input_layernorm.as_ref().unwrap();
                            if !pending_residual {
                                batch.encode_rms_norm(
                                    &self.scratch.hidden,
                                    0,
                                    in_norm,
                                    &self.scratch.normed,
                                    seq_len,
                                    h,
                                    eps,
                                );
                            } else {
                                batch.encode_rms_norm_residual(
                                    &self.scratch.hidden,
                                    &self.scratch.proj_out,
                                    in_norm,
                                    &self.scratch.normed,
                                    seq_len,
                                    h,
                                    eps,
                                );
                            }
                            batch.barrier();
                        }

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
                    // Qwen 4 QSA Indexer projection (can overlap with QKV!)
                    if let Some(indexer) = &fa.indexer {
                        let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                        batch.encode_linear_with_scratch(
                            &self.scratch.normed,
                            seq_len,
                            &indexer.index_qk_proj,
                            None,
                            &q4s.qsa_qk,
                            dq_scratch,
                        );
                    }
                    batch.barrier();

                    let pos_buf = if pos_buf_is_dec {
                        &self.scratch.position_ids_dec
                    } else {
                        &self.scratch.position_ids
                    };

                    if attn_output_gate && head_dim <= 256 {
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
                        if attn_output_gate {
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

                    // Update QSA Indexer cache (always warm in case context exceeds indexer_budget)
                    let mut ran_sparse_sdpa = false;
                    if let (Some(indexer), Some(idx_raw_k), Some(idx_block_k)) =
                        (&fa.indexer, &kv_slot.idx_raw_k, &kv_slot.idx_block_k)
                    {
                        let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                        let r = self.config.indexer_compress_ratio.max(1);
                        batch.encode_q4_qsa_update_cache(
                            &q4s.qsa_qk,
                            &indexer.q_layernorm,
                            &indexer.k_layernorm,
                            &self.inv_freq,
                            idx_raw_k,
                            idx_block_k,
                            &q4s.qsa_q_f32,
                            seq_len,
                            start_pos,
                            self.config.indexer_n_heads,
                            self.config.indexer_head_dim,
                            rotary_dim,
                            r,
                            max_seq_len,
                            eps,
                        );
                        batch.barrier();

                        if use_qsa_sparse {
                            let n_blocks = kv_len_after / r;
                            let block_topk = (self.config.indexer_budget / r).min(n_blocks);
                            let scores_buf = q4s.qsa_scores.as_ref().expect("qsa_scores");
                            let sel_buf = q4s.qsa_sel_blocks.as_ref().expect("qsa_sel_blocks");
                            if seq_len == 1 {
                                batch.encode_q4_qsa_select_topk(
                                    &q4s.qsa_q_f32,
                                    idx_block_k,
                                    scores_buf,
                                    sel_buf,
                                    1,
                                    start_pos,
                                    self.config.indexer_n_heads,
                                    self.config.indexer_head_dim,
                                    r,
                                    n_blocks,
                                    block_topk,
                                );
                                batch.barrier();
                                batch.encode_q4_sdpa_sparse_decode_splitkv(
                                    &self.scratch.q_full,
                                    &kv_slot.k,
                                    &kv_slot.v,
                                    sel_buf,
                                    &self.scratch.sdpa_m,
                                    &self.scratch.sdpa_l,
                                    &self.scratch.sdpa_o,
                                    &self.scratch.attn_out,
                                    n_heads,
                                    n_kv,
                                    head_dim,
                                    start_pos,
                                    max_seq_len,
                                    block_topk + 1,
                                    r,
                                );
                            } else {
                                // Tokens with abs_pos < indexer_budget attend to 100% of past tokens:
                                // run Metal 4 FlashAttention-2 on [0..dense_len) and QSA sparse only on [dense_len..seq_len)!
                                let dense_len = self
                                    .config
                                    .indexer_budget
                                    .saturating_sub(start_pos)
                                    .min(seq_len);
                                let sparse_seq = seq_len - dense_len;
                                if dense_len > 0 {
                                    batch.encode_sdpa_causal(
                                        &self.scratch.q_full,
                                        &kv_slot.k,
                                        &kv_slot.v,
                                        &self.scratch.attn_out,
                                        n_heads,
                                        n_kv,
                                        head_dim,
                                        start_pos,
                                        dense_len,
                                        max_seq_len,
                                    );
                                }
                                if sparse_seq > 0 {
                                    let q_idx_off = dense_len
                                        * self.config.indexer_n_heads
                                        * self.config.indexer_head_dim
                                        * 4;
                                    let q_off = dense_len * n_heads * head_dim * 2;
                                    batch.encode_q4_qsa_select_topk_at_offset(
                                        &q4s.qsa_q_f32,
                                        q_idx_off,
                                        idx_block_k,
                                        scores_buf,
                                        sel_buf,
                                        sparse_seq,
                                        start_pos + dense_len,
                                        self.config.indexer_n_heads,
                                        self.config.indexer_head_dim,
                                        r,
                                        n_blocks,
                                        block_topk,
                                    );
                                    batch.barrier();
                                    if sparse_seq <= 4 {
                                        let q_stride = n_heads * head_dim * 2;
                                        let sel_stride = (block_topk + 1) * 4;
                                        for t in 0..sparse_seq {
                                            if t > 0 {
                                                batch.barrier();
                                            }
                                            batch.encode_q4_sdpa_sparse_decode_splitkv_at_offset(
                                                &self.scratch.q_full,
                                                q_off + t * q_stride,
                                                &kv_slot.k,
                                                &kv_slot.v,
                                                sel_buf,
                                                t * sel_stride,
                                                &self.scratch.sdpa_m,
                                                &self.scratch.sdpa_l,
                                                &self.scratch.sdpa_o,
                                                &self.scratch.attn_out,
                                                q_off + t * q_stride,
                                                n_heads,
                                                n_kv,
                                                head_dim,
                                                start_pos + dense_len + t,
                                                max_seq_len,
                                                block_topk + 1,
                                                r,
                                            );
                                        }
                                    } else {
                                        batch.encode_q4_sdpa_sparse_indexed_at_offset(
                                            &self.scratch.q_full,
                                            q_off,
                                            &kv_slot.k,
                                            &kv_slot.v,
                                            sel_buf,
                                            &self.scratch.attn_out,
                                            q_off,
                                            n_heads,
                                            n_kv,
                                            head_dim,
                                            start_pos + dense_len,
                                            sparse_seq,
                                            max_seq_len,
                                            block_topk + 1,
                                            r,
                                        );
                                    }
                                }
                            }
                            ran_sparse_sdpa = true;
                        }
                    }

                    // Causal GQA Attention (when below QSA budget or non-Qwen4)
                    if !ran_sparse_sdpa {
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
                    }
                    batch.barrier();

                    if attn_output_gate {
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

            // 2b. Residual Inject / Post-Attention Norm + MLP Hyper-Connection
            if is_qwen4 {
                let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                let mlp_hcw = layer.mlp_hc.as_ref().expect("mlp_hc");
                let inject_src = Some((&self.scratch.proj_out, 0usize, &q4s.hc_inject, 0usize));
                encode_q4_hc_mix(&batch, &q4s.hyper, 0, inject_src, mlp_hcw, q4s, &self.scratch.normed, seq_len, hc, h, hc_lowrank, eps, dq_scratch);
            } else {
                batch.encode_rms_norm_residual(
                    &self.scratch.hidden,
                    &self.scratch.proj_out,
                    layer.post_attention_layernorm.as_ref().unwrap(),
                    &self.scratch.normed,
                    seq_len,
                    h,
                    eps,
                );
                batch.barrier();
            }

            // 2c. MLP Branch: 256-Expert Sparse MoE + Shared Expert OR Dense SwiGLU
            match &layer.mlp {
                MlpBranch::Moe(moe) => {
                    // Router logits (FP32) + shared expert gate scalar (FP32)
                    batch.encode_linear_f32out_with_scratch(
                        &self.scratch.normed,
                        seq_len,
                        &moe.router_gate,
                        None,
                        &self.scratch.router_logits,
                        dq_scratch,
                    );
                    batch.encode_linear_f32out_with_scratch(
                        &self.scratch.normed,
                        seq_len,
                        &moe.shared_expert_gate,
                        None,
                        &self.scratch.shared_gate_f32,
                        dq_scratch,
                    );
                    // Shared expert gate+up+silu (can overlap with router!)
                    let shared_inter = self.config.shared_expert_intermediate_size;
                    if (seq_len == 1
                        && batch.try_encode_qmv_swiglu(
                            &self.scratch.normed,
                            &moe.shared_gate,
                            &moe.shared_up,
                            &self.scratch.shared_mid,
                        ))
                        || ((2..=4).contains(&seq_len)
                            && batch.try_encode_qmm_swiglu_small(
                                &self.scratch.normed,
                                seq_len,
                                &moe.shared_gate,
                                &moe.shared_up,
                                &self.scratch.shared_mid,
                            ))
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
                    // For small verify batches (seq_len = 2..=7), the 2-kernel overlapped decode MoE
                    // hits M5 Pro's 24 MB L2 cache across tokens with only 1 barrier (faster than 4-kernel coalesce).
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
                        if !is_qwen4
                            && seq_len == 1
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

            if is_qwen4 {
                pending_q4_inject = true;
                pending_residual = false;
            }
        }

        // 3 & 4. Final Norm / Qwen4 Hyper-Connection Mixer + LM Head
        let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
        if !compute_logits {
            // Intermediate prefill chunk: finalize Qwen 4 hyper injection for MTP sync, skip LM head.
            if is_qwen4 && self.mtp.is_some() && pending_q4_inject {
                let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
                batch.encode_q4_hc_inject_add(
                    &q4s.hyper,
                    &self.scratch.proj_out,
                    &q4s.hc_inject,
                    seq_len,
                    hc,
                    h,
                );
                batch.barrier();
            }
        } else if is_qwen4 {
            let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
            let mixer = self.hc_mixer.as_ref().expect("hc_mixer");
            if verify_mode {
                if pending_q4_inject {
                    batch.encode_q4_hc_inject_add(&q4s.hyper, &self.scratch.proj_out, &q4s.hc_inject, seq_len, hc, h);
                    batch.barrier();
                }
                encode_q4_hc_mix(&batch, &q4s.hyper, 0, None, mixer, q4s, &self.scratch.normed, seq_len, hc, h, hc_lowrank, eps, None);
                if !(run_gpu_argmax
                    && q4s.verify_argmax_vals.is_some()
                    && batch.try_encode_qmm_lm_head_argmax_small(
                        &self.scratch.normed,
                        seq_len,
                        head,
                        q4s.verify_argmax_vals.as_ref().unwrap(),
                        q4s.verify_argmax_idxs.as_ref().unwrap(),
                        q4s.verify_argmax_out.as_ref().unwrap(),
                    ))
                {
                    let vlogits = q4s.verify_logits.as_ref().expect("verify_logits");
                    batch.encode_linear_f32out(&self.scratch.normed, seq_len, head, None, vlogits);
                }
            } else {
                let last_byte_off = (seq_len - 1) * hc * h * 2;
                let inject_src = if self.mtp.is_some() && pending_q4_inject {
                    batch.encode_q4_hc_inject_add(&q4s.hyper, &self.scratch.proj_out, &q4s.hc_inject, seq_len, hc, h);
                    batch.barrier();
                    None
                } else if pending_q4_inject {
                    Some((
                        &self.scratch.proj_out,
                        (seq_len - 1) * h * 2,
                        &q4s.hc_inject,
                        (seq_len - 1) * hc * 4,
                    ))
                } else {
                    None
                };
                encode_q4_hc_mix(&batch, &q4s.hyper, last_byte_off, inject_src, mixer, q4s, &self.scratch.normed, 1, hc, h, hc_lowrank, eps, None);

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
        } else if seq_len == 1
            && !pending_residual
            && run_gpu_argmax
            && batch.try_encode_qmv_lm_head_argmax_rms(
                &self.scratch.hidden,
                self.final_norm.as_ref().unwrap(),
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
            let fnorm = self.final_norm.as_ref().unwrap();
            if seq_len == 1 {
                if pending_residual {
                    batch.encode_rms_norm_residual(
                        &self.scratch.hidden,
                        &self.scratch.proj_out,
                        fnorm,
                        &self.scratch.normed,
                        1,
                        h,
                        eps,
                    );
                } else {
                    batch.encode_rms_norm(
                        &self.scratch.hidden,
                        0,
                        fnorm,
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
                    fnorm,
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
            if is_qwen4 && self.mtp.is_some() && !verify_mode {
                if let (Some(q4s), Some(lth)) = (self.scratch.q4.as_ref(), state.last_trunk_hyper.as_mut()) {
                    let row_bytes = hc * h * 2;
                    lth.copy_from_offset(&q4s.hyper, (seq_len - 1) * row_bytes, row_bytes);
                    state.has_last_trunk_hyper = true;
                }
            }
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
            false,
            true,
        )?;
        if run_gpu_argmax {
            Ok(self.scratch.argmax_out.as_u32_slice()[0])
        } else {
            Ok(0)
        }
    }

    /// Prefills a text token slice in bounded Metal chunks (`<= 2048` tokens per command buffer)
    /// so scratch RAM stays ~250 MB (instead of 15+ GB at 48K–64K context) and no command buffer
    /// ever hits macOS's GPU watchdog timeout. Keeps MTP KV cache synced per chunk.
    fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        state: &mut Qwen35MetalState,
        sync_mtp: bool,
        compute_final_logits: bool,
        run_gpu_argmax: bool,
    ) -> Result<u32> {
        const PREFILL_CHUNK: usize = 2048;
        if tokens.is_empty() {
            return Ok(0);
        }
        let hc_dim = self.config.hc_count.max(1) * self.config.hidden_size;
        let mut offset = 0usize;
        while offset < tokens.len() {
            let clen = (tokens.len() - offset).min(PREFILL_CHUNK);
            let chunk = &tokens[offset..offset + clen];
            let is_last = offset + clen == tokens.len();
            let cur_pos = state.seq_len;
            let prev_h: Option<Vec<u16>> = if sync_mtp
                && self.mtp.is_some()
                && cur_pos > 0
                && state.has_last_trunk_hyper
                && let Some(lth) = state.last_trunk_hyper.as_ref()
            {
                Some(lth.as_u16_slice()[..hc_dim].to_vec())
            } else {
                None
            };
            let chunk_pos =
                build_text_mrope_positions_signed(cur_pos as i32 + state.rope_delta, clen);
            let do_logits = is_last && compute_final_logits;
            self.encode_and_submit(
                chunk,
                &chunk_pos,
                None,
                state,
                do_logits && run_gpu_argmax,
                None,
                0,
                false,
                false,
                false,
                do_logits,
            )?;
            if sync_mtp {
                self.sync_mtp_after_prefill(chunk, cur_pos, prev_h.as_deref(), state)?;
            }
            offset += clen;
        }
        if compute_final_logits && run_gpu_argmax {
            Ok(self.scratch.argmax_out.as_u32_slice()[0])
        } else {
            Ok(0)
        }
    }

    /// Runs the Qwen 4 1-layer MTP head on `tokens` paired with either `q4s.mtp_hyper_in`
    /// (`use_mtp_last_hyper == false`) or `state.mtp_last_hyper` (`use_mtp_last_hyper == true`).
    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_step(
        &mut self,
        tokens: &[u32],
        use_mtp_last_hyper: bool,
        start_pos: usize,
        state: &mut Qwen35MetalState,
        run_gpu_argmax: bool,
        compute_logits: bool,
    ) -> Result<u32> {
        let seq_len = tokens.len();
        if seq_len == 0 || self.mtp.is_none() {
            return Ok(0);
        }
        let max_seq_len = state.max_seq_len;
        if start_pos + seq_len > max_seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "MTP KV cache overflow: {} > {max_seq_len}",
                start_pos + seq_len
            )));
        }

        self.scratch.ensure_capacity(&self.ctx, &self.config, seq_len)?;
        if seq_len >= 16 {
            self.scratch.ensure_dequant_scratch(&self.ctx)?;
        }
        if seq_len >= 2 && self.config.num_experts > 0 {
            let needed = seq_len * self.config.num_experts_per_tok.max(1) * self.config.hidden_size;
            self.scratch.ensure_moe_down_slots(&self.ctx, needed)?;
        }
        let kv_len_after = start_pos + seq_len;
        let use_qsa_sparse = self.config.indexer_head_dim > 0
            && self.config.indexer_budget > 0
            && kv_len_after > self.config.indexer_budget;
        {
            let q4s = self.scratch.q4.as_mut().expect("q4 scratch");
            q4s.ensure_mtp_scratch(&self.ctx, &self.config, seq_len)?;
            if use_qsa_sparse {
                let r = self.config.indexer_compress_ratio.max(1);
                let n_blocks = (kv_len_after / r).max(1);
                let block_topk = (self.config.indexer_budget / r).min(n_blocks);
                q4s.ensure_qsa_select(&self.ctx, seq_len * n_blocks, seq_len * (block_topk + 1))?;
            }
        }

        let pos_ids = build_text_mrope_positions(start_pos, seq_len);
        self.scratch.token_ids.as_u32_slice_mut()[..seq_len].copy_from_slice(tokens);
        self.scratch.position_ids.as_i32_slice_mut()[..3 * seq_len].copy_from_slice(&pos_ids);

        let mtp = self.mtp.as_ref().expect("mtp head");
        let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
        let dq_scratch = if seq_len >= 16 { self.scratch.dequant_scratch.as_ref() } else { None };
        let h = self.config.hidden_size;
        let hc = self.config.hc_count.max(1);
        let hc_dim = hc * h;
        let hc_lowrank = self.config.hc_lowrank;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let rotary_dim = self.config.rotary_dim();
        let eps = self.config.rms_norm_eps;
        let num_experts = self.config.num_experts;
        let top_k = self.config.num_experts_per_tok;

        let hyper_in = if use_mtp_last_hyper {
            state.mtp_last_hyper.as_ref().expect("mtp_last_hyper")
        } else {
            q4s.mtp_hyper_in.as_ref().expect("mtp_hyper_in")
        };
        let mtp_h_norm = q4s.mtp_h_norm.as_ref().expect("mtp_h_norm");
        let mtp_e_proj = q4s.mtp_e_proj.as_ref().expect("mtp_e_proj");
        let mtp_h_proj = q4s.mtp_h_proj.as_ref().expect("mtp_h_proj");
        let kv_slot = state.mtp_kv.as_ref().expect("mtp_kv");

        let batch = self.ctx.begin_batch()?;

        batch.encode_embedding(&self.embed_tokens, &self.scratch.token_ids, seq_len, &self.scratch.hidden);
        batch.encode_rms_norm(hyper_in, 0, &mtp.pre_fc_norm_hidden, mtp_h_norm, seq_len, hc_dim, eps);
        batch.barrier();
        batch.encode_rms_norm(&self.scratch.hidden, 0, &mtp.pre_fc_norm_embedding, &self.scratch.normed, seq_len, h, eps);
        batch.barrier();

        batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &mtp.fc_embedding, None, mtp_e_proj, dq_scratch);
        batch.encode_linear_with_scratch(mtp_h_norm, seq_len * hc, &mtp.fc_hidden, None, mtp_h_proj, dq_scratch);
        batch.barrier();
        batch.encode_q4_mtp_combine_eh(mtp_e_proj, mtp_h_proj, &q4s.hyper, seq_len, hc, h);
        batch.barrier();

        let attn_hcw = mtp.layer.attn_hc.as_ref().expect("mtp attn_hc");
        encode_q4_hc_mix(&batch, &q4s.hyper, 0, None, attn_hcw, q4s, &self.scratch.normed, seq_len, hc, h, hc_lowrank, eps, dq_scratch);

        if let AttnBranch::Full(fa) = &mtp.layer.attn {
            batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &fa.q_proj, None, &self.scratch.q_and_gate, dq_scratch);
            batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &fa.k_proj, None, &self.scratch.k_full, dq_scratch);
            batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &fa.v_proj, None, &self.scratch.v_full, dq_scratch);
            if let Some(ix) = &fa.indexer {
                batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &ix.index_qk_proj, None, &q4s.qsa_qk, dq_scratch);
            }
            batch.barrier();

            batch.encode_q_split_norm_mrope(
                &self.scratch.q_and_gate,
                &fa.q_norm,
                &self.scratch.position_ids,
                0,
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
                &self.scratch.position_ids,
                0,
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

            let mut ran_sparse = false;
            if let (Some(indexer), Some(idx_raw_k), Some(idx_block_k)) =
                (&fa.indexer, &kv_slot.idx_raw_k, &kv_slot.idx_block_k)
            {
                let r = self.config.indexer_compress_ratio.max(1);
                batch.encode_q4_qsa_update_cache(
                    &q4s.qsa_qk,
                    &indexer.q_layernorm,
                    &indexer.k_layernorm,
                    &self.inv_freq,
                    idx_raw_k,
                    idx_block_k,
                    &q4s.qsa_q_f32,
                    seq_len,
                    start_pos,
                    self.config.indexer_n_heads,
                    self.config.indexer_head_dim,
                    rotary_dim,
                    r,
                    max_seq_len,
                    eps,
                );
                batch.barrier();

                if use_qsa_sparse {
                    let n_blocks = kv_len_after / r;
                    let block_topk = (self.config.indexer_budget / r).min(n_blocks);
                    let scores_buf = q4s.qsa_scores.as_ref().expect("qsa_scores");
                    let sel_buf = q4s.qsa_sel_blocks.as_ref().expect("qsa_sel_blocks");
                    if seq_len == 1 {
                        batch.encode_q4_qsa_select_topk(
                            &q4s.qsa_q_f32, idx_block_k, scores_buf, sel_buf,
                            1, start_pos, self.config.indexer_n_heads, self.config.indexer_head_dim, r, n_blocks, block_topk,
                        );
                        batch.barrier();
                        batch.encode_q4_sdpa_sparse_decode_splitkv(
                            &self.scratch.q_full, &kv_slot.k, &kv_slot.v, sel_buf,
                            &self.scratch.sdpa_m, &self.scratch.sdpa_l, &self.scratch.sdpa_o, &self.scratch.attn_out,
                            n_heads, n_kv, head_dim, start_pos, max_seq_len, block_topk + 1, r,
                        );
                    } else {
                        let dense_len = self.config.indexer_budget.saturating_sub(start_pos).min(seq_len);
                        let sparse_seq = seq_len - dense_len;
                        if dense_len > 0 {
                            batch.encode_sdpa_causal(
                                &self.scratch.q_full, &kv_slot.k, &kv_slot.v, &self.scratch.attn_out,
                                n_heads, n_kv, head_dim, start_pos, dense_len, max_seq_len,
                            );
                        }
                        if sparse_seq > 0 {
                            let q_idx_off = dense_len * self.config.indexer_n_heads * self.config.indexer_head_dim * 4;
                            let q_off = dense_len * n_heads * head_dim * 2;
                            batch.encode_q4_qsa_select_topk_at_offset(
                                &q4s.qsa_q_f32, q_idx_off, idx_block_k, scores_buf, sel_buf,
                                sparse_seq, start_pos + dense_len, self.config.indexer_n_heads, self.config.indexer_head_dim, r, n_blocks, block_topk,
                            );
                            batch.barrier();
                            if sparse_seq <= 4 {
                                let q_stride = n_heads * head_dim * 2;
                                let sel_stride = (block_topk + 1) * 4;
                                for t in 0..sparse_seq {
                                    if t > 0 { batch.barrier(); }
                                    batch.encode_q4_sdpa_sparse_decode_splitkv_at_offset(
                                        &self.scratch.q_full, q_off + t * q_stride, &kv_slot.k, &kv_slot.v, sel_buf, t * sel_stride,
                                        &self.scratch.sdpa_m, &self.scratch.sdpa_l, &self.scratch.sdpa_o, &self.scratch.attn_out, q_off + t * q_stride,
                                        n_heads, n_kv, head_dim, start_pos + dense_len + t, max_seq_len, block_topk + 1, r,
                                    );
                                }
                            } else {
                                batch.encode_q4_sdpa_sparse_indexed_at_offset(
                                    &self.scratch.q_full, q_off, &kv_slot.k, &kv_slot.v, sel_buf, &self.scratch.attn_out, q_off,
                                    n_heads, n_kv, head_dim, start_pos + dense_len, sparse_seq, max_seq_len, block_topk + 1, r,
                                );
                            }
                        }
                    }
                    ran_sparse = true;
                }
            }
            if !ran_sparse {
                if seq_len == 1 && start_pos + 1 > 64 {
                    batch.encode_sdpa_decode_splitkv(
                        &self.scratch.q_full, &kv_slot.k, &kv_slot.v,
                        &self.scratch.sdpa_m, &self.scratch.sdpa_l, &self.scratch.sdpa_o, &self.scratch.attn_out,
                        n_heads, n_kv, head_dim, start_pos, max_seq_len,
                    );
                } else {
                    batch.encode_sdpa_causal(
                        &self.scratch.q_full, &kv_slot.k, &kv_slot.v, &self.scratch.attn_out,
                        n_heads, n_kv, head_dim, start_pos, seq_len, max_seq_len,
                    );
                }
            }
            batch.barrier();
            batch.encode_mul_sigmoid_inplace(&self.scratch.attn_out, &self.scratch.attn_gate, seq_len * n_heads * head_dim);
            batch.barrier();
            batch.encode_linear_with_scratch(&self.scratch.attn_out, seq_len, &fa.o_proj, None, &self.scratch.proj_out, dq_scratch);
            batch.barrier();
        }

        let mlp_hcw = mtp.layer.mlp_hc.as_ref().expect("mtp mlp_hc");
        let inject_src = Some((&self.scratch.proj_out, 0usize, &q4s.hc_inject, 0usize));
        encode_q4_hc_mix(&batch, &q4s.hyper, 0, inject_src, mlp_hcw, q4s, &self.scratch.normed, seq_len, hc, h, hc_lowrank, eps, dq_scratch);

        if let MlpBranch::Moe(moe) = &mtp.layer.mlp {
            let shared_inter = self.config.shared_expert_intermediate_size;
            batch.encode_linear_f32out_with_scratch(&self.scratch.normed, seq_len, &moe.router_gate, None, &self.scratch.router_logits, dq_scratch);
            batch.encode_linear_f32out_with_scratch(&self.scratch.normed, seq_len, &moe.shared_expert_gate, None, &self.scratch.shared_gate_f32, dq_scratch);
            batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &moe.shared_gate, None, &self.scratch.shared_mid, dq_scratch);
            batch.encode_linear_with_scratch(&self.scratch.normed, seq_len, &moe.shared_up, None, &self.scratch.shared_up, dq_scratch);
            batch.barrier();
            batch.encode_swiglu_inplace(&self.scratch.shared_mid, &self.scratch.shared_up, seq_len * shared_inter);
            batch.encode_moe_router_topk(&self.scratch.router_logits, &self.scratch.topk_ids, &self.scratch.topk_weights, seq_len, num_experts, top_k, self.config.norm_topk_prob);
            batch.barrier();
            if seq_len >= 8 {
                batch.encode_linear_with_scratch(&self.scratch.shared_mid, seq_len, &moe.shared_down, None, &self.scratch.shared_out, dq_scratch);
                batch.barrier();
            }
            let used_gather = if seq_len >= 8 {
                if let Some(down_slots) = self.scratch.moe_down_slots.as_ref() {
                    batch.try_encode_moe_prefill_gather(
                        &self.scratch.normed, &self.scratch.topk_ids, &self.scratch.topk_weights,
                        &self.scratch.moe_sorted_pairs, &self.scratch.moe_tile_exp_len, &self.scratch.moe_tile_start, &self.scratch.moe_total_tiles,
                        &moe.switch_gate, &moe.switch_up, &moe.switch_down, &self.scratch.moe_hidden, down_slots,
                        &self.scratch.shared_out, &self.scratch.shared_gate_f32, &self.scratch.proj_out,
                        seq_len, num_experts, top_k,
                    )
                } else {
                    false
                }
            } else {
                false
            };
            if used_gather {
                batch.barrier();
            } else {
                batch.encode_moe_q4_gate_up_swiglu(&self.scratch.normed, &self.scratch.topk_ids, &moe.switch_gate, &moe.switch_up, &self.scratch.moe_hidden, seq_len, top_k);
                if seq_len < 8 {
                    batch.encode_linear_with_scratch(&self.scratch.shared_mid, seq_len, &moe.shared_down, None, &self.scratch.shared_out, dq_scratch);
                }
                batch.barrier();
                batch.encode_moe_q4_down_weighted_add_shared(
                    &self.scratch.moe_hidden, &self.scratch.topk_ids, &self.scratch.topk_weights,
                    &moe.switch_down, &self.scratch.shared_out, &self.scratch.shared_gate_f32, &self.scratch.proj_out,
                    seq_len, top_k,
                );
                batch.barrier();
            }
        }

        batch.encode_q4_hc_inject_add(&q4s.hyper, &self.scratch.proj_out, &q4s.hc_inject, seq_len, hc, h);
        batch.barrier();

        if compute_logits {
            let last_off = (seq_len - 1) * hc_dim * 2;
            encode_q4_hc_mix(&batch, &q4s.hyper, last_off, None, &mtp.hc_mixer, q4s, &self.scratch.normed, 1, hc, h, hc_lowrank, eps, None);
            let head = self.lm_head.as_ref().unwrap_or(&self.embed_tokens);
            if run_gpu_argmax
                && batch.try_encode_qmv_lm_head_argmax(
                    &self.scratch.normed,
                    head,
                    &self.scratch.argmax_vals,
                    &self.scratch.argmax_idxs,
                    &self.scratch.argmax_out,
                    0,
                )
            {
                // argmax_out[0] holds draft token!
            } else {
                batch.encode_linear_f32out(&self.scratch.normed, 1, head, None, &self.scratch.logits);
                if run_gpu_argmax {
                    batch.barrier();
                    batch.encode_argmax_at_offset(
                        &self.scratch.logits, &self.scratch.argmax_vals, &self.scratch.argmax_idxs, &self.scratch.argmax_out,
                        0, 1, self.config.vocab_size,
                    );
                }
            }
        }

        batch.commit_and_wait();
        state.mtp_seq_len = start_pos + seq_len;
        if let (Some(q4s), Some(mlh)) = (self.scratch.q4.as_ref(), state.mtp_last_hyper.as_mut()) {
            let row_bytes = hc_dim * 2;
            mlh.copy_from_offset(&q4s.hyper, (seq_len - 1) * row_bytes, row_bytes);
        }
        if compute_logits && run_gpu_argmax {
            Ok(self.scratch.argmax_out.as_u32_slice()[0])
        } else {
            Ok(0)
        }
    }

    /// Syncs MTP KV cache on a newly prefilled prompt suffix (only 1 layer, no lm_head).
    fn sync_mtp_after_prefill(
        &mut self,
        suffix: &[u32],
        cached_prefix_len: usize,
        prev_trunk_hyper: Option<&[u16]>,
        state: &mut Qwen35MetalState,
    ) -> Result<()> {
        if self.mtp.is_none() || suffix.is_empty() {
            return Ok(());
        }
        let hc_dim = self.config.hc_count.max(1) * self.config.hidden_size;
        let row_bytes = hc_dim * 2;
        if cached_prefix_len == 0 {
            if suffix.len() >= 2 {
                let n = suffix.len() - 1;
                {
                    let q4s = self.scratch.q4.as_mut().expect("q4 scratch");
                    q4s.ensure_mtp_scratch(&self.ctx, &self.config, n)?;
                    let dst = q4s.mtp_hyper_in.as_mut().unwrap();
                    dst.copy_from_offset(&q4s.hyper, 0, n * row_bytes);
                }
                self.forward_mtp_step(&suffix[1..], false, 0, state, true, false)?;
            }
        } else if let Some(prev_h) = prev_trunk_hyper {
            let n = suffix.len();
            {
                let q4s = self.scratch.q4.as_mut().expect("q4 scratch");
                q4s.ensure_mtp_scratch(&self.ctx, &self.config, n)?;
                let dst = q4s.mtp_hyper_in.as_mut().unwrap();
                let dst_slice = dst.as_u16_slice_mut();
                dst_slice[..hc_dim].copy_from_slice(&prev_h[..hc_dim]);
                if n > 1 {
                    let src_slice = &q4s.hyper.as_u16_slice()[..(n - 1) * hc_dim];
                    dst_slice[hc_dim..n * hc_dim].copy_from_slice(src_slice);
                }
            }
            self.forward_mtp_step(suffix, false, cached_prefix_len - 1, state, true, false)?;
        }
        Ok(())
    }

    /// Zero-replay GPU-blit rollback of DeltaNet SSM, conv1d, and PLE states to `accepted_idx` of the verify batch.
    fn rollback_verify_state(
        &self,
        state: &mut Qwen35MetalState,
        start_pos: usize,
        accepted_idx: usize,
        verify_len: usize,
        saved_ple_prev: &[Vec<u32>],
    ) {
        if accepted_idx + 1 < verify_len {
            let q4s = self.scratch.q4.as_ref().expect("q4 scratch");
            let mut copies: Vec<(&MetalBuffer, usize, &MetalBuffer, usize, usize)> = Vec::with_capacity(80);
            for (l_idx, slot_opt) in state.linear_state.iter_mut().enumerate() {
                if let Some(slot) = slot_opt {
                    if let Some(ssm_snap) = q4s.verify_ssm_snaps.get(l_idx).and_then(|o| o.as_ref()) {
                        let ssm_bytes = slot.ssm_state.byte_len();
                        copies.push((ssm_snap, accepted_idx * ssm_bytes, &slot.ssm_state, 0, ssm_bytes));
                    }
                    if let Some(conv_snap) = q4s.verify_conv_snaps.get(l_idx).and_then(|o| o.as_ref()) {
                        let conv_bytes = slot.conv_state.byte_len();
                        copies.push((conv_snap, accepted_idx * conv_bytes, &slot.conv_state, 0, conv_bytes));
                    }
                    if let (Some(pcs), Some(ple_snap)) = (
                        slot.ple_conv_state.as_mut(),
                        q4s.verify_ple_snaps.get(l_idx).and_then(|o| o.as_ref()),
                    ) {
                        let ple_bytes = pcs.byte_len();
                        copies.push((ple_snap, accepted_idx * ple_bytes, pcs, 0, ple_bytes));
                        if let Some(pt) = saved_ple_prev.get(accepted_idx) {
                            slot.ple_prev_tokens = pt.clone();
                        }
                    }
                }
            }
            let _ = self.ctx.blit_copy_many(&copies);
        }
        state.seq_len = start_pos + accepted_idx + 1;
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
            None,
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
        let cp_slice: Vec<usize> = checkpoint_prefix_len.into_iter().collect();
        self.generate_with_prefix_cache_controlled(
            prompt_tokens,
            images,
            &cp_slice,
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
        checkpoint_prefix_lens: &[usize],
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
        let has_explicit_checkpoints = !checkpoint_prefix_lens.is_empty();
        let needs_alloc = working_state
            .as_ref()
            .is_none_or(|st| st.max_seq_len() < needed);
        if needs_alloc {
            if !has_explicit_checkpoints
                && let Some(old_st) = working_state.as_ref()
                && !working_tokens.is_empty()
                && prefix_cache.is_enabled()
                && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), old_st.snapshot());
            }
            // Grow in 8K-token steps instead of powers-of-two (avoids jumping 65K -> 131K!).
            let cap = if needed <= 4096 {
                4096
            } else {
                needed.div_ceil(8192) * 8192
            }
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
            // Restore the matching checkpoint FIRST before any LRU insertion so a large
            // previous working state can NEVER evict the exact entry we are about to reuse!
            let old_snap = if !has_explicit_checkpoints
                && !working_tokens.is_empty()
                && working_tokens.len() >= 16
            {
                Some((working_tokens.clone(), state.snapshot()))
            } else {
                None
            };
            let restored = if let Some((snap, l)) = prefix_cache.lookup_exact_prefix(prompt_tokens) {
                state.restore(snap);
                prefix_cache.record_hit(l);
                l
            } else {
                state.reset();
                prefix_cache.record_miss();
                0
            };
            if let Some((toks, snap)) = old_snap {
                prefix_cache.insert(toks, snap);
            }
            restored
        } else {
            if !has_explicit_checkpoints
                && !working_tokens.is_empty()
                && prefix_cache.is_enabled()
                && working_tokens.len() >= 16
            {
                prefix_cache.insert(working_tokens.clone(), state.snapshot());
            }
            state.reset();
            prefix_cache.record_miss();
            0
        };

        // Optional checkpoints (system prompt + per-turn pre-generation boundary) so multi-turn
        // agentic sessions (e.g. OpenCode) hit exact DeltaNet + KV + MTP cache on EVERY turn!
        let initial_cached = reuse_len;
        let mut checkpoint_ms = 0.0f64;
        let mut sorted_cps: Vec<usize> = checkpoint_prefix_lens.to_vec();
        sorted_cps.sort_unstable();
        sorted_cps.dedup();
        let mut post_prefill_checkpoint = false;
        for &cp_len in &sorted_cps {
            if !prefix_cache.is_enabled() || cp_len < 32 || cp_len <= reuse_len {
                continue;
            }
            if cp_len == prompt_tokens.len() {
                if cp_len - reuse_len >= 32 && !prefix_cache.contains_exact(prompt_tokens) {
                    post_prefill_checkpoint = true;
                }
                continue;
            }
            if cp_len < prompt_tokens.len()
                && cp_len - reuse_len >= 32
                && !prefix_cache.contains_exact(&prompt_tokens[..cp_len])
            {
                let t_cp = Instant::now();
                let cp_slice = &prompt_tokens[reuse_len..cp_len];
                self.prefill_chunked(cp_slice, state, self.mtp.is_some(), false, false)?;
                prefix_cache.insert(prompt_tokens[..cp_len].to_vec(), state.snapshot());
                checkpoint_ms += t_cp.elapsed().as_secs_f64() * 1000.0;
                reuse_len = cp_len;
            }
        }

        let suffix_len = prompt_tokens.len() - reuse_len;
        let suffix_pos = build_text_mrope_positions(reuse_len, suffix_len);
        let (mut info, final_tokens) = self.generate_with_state(
            prompt_tokens,
            reuse_len,
            &suffix_pos,
            None,
            state,
            if post_prefill_checkpoint { Some(prefix_cache) } else { None },
            max_new_tokens,
            temperature,
            top_p,
            seed,
            eos_ids,
            logit_picker,
            on_token,
        )?;
        info.prompt_ms += checkpoint_ms;
        info.cached_tokens = initial_cached;
        let uncached = prompt_tokens.len().saturating_sub(initial_cached);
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
        post_prefill_cache: Option<&mut PrefixCache<Qwen35StateSnapshot>>,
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

        // 2. Prompt prefill (uncached suffix only, chunked for text so scratch stays <= 2048 tok)
        let t_prefill = Instant::now();
        let use_mtp = self.mtp.is_some()
            && vis_ref.is_none()
            && logit_picker.is_none()
            && state.rope_delta == 0;
        let raw_tok = if vis_ref.is_none() {
            self.prefill_chunked(suffix, state, use_mtp, true, greedy)?
        } else {
            let tok = self.forward_step(suffix, suffix_position_ids, vis_ref, state, greedy)?;
            tok
        };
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
        if let Some(cache) = post_prefill_cache {
            cache.insert(prompt_tokens.to_vec(), state.snapshot());
        }
        let prompt_time_s = t_prefill.elapsed().as_secs_f64();

        let mut generated = 0usize;
        let mut spec_proposed = 0usize;
        let mut spec_accepted = 0usize;
        let t_decode = Instant::now();
        if use_mtp && max_new_tokens >= 2 && state.has_last_trunk_hyper {
            // Native Qwen 4 MTP Speculative Decoding (K = 3 drafts, 4-token batched verify,
            // zero-replay DeltaNet/conv/PLE state rollback, exact greedy & Leviathan rejection sampling!)
            let mtp_draft_k: usize = std::env::var("MLLM_MTP_K")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1)
                .clamp(1, 6);
            let mtp_diag = std::env::var_os("MLLM_MTP_DIAG").is_some();
            let mut step_prop = [0usize; 6];
            let mut step_acc = [0usize; 6];
            let mut t_d0_ms = 0.0f64;
            let mut t_drest_ms = 0.0f64;
            let mut t_ver_ms = 0.0f64;
            let mut t_rb_ms = 0.0f64;
            let mut n_cycles = 0usize;
            let hc_dim = self.config.hc_count.max(1) * self.config.hidden_size;
            let row_bytes = hc_dim * 2;
            let vocab = self.config.vocab_size;

            if let Some(first_tok) = next_tok_opt {
                if generated < max_new_tokens && !eos_ids.contains(&first_tok) {
                    let mut keep_going = on_token(first_tok);
                    generated += 1;

                    let mut cur_tok = first_tok;
                    let mut mtp_sync_toks: Vec<u32> = vec![first_tok];
                    let mut mtp_start_pos = state.seq_len.saturating_sub(1);
                    {
                        let q4s = self.scratch.q4.as_mut().expect("q4 scratch");
                        q4s.ensure_mtp_scratch(&self.ctx, &self.config, mtp_draft_k + 2)?;
                        q4s.mtp_hyper_in.as_mut().unwrap().copy_from_offset(
                            state.last_trunk_hyper.as_ref().unwrap(),
                            0,
                            row_bytes,
                        );
                    }

                    while keep_going && generated < max_new_tokens && state.seq_len + 1 < max_seq {
                        let rem = max_new_tokens - generated;
                        let max_k = mtp_draft_k
                            .min(rem.saturating_sub(1))
                            .min(max_seq.saturating_sub(state.seq_len + 2));
                        if max_k == 0 {
                            // Only 1 token left: run standard 1-token step
                            let pos = state.seq_len as i32 + state.rope_delta;
                            let dec_pos = [pos, pos, pos];
                            let raw_next = self.forward_step(&[cur_tok], &dec_pos, None, state, greedy)?;
                            state_tokens.push(cur_tok);
                            let tok = if greedy {
                                raw_next
                            } else {
                                let logits = &self.scratch.logits.as_f32_slice()[..vocab];
                                sample_token(logits, temperature, top_p, &mut rng)
                            };
                            if !eos_ids.contains(&tok) {
                                let _ = on_token(tok);
                                generated += 1;
                            }
                            break;
                        }

                        // 1. Draft up to `max_k` tokens with MTP head
                        let mut drafts: Vec<u32> = Vec::with_capacity(max_k);
                        let mut draft_probs: Vec<Vec<f32>> = if greedy {
                            Vec::new()
                        } else {
                            Vec::with_capacity(max_k)
                        };
                        let mut cur_mtp_pos = mtp_start_pos;
                        for step in 0..max_k {
                            let td = Instant::now();
                            let d_raw = if step == 0 {
                                self.forward_mtp_step(&mtp_sync_toks, false, cur_mtp_pos, state, greedy, true)?
                            } else {
                                let prev_d = *drafts.last().unwrap();
                                self.forward_mtp_step(&[prev_d], true, cur_mtp_pos, state, greedy, true)?
                            };
                            if mtp_diag {
                                let ms = td.elapsed().as_secs_f64() * 1e3;
                                if step == 0 { t_d0_ms += ms; } else { t_drest_ms += ms; }
                            }
                            cur_mtp_pos = state.mtp_seq_len;
                            let d_tok = if greedy {
                                d_raw
                            } else {
                                let logits = &self.scratch.logits.as_f32_slice()[..vocab];
                                let probs = logits_to_probs(logits, temperature, top_p);
                                let sampled = sample_from_probs(&probs, &mut rng);
                                draft_probs.push(probs);
                                sampled
                            };
                            drafts.push(d_tok);
                            if eos_ids.contains(&d_tok) {
                                break;
                            }
                        }

                        let k = drafts.len();
                        spec_proposed += k;
                        let verify_len = k + 1;
                        let start_pos = state.seq_len;
                        let mut verify_toks = Vec::with_capacity(verify_len);
                        verify_toks.push(cur_tok);
                        verify_toks.extend_from_slice(&drafts);
                        let verify_pos = build_text_mrope_positions(start_pos, verify_len);

                        // Save per-token PLE history snapshots before verify_toks advances ple_prev_tokens
                        let mut saved_ple_prev: Vec<Vec<u32>> = Vec::new();
                        if self.has_ple {
                            if let Some(slot) = state.linear_state.iter().flatten().find(|s| s.ple_conv_state.is_some()) {
                                let hist_len = slot.ple_prev_tokens.len();
                                let mut full_hist = Vec::with_capacity(hist_len + verify_len);
                                full_hist.extend_from_slice(&slot.ple_prev_tokens);
                                full_hist.extend_from_slice(&verify_toks);
                                for idx in 0..verify_len {
                                    saved_ple_prev.push(full_hist[idx + 1..idx + 1 + hist_len].to_vec());
                                }
                            }
                        }

                        // 2. Single batched Target Verification pass (`seq_len = k + 1`)
                        let use_gpu_verify_argmax = greedy && (2..=4).contains(&verify_len);
                        let tv = Instant::now();
                        self.encode_and_submit(
                            &verify_toks,
                            &verify_pos,
                            None,
                            state,
                            use_gpu_verify_argmax,
                            None,
                            0,
                            false,
                            false,
                            true,
                            true,
                        )?;
                        if mtp_diag {
                            t_ver_ms += tv.elapsed().as_secs_f64() * 1e3;
                        }

                        // 3. Exact greedy / Leviathan rejection sampling verification
                        let q4s_ref = self.scratch.q4.as_ref().unwrap();
                        let vlogits_all = q4s_ref.verify_logits.as_ref().unwrap().as_f32_slice();
                        let gpu_vtoks = if use_gpu_verify_argmax {
                            Some(q4s_ref.verify_argmax_out.as_ref().unwrap().as_u32_slice())
                        } else {
                            None
                        };

                        let mut accepted = 0usize;
                        let mut correction: Option<u32> = None;
                        for i in 0..k {
                            step_prop[i] += 1;
                            if greedy {
                                let t_tok = if let Some(gt) = gpu_vtoks {
                                    gt[i]
                                } else {
                                    argmax_slice(&vlogits_all[i * vocab..(i + 1) * vocab])
                                };
                                if t_tok == drafts[i] {
                                    accepted += 1;
                                    step_acc[i] += 1;
                                } else {
                                    correction = Some(t_tok);
                                    break;
                                }
                            } else {
                                let target_logits = &vlogits_all[i * vocab..(i + 1) * vocab];
                                let p_probs = logits_to_probs(target_logits, temperature, top_p);
                                let q_probs = &draft_probs[i];
                                let d = drafts[i] as usize;
                                let p_d = p_probs[d];
                                let q_d = q_probs[d].max(1e-12);
                                let accept_prob = (p_d / q_d).min(1.0);
                                if rng.random::<f32>() < accept_prob {
                                    accepted += 1;
                                    step_acc[i] += 1;
                                } else {
                                    // Sample from normalized max(0, p - q)
                                    let mut residual = vec![0.0f32; vocab];
                                    let mut rsum = 0.0f32;
                                    for v_idx in 0..vocab {
                                        let diff = (p_probs[v_idx] - q_probs[v_idx]).max(0.0);
                                        residual[v_idx] = diff;
                                        rsum += diff;
                                    }
                                    let corr = if rsum > 1e-12 {
                                        let inv = 1.0 / rsum;
                                        for r in &mut residual {
                                            *r *= inv;
                                        }
                                        sample_from_probs(&residual, &mut rng)
                                    } else {
                                        sample_from_probs(&p_probs, &mut rng)
                                    };
                                    correction = Some(corr);
                                    break;
                                }
                            }
                        }
                        n_cycles += 1;
                        if mtp_diag && n_cycles <= 8 {
                            let t_toks: Vec<u32> = (0..k)
                                .map(|i| {
                                    if let Some(gt) = gpu_vtoks {
                                        gt[i]
                                    } else {
                                        argmax_slice(&vlogits_all[i * vocab..(i + 1) * vocab])
                                    }
                                })
                                .collect();
                            eprintln!("[mtp-diag] cyc={n_cycles} pos={start_pos} mtp_sync={} drafts={drafts:?} target={t_toks:?} acc={accepted}/{k}", mtp_sync_toks.len());
                        }
                        if accepted == k && correction.is_none() {
                            correction = Some(if greedy {
                                if let Some(gt) = gpu_vtoks {
                                    gt[k]
                                } else {
                                    argmax_slice(&vlogits_all[k * vocab..(k + 1) * vocab])
                                }
                            } else {
                                let bonus_logits = &vlogits_all[k * vocab..(k + 1) * vocab];
                                sample_token(bonus_logits, temperature, top_p, &mut rng)
                            });
                        }
                        spec_accepted += accepted;

                        // Emit accepted drafts + correction/bonus token, tracking exact rollback point
                        let mut emitted_drafts = 0usize;
                        let mut stopped_early = false;
                        for &d_tok in &drafts[..accepted] {
                            if generated >= max_new_tokens || eos_ids.contains(&d_tok) {
                                stopped_early = true;
                                break;
                            }
                            keep_going = on_token(d_tok);
                            generated += 1;
                            emitted_drafts += 1;
                            if !keep_going || generated >= max_new_tokens {
                                stopped_early = true;
                                break;
                            }
                        }

                        let final_next = if !stopped_early {
                            let corr = correction.unwrap();
                            if generated < max_new_tokens && !eos_ids.contains(&corr) {
                                keep_going = on_token(corr);
                                generated += 1;
                                Some(corr)
                            } else {
                                stopped_early = true;
                                None
                            }
                        } else {
                            None
                        };

                        let kept_idx = if stopped_early { emitted_drafts } else { accepted };
                        // 4. Zero-replay rollback of trunk DeltaNet/conv/PLE + KV cache to `kept_idx`
                        let trb = Instant::now();
                        self.rollback_verify_state(state, start_pos, kept_idx, verify_len, &saved_ple_prev);
                        if mtp_diag {
                            t_rb_ms += trb.elapsed().as_secs_f64() * 1e3;
                        }
                        state_tokens.extend_from_slice(&verify_toks[..=kept_idx]);

                        // Update last_trunk_hyper and prepare next cycle's MTP true-hidden sync batch
                        {
                            let q4s = self.scratch.q4.as_mut().expect("q4 scratch");
                            if let Some(lth) = state.last_trunk_hyper.as_mut() {
                                lth.copy_from_offset(&q4s.hyper, kept_idx * row_bytes, row_bytes);
                                state.has_last_trunk_hyper = true;
                            }
                            if let Some(next_t) = final_next {
                                let n_sync = accepted + 1;
                                q4s.mtp_hyper_in
                                    .as_mut()
                                    .unwrap()
                                    .copy_from_offset(&q4s.hyper, 0, n_sync * row_bytes);
                                mtp_sync_toks.clear();
                                mtp_sync_toks.extend_from_slice(&drafts[..accepted]);
                                mtp_sync_toks.push(next_t);
                                mtp_start_pos = start_pos;
                                cur_tok = next_t;
                            } else {
                                // Keep MTP KV aligned at start_pos (so future prefix-cache continuation works!)
                                state.mtp_seq_len = start_pos;
                                break;
                            }
                        }
                    }
                    if mtp_diag && n_cycles > 0 {
                        let c = n_cycles as f64;
                        eprintln!(
                            "[mtp-diag] cycles={n_cycles} K={mtp_draft_k} | step0={}/{} ({:.0}%) step1={}/{} ({:.0}%) step2={}/{} ({:.0}%) | avg ms/cyc: d0={:.2} d1..k={:.2} verify={:.2} rb={:.2} total={:.2}",
                            step_acc[0], step_prop[0], 100.0 * step_acc[0] as f64 / step_prop[0].max(1) as f64,
                            step_acc[1], step_prop[1], 100.0 * step_acc[1] as f64 / step_prop[1].max(1) as f64,
                            step_acc[2], step_prop[2], 100.0 * step_acc[2] as f64 / step_prop[2].max(1) as f64,
                            t_d0_ms / c, t_drest_ms / c, t_ver_ms / c, t_rb_ms / c,
                            (t_d0_ms + t_drest_ms + t_ver_ms + t_rb_ms) / c
                        );
                    }
                }
            }
        } else if greedy && !self.has_ple {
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
                        false,
                        true,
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
                                false,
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
                let raw_next = self.forward_step(&[next_tok], &dec_pos, None, state, greedy)?;
                state_tokens.push(next_tok);
                next_tok_opt = if greedy {
                    Some(raw_next)
                } else {
                    let logits = &self.scratch.logits.as_f32_slice()[..self.config.vocab_size];
                    if let Some(picker) = logit_picker.as_deref_mut() {
                        picker(logits)
                    } else {
                        Some(sample_token(logits, temperature, top_p, &mut rng))
                    }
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
                speculative_acceptance_rate: if spec_proposed > 0 {
                    Some(spec_accepted as f64 / spec_proposed as f64)
                } else {
                    None
                },
                speculative_proposed: spec_proposed,
                speculative_accepted: spec_accepted,
            },
            state_tokens,
        ))
    }
}

use crate::metal_common::{argmax_slice, logits_to_probs, sample_from_probs};

#[allow(clippy::too_many_arguments)]
fn encode_q4_hc_mix(
    batch: &mllm_core::metal::MetalBatch<'_>,
    hyper: &MetalBuffer,
    hyper_byte_offset: usize,
    inject_src: Option<(&MetalBuffer, usize, &MetalBuffer, usize)>,
    hcw: &HyperConnWeights,
    q4s: &Qwen4Scratch,
    out_mixed: &MetalBuffer,
    seq_len: usize,
    hc: usize,
    h: usize,
    lowrank: usize,
    eps: f32,
    dq_scratch: Option<&MetalBuffer>,
) {
    if let Some((proj_out, proj_off, hc_inject, inj_off)) = inject_src {
        batch.encode_q4_hc_inject_and_group_rms_norm_at_offset(
            hyper,
            hyper_byte_offset,
            proj_out,
            proj_off,
            hc_inject,
            inj_off,
            &hcw.hc_norm,
            &q4s.hc_normed,
            seq_len,
            hc,
            h,
            eps,
        );
    } else {
        batch.encode_q4_group_rms_norm_at_offset(
            hyper,
            hyper_byte_offset,
            &hcw.hc_norm,
            &q4s.hc_normed,
            seq_len,
            hc,
            h,
            eps,
        );
    }
    batch.barrier();
    if !((seq_len == 1
        && batch.try_encode_q4_hc_down_silu_div_q6(
            &q4s.hc_normed,
            &hcw.down,
            &q4s.hc_mid,
            &q4s.hc_inject,
            lowrank,
            hc,
            hcw.use_combine,
        ))
        || ((2..=4).contains(&seq_len)
            && batch.try_encode_q4_hc_down_silu_div_q6_small(
                &q4s.hc_normed,
                &hcw.down,
                &q4s.hc_mid,
                &q4s.hc_inject,
                seq_len,
                lowrank,
                hc,
                hcw.use_combine,
            )))
    {
        batch.encode_linear_with_scratch(&q4s.hc_normed, seq_len, &hcw.down, None, &q4s.hc_down, dq_scratch);
        batch.barrier();
        batch.encode_q4_hc_silu_div_and_inject(
            &q4s.hc_down,
            &q4s.hc_mid,
            &q4s.hc_inject,
            seq_len,
            lowrank,
            hc,
            hcw.use_combine,
        );
    }
    batch.barrier();
    if !((seq_len == 1
        && batch.try_encode_q4_hc_up_sigmoid_mix_q6(
            &q4s.hc_mid,
            &q4s.hc_normed,
            &hcw.up,
            out_mixed,
            hc,
            h,
            lowrank,
        ))
        || ((2..=4).contains(&seq_len)
            && batch.try_encode_q4_hc_up_sigmoid_mix_q6_small(
                &q4s.hc_mid,
                &q4s.hc_normed,
                &hcw.up,
                out_mixed,
                seq_len,
                hc,
                h,
                lowrank,
            )))
    {
        batch.encode_linear_with_scratch(&q4s.hc_mid, seq_len, &hcw.up, None, &q4s.hc_up, dq_scratch);
        batch.barrier();
        batch.encode_q4_hc_sigmoid_mix_mean(&q4s.hc_up, &q4s.hc_normed, out_mixed, seq_len, hc, h);
    }
    batch.barrier();
}

fn build_text_mrope_positions(start_pos: usize, len: usize) -> Vec<i32> {
    build_text_mrope_positions_signed(start_pos as i32, len)
}

fn build_text_mrope_positions_signed(start_pos: i32, len: usize) -> Vec<i32> {
    let mut pos = Vec::with_capacity(3 * len);
    for _ in 0..3 {
        for i in 0..len {
            pos.push(start_pos + i as i32);
        }
    }
    pos
}
