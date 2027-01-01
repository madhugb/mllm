use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalWeightMatrix, packed_q4_g64_row_bytes};
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    /// Fused Prefill `gate_io = silu(gate_io) * (x @ up_proj^T)` using Metal 4 L2-chunked dequant + GEMM.
    /// Eliminates writing `up` to DRAM AND eliminates the separate `swiglu_inplace` pass!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_prefill_up_swiglu_fuse(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        up_proj: &MetalWeightMatrix,
        gate_io: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) -> bool {
        #[cfg(mllm_metal4)]
        if seq_len >= 128
            && let Some(w_f16) = dequant_scratch
            && let MetalWeightMatrix::Quantized {
                weight,
                scales,
                biases,
                bits: 4,
                group_size,
                out_features,
                in_features,
                scale_is_bf16,
                bias_is_bf16,
                ..
            } = up_proj
        {
            let max_rows_in_scratch = w_f16.len / (in_features * 2);
            let chunk_rows = if max_rows_in_scratch >= *out_features {
                *out_features
            } else if max_rows_in_scratch >= 128 {
                (max_rows_in_scratch / 128) * 128
            } else {
                (max_rows_in_scratch / 64) * 64
            };
            if chunk_rows >= 64 {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct DequantChunkParams {
                    n_offset: u32,
                    n_len: u32,
                }
                let params = LinearQuantParams {
                    seq_len: seq_len as u32,
                    out_features: *out_features as u32,
                    in_features: *in_features as u32,
                    group_size: *group_size as u32,
                    bits: 4,
                    scale_is_bf16: *scale_is_bf16,
                    bias_is_bf16: *bias_is_bf16,
                    has_linear_bias: 0,
                };
                let dq_pipe = if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("dequant_q4_to_f16_bf16")
                } else {
                    self.ctx.lazy_pso("dequant_q4_to_f16")
                };
                let swiglu_fuse_pipe = self.ctx.lazy_pso("gemm_f16_m4_swiglu_fuse");
                let quads_per_row = in_features / 32;
                let mut n_offset = 0usize;
                while n_offset < *out_features {
                    let n_len = (*out_features - n_offset).min(chunk_rows);
                    let cparams = DequantChunkParams {
                        n_offset: n_offset as u32,
                        n_len: n_len as u32,
                    };
                    self.encoder.setComputePipelineState(&dq_pipe);
                    self.set_buf(weight, 0);
                    self.set_buf(scales, 1);
                    self.set_buf(biases, 2);
                    self.set_buf(w_f16, 3);
                    self.set_bytes(&params, 4);
                    self.set_bytes(&cparams, 5);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: quads_per_row.div_ceil(32),
                            height: n_len.div_ceil(8),
                            depth: 1,
                        },
                        MTLSize {
                            width: 32,
                            height: 8,
                            depth: 1,
                        },
                    );
                    self.barrier();

                    self.encoder.setComputePipelineState(&swiglu_fuse_pipe);
                    self.set_buf(x, 0);
                    self.set_buf(w_f16, 1);
                    self.set_buf(gate_io, 2);
                    self.set_bytes(&params, 3);
                    self.set_bytes(&cparams, 4);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: n_len.div_ceil(128),
                            height: seq_len.div_ceil(64),
                            depth: 1,
                        },
                        MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    self.barrier();
                    n_offset += n_len;
                }
                return true;
            }
        }
        let _ = (x, seq_len, up_proj, gate_io, dequant_scratch);
        false
    }

    /// Parallel Prefill Q+K+V projection when all three dequantized FP16 weights fit simultaneously
    /// inside `dequant_scratch`: runs all 3 dequants in parallel -> ONE barrier -> all 3 GEMMs in
    /// parallel! Cuts Q/K/V barriers from 6 -> 2 and saturates all GPU cores on small K/V matrices!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qkv_prefill(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        q_proj: &MetalWeightMatrix,
        q_bias: Option<&MetalBuffer>,
        k_proj: &MetalWeightMatrix,
        k_bias: Option<&MetalBuffer>,
        v_proj: &MetalWeightMatrix,
        v_bias: Option<&MetalBuffer>,
        out_q: &MetalBuffer,
        out_k: &MetalBuffer,
        out_v: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) -> bool {
        #[cfg(mllm_metal4)]
        if seq_len >= 128
            && let Some(w_f16) = dequant_scratch
            && let (
                MetalWeightMatrix::Quantized { weight: wq, scales: sq, biases: bq, bits: 4, group_size: gq, out_features: oq, in_features: iq, scale_is_bf16: bfq, bias_is_bf16: bb_q, .. },
                MetalWeightMatrix::Quantized { weight: wk, scales: sk, biases: bk, bits: 4, group_size: gk, out_features: ok, in_features: ik, scale_is_bf16: bfk, bias_is_bf16: bb_k, .. },
                MetalWeightMatrix::Quantized { weight: wv, scales: sv, biases: bv, bits: 4, group_size: gv, out_features: ov, in_features: iv, scale_is_bf16: bfv, bias_is_bf16: bb_v, .. },
            ) = (q_proj, k_proj, v_proj)
            && iq == ik && iq == iv
        {
            let q_bytes = oq * iq * 2;
            let k_bytes = ok * ik * 2;
            let v_bytes = ov * iv * 2;
            if q_bytes + k_bytes + v_bytes <= w_f16.len {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct DequantChunkParams { n_offset: u32, n_len: u32 }
                let quads_per_row = iq / 32;
                let items = [
                    (wq, sq, bq, *gq, *oq, *bfq, *bb_q, q_bias, out_q, 0usize),
                    (wk, sk, bk, *gk, *ok, *bfk, *bb_k, k_bias, out_k, q_bytes),
                    (wv, sv, bv, *gv, *ov, *bfv, *bb_v, v_bias, out_v, q_bytes + k_bytes),
                ];

                // Stage 1: Dequant Q, K, V in parallel into disjoint slices of w_f16!
                for &(w, s, b, gs, out_f, s_bf, b_bf, bias_opt, _, scratch_off) in &items {
                    let params = LinearQuantParams {
                        seq_len: seq_len as u32,
                        out_features: out_f as u32,
                        in_features: *iq as u32,
                        group_size: gs as u32,
                        bits: 4,
                        scale_is_bf16: s_bf,
                        bias_is_bf16: b_bf,
                        has_linear_bias: u32::from(bias_opt.is_some()),
                    };
                    let cparams = DequantChunkParams { n_offset: 0, n_len: out_f as u32 };
                    let dq_pipe = if s_bf != 0 {
                        self.ctx.lazy_pso("dequant_q4_to_f16_bf16")
                    } else {
                        self.ctx.lazy_pso("dequant_q4_to_f16")
                    };
                    self.encoder.setComputePipelineState(&dq_pipe);
                    self.set_buf(w, 0);
                    self.set_buf(s, 1);
                    self.set_buf(b, 2);
                    self.set_buf_with_extra_offset(w_f16, scratch_off, 3);
                    self.set_bytes(&params, 4);
                    self.set_bytes(&cparams, 5);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: quads_per_row.div_ceil(32), height: out_f.div_ceil(8), depth: 1 },
                        MTLSize { width: 32, height: 8, depth: 1 },
                    );
                }
                self.barrier();

                // Stage 2: Run Q, K, V Metal 4 GEMMs concurrently (adaptive 64x64 / 64x128)!
                for &(_, _, _, gs, out_f, s_bf, b_bf, bias_opt, out_buf, scratch_off) in &items {
                    let params = LinearQuantParams {
                        seq_len: seq_len as u32,
                        out_features: out_f as u32,
                        in_features: *iq as u32,
                        group_size: gs as u32,
                        bits: 4,
                        scale_is_bf16: s_bf,
                        bias_is_bf16: b_bf,
                        has_linear_bias: u32::from(bias_opt.is_some()),
                    };
                    let cparams = DequantChunkParams { n_offset: 0, n_len: out_f as u32 };
                    let (pipe, tile_n) = if out_f >= 1024 {
                        (self.ctx.lazy_pso("gemm_f16_m4_64x128"), 128usize)
                    } else {
                        (self.ctx.lazy_pso("gemm_f16_m4"), 64usize)
                    };
                    self.encoder.setComputePipelineState(&pipe);
                    self.set_buf(x, 0);
                    self.set_buf_with_extra_offset(w_f16, scratch_off, 1);
                    self.set_buf(bias_opt.unwrap_or(&self.ctx.dummy_buf), 2);
                    self.set_buf(out_buf, 3);
                    self.set_bytes(&params, 4);
                    self.set_bytes(&cparams, 5);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: out_f.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                }
                return true;
            }
        }
        let _ = (x, seq_len, q_proj, q_bias, k_proj, k_bias, v_proj, v_bias, out_q, out_k, out_v, dequant_scratch);
        false
    }

    /// Fused One-Shot INT8 Metal 4 QKV prefill: runs `quant_x_row_i8` ONCE concurrently with
    /// `dq_q4_to_i8` for Q, K, and V, then runs all 3 INT8 Neural Accelerator GEMMs concurrently!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmm_i8_qkv(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        q_proj: &MetalWeightMatrix,
        q_bias: Option<&MetalBuffer>,
        k_proj: &MetalWeightMatrix,
        k_bias: Option<&MetalBuffer>,
        v_proj: &MetalWeightMatrix,
        v_bias: Option<&MetalBuffer>,
        out_q: &MetalBuffer,
        out_k: &MetalBuffer,
        out_v: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) -> bool {
        #[cfg(mllm_metal4)]
        {
            if let (
                MetalWeightMatrix::Quantized { weight: wq, scales: sq, biases: bq, bits: 4, group_size: 64, out_features: oq, in_features: iq, scale_is_bf16: bfq, bias_is_bf16: bb_q, .. },
                MetalWeightMatrix::Quantized { weight: wk, scales: sk, biases: bk, bits: 4, group_size: 64, out_features: ok, in_features: ik, scale_is_bf16: bfk, bias_is_bf16: bb_k, .. },
                MetalWeightMatrix::Quantized { weight: wv, scales: sv, biases: bv, bits: 4, group_size: 64, out_features: ov, in_features: iv, scale_is_bf16: bfv, bias_is_bf16: bb_v, .. },
                Some(scratch),
            ) = (q_proj, k_proj, v_proj, dequant_scratch)
                && seq_len >= 128
                && iq == ik && iq == iv
                && iq.is_multiple_of(64)
                && oq.is_multiple_of(64) && ok.is_multiple_of(64) && ov.is_multiple_of(64)
                && wq.offset.is_multiple_of(8) && wk.offset.is_multiple_of(8) && wv.offset.is_multiple_of(8)
                && scratch.len >= 39 * 1024 * 1024
                && seq_len * *iq <= 8 * 1024 * 1024
                && (*oq + *ok + *ov) * *iq <= 30 * 1024 * 1024
                && (*oq + *ok + *ov) * 4 <= 256 * 1024
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct DequantChunkParams {
                    n_offset: u32,
                    n_len: u32,
                }
                let xq_off = 0usize;
                let xsc_off = 8 * 1024 * 1024;
                let wsc_base = 8 * 1024 * 1024 + 65536;
                let wi_base = 9 * 1024 * 1024;

                let k_dim = *iq;
                let q_w_bytes = (*oq * k_dim).div_ceil(256) * 256;
                let k_w_bytes = (*ok * k_dim).div_ceil(256) * 256;
                let q_s_bytes = (*oq * 4).div_ceil(256) * 256;
                let k_s_bytes = (*ok * 4).div_ceil(256) * 256;

                let items = [
                    (wq, sq, bq, q_bias, out_q, *oq, *bfq, *bb_q, wi_base, wsc_base),
                    (wk, sk, bk, k_bias, out_k, *ok, *bfk, *bb_k, wi_base + q_w_bytes, wsc_base + q_s_bytes),
                    (wv, sv, bv, v_bias, out_v, *ov, *bfv, *bb_v, wi_base + q_w_bytes + k_w_bytes, wsc_base + q_s_bytes + k_s_bytes),
                ];

                // Stage 1: quant_x_row_i8 ONCE + all 3 dq_q4_to_i8 CONCURRENTLY!
                let x_params = LinearQuantParams {
                    seq_len: seq_len as u32,
                    out_features: *oq as u32,
                    in_features: k_dim as u32,
                    group_size: 64,
                    bits: 4,
                    scale_is_bf16: *bfq,
                    bias_is_bf16: *bb_q,
                    has_linear_bias: 0,
                };
                self.encoder.setComputePipelineState(&self.ctx.p_quant_x_row_i8);
                self.set_buf(x, 0);
                self.set_buf_with_extra_offset(scratch, xq_off, 1);
                self.set_buf_with_extra_offset(scratch, xsc_off, 2);
                self.set_bytes(&x_params, 3);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: seq_len, height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );

                for &(w, s, b, bias_opt, _out_buf, out_f, bf, bb, wi_off, wsc_off) in &items {
                    let params = LinearQuantParams {
                        seq_len: seq_len as u32,
                        out_features: out_f as u32,
                        in_features: k_dim as u32,
                        group_size: 64,
                        bits: 4,
                        scale_is_bf16: bf,
                        bias_is_bf16: bb,
                        has_linear_bias: u32::from(bias_opt.is_some()),
                    };
                    let cp = DequantChunkParams { n_offset: 0, n_len: out_f as u32 };
                    let dq_pipe = if bf != 0 { self.ctx.lazy_pso("dq_q4_to_i8_bf16") } else { self.ctx.p_dq_q4_to_i8.clone() };
                    self.encoder.setComputePipelineState(&dq_pipe);
                    self.set_buf(w, 0);
                    self.set_buf(s, 1);
                    self.set_buf(b, 2);
                    self.set_buf_with_extra_offset(scratch, wi_off, 3);
                    self.set_buf_with_extra_offset(scratch, wsc_off, 4);
                    self.set_bytes(&params, 5);
                    self.set_bytes(&cp, 6);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: out_f.div_ceil(4), height: 1, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                }
                self.barrier();

                // Stage 2: all 3 INT8 Neural Accelerator GEMMs CONCURRENTLY!
                for &(_w, _s, _b, bias_opt, out_buf, out_f, bf, bb, wi_off, wsc_off) in &items {
                    let params = LinearQuantParams {
                        seq_len: seq_len as u32,
                        out_features: out_f as u32,
                        in_features: k_dim as u32,
                        group_size: 64,
                        bits: 4,
                        scale_is_bf16: bf,
                        bias_is_bf16: bb,
                        has_linear_bias: u32::from(bias_opt.is_some()),
                    };
                    let cp = DequantChunkParams { n_offset: 0, n_len: out_f as u32 };
                    let (g_pipe, tile_n) = if out_f >= 1024 && out_f.is_multiple_of(128) {
                        (&self.ctx.p_gemm_i8_m4_64x128, 128usize)
                    } else {
                        (&self.ctx.p_gemm_i8_m4_64x64, 64usize)
                    };
                    self.encoder.setComputePipelineState(g_pipe);
                    self.set_buf_with_extra_offset(scratch, xq_off, 0);
                    self.set_buf_with_extra_offset(scratch, xsc_off, 1);
                    self.set_buf_with_extra_offset(scratch, wi_off, 2);
                    self.set_buf_with_extra_offset(scratch, wsc_off, 3);
                    self.set_buf(bias_opt.unwrap_or(&self.ctx.dummy_buf), 4);
                    self.set_buf(out_buf, 5);
                    self.set_bytes(&params, 6);
                    self.set_bytes(&cp, 7);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: out_f.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                }
                return true;
            }
        }
        let _ = (x, seq_len, q_proj, q_bias, k_proj, k_bias, v_proj, v_bias, out_q, out_k, out_v, dequant_scratch);
        false
    }

    /// Fused One-Shot INT8 Metal 4 Gate+Up prefill: runs `quant_x_row_i8` ONCE and pipelines
    /// both `gate_proj` and `up_proj` (concurrently when both fit in 30 MB scratch, or double-buffered
    /// strips overlapping `gemm(gate last strip)` with `dq(up strip 0)`!).
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmm_i8_pair(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        w_a: &MetalWeightMatrix,
        out_a: &MetalBuffer,
        w_b: &MetalWeightMatrix,
        out_b: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) -> bool {
        #[cfg(mllm_metal4)]
        {
            if let (
                MetalWeightMatrix::Quantized { weight: wa, scales: sa, biases: ba, bits: 4, group_size: 64, out_features: oa, in_features: ia, scale_is_bf16: bfa, bias_is_bf16: bba, .. },
                MetalWeightMatrix::Quantized { weight: wb, scales: sb, biases: bb, bits: 4, group_size: 64, out_features: ob, in_features: ib, scale_is_bf16: bfb, bias_is_bf16: bbb, .. },
                Some(scratch),
            ) = (w_a, w_b, dequant_scratch)
                && seq_len >= 128
                && ia == ib && oa == ob
                && ia.is_multiple_of(64) && oa.is_multiple_of(64)
                && wa.offset.is_multiple_of(8) && wb.offset.is_multiple_of(8)
                && scratch.len >= 39 * 1024 * 1024
                && seq_len * *ia <= 8 * 1024 * 1024
            {
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct DequantChunkParams {
                    n_offset: u32,
                    n_len: u32,
                }
                let xq_off = 0usize;
                let xsc_off = 8 * 1024 * 1024;
                let wsc_offs = [8 * 1024 * 1024 + 65536, 8 * 1024 * 1024 + 131072];
                let wi_offs = [9 * 1024 * 1024, 24 * 1024 * 1024];

                let k_dim = *ia;
                let n_dim = *oa;
                let params_a = LinearQuantParams {
                    seq_len: seq_len as u32, out_features: n_dim as u32, in_features: k_dim as u32,
                    group_size: 64, bits: 4, scale_is_bf16: *bfa, bias_is_bf16: *bba, has_linear_bias: 0,
                };
                let params_b = LinearQuantParams {
                    seq_len: seq_len as u32, out_features: n_dim as u32, in_features: k_dim as u32,
                    group_size: 64, bits: 4, scale_is_bf16: *bfb, bias_is_bf16: *bbb, has_linear_bias: 0,
                };
                let dq_a = if *bfa != 0 { self.ctx.lazy_pso("dq_q4_to_i8_bf16") } else { self.ctx.p_dq_q4_to_i8.clone() };
                let dq_b = if *bfb != 0 { self.ctx.lazy_pso("dq_q4_to_i8_bf16") } else { self.ctx.p_dq_q4_to_i8.clone() };

                // Quantize x ONCE!
                self.encoder.setComputePipelineState(&self.ctx.p_quant_x_row_i8);
                self.set_buf(x, 0);
                self.set_buf_with_extra_offset(scratch, xq_off, 1);
                self.set_buf_with_extra_offset(scratch, xsc_off, 2);
                self.set_bytes(&params_a, 3);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: seq_len, height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );

                let max_slot = 15 * 1024 * 1024usize;
                if n_dim * k_dim <= max_slot && n_dim * 4 <= 65536 {
                    // Both gate & up fit simultaneously in slots 0 & 1 -> 1 barrier total!
                    let cp = DequantChunkParams { n_offset: 0, n_len: n_dim as u32 };
                    for &(dq_p, w, s, b, pr, wi_o, ws_o) in &[
                        (&dq_a, wa, sa, ba, params_a, wi_offs[0], wsc_offs[0]),
                        (&dq_b, wb, sb, bb, params_b, wi_offs[1], wsc_offs[1]),
                    ] {
                        self.encoder.setComputePipelineState(dq_p);
                        self.set_buf(w, 0); self.set_buf(s, 1); self.set_buf(b, 2);
                        self.set_buf_with_extra_offset(scratch, wi_o, 3);
                        self.set_buf_with_extra_offset(scratch, ws_o, 4);
                        self.set_bytes(&pr, 5); self.set_bytes(&cp, 6);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: n_dim.div_ceil(4), height: 1, depth: 1 },
                            MTLSize { width: 128, height: 1, depth: 1 },
                        );
                    }
                    self.barrier();

                    let (g_pipe, tile_n) = if n_dim.is_multiple_of(128) {
                        (&self.ctx.p_gemm_i8_m4_64x128, 128usize)
                    } else {
                        (&self.ctx.p_gemm_i8_m4_64x64, 64usize)
                    };
                    for &(out_buf, pr, wi_o, ws_o) in &[
                        (out_a, params_a, wi_offs[0], wsc_offs[0]),
                        (out_b, params_b, wi_offs[1], wsc_offs[1]),
                    ] {
                        self.encoder.setComputePipelineState(g_pipe);
                        self.set_buf_with_extra_offset(scratch, xq_off, 0);
                        self.set_buf_with_extra_offset(scratch, xsc_off, 1);
                        self.set_buf_with_extra_offset(scratch, wi_o, 2);
                        self.set_buf_with_extra_offset(scratch, ws_o, 3);
                        self.set_buf(&self.ctx.dummy_buf, 4);
                        self.set_buf(out_buf, 5);
                        self.set_bytes(&pr, 6); self.set_bytes(&cp, 7);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: n_dim.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                            MTLSize { width: 128, height: 1, depth: 1 },
                        );
                    }
                    return true;
                }

                // Double-buffered strip pipeline seamlessly across BOTH matrices (gate then up)!
                let fit = (max_slot / k_dim) & !127usize;
                let target = if k_dim <= 2048 { 2816usize } else { 1024usize };
                let chunk_n = fit.min(target).max(128);
                let n_strips = n_dim.div_ceil(chunk_n);
                let total_steps = n_strips * 2;

                let step_info = |step: usize| {
                    if step < n_strips {
                        let no = step * chunk_n;
                        let nl = (n_dim - no).min(chunk_n);
                        (&dq_a, wa, sa, ba, out_a, params_a, no, nl)
                    } else {
                        let s = step - n_strips;
                        let no = s * chunk_n;
                        let nl = (n_dim - no).min(chunk_n);
                        (&dq_b, wb, sb, bb, out_b, params_b, no, nl)
                    }
                };

                // Prime strip 0 concurrently with quant_x_row_i8!
                let (dq0, w0, s0, b0, _, pr0, no0, nl0) = step_info(0);
                let cp0 = DequantChunkParams { n_offset: no0 as u32, n_len: nl0 as u32 };
                self.encoder.setComputePipelineState(dq0);
                self.set_buf(w0, 0); self.set_buf(s0, 1); self.set_buf(b0, 2);
                self.set_buf_with_extra_offset(scratch, wi_offs[0], 3);
                self.set_buf_with_extra_offset(scratch, wsc_offs[0], 4);
                self.set_bytes(&pr0, 5); self.set_bytes(&cp0, 6);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: nl0.div_ceil(4), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                self.barrier();

                for step in 0..total_steps {
                    let cur = step & 1;
                    let nxt = cur ^ 1;
                    let (_, _, _, _, out_buf, pr, no, nl) = step_info(step);
                    let cp = DequantChunkParams { n_offset: no as u32, n_len: nl as u32 };
                    let (g_pipe, tile_n) = if nl.is_multiple_of(128) {
                        (&self.ctx.p_gemm_i8_m4_64x128, 128usize)
                    } else {
                        (&self.ctx.p_gemm_i8_m4_64x64, 64usize)
                    };
                    self.encoder.setComputePipelineState(g_pipe);
                    self.set_buf_with_extra_offset(scratch, xq_off, 0);
                    self.set_buf_with_extra_offset(scratch, xsc_off, 1);
                    self.set_buf_with_extra_offset(scratch, wi_offs[cur], 2);
                    self.set_buf_with_extra_offset(scratch, wsc_offs[cur], 3);
                    self.set_buf(&self.ctx.dummy_buf, 4);
                    self.set_buf(out_buf, 5);
                    self.set_bytes(&pr, 6); self.set_bytes(&cp, 7);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: nl.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );

                    if step + 1 < total_steps {
                        let (dqn, wn, sn, bn, _, prn, non, nln) = step_info(step + 1);
                        let ncp = DequantChunkParams { n_offset: non as u32, n_len: nln as u32 };
                        self.encoder.setComputePipelineState(dqn);
                        self.set_buf(wn, 0); self.set_buf(sn, 1); self.set_buf(bn, 2);
                        self.set_buf_with_extra_offset(scratch, wi_offs[nxt], 3);
                        self.set_buf_with_extra_offset(scratch, wsc_offs[nxt], 4);
                        self.set_bytes(&prn, 5); self.set_bytes(&ncp, 6);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: nln.div_ceil(4), height: 1, depth: 1 },
                            MTLSize { width: 128, height: 1, depth: 1 },
                        );
                    }
                    if step + 1 < total_steps {
                        self.barrier();
                    }
                }
                return true;
            }
        }
        let _ = (x, seq_len, w_a, out_a, w_b, out_b, dequant_scratch);
        false
    }

    /// Decode-only (`seq_len == 1`) linear projection with fused in-place residual add:
    /// `hidden[row] += (x @ W^T)[row] + bias[row]`. Eliminates writing `proj_out` & separate residual add!
    pub fn try_encode_linear_residual_add(
        &self,
        x: &MetalBuffer,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        hidden: &MetalBuffer,
    ) -> bool {
        if let MetalWeightMatrix::Gguf {
            weight: w,
            quant_type,
            out_features,
            in_features,
            ..
        } = weight
        {
            self.encode_gguf_linear_residual_add(
                x,
                w,
                *quant_type,
                *out_features,
                *in_features,
                bias,
                hidden,
            );
            return true;
        }
        if let MetalWeightMatrix::Quantized {
            weight: w,
            scales,
            biases,
            bits: 4,
            group_size: 64,
            out_features,
            in_features,
            scale_is_bf16,
            bias_is_bf16,
            ..
        } = weight
        {
            let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);
            let params = LinearQuantParams {
                seq_len: 1,
                out_features: *out_features as u32,
                in_features: *in_features as u32,
                group_size: 64,
                bits: 4,
                scale_is_bf16: *scale_is_bf16,
                bias_is_bf16: *bias_is_bf16,
                has_linear_bias: u32::from(bias.is_some()) | 2u32, // bit 1 = add_residual
            };
            if w.offset.is_multiple_of(16)
                && *in_features >= 1536
                && in_features.is_multiple_of(32)
                && *out_features >= 1536
                && out_features.is_multiple_of(2)
                && (*in_features > *out_features || *out_features <= 2048)
            {
                let pipe = if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_2r_u4_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_2r_u4.clone()
                };
                self.encoder.setComputePipelineState(&pipe);
                self.set_buf(x, 0);
                self.set_buf(w, 1);
                self.set_buf(scales, 2);
                self.set_buf(biases, 3);
                self.set_buf(bias_buf, 4);
                self.set_buf(hidden, 5);
                self.set_bytes(&params, 6);
                let simds_per_tg = if *in_features > *out_features { 8usize } else { 4usize };
                let rows_per_tg = simds_per_tg * 2;
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: out_features.div_ceil(rows_per_tg), height: 1, depth: 1 },
                    MTLSize { width: simds_per_tg * 32, height: 1, depth: 1 },
                );
                return true;
            }
            if w.offset.is_multiple_of(8)
                && *in_features >= 768
                && in_features.is_multiple_of(32)
                && (*in_features > *out_features || *out_features <= 2048)
            {
                let pipe = if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_g64_1r_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_g64_1r.clone()
                };
                self.encoder.setComputePipelineState(&pipe);
                self.set_buf(x, 0);
                self.set_buf(w, 1);
                self.set_buf(scales, 2);
                self.set_buf(biases, 3);
                self.set_buf(bias_buf, 4);
                self.set_buf(hidden, 5);
                self.set_bytes(&params, 6);
                let simds_per_tg = 4usize;
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: out_features.div_ceil(simds_per_tg), height: 1, depth: 1 },
                    MTLSize { width: simds_per_tg * 32, height: 1, depth: 1 },
                );
                return true;
            }
        }
        false
    }

    /// Fused RMSNorm + Q+K+V QMV (`seq_len == 1`, `in_features <= 2048`).
    /// Eliminates separate `rms_norm` dispatch + full GPU barrier before every attention block!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_qkv_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        eps: f32,
        q_proj: &MetalWeightMatrix,
        q_bias: Option<&MetalBuffer>,
        k_proj: &MetalWeightMatrix,
        k_bias: Option<&MetalBuffer>,
        v_proj: &MetalWeightMatrix,
        v_bias: Option<&MetalBuffer>,
        out_q: &MetalBuffer,
        out_k: &MetalBuffer,
        out_v: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized { weight: wq, scales: sq, biases: bq, bits: 4, group_size: 64, out_features: oq, in_features: iq, scale_is_bf16: bfq, .. },
            MetalWeightMatrix::Quantized { weight: wk, scales: sk, biases: bk, bits: 4, group_size: 64, out_features: ok, in_features: ik, scale_is_bf16: bfk, .. },
            MetalWeightMatrix::Quantized { weight: wv, scales: sv, biases: bv, bits: 4, group_size: 64, out_features: ov, in_features: iv, scale_is_bf16: bfv, .. },
        ) = (q_proj, k_proj, v_proj)
            && iq == ik && iq == iv
            && bfq == bfk && bfq == bfv
            && *iq >= 768 && *iq <= 2048 && iq.is_multiple_of(64)
            && oq.is_multiple_of(2) && ok.is_multiple_of(2) && ov.is_multiple_of(2)
            && wq.offset.is_multiple_of(8) && wk.offset.is_multiple_of(8) && wv.offset.is_multiple_of(8)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct QkvRmsParams {
                q_out: u32,
                k_out: u32,
                v_out: u32,
                in_features: u32,
                group_size: u32,
                has_q_bias: u32,
                has_k_bias: u32,
                has_v_bias: u32,
                eps: f32,
            }
            let params = QkvRmsParams {
                q_out: *oq as u32,
                k_out: *ok as u32,
                v_out: *ov as u32,
                in_features: *iq as u32,
                group_size: 64,
                has_q_bias: u32::from(q_bias.is_some()),
                has_k_bias: u32::from(k_bias.is_some()),
                has_v_bias: u32::from(v_bias.is_some()),
                eps,
            };
            let pipe = if *iq <= 1024 {
                if *bfq != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_qkv_rms_k32_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_qkv_rms_k32.clone()
                }
            } else if *bfq != 0 {
                self.ctx.lazy_pso("qmv_mlx_q4_qkv_rms_bf16")
            } else {
                self.ctx.p_qmv_mlx_q4_qkv_rms.clone()
            };
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(hidden, 0);
            self.set_buf(norm_w, 1);
            self.set_buf(wq, 2); self.set_buf(sq, 3); self.set_buf(bq, 4); self.set_buf(q_bias.unwrap_or(&self.ctx.dummy_buf), 5);
            self.set_buf(wk, 6); self.set_buf(sk, 7); self.set_buf(bk, 8); self.set_buf(k_bias.unwrap_or(&self.ctx.dummy_buf), 9);
            self.set_buf(wv, 10); self.set_buf(sv, 11); self.set_buf(bv, 12); self.set_buf(v_bias.unwrap_or(&self.ctx.dummy_buf), 13);
            self.set_buf(out_q, 14); self.set_buf(out_k, 15); self.set_buf(out_v, 16);
            self.set_bytes(&params, 17);
            let total_rows = *oq + *ok + *ov;
            let simds_per_tg = 4usize;
            let rows_per_tg = simds_per_tg * 2;
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: total_rows.div_ceil(rows_per_tg), height: 1, depth: 1 },
                MTLSize { width: simds_per_tg * 32, height: 1, depth: 1 },
            );
            return true;
        }
        false
    }

    /// Fused RMSNorm + SwiGLU QMV (`seq_len == 1`, `in_features <= 2048`).
    /// Eliminates separate `rms_norm_residual` dispatch + full GPU barrier before every MLP block!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_swiglu_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        eps: f32,
        gate_proj: &MetalWeightMatrix,
        up_proj: &MetalWeightMatrix,
        out: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized { weight: wg, scales: sg, biases: bg, bits: 4, group_size: 64, out_features: out_g, in_features: in_g, scale_is_bf16: bf_g, .. },
            MetalWeightMatrix::Quantized { weight: wu, scales: su, biases: bu, bits: 4, group_size: 64, out_features: out_u, in_features: in_u, scale_is_bf16: bf_u, .. },
        ) = (gate_proj, up_proj)
            && out_g == out_u && in_g == in_u && bf_g == bf_u
            && *in_g >= 768 && *in_g <= 2048 && in_g.is_multiple_of(64)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct SwigluRmsParams {
                out_features: u32,
                in_features: u32,
                eps: f32,
            }
            let params = SwigluRmsParams {
                out_features: *out_g as u32,
                in_features: *in_g as u32,
                eps,
            };
            if *in_g <= 1024 && wg.offset.is_multiple_of(8) && wu.offset.is_multiple_of(8) {
                let pipe = if *bf_g != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_1r_rms_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_swiglu_1r_rms.clone()
                };
                self.encoder.setComputePipelineState(&pipe);
                self.set_buf(hidden, 0); self.set_buf(norm_w, 1);
                self.set_buf(wg, 2); self.set_buf(sg, 3); self.set_buf(bg, 4);
                self.set_buf(wu, 5); self.set_buf(su, 6); self.set_buf(bu, 7);
                self.set_buf(out, 8); self.set_bytes(&params, 9);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: out_g.div_ceil(4), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                return true;
            }
            if *in_g > 1024 && out_g.is_multiple_of(2) && wg.offset.is_multiple_of(16) && wu.offset.is_multiple_of(16) {
                let pipe = if *bf_g != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_2r_rms_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_swiglu_2r_rms.clone()
                };
                self.encoder.setComputePipelineState(&pipe);
                self.set_buf(hidden, 0); self.set_buf(norm_w, 1);
                self.set_buf(wg, 2); self.set_buf(sg, 3); self.set_buf(bg, 4);
                self.set_buf(wu, 5); self.set_buf(su, 6); self.set_buf(bu, 7);
                self.set_buf(out, 8); self.set_bytes(&params, 9);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: out_g.div_ceil(16), height: 1, depth: 1 },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
                return true;
            }
        }
        false
    }

    /// Fused Final RMSNorm + Persistent LM-Head Q4 QMV + Argmax (`seq_len == 1`, `in_features <= 2048`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_lm_head_argmax_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        eps: f32,
        lm_head: &MetalWeightMatrix,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_byte_offset: usize,
    ) -> bool {
        if let MetalWeightMatrix::Quantized {
            weight,
            scales,
            biases,
            bits: 4,
            group_size: 64,
            out_features,
            in_features,
            scale_is_bf16,
            bias_is_bf16,
            ..
        } = lm_head
            && *scale_is_bf16 == *bias_is_bf16
            && *in_features >= 768
            && *in_features <= 2048
            && in_features.is_multiple_of(64)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct SwigluRmsParams {
                out_features: u32,
                in_features: u32,
                eps: f32,
            }
            let params = SwigluRmsParams {
                out_features: *out_features as u32,
                in_features: *in_features as u32,
                eps,
            };
            let pipe = if *in_features <= 1024 && weight.offset.is_multiple_of(8) {
                if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_argmax_rms_k32_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_argmax_rms_k32.clone()
                }
            } else if *in_features > 1024 && weight.offset.is_multiple_of(16) {
                if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_argmax_rms_u4_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_argmax_rms_u4.clone()
                }
            } else {
                return false;
            };
            let num_tgs = 256usize;
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(hidden, 0);
            self.set_buf(norm_w, 1);
            self.set_buf(weight, 2);
            self.set_buf(scales, 3);
            self.set_buf(biases, 4);
            self.set_buf(partial_vals, 5);
            self.set_buf(partial_idxs, 6);
            self.set_bytes(&params, 7);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: num_tgs, height: 1, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            self.barrier();

            let num_partials = num_tgs as u32;
            self.encoder.setComputePipelineState(&self.ctx.p_argmax_stage2);
            self.set_buf(partial_vals, 0);
            self.set_buf(partial_idxs, 1);
            self.set_buf_with_extra_offset(out_tokens, out_byte_offset, 2);
            self.set_bytes(&num_partials, 3);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            return true;
        }
        false
    }

    /// One-time GPU repack of a 4-bit g=64 f16-scale matrix into contiguous `[w, half2(s, b)]` rows.
    pub fn encode_pack_q4_g64_row(
        &self,
        weight: &MetalWeightMatrix,
        dst: &MetalBuffer,
        dst_byte_offset: usize,
    ) -> bool {
        if let MetalWeightMatrix::Quantized {
            weight: w,
            scales,
            biases,
            bits: 4,
            group_size: 64,
            out_features,
            in_features,
            scale_is_bf16: 0,
            bias_is_bf16: 0,
            ..
        } = weight
            && in_features.is_multiple_of(64)
            && w.offset.is_multiple_of(16)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct PackRowParams {
                out_features: u32,
                in_features: u32,
                row_bytes: u32,
            }
            let params = PackRowParams {
                out_features: *out_features as u32,
                in_features: *in_features as u32,
                row_bytes: packed_q4_g64_row_bytes(*in_features) as u32,
            };
            let pipe = self.ctx.lazy_pso("pack_q4_g64_row");
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(w, 0);
            self.set_buf(scales, 1);
            self.set_buf(biases, 2);
            self.set_buf_with_extra_offset(dst, dst_byte_offset, 3);
            self.set_bytes(&params, 4);
            let tgs = (*in_features / 32).clamp(32, 256);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: *out_features, height: 1, depth: 1 },
                MTLSize { width: tgs, height: 1, depth: 1 },
            );
            return true;
        }
        false
    }

    /// One-time GPU repack of `(gate_proj, up_proj)` into contiguous `[gate_w, gate_sb, up_w, up_sb]` rows.
    pub fn encode_pack_q4_g64_swiglu(
        &self,
        gate: &MetalWeightMatrix,
        up: &MetalWeightMatrix,
        dst: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized {
                weight: wg, scales: sg, biases: bg, bits: 4, group_size: 64,
                out_features: og, in_features: ig, scale_is_bf16: 0, bias_is_bf16: 0, ..
            },
            MetalWeightMatrix::Quantized {
                weight: wu, scales: su, biases: bu, bits: 4, group_size: 64,
                out_features: ou, in_features: iu, scale_is_bf16: 0, bias_is_bf16: 0, ..
            },
        ) = (gate, up)
            && og == ou && ig == iu
            && ig.is_multiple_of(64)
            && wg.offset.is_multiple_of(16)
            && wu.offset.is_multiple_of(16)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct PackRowParams {
                out_features: u32,
                in_features: u32,
                row_bytes: u32,
            }
            let params = PackRowParams {
                out_features: *og as u32,
                in_features: *ig as u32,
                row_bytes: packed_q4_g64_row_bytes(*ig) as u32,
            };
            let pipe = self.ctx.lazy_pso("pack_q4_g64_swiglu");
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(wg, 0); self.set_buf(sg, 1); self.set_buf(bg, 2);
            self.set_buf(wu, 3); self.set_buf(su, 4); self.set_buf(bu, 5);
            self.set_buf(dst, 6);
            self.set_bytes(&params, 7);
            let tgs = (*ig / 32).clamp(32, 256);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: *og, height: 1, depth: 1 },
                MTLSize { width: tgs, height: 1, depth: 1 },
            );
            return true;
        }
        false
    }

    /// Fast 1-TG RMSNorm + Single-stream packed SwiGLU (zero TG mem, zero TG barrier -> 290.7 GB/s!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_packed_swiglu_k2048_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        normed_scratch: &MetalBuffer,
        eps: f32,
        packed_swiglu: &MetalBuffer,
        out: &MetalBuffer,
        out_features: usize,
    ) {
        let p3b = self.ctx.packed3b();
        self.encoder.setComputePipelineState(&p3b.p_rms_norm_1tg_k2048);
        self.set_buf(hidden, 0);
        self.set_buf(norm_w, 1);
        self.set_buf(normed_scratch, 2);
        self.set_bytes(&eps, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        self.barrier();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SwigluRmsParams {
            out_features: u32,
            in_features: u32,
            eps: f32,
        }
        let params = SwigluRmsParams {
            out_features: out_features as u32,
            in_features: 2048,
            eps,
        };
        self.encoder
            .setComputePipelineState(&p3b.p_qmv_packed_q4_swiglu_k2048_notg);
        self.set_buf(normed_scratch, 0);
        self.set_buf(packed_swiglu, 1);
        self.set_buf(out, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: out_features.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Single-stream packed QMV + 4x-unrolled uint4 loads + fused residual add (`down_proj`, K > 2048).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_packed_1r_u4_res(
        &self,
        x: &MetalBuffer,
        packed: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        hidden: &MetalBuffer,
        out_features: usize,
        in_features: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PackedLinearParams {
            out_features: u32,
            in_features: u32,
            row_bytes: u32,
            has_bias: u32,
        }
        let params = PackedLinearParams {
            out_features: out_features as u32,
            in_features: in_features as u32,
            row_bytes: packed_q4_g64_row_bytes(in_features) as u32,
            has_bias: u32::from(bias.is_some()),
        };
        self.encoder
            .setComputePipelineState(&self.ctx.packed3b().p_qmv_packed_q4_1r_u4_res);
        self.set_buf(x, 0);
        self.set_buf(packed, 1);
        self.set_buf(bias.unwrap_or(&self.ctx.dummy_buf), 2);
        self.set_buf(hidden, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: out_features.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Single-stream packed QMV for `in_features == 2048` (`o_proj`), 2 rows/sg (zero TG mem) + fused residual add.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_packed_k2048_2r_res(
        &self,
        x: &MetalBuffer,
        packed: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        hidden: &MetalBuffer,
        out_features: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PackedLinearParams {
            out_features: u32,
            in_features: u32,
            row_bytes: u32,
            has_bias: u32,
        }
        let params = PackedLinearParams {
            out_features: out_features as u32,
            in_features: 2048,
            row_bytes: packed_q4_g64_row_bytes(2048) as u32,
            has_bias: u32::from(bias.is_some()),
        };
        self.encoder
            .setComputePipelineState(&self.ctx.packed3b().p_qmv_packed_q4_k2048_2r_res);
        self.set_buf(x, 0);
        self.set_buf(packed, 1);
        self.set_buf(bias.unwrap_or(&self.ctx.dummy_buf), 2);
        self.set_buf(hidden, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: out_features.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Fast 1-TG RMSNorm + Single-stream packed Q+K+V (zero TG mem, zero TG barrier -> 212 GB/s!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_packed_qkv_k2048_2r_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        normed_scratch: &MetalBuffer,
        eps: f32,
        packed_qkv: &MetalBuffer,
        qkv_bias: Option<&MetalBuffer>,
        out_q: &MetalBuffer,
        out_k: &MetalBuffer,
        out_v: &MetalBuffer,
        q_out: usize,
        k_out: usize,
        v_out: usize,
    ) {
        let p3b = self.ctx.packed3b();
        self.encoder.setComputePipelineState(&p3b.p_rms_norm_1tg_k2048);
        self.set_buf(hidden, 0);
        self.set_buf(norm_w, 1);
        self.set_buf(normed_scratch, 2);
        self.set_bytes(&eps, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        self.barrier();

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PackedQkvRmsParams {
            q_out: u32,
            k_out: u32,
            v_out: u32,
            has_bias: u32,
            eps: f32,
        }
        let params = PackedQkvRmsParams {
            q_out: q_out as u32,
            k_out: k_out as u32,
            v_out: v_out as u32,
            has_bias: u32::from(qkv_bias.is_some()),
            eps,
        };
        self.encoder
            .setComputePipelineState(&p3b.p_qmv_packed_q4_qkv_k2048_2r_notg);
        self.set_buf(normed_scratch, 0);
        self.set_buf(packed_qkv, 1);
        self.set_buf(qkv_bias.unwrap_or(&self.ctx.dummy_buf), 2);
        self.set_buf(out_q, 3);
        self.set_buf(out_k, 4);
        self.set_buf(out_v, 5);
        self.set_bytes(&params, 6);
        let total_rows = q_out + k_out + v_out;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: total_rows.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    /// Single-stream packed LM-Head + fused RMSNorm + 2-stage Argmax for `in_features == 2048` (`nsg=16`, 2 rows/sg -> 286 GB/s!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_qmv_packed_argmax_k2048_2r_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        eps: f32,
        packed_lm: &MetalBuffer,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_byte_offset: usize,
        out_features: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SwigluRmsParams {
            out_features: u32,
            in_features: u32,
            eps: f32,
        }
        let params = SwigluRmsParams {
            out_features: out_features as u32,
            in_features: 2048,
            eps,
        };
        let num_tgs = 256usize;
        self.encoder
            .setComputePipelineState(&self.ctx.packed3b().p_qmv_packed_q4_argmax_k2048_2r_rms);
        self.set_buf(hidden, 0);
        self.set_buf(norm_w, 1);
        self.set_buf(packed_lm, 2);
        self.set_buf(partial_vals, 3);
        self.set_buf(partial_idxs, 4);
        self.set_bytes(&params, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_tgs, height: 1, depth: 1 },
            MTLSize { width: 512, height: 1, depth: 1 },
        );
        self.barrier();

        let num_partials = num_tgs as u32;
        self.encoder.setComputePipelineState(&self.ctx.p_argmax_stage2);
        self.set_buf(partial_vals, 0);
        self.set_buf(partial_idxs, 1);
        self.set_buf_with_extra_offset(out_tokens, out_byte_offset, 2);
        self.set_bytes(&num_partials, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

}
