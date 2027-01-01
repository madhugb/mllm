use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalStackedMoeWeights, MetalWeightMatrix};
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    pub fn encode_linear(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
    ) {
        self.encode_linear_impl(x, seq_len, weight, bias, out, false, None);
    }

    /// Linear projection with an optional FP16 dequantization scratch buffer for long prefill.
    /// On Metal 4 (M5) with `seq_len >= 128`, dequantizes 4-bit weights once into `dequant_scratch`
    /// and executes Apple's single-shot `K=dynamic_extent` Neural Accelerator GEMM.
    pub fn encode_linear_with_scratch(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) {
        self.encode_linear_impl(x, seq_len, weight, bias, out, false, dequant_scratch);
    }

    pub fn encode_linear_f32out(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
    ) {
        self.encode_linear_impl(x, seq_len, weight, bias, out, true, None);
    }

    pub fn encode_linear_f32out_with_scratch(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        dequant_scratch: Option<&MetalBuffer>,
    ) {
        self.encode_linear_impl(x, seq_len, weight, bias, out, true, dequant_scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_impl(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalWeightMatrix,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        out_f32: bool,
        dequant_scratch: Option<&MetalBuffer>,
    ) {
        let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);
        let has_linear_bias = u32::from(bias.is_some());

        match weight {
            MetalWeightMatrix::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                out_features,
                in_features,
                scale_is_bf16,
                bias_is_bf16,
                ..
            } => {
                let params = LinearQuantParams {
                    seq_len: seq_len as u32,
                    out_features: *out_features as u32,
                    in_features: *in_features as u32,
                    group_size: *group_size as u32,
                    bits: *bits,
                    scale_is_bf16: *scale_is_bf16,
                    bias_is_bf16: *bias_is_bf16,
                    has_linear_bias,
                };

                #[cfg(mllm_metal4)]
                if *bits == 4
                    && !out_f32
                    && seq_len >= 128
                    && out_features.is_multiple_of(64)
                    && in_features.is_multiple_of(64)
                    && *group_size == 64
                    && weight.offset.is_multiple_of(8)
                    && let Some(scratch) = dequant_scratch
                    && scratch.len >= 39 * 1024 * 1024
                    && seq_len * *in_features <= 8 * 1024 * 1024
                {
                    // One-Shot Per-Row INT8 Metal 4 Neural Accelerator QMM (~45 TFLOPS, 2x faster than FP16!)
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct DequantChunkParams {
                        n_offset: u32,
                        n_len: u32,
                    }
                    // Scratchpad layout (39 MB total):
                    //   [0..8MB)        xq (int8_t[M, K])
                    //   [8MB..8MB+64KB) xsc (float[M])
                    //   [8MB+64KB..128) wsc0 (float[max_chunk_n])
                    //   [8MB+128..192)  wsc1 (float[max_chunk_n])
                    //   [9MB..24MB)     wi0 (int8_t[chunk_n, K])
                    //   [24MB..39MB)    wi1 (int8_t[chunk_n, K])
                    let xq_off = 0usize;
                    let xsc_off = 8 * 1024 * 1024;
                    let wsc_offs = [8 * 1024 * 1024 + 65536, 8 * 1024 * 1024 + 131072];
                    let wi_offs = [9 * 1024 * 1024, 24 * 1024 * 1024];

                    let max_slot = 15 * 1024 * 1024usize;
                    let chunk_n = if *out_features * *in_features <= max_slot {
                        *out_features
                    } else {
                        let fit = (max_slot / *in_features) & !127usize;
                        let target = if *in_features <= 2048 { 2816usize } else { 1024usize };
                        fit.min(target).max(128)
                    };
                    let n_strips = out_features.div_ceil(chunk_n);
                    let dq_pipe = if *scale_is_bf16 != 0 {
                        self.ctx.lazy_pso("dq_q4_to_i8_bf16")
                    } else {
                        self.ctx.p_dq_q4_to_i8.clone()
                    };

                    // Prime: quantize x -> xq + xsc CONCURRENTLY with dequantizing strip 0 -> wi0!
                    self.encoder.setComputePipelineState(&self.ctx.p_quant_x_row_i8);
                    self.set_buf(x, 0);
                    self.set_buf_with_extra_offset(scratch, xq_off, 1);
                    self.set_buf_with_extra_offset(scratch, xsc_off, 2);
                    self.set_bytes(&params, 3);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: seq_len, height: 1, depth: 1 },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );

                    let first_nl = (*out_features).min(chunk_n);
                    let first_cp = DequantChunkParams { n_offset: 0, n_len: first_nl as u32 };
                    self.encoder.setComputePipelineState(&dq_pipe);
                    self.set_buf(weight, 0);
                    self.set_buf(scales, 1);
                    self.set_buf(biases, 2);
                    self.set_buf_with_extra_offset(scratch, wi_offs[0], 3);
                    self.set_buf_with_extra_offset(scratch, wsc_offs[0], 4);
                    self.set_bytes(&params, 5);
                    self.set_bytes(&first_cp, 6);
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: first_nl.div_ceil(4), height: 1, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                    self.barrier();

                    for s in 0..n_strips {
                        let cur = s & 1;
                        let nxt = cur ^ 1;
                        let no = s * chunk_n;
                        let nl = (*out_features - no).min(chunk_n);
                        let cp = DequantChunkParams { n_offset: no as u32, n_len: nl as u32 };
                        let (g_pipe, tile_n) = if nl.is_multiple_of(128) && !(*out_features == 896 && *in_features == 4864) {
                            (&self.ctx.p_gemm_i8_m4_64x128, 128usize)
                        } else {
                            (&self.ctx.p_gemm_i8_m4_64x64, 64usize)
                        };
                        self.encoder.setComputePipelineState(g_pipe);
                        self.set_buf_with_extra_offset(scratch, xq_off, 0);
                        self.set_buf_with_extra_offset(scratch, xsc_off, 1);
                        self.set_buf_with_extra_offset(scratch, wi_offs[cur], 2);
                        self.set_buf_with_extra_offset(scratch, wsc_offs[cur], 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        self.set_bytes(&cp, 7);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: nl.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                            MTLSize { width: 128, height: 1, depth: 1 },
                        );

                        // Concurrently dequant strip s+1 -> nxt slot while GPU runs GEMM on cur slot!
                        if s + 1 < n_strips {
                            let nno = (s + 1) * chunk_n;
                            let nnl = (*out_features - nno).min(chunk_n);
                            let ncp = DequantChunkParams { n_offset: nno as u32, n_len: nnl as u32 };
                            self.encoder.setComputePipelineState(&dq_pipe);
                            self.set_buf(weight, 0);
                            self.set_buf(scales, 1);
                            self.set_buf(biases, 2);
                            self.set_buf_with_extra_offset(scratch, wi_offs[nxt], 3);
                            self.set_buf_with_extra_offset(scratch, wsc_offs[nxt], 4);
                            self.set_bytes(&params, 5);
                            self.set_bytes(&ncp, 6);
                            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                MTLSize { width: nnl.div_ceil(4), height: 1, depth: 1 },
                                MTLSize { width: 128, height: 1, depth: 1 },
                            );
                        }
                        // Ensure scratch slot reuse and back-to-back callers under Concurrent encoder never race!
                        self.barrier();
                    }
                    return;
                }

                #[cfg(mllm_metal4)]
                if (*bits == 6 || *bits == 8)
                    && seq_len >= 16
                    && in_features.is_multiple_of(64)
                    && *scale_is_bf16 == *bias_is_bf16
                    && let Some(scratch) = dequant_scratch
                    && scratch.len >= 16 * 1024 * 1024
                {
                    // 6-bit / 8-bit Metal 4 Prefill: L2-chunked dequant_q{6,8}_to_f16 -> gemm_f16_m4 Neural Accelerator!
                    // Supports arbitrary out_features (e.g. Qwen4 260-row HC down, 32-row DeltaNet a/b, 1-row gate).
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct DequantChunkParams {
                        n_offset: u32,
                        n_len: u32,
                    }
                    let row_bytes = *in_features * 2;
                    let max_rows = (scratch.len / row_bytes) & !127usize;
                    let chunk_n = (*out_features).min(max_rows.max(64)).max(1);
                    let n_strips = out_features.div_ceil(chunk_n);
                    let dq_pipe = match (*bits, *scale_is_bf16 != 0) {
                        (6, true) => self.ctx.lazy_pso("dequant_q6_to_f16_bf16"),
                        (6, false) => self.ctx.lazy_pso("dequant_q6_to_f16"),
                        (_, true) => self.ctx.lazy_pso("dequant_q8_to_f16_bf16"),
                        (_, false) => self.ctx.lazy_pso("dequant_q8_to_f16"),
                    };
                    let chunks_per_row = *in_features / 16;

                    for s in 0..n_strips {
                        let no = s * chunk_n;
                        let nl = (*out_features - no).min(chunk_n);
                        let cp = DequantChunkParams {
                            n_offset: no as u32,
                            n_len: nl as u32,
                        };
                        self.encoder.setComputePipelineState(&dq_pipe);
                        self.set_buf(weight, 0);
                        self.set_buf(scales, 1);
                        self.set_buf(biases, 2);
                        self.set_buf(scratch, 3);
                        self.set_bytes(&params, 4);
                        self.set_bytes(&cp, 5);
                        let tg_x = 16usize.min(chunks_per_row.max(1));
                        let tg_y = 8usize.min(nl.max(1));
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: chunks_per_row.div_ceil(tg_x),
                                height: nl.div_ceil(tg_y),
                                depth: 1,
                            },
                            MTLSize {
                                width: tg_x,
                                height: tg_y,
                                depth: 1,
                            },
                        );
                        self.barrier();

                        let (g_pipe, tile_n) = if out_f32 {
                            (self.ctx.lazy_pso("gemm_f16_m4_f32out"), 64usize)
                        } else if nl.is_multiple_of(128) {
                            (self.ctx.lazy_pso("gemm_f16_m4_64x128"), 128usize)
                        } else {
                            (self.ctx.lazy_pso("gemm_f16_m4"), 64usize)
                        };
                        self.encoder.setComputePipelineState(&g_pipe);
                        self.set_buf(x, 0);
                        self.set_buf(scratch, 1);
                        self.set_buf(bias_buf, 2);
                        self.set_buf(out, 3);
                        self.set_bytes(&params, 4);
                        self.set_bytes(&cp, 5);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: nl.div_ceil(tile_n),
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
                    }
                    return;
                }

                let _ = dequant_scratch;

                if *bits == 4 && seq_len > 8 {
                    #[cfg(mllm_metal4)]
                    let use_fast = !out_f32
                        && seq_len.is_multiple_of(128)
                        && out_features.is_multiple_of(64)
                        && in_features.is_multiple_of(64)
                        && *group_size == 64;
                    #[cfg(not(mllm_metal4))]
                    let use_fast = false;

                    let pipe = if use_fast {
                        #[cfg(mllm_metal4)]
                        {
                            if *scale_is_bf16 != 0 {
                                self.ctx.lazy_pso("qmm_mlx_q4_fast_bf16")
                            } else {
                                self.ctx.lazy_pso("qmm_mlx_q4_fast")
                            }
                        }
                        #[cfg(not(mllm_metal4))]
                        {
                            unreachable!()
                        }
                    } else {
                        match (*scale_is_bf16 != 0, out_f32) {
                            (false, false) => self.ctx.p_qmm_mlx_q4.clone(),
                            (true, false) => self.ctx.lazy_pso("qmm_mlx_q4_bf16"),
                            (false, true) => self.ctx.lazy_pso("qmm_mlx_q4_f32out"),
                            (true, true) => self.ctx.lazy_pso("qmm_mlx_q4_bf16_f32out"),
                        }
                    };
                    self.encoder.setComputePipelineState(&pipe);
                    self.set_buf(x, 0);
                    self.set_buf(weight, 1);
                    self.set_buf(scales, 2);
                    self.set_buf(biases, 3);
                    self.set_buf(bias_buf, 4);
                    self.set_buf(out, 5);
                    self.set_bytes(&params, 6);

                    let (tile_m, tile_n, threads) = if cfg!(mllm_metal4) {
                        (128usize, 64usize, 128usize)
                    } else {
                        (32usize, 32usize, 128usize)
                    };
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: out_features.div_ceil(tile_n),
                            height: seq_len.div_ceil(tile_m),
                            depth: 1,
                        },
                        MTLSize {
                            width: threads,
                            height: 1,
                            depth: 1,
                        },
                    );
                } else if *bits == 4 && seq_len >= 2 {
                    let pipe = match (*scale_is_bf16 != 0, out_f32) {
                        (false, false) => self.ctx.lazy_pso("qmv_mlx_q4_batched"),
                        (true, false) => self.ctx.lazy_pso("qmv_mlx_q4_batched_bf16"),
                        (false, true) => self.ctx.lazy_pso("qmv_mlx_q4_batched_f32out"),
                        (true, true) => self.ctx.lazy_pso("qmv_mlx_q4_batched_bf16_f32out"),
                    };
                    self.encoder.setComputePipelineState(&pipe);
                    self.set_buf(x, 0);
                    self.set_buf(weight, 1);
                    self.set_buf(scales, 2);
                    self.set_buf(biases, 3);
                    self.set_buf(bias_buf, 4);
                    self.set_buf(out, 5);
                    self.set_bytes(&params, 6);

                    let simds_per_tg = if *out_features >= 1024 { 8usize } else { 4usize };
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: out_features.div_ceil(simds_per_tg),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: simds_per_tg * 32,
                            height: 1,
                            depth: 1,
                        },
                    );
                } else if *bits == 4 {
                    if !out_f32
                        && seq_len == 1
                        && weight.offset.is_multiple_of(16)
                        && *in_features >= 1536
                        && in_features.is_multiple_of(32)
                        && *out_features >= 1536
                        && out_features.is_multiple_of(2)
                        && *group_size == 64
                        && (*in_features > *out_features || *out_features <= 2048)
                    {
                        // Large wide-K down_proj (e.g. 3B [2048, 11008]) & square o_proj ([2048, 2048]):
                        // zero-branch 2 rows/sg 16B-aligned uint4 (nsg=8 for wide-K, nsg=4 for square)!
                        let pipe = if *scale_is_bf16 != 0 {
                            self.ctx.lazy_pso("qmv_mlx_q4_2r_u4_bf16")
                        } else {
                            self.ctx.p_qmv_mlx_q4_2r_u4.clone()
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = if *in_features > *out_features { 8usize } else { 4usize };
                        let rows_per_tg = simds_per_tg * 2;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else if !out_f32
                        && seq_len == 1
                        && weight.offset.is_multiple_of(8)
                        && *in_features >= 768
                        && in_features.is_multiple_of(32)
                        && *group_size == 64
                        && (*in_features > *out_features || *out_features <= 2048)
                    {
                        // Wide-K (down_proj [2048, 11008], [896, 4864], DeltaNet out_proj) & square/small-N (o_proj):
                        // zero-branch 1 row/sg uint4 x 4 sg/TG -> 257 GB/s on 3B down_proj, 216 GB/s on o_proj!
                        let pipe = if *scale_is_bf16 != 0 {
                            self.ctx.lazy_pso("qmv_mlx_q4_g64_1r_bf16")
                        } else {
                            self.ctx.p_qmv_mlx_q4_g64_1r.clone()
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 4usize;
                        let rows_per_tg = simds_per_tg;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else if !out_f32
                        && seq_len == 1
                        && weight.offset.is_multiple_of(8)
                        && *in_features <= 1024
                        && in_features.is_multiple_of(64)
                        && *group_size == 64
                    {
                        // 8B-aligned small-K fallback: 16-lane half-simdgroup, zero loop!
                        let pipe = if *scale_is_bf16 != 0 {
                            self.ctx.lazy_pso("qmv_mlx_q4_hsg_1r_bf16")
                        } else {
                            self.ctx.lazy_pso("qmv_mlx_q4_hsg_1r")
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 4usize;
                        let rows_per_tg = simds_per_tg * 2;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else if !out_f32
                        && seq_len == 1
                        && weight.offset.is_multiple_of(8)
                        && *in_features >= 768
                        && in_features.is_multiple_of(64)
                        && *group_size == 64
                        && (*in_features > *out_features || *out_features <= 2048)
                    {
                        // 8B-aligned wide-K fallback: low-register split-32 uint2 Group-64 1r
                        let pipe = if *scale_is_bf16 != 0 {
                            self.ctx.lazy_pso("qmv_mlx_q4_lo_1r_u2_bf16")
                        } else {
                            self.ctx.lazy_pso("qmv_mlx_q4_lo_1r_u2")
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 8usize;
                        let rows_per_tg = simds_per_tg;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else if !out_f32
                        && seq_len == 1
                        && weight.offset.is_multiple_of(16)
                        && *in_features >= 768
                        && in_features.is_multiple_of(32)
                        && *group_size == 64
                        && out_features.is_multiple_of(4)
                    {
                        // Tall-N matrices: zero-branch 4 rows/sg x 4 sg/TG!
                        let pipe = if *scale_is_bf16 != 0 {
                            self.ctx.lazy_pso("qmv_mlx_q4_4r_u4_bf16")
                        } else {
                            self.ctx.lazy_pso("qmv_mlx_q4_4r_u4")
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 4usize;
                        let rows_per_tg = simds_per_tg * 4;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else {
                        let pipe = match (*scale_is_bf16 != 0, out_f32) {
                            (false, false) => self.ctx.lazy_pso("qmv_mlx_q4"),
                            (true, false) => self.ctx.lazy_pso("qmv_mlx_q4_bf16"),
                            (false, true) => self.ctx.lazy_pso("qmv_mlx_q4_f32out"),
                            (true, true) => self.ctx.lazy_pso("qmv_mlx_q4_bf16_f32out"),
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);

                        let simds_per_tg = 4usize;
                        let rows_per_tg = simds_per_tg * 4;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: seq_len,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                } else if *bits == 6 {
                    if (2..=8).contains(&seq_len)
                        && in_features.is_multiple_of(16)
                        && *scale_is_bf16 == *bias_is_bf16
                    {
                        let use_s2_2r = seq_len == 2 && *out_features >= 128;
                        let pipe = if use_s2_2r {
                            match (*scale_is_bf16 != 0, out_f32) {
                                (false, false) => self.ctx.lazy_pso("qmm_mlx_q6_s2_2r"),
                                (true, false) => self.ctx.lazy_pso("qmm_mlx_q6_s2_2r_bf16"),
                                (false, true) => self.ctx.lazy_pso("qmm_mlx_q6_s2_2r_f32out"),
                                (true, true) => self.ctx.lazy_pso("qmm_mlx_q6_s2_2r_bf16_f32out"),
                            }
                        } else {
                            match (seq_len, *scale_is_bf16 != 0, out_f32) {
                                (2, false, false) => self.ctx.lazy_pso("qmm_mlx_q6_s2"),
                                (2, true, false) => self.ctx.lazy_pso("qmm_mlx_q6_s2_bf16"),
                                (2, false, true) => self.ctx.lazy_pso("qmm_mlx_q6_s2_f32out"),
                                (2, true, true) => self.ctx.lazy_pso("qmm_mlx_q6_s2_bf16_f32out"),
                                (3, false, false) => self.ctx.lazy_pso("qmm_mlx_q6_s3"),
                                (3, true, false) => self.ctx.lazy_pso("qmm_mlx_q6_s3_bf16"),
                                (3, false, true) => self.ctx.lazy_pso("qmm_mlx_q6_s3_f32out"),
                                (3, true, true) => self.ctx.lazy_pso("qmm_mlx_q6_s3_bf16_f32out"),
                                (4, false, false) => self.ctx.lazy_pso("qmm_mlx_q6_s4"),
                                (4, true, false) => self.ctx.lazy_pso("qmm_mlx_q6_s4_bf16"),
                                (4, false, true) => self.ctx.lazy_pso("qmm_mlx_q6_s4_f32out"),
                                (4, true, true) => self.ctx.lazy_pso("qmm_mlx_q6_s4_bf16_f32out"),
                                (_, false, false) => self.ctx.lazy_pso("qmm_mlx_q6_small"),
                                (_, true, false) => self.ctx.lazy_pso("qmm_mlx_q6_small_bf16"),
                                (_, false, true) => self.ctx.lazy_pso("qmm_mlx_q6_small_f32out"),
                                (_, true, true) => self.ctx.lazy_pso("qmm_mlx_q6_small_bf16_f32out"),
                            }
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 4usize;
                        let rows_per_tg = if use_s2_2r { simds_per_tg * 2 } else { simds_per_tg };
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else {
                        let pipe = match (*scale_is_bf16 != 0, out_f32) {
                            (false, false) => self.ctx.lazy_pso("qmv_mlx_q6"),
                            (true, false) => self.ctx.lazy_pso("qmv_mlx_q6_bf16"),
                            (false, true) => self.ctx.lazy_pso("qmv_mlx_q6_f32out"),
                            (true, true) => self.ctx.lazy_pso("qmv_mlx_q6_bf16_f32out"),
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);

                        let simds_per_tg = 4usize;
                        let rows_per_tg = simds_per_tg * 2;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(rows_per_tg),
                                height: seq_len,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                } else {
                    if (2..=8).contains(&seq_len)
                        && in_features.is_multiple_of(16)
                        && *scale_is_bf16 == *bias_is_bf16
                    {
                        let pipe = match (*scale_is_bf16 != 0, out_f32) {
                            (false, false) => self.ctx.lazy_pso("qmm_mlx_q8_small"),
                            (true, false) => self.ctx.lazy_pso("qmm_mlx_q8_small_bf16"),
                            (false, true) => self.ctx.lazy_pso("qmm_mlx_q8_small_f32out"),
                            (true, true) => self.ctx.lazy_pso("qmm_mlx_q8_small_bf16_f32out"),
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);
                        let simds_per_tg = 4usize;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(simds_per_tg),
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    } else {
                        let pipe = if out_f32 {
                            self.ctx.lazy_pso("qmv_mlx_q8_f32out")
                        } else {
                            self.ctx.lazy_pso("qmv_mlx_q8")
                        };
                        self.encoder.setComputePipelineState(&pipe);
                        self.set_buf(x, 0);
                        self.set_buf(weight, 1);
                        self.set_buf(scales, 2);
                        self.set_buf(biases, 3);
                        self.set_buf(bias_buf, 4);
                        self.set_buf(out, 5);
                        self.set_bytes(&params, 6);

                        let simds_per_tg = 4usize;
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: out_features.div_ceil(simds_per_tg),
                                height: seq_len,
                                depth: 1,
                            },
                            MTLSize {
                                width: simds_per_tg * 32,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                }
            }
            MetalWeightMatrix::Dense {
                weight,
                dtype_tag,
                out_features,
                in_features,
                ..
            } => {
                let params = LinearDenseParams {
                    seq_len: seq_len as u32,
                    out_features: *out_features as u32,
                    in_features: *in_features as u32,
                    dtype_tag: *dtype_tag,
                    has_linear_bias,
                };
                #[cfg(mllm_metal4)]
                if seq_len >= 16
                    && in_features.is_multiple_of(16)
                    && let Some(scratch) = dequant_scratch
                    && scratch.len >= 16 * 1024 * 1024
                {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct DequantChunkParams {
                        n_offset: u32,
                        n_len: u32,
                    }
                    let qparams = LinearQuantParams {
                        seq_len: seq_len as u32,
                        out_features: *out_features as u32,
                        in_features: *in_features as u32,
                        group_size: 64,
                        bits: 16,
                        scale_is_bf16: 0,
                        bias_is_bf16: 0,
                        has_linear_bias,
                    };
                    let row_bytes = *in_features * 2;
                    let max_rows = (scratch.len / row_bytes) & !127usize;
                    let chunk_n = (*out_features).min(max_rows.max(64)).max(1);
                    let n_strips = out_features.div_ceil(chunk_n);
                    let cast_pipe = self.ctx.lazy_pso("cast_dense_to_f16");
                    let k4 = *in_features / 4;

                    for s in 0..n_strips {
                        let no = s * chunk_n;
                        let nl = (*out_features - no).min(chunk_n);
                        let cp = DequantChunkParams {
                            n_offset: no as u32,
                            n_len: nl as u32,
                        };
                        self.encoder.setComputePipelineState(&cast_pipe);
                        self.set_buf(weight, 0);
                        self.set_buf(scratch, 1);
                        self.set_bytes(&params, 2);
                        self.set_bytes(&cp, 3);
                        let tg_x = 16usize.min(k4.max(1));
                        let tg_y = 8usize.min(nl.max(1));
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: k4.div_ceil(tg_x), height: nl.div_ceil(tg_y), depth: 1 },
                            MTLSize { width: tg_x, height: tg_y, depth: 1 },
                        );
                        self.barrier();

                        let (g_pipe, tile_n) = if out_f32 {
                            (self.ctx.lazy_pso("gemm_f16_m4_f32out"), 64usize)
                        } else if nl.is_multiple_of(128) {
                            (self.ctx.lazy_pso("gemm_f16_m4_64x128"), 128usize)
                        } else {
                            (self.ctx.lazy_pso("gemm_f16_m4"), 64usize)
                        };
                        self.encoder.setComputePipelineState(&g_pipe);
                        self.set_buf(x, 0);
                        self.set_buf(scratch, 1);
                        self.set_buf(bias_buf, 2);
                        self.set_buf(out, 3);
                        self.set_bytes(&qparams, 4);
                        self.set_bytes(&cp, 5);
                        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: nl.div_ceil(tile_n), height: seq_len.div_ceil(64), depth: 1 },
                            MTLSize { width: 128, height: 1, depth: 1 },
                        );
                        self.barrier();
                    }
                    return;
                }
                if out_f32 && *dtype_tag == 2 && (2..=4).contains(&seq_len) && in_features.is_multiple_of(4) {
                    let pipe = self.ctx.lazy_pso("linear_dense_bf16_small_f32out");
                    self.encoder.setComputePipelineState(&pipe);
                    self.set_buf(x, 0);
                    self.set_buf(weight, 1);
                    self.set_buf(bias_buf, 2);
                    self.set_buf(out, 3);
                    self.set_bytes(&params, 4);
                    let simds_per_tg = 4usize;
                    self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: out_features.div_ceil(simds_per_tg), height: 1, depth: 1 },
                        MTLSize { width: simds_per_tg * 32, height: 1, depth: 1 },
                    );
                    return;
                }
                let pipe = if out_f32 {
                    self.ctx.lazy_pso("linear_dense_f32out")
                } else {
                    self.ctx.lazy_pso("linear_dense")
                };
                self.encoder.setComputePipelineState(&pipe);
                self.set_buf(x, 0);
                self.set_buf(weight, 1);
                self.set_buf(bias_buf, 2);
                self.set_buf(out, 3);
                self.set_bytes(&params, 4);

                let simds_per_tg = 4usize;
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: out_features.div_ceil(simds_per_tg),
                        height: seq_len,
                        depth: 1,
                    },
                    MTLSize {
                        width: simds_per_tg * 32,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            MetalWeightMatrix::Gguf {
                weight,
                quant_type,
                out_features,
                in_features,
                ..
            } => {
                self.encode_gguf_linear(
                    x,
                    seq_len,
                    weight,
                    *quant_type,
                    *out_features,
                    *in_features,
                    bias,
                    out,
                    out_f32,
                    dequant_scratch,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_qkv(
        &self,
        x: &MetalBuffer,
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
            MetalWeightMatrix::Gguf {
                weight: wq,
                quant_type: qt_q,
                out_features: oq,
                in_features: iq,
                ..
            },
            MetalWeightMatrix::Gguf {
                weight: wk,
                quant_type: qt_k,
                out_features: ok,
                in_features: ik,
                ..
            },
            MetalWeightMatrix::Gguf {
                weight: wv,
                quant_type: qt_v,
                out_features: ov,
                in_features: iv,
                ..
            },
        ) = (q_proj, k_proj, v_proj)
            && qt_q.has_fused_kernels()
            && qt_k.has_fused_kernels()
            && qt_v.has_fused_kernels()
            && iq == ik
            && iq == iv
            && oq.is_multiple_of(4)
            && ok.is_multiple_of(4)
            && ov.is_multiple_of(4)
        {
            self.encode_gguf_qkv(
                x, wq, *qt_q, *oq, q_bias, wk, *qt_k, *ok, k_bias, wv, *qt_v, *ov, v_bias, *iq,
                out_q, out_k, out_v,
            );
            return true;
        }
        if let (
            MetalWeightMatrix::Quantized {
                weight: wq,
                scales: sq,
                biases: bq,
                bits: 4,
                group_size: gsq,
                out_features: oq,
                in_features: iq,
                scale_is_bf16: bfq,
                ..
            },
            MetalWeightMatrix::Quantized {
                weight: wk,
                scales: sk,
                biases: bk,
                bits: 4,
                group_size: gsk,
                out_features: ok,
                in_features: ik,
                scale_is_bf16: bfk,
                ..
            },
            MetalWeightMatrix::Quantized {
                weight: wv,
                scales: sv,
                biases: bv,
                bits: 4,
                group_size: gsv,
                out_features: ov,
                in_features: iv,
                scale_is_bf16: bfv,
                ..
            },
        ) = (q_proj, k_proj, v_proj)
            && gsq == gsk
            && gsq == gsv
            && iq == ik
            && iq == iv
            && bfq == bfk
            && bfq == bfv
            && oq.is_multiple_of(4)
            && ok.is_multiple_of(4)
            && ov.is_multiple_of(4)
        {
            let params = QkvQuantParams {
                q_out: *oq as u32,
                k_out: *ok as u32,
                v_out: *ov as u32,
                in_features: *iq as u32,
                group_size: *gsq as u32,
                has_q_bias: u32::from(q_bias.is_some()),
                has_k_bias: u32::from(k_bias.is_some()),
                has_v_bias: u32::from(v_bias.is_some()),
            };
            let use_1r_u4 = wq.offset.is_multiple_of(8)
                && wk.offset.is_multiple_of(8)
                && wv.offset.is_multiple_of(8)
                && *iq >= 768
                && iq.is_multiple_of(32)
                && *gsq == 64;
            let use_hsg = !use_1r_u4
                && wq.offset.is_multiple_of(8)
                && wk.offset.is_multiple_of(8)
                && wv.offset.is_multiple_of(8)
                && *iq <= 1024
                && iq.is_multiple_of(64)
                && *gsq == 64;
            let pipe = if use_1r_u4 {
                if *bfq != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_qkv_2r_u4_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_qkv_2r_u4.clone()
                }
            } else if use_hsg {
                if *bfq != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_qkv_hsg_u2_bf16")
                } else {
                    self.ctx.lazy_pso("qmv_mlx_q4_qkv_hsg_u2")
                }
            } else if *bfq != 0 {
                self.ctx.lazy_pso("qmv_mlx_q4_qkv_bf16")
            } else {
                self.ctx.lazy_pso("qmv_mlx_q4_qkv")
            };
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(x, 0);
            self.set_buf(wq, 1);
            self.set_buf(sq, 2);
            self.set_buf(bq, 3);
            self.set_buf(q_bias.unwrap_or(&self.ctx.dummy_buf), 4);
            self.set_buf(wk, 5);
            self.set_buf(sk, 6);
            self.set_buf(bk, 7);
            self.set_buf(k_bias.unwrap_or(&self.ctx.dummy_buf), 8);
            self.set_buf(wv, 9);
            self.set_buf(sv, 10);
            self.set_buf(bv, 11);
            self.set_buf(v_bias.unwrap_or(&self.ctx.dummy_buf), 12);
            self.set_buf(out_q, 13);
            self.set_buf(out_k, 14);
            self.set_buf(out_v, 15);
            self.set_bytes(&params, 16);

            let total_rows = *oq + *ok + *ov;
            let simds_per_tg = 4usize;
            let rows_per_tg = if use_1r_u4 || use_hsg {
                simds_per_tg * 2
            } else {
                simds_per_tg * 4
            };
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: total_rows.div_ceil(rows_per_tg),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: simds_per_tg * 32,
                    height: 1,
                    depth: 1,
                },
            );
            return true;
        }
        false
    }

    /// 4-way fused QMV for Qwen 3.5 Gated DeltaNet input projections (`in_proj_qkv + z + a + b`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_quad(
        &self,
        x: &MetalBuffer,
        m0: &MetalWeightMatrix,
        m1: &MetalWeightMatrix,
        m2: &MetalWeightMatrix,
        m3: &MetalWeightMatrix,
        o0: &MetalBuffer,
        o1: &MetalBuffer,
        o2: &MetalBuffer,
        o3: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized { weight: w0, scales: s0, biases: b0, bits: 4, group_size: g0, out_features: n0, in_features: i0, scale_is_bf16: bf0, .. },
            MetalWeightMatrix::Quantized { weight: w1, scales: s1, biases: b1, bits: 4, group_size: g1, out_features: n1, in_features: i1, scale_is_bf16: bf1, .. },
            MetalWeightMatrix::Quantized { weight: w2, scales: s2, biases: b2, bits: 4, group_size: g2, out_features: n2, in_features: i2, scale_is_bf16: bf2, .. },
            MetalWeightMatrix::Quantized { weight: w3, scales: s3, biases: b3, bits: 4, group_size: g3, out_features: n3, in_features: i3, scale_is_bf16: bf3, .. },
        ) = (m0, m1, m2, m3)
            && g0 == g1 && g0 == g2 && g0 == g3
            && i0 == i1 && i0 == i2 && i0 == i3
            && bf0 == bf1 && bf0 == bf2 && bf0 == bf3
            && n0.is_multiple_of(4) && n1.is_multiple_of(4) && n2.is_multiple_of(4)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct QuadQuantParams {
                n0: u32,
                n1: u32,
                n2: u32,
                n3: u32,
                in_features: u32,
                group_size: u32,
            }
            let params = QuadQuantParams {
                n0: *n0 as u32,
                n1: *n1 as u32,
                n2: *n2 as u32,
                n3: *n3 as u32,
                in_features: *i0 as u32,
                group_size: *g0 as u32,
            };
            let use_2r_u4 = w0.offset.is_multiple_of(16)
                && w1.offset.is_multiple_of(16)
                && w2.offset.is_multiple_of(16)
                && w3.offset.is_multiple_of(16)
                && *i0 >= 768
                && i0.is_multiple_of(32)
                && *g0 == 64
                && n3.is_multiple_of(2);
            let pipe = match (use_2r_u4, *bf0 != 0) {
                (true, true) => &self.ctx.q35().p_qmv_mlx_q4_quad_2r_u4_bf16,
                (true, false) => &self.ctx.q35().p_qmv_mlx_q4_quad_2r_u4,
                (false, true) => &self.ctx.q35().p_qmv_mlx_q4_quad_bf16,
                (false, false) => &self.ctx.q35().p_qmv_mlx_q4_quad,
            };
            self.encoder.setComputePipelineState(pipe);
            self.set_buf(x, 0);
            self.set_buf(w0, 1); self.set_buf(s0, 2); self.set_buf(b0, 3);
            self.set_buf(w1, 4); self.set_buf(s1, 5); self.set_buf(b1, 6);
            self.set_buf(w2, 7); self.set_buf(s2, 8); self.set_buf(b2, 9);
            self.set_buf(w3, 10); self.set_buf(s3, 11); self.set_buf(b3, 12);
            self.set_buf(o0, 13); self.set_buf(o1, 14); self.set_buf(o2, 15); self.set_buf(o3, 16);
            self.set_bytes(&params, 17);

            let total_rows = *n0 + *n1 + *n2 + *n3;
            let simds_per_tg = 4usize;
            let rows_per_tg = simds_per_tg * if use_2r_u4 { 2 } else { 4 };
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: total_rows.div_ceil(rows_per_tg),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: simds_per_tg * 32,
                    height: 1,
                    depth: 1,
                },
            );
            return true;
        }
        false
    }

    /// Fused RMSNorm + 4-way DeltaNet QMV (`seq_len == 1`, `in_features <= 2048`).
    /// Eliminates 30 rms_norm_residual dispatches + 30 barriers on Qwen 3.5-35B decode!
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmv_quad_rms(
        &self,
        hidden: &MetalBuffer,
        norm_w: &MetalBuffer,
        eps: f32,
        m0: &MetalWeightMatrix,
        m1: &MetalWeightMatrix,
        m2: &MetalWeightMatrix,
        m3: &MetalWeightMatrix,
        o0: &MetalBuffer,
        o1: &MetalBuffer,
        o2: &MetalBuffer,
        o3: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized { weight: w0, scales: s0, biases: b0, bits: 4, group_size: 64, out_features: n0, in_features: i0, scale_is_bf16: bf0, .. },
            MetalWeightMatrix::Quantized { weight: w1, scales: s1, biases: b1, bits: 4, group_size: 64, out_features: n1, in_features: i1, scale_is_bf16: bf1, .. },
            MetalWeightMatrix::Quantized { weight: w2, scales: s2, biases: b2, bits: 4, group_size: 64, out_features: n2, in_features: i2, scale_is_bf16: bf2, .. },
            MetalWeightMatrix::Quantized { weight: w3, scales: s3, biases: b3, bits: 4, group_size: 64, out_features: n3, in_features: i3, scale_is_bf16: bf3, .. },
        ) = (m0, m1, m2, m3)
            && i0 == i1 && i0 == i2 && i0 == i3
            && bf0 == bf1 && bf0 == bf2 && bf0 == bf3
            && *i0 >= 768 && *i0 <= 2048 && i0.is_multiple_of(64)
            && n0.is_multiple_of(2) && n1.is_multiple_of(2) && n2.is_multiple_of(2) && n3.is_multiple_of(2)
            && w0.offset.is_multiple_of(16) && w1.offset.is_multiple_of(16)
            && w2.offset.is_multiple_of(16) && w3.offset.is_multiple_of(16)
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct QuadRmsParams {
                n0: u32,
                n1: u32,
                n2: u32,
                n3: u32,
                in_features: u32,
                group_size: u32,
                eps: f32,
            }
            let params = QuadRmsParams {
                n0: *n0 as u32,
                n1: *n1 as u32,
                n2: *n2 as u32,
                n3: *n3 as u32,
                in_features: *i0 as u32,
                group_size: 64,
                eps,
            };
            let pipe = if *bf0 != 0 {
                &self.ctx.q35().p_qmv_mlx_q4_quad_rms_bf16
            } else {
                &self.ctx.q35().p_qmv_mlx_q4_quad_rms
            };
            self.encoder.setComputePipelineState(pipe);
            self.set_buf(hidden, 0);
            self.set_buf(norm_w, 1);
            self.set_buf(w0, 2); self.set_buf(s0, 3); self.set_buf(b0, 4);
            self.set_buf(w1, 5); self.set_buf(s1, 6); self.set_buf(b1, 7);
            self.set_buf(w2, 8); self.set_buf(s2, 9); self.set_buf(b2, 10);
            self.set_buf(w3, 11); self.set_buf(s3, 12); self.set_buf(b3, 13);
            self.set_buf(o0, 14); self.set_buf(o1, 15); self.set_buf(o2, 16); self.set_buf(o3, 17);
            self.set_bytes(&params, 18);
            let total_rows = *n0 + *n1 + *n2 + *n3;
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

    /// Persistent Fused LM-Head Q4 QMV + Argmax (writes winning token ID directly into `out_tokens` at `out_byte_offset`).
    /// Eliminates writing & reading 1 MB of FP32 logits during greedy decode!
    #[allow(clippy::too_many_arguments)]
    /// Multi-token (`seq_len = 2..=4`) fused Q6 LM-Head + GPU Argmax for greedy speculative verify!
    /// Reads the 413 MB LM head ONCE across all `seq_len` verify tokens and writes `seq_len` u32 tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_qmm_lm_head_argmax_small(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        lm_head: &MetalWeightMatrix,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
    ) -> bool {
        if !(2..=4).contains(&seq_len) {
            return false;
        }
        let MetalWeightMatrix::Quantized {
            weight,
            scales,
            biases,
            bits: 6,
            group_size,
            out_features,
            in_features,
            scale_is_bf16,
            bias_is_bf16,
            ..
        } = lm_head
        else {
            return false;
        };
        if !in_features.is_multiple_of(16) || *scale_is_bf16 != *bias_is_bf16 {
            return false;
        }
        let num_tgs = 256usize;
        if partial_vals.len < seq_len * num_tgs * 4
            || partial_idxs.len < seq_len * num_tgs * 4
            || out_tokens.len < seq_len * 4
        {
            return false;
        }
        let params = LinearQuantParams {
            seq_len: seq_len as u32,
            out_features: *out_features as u32,
            in_features: *in_features as u32,
            group_size: *group_size as u32,
            bits: 6,
            scale_is_bf16: *scale_is_bf16,
            bias_is_bf16: *bias_is_bf16,
            has_linear_bias: 0,
        };
        let pipe = if *scale_is_bf16 != 0 {
            self.ctx.lazy_pso("qmm_mlx_q6_small_argmax_bf16")
        } else {
            self.ctx.lazy_pso("qmm_mlx_q6_small_argmax")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(scales, 2);
        self.set_buf(biases, 3);
        self.set_buf(partial_vals, 4);
        self.set_buf(partial_idxs, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_tgs, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        self.barrier();

        let num_partials = num_tgs as u32;
        let p2 = self.ctx.lazy_pso("argmax_stage2_multi");
        self.encoder.setComputePipelineState(&p2);
        self.set_buf(partial_vals, 0);
        self.set_buf(partial_idxs, 1);
        self.set_buf(out_tokens, 2);
        self.set_bytes(&num_partials, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: seq_len, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    pub fn try_encode_qmv_lm_head_argmax(
        &self,
        x: &MetalBuffer,
        lm_head: &MetalWeightMatrix,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_byte_offset: usize,
    ) -> bool {
        if let MetalWeightMatrix::Gguf {
            weight,
            quant_type,
            out_features,
            in_features,
            ..
        } = lm_head
            && quant_type.has_fused_kernels()
        {
            self.encode_gguf_lm_head_argmax(
                x,
                weight,
                *quant_type,
                *out_features,
                *in_features,
                partial_vals,
                partial_idxs,
                out_tokens,
                out_byte_offset,
            );
            return true;
        }
        if let MetalWeightMatrix::Quantized {
            weight,
            scales,
            biases,
            bits,
            group_size,
            out_features,
            in_features,
            scale_is_bf16,
            bias_is_bf16,
            ..
        } = lm_head
            && (*bits == 4 || (*bits == 6 && in_features.is_multiple_of(16)))
            && *scale_is_bf16 == *bias_is_bf16
        {
            let params = LinearQuantParams {
                seq_len: 1,
                out_features: *out_features as u32,
                in_features: *in_features as u32,
                group_size: *group_size as u32,
                bits: *bits,
                scale_is_bf16: *scale_is_bf16,
                bias_is_bf16: *bias_is_bf16,
                has_linear_bias: 0,
            };
            let pipe = if *bits == 6 {
                if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q6_argmax_bf16")
                } else {
                    self.ctx.lazy_pso("qmv_mlx_q6_argmax")
                }
            } else {
                let use_u4_k32 = weight.offset.is_multiple_of(8)
                    && *in_features >= 768
                    && *in_features <= 1024
                    && in_features.is_multiple_of(32)
                    && *group_size == 64;
                let use_u4 = !use_u4_k32
                    && weight.offset.is_multiple_of(16)
                    && *in_features >= 768
                    && in_features.is_multiple_of(32)
                    && *group_size == 64;
                let use_hsg = !use_u4_k32
                    && !use_u4
                    && weight.offset.is_multiple_of(8)
                    && *in_features <= 1024
                    && in_features.is_multiple_of(64)
                    && *group_size == 64;
                if use_u4_k32 {
                    if *scale_is_bf16 != 0 {
                        self.ctx.lazy_pso("qmv_mlx_q4_argmax_u4_k32_bf16")
                    } else {
                        self.ctx.p_qmv_mlx_q4_argmax_u4_k32.clone()
                    }
                } else if use_u4 {
                    if *scale_is_bf16 != 0 {
                        self.ctx.lazy_pso("qmv_mlx_q4_argmax_u4_bf16")
                    } else {
                        self.ctx.p_qmv_mlx_q4_argmax_u4.clone()
                    }
                } else if use_hsg {
                    if *scale_is_bf16 != 0 {
                        self.ctx.lazy_pso("qmv_mlx_q4_argmax_hsg_u2_bf16")
                    } else {
                        self.ctx.lazy_pso("qmv_mlx_q4_argmax_hsg_u2")
                    }
                } else if *scale_is_bf16 != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_argmax_bf16")
                } else {
                    self.ctx.lazy_pso("qmv_mlx_q4_argmax")
                }
            };
            let num_tgs = 256usize;
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(x, 0);
            self.set_buf(weight, 1);
            self.set_buf(scales, 2);
            self.set_buf(biases, 3);
            self.set_buf(partial_vals, 4);
            self.set_buf(partial_idxs, 5);
            self.set_bytes(&params, 6);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: num_tgs,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128, // 4 simdgroups x 4 rows/sg = 1024 active simdgroups across 256 TGs (zero SRAM!)
                    height: 1,
                    depth: 1,
                },
            );
            self.barrier();

            let num_partials = num_tgs as u32;
            self.encoder
                .setComputePipelineState(&self.ctx.p_argmax_stage2);
            self.set_buf(partial_vals, 0);
            self.set_buf(partial_idxs, 1);
            self.set_buf_with_extra_offset(out_tokens, out_byte_offset, 2);
            self.set_bytes(&num_partials, 3);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            return true;
        }
        false
    }


    /// Tries to encode fused `out = silu(x @ W_gate^T) * (x @ W_up^T)` for `seq_len == 1`
    /// when both weights are 4-bit MLX quantized with matching group_size & scale dtype.
    /// Returns `true` if fused kernel was encoded, `false` if caller should fall back to separate ops.
    /// Fused small-batch (`seq_len = 2..=4`) Q6 SwiGLU (`silu(x @ W_gate) * (x @ W_up)`).
    pub fn try_encode_qmm_swiglu_small(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        w_gate: &MetalWeightMatrix,
        w_up: &MetalWeightMatrix,
        out: &MetalBuffer,
    ) -> bool {
        if !(2..=4).contains(&seq_len) {
            return false;
        }
        let (
            MetalWeightMatrix::Quantized {
                weight: wg, scales: sg, biases: bg, bits: 6, group_size: gs_g,
                out_features: out_g, in_features: in_g, scale_is_bf16: bf_g, bias_is_bf16: bfb_g, ..
            },
            MetalWeightMatrix::Quantized {
                weight: wu, scales: su, biases: bu, bits: 6, group_size: gs_u,
                out_features: out_u, in_features: in_u, scale_is_bf16: bf_u, bias_is_bf16: bfb_u, ..
            },
        ) = (w_gate, w_up)
        else {
            return false;
        };
        if out_g != out_u || in_g != in_u || gs_g != gs_u || bf_g != bf_u || bf_g != bfb_g || bf_u != bfb_u || !in_g.is_multiple_of(16) {
            return false;
        }
        let params = LinearQuantParams {
            seq_len: seq_len as u32,
            out_features: *out_g as u32,
            in_features: *in_g as u32,
            group_size: *gs_g as u32,
            bits: 6,
            scale_is_bf16: *bf_g,
            bias_is_bf16: *bf_g,
            has_linear_bias: 0,
        };
        let pipe = if *bf_g != 0 {
            self.ctx.lazy_pso("qmm_mlx_q6_swiglu_small_bf16")
        } else {
            self.ctx.lazy_pso("qmm_mlx_q6_swiglu_small")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(wg, 1);
        self.set_buf(sg, 2);
        self.set_buf(bg, 3);
        self.set_buf(wu, 4);
        self.set_buf(su, 5);
        self.set_buf(bu, 6);
        self.set_buf(out, 7);
        self.set_bytes(&params, 8);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: out_g.div_ceil(4), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    /// Expert-coalesced small-batch (`seq_len = 2..=8`) 6-bit MoE routed experts + shared expert add!
    /// Deduplicates `(tok, k)` routed pairs into unique active experts so every unique expert's
    /// 2.56 MB weights are read ONCE from DRAM across all tokens that selected it.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_moe_q6_small_coalesced(
        &self,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        coalesce_buf: &MetalBuffer,
        gate_w: &MetalStackedMoeWeights,
        up_w: &MetalStackedMoeWeights,
        down_w: &MetalStackedMoeWeights,
        moe_hidden: &MetalBuffer,
        down_slots: &MetalBuffer,
        shared_out: &MetalBuffer,
        shared_gate: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
    ) -> bool {
        if !(2..=8).contains(&seq_len)
            || seq_len * top_k > 64
            || gate_w.bits != 6
            || up_w.bits != 6
            || down_w.bits != 6
            || !gate_w.in_features.is_multiple_of(16)
            || !down_w.in_features.is_multiple_of(16)
            || coalesce_buf.len < 641 * 4
        {
            return false;
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let gu_params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: gate_w.out_features as u32,
            in_features: gate_w.in_features as u32,
            group_size: gate_w.group_size as u32,
        };
        let dn_params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: down_w.out_features as u32,
            in_features: down_w.in_features as u32,
            group_size: down_w.group_size as u32,
        };
        let max_uniq = seq_len * top_k;

        // 1. Coalesce active (tok, k) pairs into unique active experts (< 1 us)
        let p_coal = self.ctx.lazy_pso("moe_small_coalesce");
        self.encoder.setComputePipelineState(&p_coal);
        self.set_buf(topk_ids, 0);
        self.set_buf(coalesce_buf, 1);
        self.set_bytes(&gu_params, 2);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: 1, height: 1, depth: 1 },
        );
        self.barrier();

        // 2. Expert-coalesced Gate+Up+SwiGLU
        let p_gu = if gate_w.scale_is_bf16 {
            self.ctx.lazy_pso("moe_q6_small_gate_up_swiglu_bf16")
        } else {
            self.ctx.lazy_pso("moe_q6_small_gate_up_swiglu")
        };
        self.encoder.setComputePipelineState(&p_gu);
        self.set_buf(x, 0);
        self.set_buf(coalesce_buf, 1);
        self.set_buf(&gate_w.weight, 2);
        self.set_buf(&gate_w.scales, 3);
        self.set_buf(&gate_w.biases, 4);
        self.set_buf(&up_w.weight, 5);
        self.set_buf(&up_w.scales, 6);
        self.set_buf(&up_w.biases, 7);
        self.set_buf(moe_hidden, 8);
        self.set_bytes(&gu_params, 9);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: gate_w.out_features.div_ceil(4), height: max_uniq, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        self.barrier();

        // 3. Expert-coalesced Down -> down_slots
        let p_dn = if down_w.scale_is_bf16 {
            self.ctx.lazy_pso("moe_q6_small_down_bf16")
        } else {
            self.ctx.lazy_pso("moe_q6_small_down")
        };
        self.encoder.setComputePipelineState(&p_dn);
        self.set_buf(moe_hidden, 0);
        self.set_buf(coalesce_buf, 1);
        self.set_buf(&down_w.weight, 2);
        self.set_buf(&down_w.scales, 3);
        self.set_buf(&down_w.biases, 4);
        self.set_buf(down_slots, 5);
        self.set_bytes(&dn_params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: down_w.out_features.div_ceil(4), height: max_uniq, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        self.barrier();

        // 4. Weighted slot reduce + shared expert add -> out
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeReduceSharedParams {
            seq_len: u32,
            top_k: u32,
            dim: u32,
        }
        let rparams = MoeReduceSharedParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            dim: down_w.out_features as u32,
        };
        let p_red = self.ctx.lazy_pso("moe_reduce_add_shared");
        self.encoder.setComputePipelineState(&p_red);
        self.set_buf(down_slots, 0);
        self.set_buf(topk_weights, 1);
        self.set_buf(shared_out, 2);
        self.set_buf(shared_gate, 3);
        self.set_buf(out, 4);
        self.set_bytes(&rparams, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: down_w.out_features.div_ceil(256), height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        true
    }

    pub fn try_encode_qmv_swiglu(
        &self,
        x: &MetalBuffer,
        gate_proj: &MetalWeightMatrix,
        up_proj: &MetalWeightMatrix,
        out: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Gguf {
                weight: wg,
                quant_type: qt_g,
                out_features: out_g,
                in_features: in_g,
                ..
            },
            MetalWeightMatrix::Gguf {
                weight: wu,
                quant_type: qt_u,
                out_features: out_u,
                in_features: in_u,
                ..
            },
        ) = (gate_proj, up_proj)
            && qt_g.has_fused_kernels()
            && qt_g == qt_u
            && out_g == out_u
            && in_g == in_u
        {
            self.encode_gguf_swiglu(x, wg, wu, *qt_g, *out_g, *in_g, out);
            return true;
        }
        if let (
            MetalWeightMatrix::Quantized {
                weight: wg,
                scales: sg,
                biases: bg,
                bits: 6,
                group_size: gs_g,
                out_features: out_g,
                in_features: in_g,
                scale_is_bf16: bf_g,
                ..
            },
            MetalWeightMatrix::Quantized {
                weight: wu,
                scales: su,
                biases: bu,
                bits: 6,
                group_size: gs_u,
                out_features: out_u,
                in_features: in_u,
                scale_is_bf16: bf_u,
                ..
            },
        ) = (gate_proj, up_proj)
            && gs_g == gs_u
            && out_g == out_u
            && in_g == in_u
            && bf_g == bf_u
            && in_g.is_multiple_of(16)
        {
            let params = LinearQuantParams {
                seq_len: 1,
                out_features: *out_g as u32,
                in_features: *in_g as u32,
                group_size: *gs_g as u32,
                bits: 6,
                scale_is_bf16: *bf_g,
                bias_is_bf16: *bf_g,
                has_linear_bias: 0,
            };
            let pipe = if *bf_g != 0 {
                self.ctx.lazy_pso("qmv_mlx_q6_swiglu_bf16")
            } else {
                self.ctx.lazy_pso("qmv_mlx_q6_swiglu")
            };
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(x, 0);
            self.set_buf(wg, 1);
            self.set_buf(sg, 2);
            self.set_buf(bg, 3);
            self.set_buf(wu, 4);
            self.set_buf(su, 5);
            self.set_buf(bu, 6);
            self.set_buf(out, 7);
            self.set_bytes(&params, 8);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: out_g.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return true;
        }
        if let (
            MetalWeightMatrix::Quantized {
                weight: wg,
                scales: sg,
                biases: bg,
                bits: 4,
                group_size: gs_g,
                out_features: out_g,
                in_features: in_g,
                scale_is_bf16: bf_g,
                ..
            },
            MetalWeightMatrix::Quantized {
                weight: wu,
                scales: su,
                biases: bu,
                bits: 4,
                group_size: gs_u,
                out_features: out_u,
                in_features: in_u,
                scale_is_bf16: bf_u,
                ..
            },
        ) = (gate_proj, up_proj)
            && gs_g == gs_u
            && out_g == out_u
            && in_g == in_u
            && bf_g == bf_u
        {
            let params = LinearQuantParams {
                seq_len: 1,
                out_features: *out_g as u32,
                in_features: *in_g as u32,
                group_size: *gs_g as u32,
                bits: 4,
                scale_is_bf16: *bf_g,
                bias_is_bf16: *bf_g,
                has_linear_bias: 0,
            };
            let use_2r_u4 = wg.offset.is_multiple_of(16)
                && wu.offset.is_multiple_of(16)
                && *in_g >= 1536
                && in_g.is_multiple_of(32)
                && out_g.is_multiple_of(2)
                && *gs_g == 64;
            let use_1r_u4 = !use_2r_u4
                && wg.offset.is_multiple_of(8)
                && wu.offset.is_multiple_of(8)
                && *in_g >= 768
                && in_g.is_multiple_of(32)
                && *gs_g == 64;
            let use_hsg = !use_2r_u4
                && !use_1r_u4
                && wg.offset.is_multiple_of(8)
                && wu.offset.is_multiple_of(8)
                && *in_g <= 1024
                && in_g.is_multiple_of(64)
                && *gs_g == 64;
            let pipe = if use_2r_u4 {
                if *bf_g != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_2r_u4_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_swiglu_2r_u4.clone()
                }
            } else if use_1r_u4 {
                if *bf_g != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_1r_u4_bf16")
                } else {
                    self.ctx.p_qmv_mlx_q4_swiglu_1r_u4.clone()
                }
            } else if use_hsg {
                if *bf_g != 0 {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_hsg_u2_bf16")
                } else {
                    self.ctx.lazy_pso("qmv_mlx_q4_swiglu_hsg_u2")
                }
            } else if *bf_g != 0 {
                self.ctx.lazy_pso("qmv_mlx_q4_swiglu_bf16")
            } else {
                self.ctx.lazy_pso("qmv_mlx_q4_swiglu")
            };
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf(x, 0);
            self.set_buf(wg, 1);
            self.set_buf(sg, 2);
            self.set_buf(bg, 3);
            self.set_buf(wu, 4);
            self.set_buf(su, 5);
            self.set_buf(bu, 6);
            self.set_buf(out, 7);
            self.set_bytes(&params, 8);

            let (simds_per_tg, rows_per_tg) = if use_2r_u4 {
                (4usize, 8usize) // 2 rows/sg x 4 sg/TG 16B-aligned uint4 on 3B!
            } else if use_1r_u4 {
                (4usize, 4usize) // 1 row/sg x 4 sg/TG -> 245 GB/s on 0.5B!
            } else if use_hsg {
                (8usize, 16usize) // 8B-aligned half-sg fallback
            } else {
                (4usize, 8usize)
            };
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: out_g.div_ceil(rows_per_tg),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: simds_per_tg * 32,
                    height: 1,
                    depth: 1,
                },
            );
            return true;
        }
        false
    }

}
