use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{GgmlQuantType, MetalBuffer};
use crate::metal::params::LinearQuantParams;

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufLinearParams {
    seq_len: u32,
    out_features: u32,
    in_features: u32,
    has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DequantChunkParams {
    n_offset: u32,
    n_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufEmbedParams {
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
}

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_linear(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        out_f32: bool,
        dequant_scratch: Option<&MetalBuffer>,
    ) {
        let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);
        let params = GgufLinearParams {
            seq_len: seq_len as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            has_linear_bias: u32::from(bias.is_some()),
        };

        // Metal 4 M5 Neural Accelerator two-stage prefill: L2-chunked dequant_gguf_*_to_f16 -> gemm_f16_m4!
        #[cfg(mllm_metal4)]
        if seq_len >= 16
            && in_features.is_multiple_of(64)
            && let Some(scratch) = dequant_scratch
            && scratch.len >= 16 * 1024 * 1024
        {
            let row_bytes = in_features * 2;
            let max_rows = (scratch.len / row_bytes) & !127usize;
            let chunk_n = out_features.min(max_rows.max(64)).max(1);
            let n_strips = out_features.div_ceil(chunk_n);
            let (dq_name, blocks_per_row) = match quant_type {
                GgmlQuantType::Q8_0 => ("dequant_gguf_q8_0_to_f16", in_features / 32),
                GgmlQuantType::Q4K => ("dequant_gguf_q4_k_to_f16", in_features / 256),
                GgmlQuantType::Q6K => ("dequant_gguf_q6_k_to_f16", in_features / 256),
            };
            let dq_pipe = self.ctx.lazy_pso(dq_name);
            let lq_params = LinearQuantParams {
                seq_len: seq_len as u32,
                out_features: out_features as u32,
                in_features: in_features as u32,
                group_size: 64,
                bits: 4,
                scale_is_bf16: 0,
                bias_is_bf16: 0,
                has_linear_bias: u32::from(bias.is_some()),
            };

            for s in 0..n_strips {
                let no = s * chunk_n;
                let nl = (out_features - no).min(chunk_n);
                let cp = DequantChunkParams {
                    n_offset: no as u32,
                    n_len: nl as u32,
                };
                self.encoder.setComputePipelineState(&dq_pipe);
                self.set_buf(weight, 0);
                self.set_buf(scratch, 1);
                self.set_bytes(&params, 2);
                self.set_bytes(&cp, 3);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: blocks_per_row,
                        height: nl,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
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
                self.set_bytes(&lq_params, 4);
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

        let pso_name = match (quant_type, out_f32) {
            (GgmlQuantType::Q8_0, false) => "qmv_gguf_q8_0",
            (GgmlQuantType::Q8_0, true) => "qmv_gguf_q8_0_f32out",
            (GgmlQuantType::Q4K, false) => "qmv_gguf_q4_k",
            (GgmlQuantType::Q4K, true) => "qmv_gguf_q4_k_f32out",
            (GgmlQuantType::Q6K, false) => "qmv_gguf_q6_k",
            (GgmlQuantType::Q6K, true) => "qmv_gguf_q6_k_f32out",
        };
        let pipe = self.ctx.lazy_pso(pso_name);
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(bias_buf, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        let (rows_per_tg, tg_threads) = match quant_type {
            GgmlQuantType::Q8_0 => (8usize, 128usize),
            GgmlQuantType::Q4K | GgmlQuantType::Q6K => (4usize, 64usize),
        };
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_features.div_ceil(rows_per_tg),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: tg_threads,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_embedding_at_offset(
        &self,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &MetalBuffer,
        token_id_byte_offset: usize,
        seq_len: usize,
        out: &MetalBuffer,
    ) {
        let (pso_name, blocks_per_row) = match quant_type {
            GgmlQuantType::Q8_0 => ("embedding_gguf_q8_0", hidden_size / 32),
            GgmlQuantType::Q4K => ("embedding_gguf_q4_k", hidden_size / 256),
            GgmlQuantType::Q6K => ("embedding_gguf_q6_k", hidden_size / 256),
        };
        let pipe = self.ctx.lazy_pso(pso_name);
        let params = GgufEmbedParams {
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            vocab_size: vocab_size as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf_with_extra_offset(token_ids, token_id_byte_offset, 0);
        self.set_buf(weight, 1);
        self.set_buf(out, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: blocks_per_row,
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
}
