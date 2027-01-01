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
                GgmlQuantType::Q4_0 => ("dequant_gguf_q4_0_to_f16", in_features / 32),
                GgmlQuantType::Q8_0 => ("dequant_gguf_q8_0_to_f16", in_features / 32),
                GgmlQuantType::Q2K => ("dequant_gguf_q2_k_to_f16", in_features / 256),
                GgmlQuantType::Q3K => ("dequant_gguf_q3_k_to_f16", in_features / 256),
                GgmlQuantType::Q4K => ("dequant_gguf_q4_k_to_f16", in_features / 256),
                GgmlQuantType::Q5K => ("dequant_gguf_q5_k_to_f16", in_features / 256),
                GgmlQuantType::Q6K => ("dequant_gguf_q6_k_to_f16", in_features / 256),
                GgmlQuantType::IQ4NL => ("dequant_gguf_iq4_nl_to_f16", in_features / 32),
                GgmlQuantType::IQ4XS => ("dequant_gguf_iq4_xs_to_f16", in_features / 256),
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

        // Weight-sharing batched GGUF decode (seq_len = 2..=4): reads Q4_K / Q6_K weights ONCE!
        if (2..=4).contains(&seq_len)
            && matches!(quant_type, GgmlQuantType::Q4K | GgmlQuantType::Q6K)
        {
            let gp = self.ctx.gguf_paged();
            let pipe = match (quant_type, out_f32) {
                (GgmlQuantType::Q4K, false) => &gp.p_qmv_gguf_q4_k_batched,
                (GgmlQuantType::Q4K, true) => &gp.p_qmv_gguf_q4_k_batched_f32out,
                (GgmlQuantType::Q6K, false) => &gp.p_qmv_gguf_q6_k_batched,
                (GgmlQuantType::Q6K, true) => &gp.p_qmv_gguf_q6_k_batched_f32out,
                _ => unreachable!(),
            };
            let simds_per_tg = if out_features >= 1024 { 8usize } else { 4usize };
            self.encoder.setComputePipelineState(pipe);
            self.set_buf(x, 0);
            self.set_buf(weight, 1);
            self.set_buf(bias_buf, 2);
            self.set_buf(out, 3);
            self.set_bytes(&params, 4);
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
            return;
        }

        let lazy_pipe;
        let pipe = match (quant_type, out_f32) {
            (GgmlQuantType::Q8_0, false) => &self.ctx.gguf_paged().p_qmv_gguf_q8_0,
            (GgmlQuantType::Q8_0, true) => &self.ctx.gguf_paged().p_qmv_gguf_q8_0_f32out,
            (GgmlQuantType::Q4K, false) => &self.ctx.gguf_paged().p_qmv_gguf_q4_k,
            (GgmlQuantType::Q4K, true) => &self.ctx.gguf_paged().p_qmv_gguf_q4_k_f32out,
            (GgmlQuantType::Q6K, false) => &self.ctx.gguf_paged().p_qmv_gguf_q6_k,
            (GgmlQuantType::Q6K, true) => &self.ctx.gguf_paged().p_qmv_gguf_q6_k_f32out,
            (qt, f32o) => {
                let name = match (qt, f32o) {
                    (GgmlQuantType::Q4_0, false) => "qmv_gguf_q4_0",
                    (GgmlQuantType::Q4_0, true) => "qmv_gguf_q4_0_f32out",
                    (GgmlQuantType::Q2K, false) => "qmv_gguf_q2_k",
                    (GgmlQuantType::Q2K, true) => "qmv_gguf_q2_k_f32out",
                    (GgmlQuantType::Q3K, false) => "qmv_gguf_q3_k",
                    (GgmlQuantType::Q3K, true) => "qmv_gguf_q3_k_f32out",
                    (GgmlQuantType::Q5K, false) => "qmv_gguf_q5_k",
                    (GgmlQuantType::Q5K, true) => "qmv_gguf_q5_k_f32out",
                    (GgmlQuantType::IQ4NL, false) => "qmv_gguf_iq4_nl",
                    (GgmlQuantType::IQ4NL, true) => "qmv_gguf_iq4_nl_f32out",
                    (GgmlQuantType::IQ4XS, false) => "qmv_gguf_iq4_xs",
                    (GgmlQuantType::IQ4XS, true) => "qmv_gguf_iq4_xs_f32out",
                    _ => unreachable!(),
                };
                lazy_pipe = self.ctx.lazy_pso(name);
                &lazy_pipe
            }
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(bias_buf, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        let simds_per_tg = match quant_type {
            GgmlQuantType::Q4K | GgmlQuantType::Q6K if in_features > out_features => 8usize,
            _ => 4usize,
        };
        let rows_per_tg = simds_per_tg * 2;
        let tg_threads = simds_per_tg * 32;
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
            GgmlQuantType::Q4_0 => ("embedding_gguf_q4_0", hidden_size / 32),
            GgmlQuantType::Q8_0 => ("embedding_gguf_q8_0", hidden_size / 32),
            GgmlQuantType::Q2K => ("embedding_gguf_q2_k", hidden_size / 256),
            GgmlQuantType::Q3K => ("embedding_gguf_q3_k", hidden_size / 256),
            GgmlQuantType::Q4K => ("embedding_gguf_q4_k", hidden_size / 256),
            GgmlQuantType::Q5K => ("embedding_gguf_q5_k", hidden_size / 256),
            GgmlQuantType::Q6K => ("embedding_gguf_q6_k", hidden_size / 256),
            GgmlQuantType::IQ4NL => ("embedding_gguf_iq4_nl", hidden_size / 32),
            GgmlQuantType::IQ4XS => ("embedding_gguf_iq4_xs", hidden_size / 256),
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_linear_residual_add(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
        bias: Option<&MetalBuffer>,
        hidden: &MetalBuffer,
    ) {
        let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);
        let params = GgufLinearParams {
            seq_len: 1,
            out_features: out_features as u32,
            in_features: in_features as u32,
            has_linear_bias: u32::from(bias.is_some()) | 2u32, // bit 1 = in-place residual add
        };
        let lazy_pipe;
        let pipe = match quant_type {
            GgmlQuantType::Q8_0 => &self.ctx.gguf_paged().p_qmv_gguf_q8_0,
            GgmlQuantType::Q4K => &self.ctx.gguf_paged().p_qmv_gguf_q4_k,
            GgmlQuantType::Q6K => &self.ctx.gguf_paged().p_qmv_gguf_q6_k,
            qt => {
                let name = match qt {
                    GgmlQuantType::Q4_0 => "qmv_gguf_q4_0",
                    GgmlQuantType::Q2K => "qmv_gguf_q2_k",
                    GgmlQuantType::Q3K => "qmv_gguf_q3_k",
                    GgmlQuantType::Q5K => "qmv_gguf_q5_k",
                    GgmlQuantType::IQ4NL => "qmv_gguf_iq4_nl",
                    GgmlQuantType::IQ4XS => "qmv_gguf_iq4_xs",
                    _ => unreachable!(),
                };
                lazy_pipe = self.ctx.lazy_pso(name);
                &lazy_pipe
            }
        };
        let simds_per_tg = match quant_type {
            GgmlQuantType::Q4K | GgmlQuantType::Q6K if in_features > out_features => 8usize,
            _ => 4usize,
        };
        let rows_per_tg = simds_per_tg * 2;
        let tg_threads = simds_per_tg * 32;
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(bias_buf, 2);
        self.set_buf(hidden, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_features.div_ceil(rows_per_tg),
                height: 1,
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
    pub fn encode_gguf_qkv(
        &self,
        x: &MetalBuffer,
        wq: &MetalBuffer,
        q_type: GgmlQuantType,
        q_out: usize,
        q_bias: Option<&MetalBuffer>,
        wk: &MetalBuffer,
        k_type: GgmlQuantType,
        k_out: usize,
        k_bias: Option<&MetalBuffer>,
        wv: &MetalBuffer,
        v_type: GgmlQuantType,
        v_out: usize,
        v_bias: Option<&MetalBuffer>,
        in_features: usize,
        out_q: &MetalBuffer,
        out_k: &MetalBuffer,
        out_v: &MetalBuffer,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GgufQkvParams {
            q_out: u32,
            k_out: u32,
            v_out: u32,
            in_features: u32,
            q_type: u32,
            k_type: u32,
            v_type: u32,
            bias_mask: u32,
        }
        let qcode = |qt: GgmlQuantType| match qt {
            GgmlQuantType::Q8_0 => 0u32,
            GgmlQuantType::Q4K => 1u32,
            GgmlQuantType::Q6K => 2u32,
            _ => unreachable!("encode_gguf_qkv only called for core fused quant types"),
        };
        let params = GgufQkvParams {
            q_out: q_out as u32,
            k_out: k_out as u32,
            v_out: v_out as u32,
            in_features: in_features as u32,
            q_type: qcode(q_type),
            k_type: qcode(k_type),
            v_type: qcode(v_type),
            bias_mask: u32::from(q_bias.is_some())
                | (u32::from(k_bias.is_some()) << 1)
                | (u32::from(v_bias.is_some()) << 2),
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gguf_paged().p_qmv_gguf_qkv);
        self.set_buf(x, 0);
        self.set_buf(wq, 1);
        self.set_buf(q_bias.unwrap_or(&self.ctx.dummy_buf), 2);
        self.set_buf(wk, 3);
        self.set_buf(k_bias.unwrap_or(&self.ctx.dummy_buf), 4);
        self.set_buf(wv, 5);
        self.set_buf(v_bias.unwrap_or(&self.ctx.dummy_buf), 6);
        self.set_buf(out_q, 7);
        self.set_buf(out_k, 8);
        self.set_buf(out_v, 9);
        self.set_bytes(&params, 10);
        let total_rows = q_out + k_out + v_out;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: total_rows.div_ceil(8),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_swiglu(
        &self,
        x: &MetalBuffer,
        w_gate: &MetalBuffer,
        w_up: &MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
        out: &MetalBuffer,
    ) {
        let gp = self.ctx.gguf_paged();
        let pipe = match quant_type {
            GgmlQuantType::Q8_0 => &gp.p_qmv_gguf_q8_0_swiglu,
            GgmlQuantType::Q4K => &gp.p_qmv_gguf_q4_k_swiglu,
            GgmlQuantType::Q6K => &gp.p_qmv_gguf_q6_k_swiglu,
            _ => unreachable!("encode_gguf_swiglu only called for core fused quant types"),
        };
        let params = GgufLinearParams {
            seq_len: 1,
            out_features: out_features as u32,
            in_features: in_features as u32,
            has_linear_bias: 0,
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(w_gate, 1);
        self.set_buf(w_up, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_features.div_ceil(8),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_lm_head_argmax(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_byte_offset: usize,
    ) {
        let gp = self.ctx.gguf_paged();
        let pipe = match quant_type {
            GgmlQuantType::Q8_0 => &gp.p_qmv_gguf_q8_0_argmax,
            GgmlQuantType::Q4K => &gp.p_qmv_gguf_q4_k_argmax,
            GgmlQuantType::Q6K => &gp.p_qmv_gguf_q6_k_argmax,
            _ => unreachable!("encode_gguf_lm_head_argmax only called for core fused quant types"),
        };
        let params = GgufLinearParams {
            seq_len: 1,
            out_features: out_features as u32,
            in_features: in_features as u32,
            has_linear_bias: 0,
        };
        let num_tgs = 256usize;
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(partial_vals, 2);
        self.set_buf(partial_idxs, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_tgs,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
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
    }
}
