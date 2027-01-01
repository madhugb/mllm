use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalWeightMatrix};
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    pub fn encode_embedding(
        &self,
        table: &MetalWeightMatrix,
        token_ids: &MetalBuffer,
        seq_len: usize,
        out: &MetalBuffer,
    ) {
        self.encode_embedding_at_offset(table, token_ids, 0, seq_len, out);
    }

    pub fn encode_embedding_at_offset(
        &self,
        table: &MetalWeightMatrix,
        token_ids: &MetalBuffer,
        token_id_byte_offset: usize,
        seq_len: usize,
        out: &MetalBuffer,
    ) {
        match table {
            MetalWeightMatrix::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                in_features,
                scale_is_bf16,
                bias_is_bf16,
                ..
            } => {
                let work_x = if *bits == 6 {
                    *in_features / 16
                } else {
                    let pack_factor = 32 / (*bits as usize);
                    *in_features / pack_factor
                };
                let params = EmbedQuantParams {
                    seq_len: seq_len as u32,
                    hidden_size: *in_features as u32,
                    group_size: *group_size as u32,
                    bits: *bits,
                    scale_is_bf16: *scale_is_bf16,
                    bias_is_bf16: *bias_is_bf16,
                };
                self.encoder
                    .setComputePipelineState(&self.ctx.p_embedding_mlx_quant);
                self.set_buf_with_extra_offset(token_ids, token_id_byte_offset, 0);
                self.set_buf(weight, 1);
                self.set_buf(scales, 2);
                self.set_buf(biases, 3);
                self.set_buf(out, 4);
                self.set_bytes(&params, 5);

                let tg_x = 64usize.min(work_x.max(1));
                let grid = MTLSize {
                    width: work_x.div_ceil(tg_x),
                    height: seq_len,
                    depth: 1,
                };
                let tg = MTLSize {
                    width: tg_x,
                    height: 1,
                    depth: 1,
                };
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
            }
            MetalWeightMatrix::Dense {
                weight,
                dtype_tag,
                in_features,
                ..
            } => {
                let params = EmbedDenseParams {
                    seq_len: seq_len as u32,
                    hidden_size: *in_features as u32,
                    dtype_tag: *dtype_tag,
                };
                self.encoder
                    .setComputePipelineState(&self.ctx.lazy_pso("embedding_dense"));
                self.set_buf_with_extra_offset(token_ids, token_id_byte_offset, 0);
                self.set_buf(weight, 1);
                self.set_buf(out, 2);
                self.set_bytes(&params, 3);

                let tg_x = 128usize.min((*in_features).max(1));
                let grid = MTLSize {
                    width: in_features.div_ceil(tg_x),
                    height: seq_len,
                    depth: 1,
                };
                let tg = MTLSize {
                    width: tg_x,
                    height: 1,
                    depth: 1,
                };
                self.encoder
                    .dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
            }
            MetalWeightMatrix::Gguf {
                weight,
                quant_type,
                out_features,
                in_features,
                ..
            } => {
                self.encode_gguf_embedding_at_offset(
                    weight,
                    *quant_type,
                    *out_features,
                    *in_features,
                    token_ids,
                    token_id_byte_offset,
                    seq_len,
                    out,
                );
            }
        }
    }

    pub fn encode_rms_norm(
        &self,
        x: &MetalBuffer,
        x_extra_byte_offset: usize,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let params = RmsNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder.setComputePipelineState(&self.ctx.p_rms_norm);
        self.set_buf_with_extra_offset(x, x_extra_byte_offset, 0);
        self.set_buf(weight, 1);
        self.set_buf(out, 2);
        self.set_bytes(&params, 3);

        let tg_size = 128usize;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_size,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_rms_norm_residual(
        &self,
        hidden: &MetalBuffer,
        residual: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let params = RmsNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.p_rms_norm_residual);
        self.set_buf(hidden, 0);
        self.set_buf(residual, 1);
        self.set_buf(weight, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);

        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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

    pub fn encode_rms_norm_inplace(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let params = RmsNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("rms_norm_inplace"));
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_bytes(&params, 2);

        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_add_inplace(&self, dst: &MetalBuffer, src: &MetalBuffer, count: usize) {
        let count_u32 = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.p_add_inplace);
        self.set_buf(dst, 0);
        self.set_buf(src, 1);
        self.set_bytes(&count_u32, 2);

        let tg = 256usize;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: count.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_rope_inplace(
        &self,
        x: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
    ) {
        let params = RopeParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: 0,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("rope_inplace"));
        self.set_buf(x, 0);
        self.set_buf(inv_freq, 1);
        self.set_bytes(&params, 2);

        let half = head_dim / 2;
        let tg_x = half.min(64);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half.div_ceil(tg_x),
                height: n_heads,
                depth: seq_len,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_k_and_kv_write(
        &self,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
    ) {
        let params = RopeParams {
            n_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("rope_k_and_kv_write"));
        self.set_buf(k_in, 0);
        self.set_buf(v_in, 1);
        self.set_buf(k_cache, 2);
        self.set_buf(v_cache, 3);
        self.set_buf(inv_freq, 4);
        self.set_bytes(&params, 5);

        let half = head_dim / 2;
        let tg_x = half.min(64);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half.div_ceil(tg_x),
                height: n_kv_heads,
                depth: seq_len,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_qk_and_kv_write(
        &self,
        q_io: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FusedRopeQkParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
        }
        let params = FusedRopeQkParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.p_rope_qk_and_kv_write);
        self.set_buf(q_io, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(k_cache, 3);
        self.set_buf(v_cache, 4);
        self.set_buf(inv_freq, 5);
        self.set_bytes(&params, 6);

        let half = head_dim / 2;
        let tg_x = half.min(64);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half.div_ceil(tg_x),
                height: n_heads + n_kv_heads,
                depth: seq_len,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_qk_norm_rope_kv_write_d128(
        &self,
        q_io: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FusedQkNormRopeParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
            eps: f32,
        }
        let params = FusedQkNormRopeParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: 128,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
            eps,
        };
        let pipe = self.ctx.lazy_pso("qk_norm_rope_kv_write_d128");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q_io, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(q_norm_w, 3);
        self.set_buf(k_norm_w, 4);
        self.set_buf(k_cache, 5);
        self.set_buf(v_cache, 6);
        self.set_buf(inv_freq, 7);
        self.set_bytes(&params, 8);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads + n_kv_heads,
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


    pub fn encode_swiglu_inplace(&self, gate: &MetalBuffer, up: &MetalBuffer, count: usize) {
        let count_u32 = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.p_swiglu_inplace);
        self.set_buf(gate, 0);
        self.set_buf(up, 1);
        self.set_bytes(&count_u32, 2);

        let tg = 256usize;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: count.div_ceil(tg * 4),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }


    pub fn encode_argmax(
        &self,
        logits: &MetalBuffer,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_token: &MetalBuffer,
        vocab_size: usize,
    ) {
        self.encode_argmax_at_offset(logits, partial_vals, partial_idxs, out_token, 0, 1, vocab_size);
    }

    pub fn encode_argmax_batched(
        &self,
        logits: &MetalBuffer,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        rows: usize,
        vocab_size: usize,
    ) {
        self.encode_argmax_at_offset(logits, partial_vals, partial_idxs, out_tokens, 0, rows, vocab_size);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_argmax_at_offset(
        &self,
        logits: &MetalBuffer,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_byte_offset: usize,
        rows: usize,
        vocab_size: usize,
    ) {
        let num_tgs = 256usize;
        let vocab_u32 = vocab_size as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("argmax_stage1"));
        self.set_buf(logits, 0);
        self.set_buf(partial_vals, 1);
        self.set_buf(partial_idxs, 2);
        self.set_bytes(&vocab_u32, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_tgs,
                height: rows,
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
                height: rows,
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
