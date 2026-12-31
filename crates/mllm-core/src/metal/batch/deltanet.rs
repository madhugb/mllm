use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalWeightMatrix};
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    // ------------------------------------------------------------------------
    // Qwen 3.5 Hybrid & Vision Tower Encoders
    // ------------------------------------------------------------------------

    pub fn encode_split_q_and_gate(
        &self,
        q_and_gate: &MetalBuffer,
        q_out: &MetalBuffer,
        gate_out: &MetalBuffer,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SplitQGateParams {
            seq_len: u32,
            n_heads: u32,
            head_dim: u32,
        }
        let params = SplitQGateParams {
            seq_len: seq_len as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_split_q_and_gate);
        self.set_buf(q_and_gate, 0);
        self.set_buf(q_out, 1);
        self.set_buf(gate_out, 2);
        self.set_bytes(&params, 3);
        let tg_x = head_dim.min(64);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim.div_ceil(tg_x),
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

    pub fn encode_mul_sigmoid_inplace(&self, x: &MetalBuffer, gate: &MetalBuffer, count: usize) {
        let count_u32 = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_mul_sigmoid_inplace);
        self.set_buf(x, 0);
        self.set_buf(gate, 1);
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mrope_partial_inplace(
        &self,
        x: &MetalBuffer,
        position_ids: &MetalBuffer,
        selector: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        seq_len: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MRopeParams {
            n_heads: u32,
            head_dim: u32,
            rotary_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
        }
        let params = MRopeParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: 0,
            seq_len: seq_len as u32,
            max_seq_len: 0,
        };
        let half_rot = rotary_dim / 2;
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_mrope_partial_inplace);
        self.set_buf(x, 0);
        self.set_buf(position_ids, 1);
        self.set_buf(selector, 2);
        self.set_buf(inv_freq, 3);
        self.set_bytes(&params, 4);
        let tg_x = half_rot.min(64).max(1);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half_rot.div_ceil(tg_x),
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
    pub fn encode_mrope_k_and_kv_write(
        &self,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        position_ids: &MetalBuffer,
        selector: &MetalBuffer,
        inv_freq: &MetalBuffer,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MRopeParams {
            n_heads: u32,
            head_dim: u32,
            rotary_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
        }
        let params = MRopeParams {
            n_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_mrope_k_and_kv_write);
        self.set_buf(k_in, 0);
        self.set_buf(v_in, 1);
        self.set_buf(k_cache, 2);
        self.set_buf(v_cache, 3);
        self.set_buf(position_ids, 4);
        self.set_buf(selector, 5);
        self.set_buf(inv_freq, 6);
        self.set_bytes(&params, 7);
        let tg_x = head_dim.min(64).max(1);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim.div_ceil(tg_x),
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
    pub fn encode_q_split_norm_mrope(
        &self,
        q_and_gate: &MetalBuffer,
        q_norm: &MetalBuffer,
        position_ids: &MetalBuffer,
        pos_byte_offset: usize,
        selector: &MetalBuffer,
        inv_freq: &MetalBuffer,
        q_out: &MetalBuffer,
        gate_out: &MetalBuffer,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        seq_len: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FusedMRopeNormParams {
            n_heads: u32,
            head_dim: u32,
            rotary_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
            eps: f32,
        }
        let params = FusedMRopeNormParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: 0,
            seq_len: seq_len as u32,
            max_seq_len: 0,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_q_split_norm_mrope);
        self.set_buf(q_and_gate, 0);
        self.set_buf(q_norm, 1);
        self.set_buf_with_extra_offset(position_ids, pos_byte_offset, 2);
        self.set_buf(selector, 3);
        self.set_buf(inv_freq, 4);
        self.set_buf(q_out, 5);
        self.set_buf(gate_out, 6);
        self.set_bytes(&params, 7);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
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
    pub fn encode_k_norm_mrope_kv_write(
        &self,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_norm: &MetalBuffer,
        position_ids: &MetalBuffer,
        pos_byte_offset: usize,
        selector: &MetalBuffer,
        inv_freq: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FusedMRopeNormParams {
            n_heads: u32,
            head_dim: u32,
            rotary_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
            eps: f32,
        }
        let params = FusedMRopeNormParams {
            n_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_k_norm_mrope_kv_write);
        self.set_buf(k_in, 0);
        self.set_buf(v_in, 1);
        self.set_buf(k_norm, 2);
        self.set_buf_with_extra_offset(position_ids, pos_byte_offset, 3);
        self.set_buf(selector, 4);
        self.set_buf(inv_freq, 5);
        self.set_buf(k_cache, 6);
        self.set_buf(v_cache, 7);
        self.set_bytes(&params, 8);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_kv_heads,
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
    pub fn encode_causal_conv1d_silu_split(
        &self,
        qkv_in: &MetalBuffer,
        conv_state: &MetalBuffer,
        conv_weight: &MetalBuffer,
        q_out: &MetalBuffer,
        k_out: &MetalBuffer,
        v_out: &MetalBuffer,
        seq_len: usize,
        conv_dim: usize,
        key_dim: usize,
        value_dim: usize,
        kernel_size: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Conv1dSplitParams {
            seq_len: u32,
            conv_dim: u32,
            key_dim: u32,
            value_dim: u32,
            kernel_size: u32,
        }
        let params = Conv1dSplitParams {
            seq_len: seq_len as u32,
            conv_dim: conv_dim as u32,
            key_dim: key_dim as u32,
            value_dim: value_dim as u32,
            kernel_size: kernel_size as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_causal_conv1d_silu_split);
        self.set_buf(qkv_in, 0);
        self.set_buf(conv_state, 1);
        self.set_buf(conv_weight, 2);
        self.set_buf(q_out, 3);
        self.set_buf(k_out, 4);
        self.set_buf(v_out, 5);
        self.set_bytes(&params, 6);
        let tg = 256usize;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: conv_dim.div_ceil(tg),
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_causal_conv1d_silu_split_snap(
        &self,
        qkv_in: &MetalBuffer,
        conv_state: &MetalBuffer,
        conv_weight: &MetalBuffer,
        q_out: &MetalBuffer,
        k_out: &MetalBuffer,
        v_out: &MetalBuffer,
        snap_out: &MetalBuffer,
        seq_len: usize,
        conv_dim: usize,
        key_dim: usize,
        value_dim: usize,
        kernel_size: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Conv1dSplitParams {
            seq_len: u32,
            conv_dim: u32,
            key_dim: u32,
            value_dim: u32,
            kernel_size: u32,
        }
        let params = Conv1dSplitParams {
            seq_len: seq_len as u32,
            conv_dim: conv_dim as u32,
            key_dim: key_dim as u32,
            value_dim: value_dim as u32,
            kernel_size: kernel_size as u32,
        };
        let pipe = self.ctx.lazy_pso("causal_conv1d_silu_split_snap");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(qkv_in, 0);
        self.set_buf(conv_state, 1);
        self.set_buf(conv_weight, 2);
        self.set_buf(q_out, 3);
        self.set_buf(k_out, 4);
        self.set_buf(v_out, 5);
        self.set_buf(snap_out, 6);
        self.set_bytes(&params, 7);
        let tg = 256usize;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: conv_dim.div_ceil(tg), height: 1, depth: 1 },
            MTLSize { width: tg, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_recurrence_snap(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        a_in: &MetalBuffer,
        b_in: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        state_io: &MetalBuffer,
        y_out: &MetalBuffer,
        snap_out: &MetalBuffer,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DeltaNetParams {
            seq_len: u32,
            num_k_heads: u32,
            num_v_heads: u32,
            head_k_dim: u32,
            head_v_dim: u32,
        }
        let params = DeltaNetParams {
            seq_len: seq_len as u32,
            num_k_heads: num_k_heads as u32,
            num_v_heads: num_v_heads as u32,
            head_k_dim: head_k_dim as u32,
            head_v_dim: head_v_dim as u32,
        };
        let pipe = self.ctx.lazy_pso("gated_delta_recurrence_packed_snap");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q, 0);
        self.set_buf(k, 1);
        self.set_buf(v, 2);
        self.set_buf(a_in, 3);
        self.set_buf(b_in, 4);
        self.set_buf(a_log, 5);
        self.set_buf(dt_bias, 6);
        self.set_buf(state_io, 7);
        self.set_buf(y_out, 8);
        self.set_buf(snap_out, 9);
        self.set_bytes(&params, 10);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: head_v_dim.div_ceil(32), depth: num_v_heads },
            MTLSize { width: 32, height: 4, depth: 1 },
        );
    }

    pub fn encode_l2_norm_qk_deltanet(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        seq_len: usize,
        num_k_heads: usize,
        head_k_dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct L2NormQkParams {
            seq_len: u32,
            num_k_heads: u32,
            head_k_dim: u32,
            q_scale: f32,
        }
        let params = L2NormQkParams {
            seq_len: seq_len as u32,
            num_k_heads: num_k_heads as u32,
            head_k_dim: head_k_dim as u32,
            q_scale: 1.0f32 / (head_k_dim as f32).sqrt(),
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_l2_norm_qk_deltanet);
        self.set_buf(q, 0);
        self.set_buf(k, 1);
        self.set_bytes(&params, 2);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_k_heads,
                height: seq_len,
                depth: 2,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Fused decode-only (`seq_len == 1`, `Dk == 128`, `Dv == 128`) Qwen 3.5 Gated DeltaNet:
    /// L2Norm(Q,K) + float4 State Recurrence + RMSNorm(Y)*SiLU(Z) in ONE dispatch!
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_decode_fused(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        z_in: &MetalBuffer,
        a_in: &MetalBuffer,
        b_in: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        norm_w: &MetalBuffer,
        state_io: &MetalBuffer,
        out: &MetalBuffer,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DeltaNetFusedParams {
            num_k_heads: u32,
            num_v_heads: u32,
            q_scale: f32,
            eps: f32,
        }
        let params = DeltaNetFusedParams {
            num_k_heads: num_k_heads as u32,
            num_v_heads: num_v_heads as u32,
            q_scale: 1.0f32 / (head_k_dim as f32).sqrt(),
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_gated_delta_decode_fused);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(z_in, 3);
        self.set_buf(a_in, 4);
        self.set_buf(b_in, 5);
        self.set_buf(a_log, 6);
        self.set_buf(dt_bias, 7);
        self.set_buf(norm_w, 8);
        self.set_buf(state_io, 9);
        self.set_buf(out, 10);
        self.set_bytes(&params, 11);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_v_heads, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// 3-Stage Metal 4 Chunked WY Gated DeltaNet Prefill (`C = 32`, `Dk = 128`, `Dv = 128`).
    /// Returns `true` if encoded on Metal 4 Tensor Cores; caller falls back to `encode_gated_delta_recurrence` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_gated_delta_recurrence_wy(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        a_in: &MetalBuffer,
        b_in: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        state_io: &MetalBuffer,
        y_out: &MetalBuffer,
        wy_u: &MetalBuffer,
        wy_w: &MetalBuffer,
        wy_g: &MetalBuffer,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> bool {
        #[cfg(mllm_metal4)]
        if seq_len >= 64 && head_k_dim == 128 && head_v_dim == 128 {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct DeltaNetParams {
                seq_len: u32,
                num_k_heads: u32,
                num_v_heads: u32,
                head_k_dim: u32,
                head_v_dim: u32,
            }
            let params = DeltaNetParams {
                seq_len: seq_len as u32,
                num_k_heads: num_k_heads as u32,
                num_v_heads: num_v_heads as u32,
                head_k_dim: head_k_dim as u32,
                head_v_dim: head_v_dim as u32,
            };
            let n_chunks = seq_len.div_ceil(32);

            // Stage 1: parallel WY prep across all (N_chunks, Hv)
            let p1 = self.ctx.lazy_pso("gated_delta_wy_prep_m4");
            self.encoder.setComputePipelineState(&p1);
            self.set_buf(k, 0);
            self.set_buf(v, 1);
            self.set_buf(a_in, 2);
            self.set_buf(b_in, 3);
            self.set_buf(a_log, 4);
            self.set_buf(dt_bias, 5);
            self.set_buf(wy_u, 6);
            self.set_buf(wy_w, 7);
            self.set_buf(wy_g, 8);
            self.set_bytes(&params, 9);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: n_chunks, height: num_v_heads, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            self.barrier();

            // Stage 2: inter-chunk recurrence (32x fewer steps, FP32 state in cooperative tensor registers!)
            let p2 = self.ctx.lazy_pso("gated_delta_wy_state_m4");
            self.encoder.setComputePipelineState(&p2);
            self.set_buf(q, 0);
            self.set_buf(k, 1);
            self.set_buf(wy_u, 2);
            self.set_buf(wy_w, 3);
            self.set_buf(wy_g, 4);
            self.set_buf(state_io, 5);
            self.set_buf(y_out, 6);
            self.set_bytes(&params, 7);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: head_v_dim / 32, height: num_v_heads, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            self.barrier();

            // Stage 3: parallel intra-chunk causal matmul2d across all (N_chunks, Hv)
            let p3 = self.ctx.lazy_pso("gated_delta_wy_intra_m4");
            self.encoder.setComputePipelineState(&p3);
            self.set_buf(q, 0);
            self.set_buf(k, 1);
            self.set_buf(wy_u, 2);
            self.set_buf(wy_g, 3);
            self.set_buf(y_out, 4);
            self.set_bytes(&params, 5);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: n_chunks, height: num_v_heads, depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return true;
        }
        let _ = (q, k, v, a_in, b_in, a_log, dt_bias, state_io, y_out, wy_u, wy_w, wy_g, seq_len, num_k_heads, num_v_heads, head_k_dim, head_v_dim);
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_recurrence(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        a_in: &MetalBuffer,
        b_in: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        state_io: &MetalBuffer,
        y_out: &MetalBuffer,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DeltaNetParams {
            seq_len: u32,
            num_k_heads: u32,
            num_v_heads: u32,
            head_k_dim: u32,
            head_v_dim: u32,
        }
        let params = DeltaNetParams {
            seq_len: seq_len as u32,
            num_k_heads: num_k_heads as u32,
            num_v_heads: num_v_heads as u32,
            head_k_dim: head_k_dim as u32,
            head_v_dim: head_v_dim as u32,
        };
        if seq_len > 1 && head_k_dim == 128 && head_v_dim.is_multiple_of(8) {
            self.encoder
                .setComputePipelineState(&self.ctx.q35().p_gated_delta_recurrence_packed);
            self.set_buf(q, 0);
            self.set_buf(k, 1);
            self.set_buf(v, 2);
            self.set_buf(a_in, 3);
            self.set_buf(b_in, 4);
            self.set_buf(a_log, 5);
            self.set_buf(dt_bias, 6);
            self.set_buf(state_io, 7);
            self.set_buf(y_out, 8);
            self.set_bytes(&params, 9);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: head_v_dim.div_ceil(32),
                    depth: num_v_heads,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
        } else {
            self.encoder
                .setComputePipelineState(&self.ctx.q35().p_gated_delta_recurrence);
            self.set_buf(q, 0);
            self.set_buf(k, 1);
            self.set_buf(v, 2);
            self.set_buf(a_in, 3);
            self.set_buf(b_in, 4);
            self.set_buf(a_log, 5);
            self.set_buf(dt_bias, 6);
            self.set_buf(state_io, 7);
            self.set_buf(y_out, 8);
            self.set_bytes(&params, 9);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: 1,
                    height: head_v_dim.div_ceil(4),
                    depth: num_v_heads,
                },
                MTLSize {
                    width: 32,
                    height: 4,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rms_norm_gated_silu(
        &self,
        x: &MetalBuffer,
        z: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GatedRmsNormParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            eps: f32,
        }
        let params = GatedRmsNormParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_rms_norm_gated_silu);
        self.set_buf(x, 0);
        self.set_buf(z, 1);
        self.set_buf(weight, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_heads,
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


    // ------------------------------------------------------------------------
    // Qwen 4 (qwen4_moe) kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gated_delta_decode_fused_sigmoid(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        z_in: &MetalBuffer,
        a_in: &MetalBuffer,
        b_in: &MetalBuffer,
        a_log: &MetalBuffer,
        dt_bias: &MetalBuffer,
        norm_w: &MetalBuffer,
        state_io: &MetalBuffer,
        out: &MetalBuffer,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DeltaNetFusedParams {
            num_k_heads: u32,
            num_v_heads: u32,
            q_scale: f32,
            eps: f32,
        }
        let params = DeltaNetFusedParams {
            num_k_heads: num_k_heads as u32,
            num_v_heads: num_v_heads as u32,
            q_scale: (head_k_dim as f32).sqrt().recip(),
            eps,
        };
        let pipe = self.ctx.lazy_pso("gated_delta_decode_fused_sigmoid");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(z_in, 3);
        self.set_buf(a_in, 4);
        self.set_buf(b_in, 5);
        self.set_buf(a_log, 6);
        self.set_buf(dt_bias, 7);
        self.set_buf(norm_w, 8);
        self.set_buf(state_io, 9);
        self.set_buf(out, 10);
        self.set_bytes(&params, 11);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_v_heads, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_rms_norm_gated_sigmoid(
        &self,
        x: &MetalBuffer,
        z: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GatedRmsNormParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            eps: f32,
        }
        let params = GatedRmsNormParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            eps,
        };
        let pipe = self.ctx.lazy_pso("rms_norm_gated_sigmoid");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(z, 1);
        self.set_buf(weight, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: num_heads, height: seq_len, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    pub fn encode_q4_tile_streams(
        &self,
        x: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps: 0.0,
        };
        let pipe = self.ctx.lazy_pso("q4_tile_streams");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(out, 1);
        self.set_bytes(&params, 2);
        let hc_dim = hc * d;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc_dim.div_ceil(256), height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_group_rms_norm(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        eps: f32,
    ) {
        self.encode_q4_group_rms_norm_at_offset(x, 0, weight, out, seq_len, hc, d, eps);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_group_rms_norm_at_offset(
        &self,
        x: &MetalBuffer,
        x_byte_offset: usize,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps,
        };
        let pipe = self.ctx.lazy_pso("q4_group_rms_norm");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf_with_extra_offset(x, x_byte_offset, 0);
        self.set_buf(weight, 1);
        self.set_buf(out, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc, height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_hc_silu_div_and_inject(
        &self,
        down: &MetalBuffer,
        w_mid: &MetalBuffer,
        inject: &MetalBuffer,
        seq_len: usize,
        lowrank: usize,
        hc: usize,
        has_combine: bool,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4HcSplitParams {
            seq_len: u32,
            lowrank: u32,
            hc: u32,
            has_combine: u32,
        }
        let params = Q4HcSplitParams {
            seq_len: seq_len as u32,
            lowrank: lowrank as u32,
            hc: hc as u32,
            has_combine: u32::from(has_combine),
        };
        let pipe = self.ctx.lazy_pso("q4_hc_silu_div_and_inject");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(down, 0);
        self.set_buf(w_mid, 1);
        self.set_buf(inject, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: seq_len, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_hc_sigmoid_mix_mean(
        &self,
        w_up: &MetalBuffer,
        normed: &MetalBuffer,
        mixed: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps: 0.0,
        };
        let pipe = self.ctx.lazy_pso("q4_hc_sigmoid_mix_mean");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(w_up, 0);
        self.set_buf(normed, 1);
        self.set_buf(mixed, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: d.div_ceil(256), height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_q4_hc_up_sigmoid_mix_q6(
        &self,
        w_mid: &MetalBuffer,
        normed: &MetalBuffer,
        up_w: &MetalWeightMatrix,
        mixed: &MetalBuffer,
        hc: usize,
        d: usize,
        lowrank: usize,
    ) -> bool {
        if lowrank != 256 {
            return false;
        }
        let MetalWeightMatrix::Quantized {
            weight,
            scales,
            biases,
            in_features,
            out_features,
            bits,
            group_size,
            scale_is_bf16,
            bias_is_bf16,
            ..
        } = up_w
        else {
            return false;
        };
        if *bits != 6 || *in_features != 256 || *out_features != hc * d || *scale_is_bf16 != *bias_is_bf16 {
            return false;
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4HcUpMixParams {
            d: u32,
            hc: u32,
            lowrank: u32,
            group_size: u32,
        }
        let params = Q4HcUpMixParams {
            d: d as u32,
            hc: hc as u32,
            lowrank: lowrank as u32,
            group_size: *group_size as u32,
        };
        let pipe = if *scale_is_bf16 != 0 {
            self.ctx.lazy_pso("q4_hc_up_sigmoid_mix_q6_bf16")
        } else {
            self.ctx.lazy_pso("q4_hc_up_sigmoid_mix_q6")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(w_mid, 0);
        self.set_buf(normed, 1);
        self.set_buf(weight, 2);
        self.set_buf(scales, 3);
        self.set_buf(biases, 4);
        self.set_buf(mixed, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: d.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    /// Small-batch (`seq_len = 2..=4`) fused Qwen4 `hcw.up` (Q6, `lowrank == 256`) + `sigmoid_mix_mean`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_q4_hc_up_sigmoid_mix_q6_small(
        &self,
        w_mid: &MetalBuffer,
        normed: &MetalBuffer,
        up_w: &MetalWeightMatrix,
        mixed: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        lowrank: usize,
    ) -> bool {
        if !(2..=4).contains(&seq_len) || lowrank != 256 {
            return false;
        }
        let MetalWeightMatrix::Quantized {
            weight, scales, biases, bits: 6, group_size, out_features, in_features, scale_is_bf16, ..
        } = up_w
        else {
            return false;
        };
        if *out_features != hc * d || *in_features != lowrank {
            return false;
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4HcUpMixSmallParams {
            seq_len: u32,
            d: u32,
            hc: u32,
            lowrank: u32,
            group_size: u32,
        }
        let params = Q4HcUpMixSmallParams {
            seq_len: seq_len as u32,
            d: d as u32,
            hc: hc as u32,
            lowrank: lowrank as u32,
            group_size: *group_size as u32,
        };
        let pipe = if *scale_is_bf16 != 0 {
            self.ctx.lazy_pso("q4_hc_up_sigmoid_mix_q6_small_bf16")
        } else {
            self.ctx.lazy_pso("q4_hc_up_sigmoid_mix_q6_small")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(w_mid, 0);
        self.set_buf(normed, 1);
        self.set_buf(weight, 2);
        self.set_buf(scales, 3);
        self.set_buf(biases, 4);
        self.set_buf(mixed, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: d.div_ceil(8), height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_hc_inject_add(
        &self,
        hyper: &MetalBuffer,
        x: &MetalBuffer,
        inject: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps: 0.0,
        };
        let pipe = self.ctx.lazy_pso("q4_hc_inject_add");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(hyper, 0);
        self.set_buf(x, 1);
        self.set_buf(inject, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: d.div_ceil(256), height: hc, depth: seq_len },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// Fused `q4_hc_inject_add` + `q4_group_rms_norm` at optional byte offsets into `hyper`, `x`, `inject`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_hc_inject_and_group_rms_norm_at_offset(
        &self,
        hyper: &MetalBuffer,
        hyper_byte_offset: usize,
        x: &MetalBuffer,
        x_byte_offset: usize,
        inject: &MetalBuffer,
        inject_byte_offset: usize,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps,
        };
        let pipe = self.ctx.lazy_pso("q4_hc_inject_and_group_rms_norm");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf_with_extra_offset(hyper, hyper_byte_offset, 0);
        self.set_buf_with_extra_offset(x, x_byte_offset, 1);
        self.set_buf_with_extra_offset(inject, inject_byte_offset, 2);
        self.set_buf(weight, 3);
        self.set_buf(out, 4);
        self.set_bytes(&params, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc, height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    /// High-occupancy Split-K fused Qwen4 `hcw.down` (Q6, seq_len==1) + `silu(v/hc)` / `2*sigmoid(v/hc)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_q4_hc_down_silu_div_q6(
        &self,
        x: &MetalBuffer,
        down_w: &MetalWeightMatrix,
        w_mid: &MetalBuffer,
        inject: &MetalBuffer,
        lowrank: usize,
        hc: usize,
        has_combine: bool,
    ) -> bool {
        let MetalWeightMatrix::Quantized {
            weight,
            scales,
            biases,
            bits: 6,
            group_size,
            out_features,
            in_features,
            scale_is_bf16,
            ..
        } = down_w
        else {
            return false;
        };
        if !in_features.is_multiple_of(16) || *out_features < lowrank {
            return false;
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4HcDownFusedParams {
            out_features: u32,
            in_features: u32,
            group_size: u32,
            lowrank: u32,
            hc: u32,
            has_combine: u32,
        }
        let params = Q4HcDownFusedParams {
            out_features: *out_features as u32,
            in_features: *in_features as u32,
            group_size: *group_size as u32,
            lowrank: lowrank as u32,
            hc: hc as u32,
            has_combine: u32::from(has_combine),
        };
        let pipe = if *scale_is_bf16 != 0 {
            self.ctx.lazy_pso("q4_hc_down_silu_div_q6_bf16")
        } else {
            self.ctx.lazy_pso("q4_hc_down_silu_div_q6")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(scales, 2);
        self.set_buf(biases, 3);
        self.set_buf(w_mid, 4);
        self.set_buf(inject, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: *out_features, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    /// Small-batch (`seq_len = 2..=4`) Split-K fused Qwen4 `hcw.down` (Q6) + `silu(v/hc)` / `2*sigmoid(v/hc)`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_q4_hc_down_silu_div_q6_small(
        &self,
        x: &MetalBuffer,
        down_w: &MetalWeightMatrix,
        w_mid: &MetalBuffer,
        inject: &MetalBuffer,
        seq_len: usize,
        lowrank: usize,
        hc: usize,
        has_combine: bool,
    ) -> bool {
        if !(2..=4).contains(&seq_len) {
            return false;
        }
        let MetalWeightMatrix::Quantized {
            weight, scales, biases, bits: 6, group_size, out_features, in_features, scale_is_bf16, ..
        } = down_w
        else {
            return false;
        };
        if !in_features.is_multiple_of(16) || *out_features < lowrank {
            return false;
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4HcDownSmallParams {
            seq_len: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
            lowrank: u32,
            hc: u32,
            has_combine: u32,
        }
        let params = Q4HcDownSmallParams {
            seq_len: seq_len as u32,
            out_features: *out_features as u32,
            in_features: *in_features as u32,
            group_size: *group_size as u32,
            lowrank: lowrank as u32,
            hc: hc as u32,
            has_combine: u32::from(has_combine),
        };
        let pipe = if *scale_is_bf16 != 0 {
            self.ctx.lazy_pso("q4_hc_down_silu_div_q6_small_bf16")
        } else {
            self.ctx.lazy_pso("q4_hc_down_silu_div_q6_small")
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(scales, 2);
        self.set_buf(biases, 3);
        self.set_buf(w_mid, 4);
        self.set_buf(inject, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: *out_features, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_ple_gate(
        &self,
        key: &MetalBuffer,
        query: &MetalBuffer,
        value: &MetalBuffer,
        gated: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps: 0.0,
        };
        let pipe = self.ctx.lazy_pso("q4_ple_gate");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(key, 0);
        self.set_buf(query, 1);
        self.set_buf(value, 2);
        self.set_buf(gated, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc, height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_ple_dilated_conv_silu_add(
        &self,
        gated: &MetalBuffer,
        norm_g: &MetalBuffer,
        conv_state: &MetalBuffer,
        conv_w: &MetalBuffer,
        hyper: &MetalBuffer,
        seq_len: usize,
        hc_dim: usize,
        k: usize,
        dilation: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4PleConvParams {
            seq_len: u32,
            hc_dim: u32,
            k: u32,
            dilation: u32,
        }
        let params = Q4PleConvParams {
            seq_len: seq_len as u32,
            hc_dim: hc_dim as u32,
            k: k as u32,
            dilation: dilation as u32,
        };
        let pipe = self.ctx.lazy_pso("q4_ple_dilated_conv_silu_add");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(gated, 0);
        self.set_buf(norm_g, 1);
        self.set_buf(conv_state, 2);
        self.set_buf(conv_w, 3);
        self.set_buf(hyper, 4);
        self.set_bytes(&params, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc_dim.div_ceil(256), height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_ple_dilated_conv_silu_add_snap(
        &self,
        gated: &MetalBuffer,
        norm_g: &MetalBuffer,
        conv_state: &MetalBuffer,
        conv_w: &MetalBuffer,
        hyper: &MetalBuffer,
        snap_out: &MetalBuffer,
        seq_len: usize,
        hc_dim: usize,
        k: usize,
        dilation: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4PleConvParams {
            seq_len: u32,
            hc_dim: u32,
            k: u32,
            dilation: u32,
        }
        let params = Q4PleConvParams {
            seq_len: seq_len as u32,
            hc_dim: hc_dim as u32,
            k: k as u32,
            dilation: dilation as u32,
        };
        let pipe = self.ctx.lazy_pso("q4_ple_dilated_conv_silu_add_snap");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(gated, 0);
        self.set_buf(norm_g, 1);
        self.set_buf(conv_state, 2);
        self.set_buf(conv_w, 3);
        self.set_buf(hyper, 4);
        self.set_buf(snap_out, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: hc_dim.div_ceil(256), height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_mtp_combine_eh(
        &self,
        e_proj: &MetalBuffer,
        h_proj: &MetalBuffer,
        out_hyper: &MetalBuffer,
        seq_len: usize,
        hc: usize,
        d: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4StreamParams {
            seq_len: u32,
            hc: u32,
            d: u32,
            eps: f32,
        }
        let params = Q4StreamParams {
            seq_len: seq_len as u32,
            hc: hc as u32,
            d: d as u32,
            eps: 0.0,
        };
        let pipe = self.ctx.lazy_pso("q4_mtp_combine_eh");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(e_proj, 0);
        self.set_buf(h_proj, 1);
        self.set_buf(out_hyper, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: (hc * d).div_ceil(256), height: seq_len, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_qsa_update_cache(
        &self,
        qk_proj: &MetalBuffer,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        inv_freq: &MetalBuffer,
        idx_raw_k: &MetalBuffer,
        idx_block_k: &MetalBuffer,
        q_idx_f32: &MetalBuffer,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        compress_ratio: usize,
        max_seq_len: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4QsaCacheParams {
            seq_len: u32,
            start_pos: u32,
            n_heads: u32,
            head_dim: u32,
            rotary_dim: u32,
            compress_ratio: u32,
            max_seq_len: u32,
            eps: f32,
        }
        let params = Q4QsaCacheParams {
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            compress_ratio: compress_ratio as u32,
            max_seq_len: max_seq_len as u32,
            eps,
        };
        let p1 = self.ctx.lazy_pso("q4_qsa_prep_q_and_raw_k");
        self.encoder.setComputePipelineState(&p1);
        self.set_buf(qk_proj, 0);
        self.set_buf(q_norm_w, 1);
        self.set_buf(inv_freq, 2);
        self.set_buf(idx_raw_k, 3);
        self.set_buf(q_idx_f32, 4);
        self.set_bytes(&params, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_heads + 1, height: seq_len, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        self.barrier();

        let p2 = self.ctx.lazy_pso("q4_qsa_pool_block_k");
        self.encoder.setComputePipelineState(&p2);
        self.set_buf(idx_raw_k, 0);
        self.set_buf(k_norm_w, 1);
        self.set_buf(inv_freq, 2);
        self.set_buf(idx_block_k, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: seq_len, height: 1, depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_qsa_select_topk(
        &self,
        q_idx_f32: &MetalBuffer,
        idx_block_k: &MetalBuffer,
        scores_scratch: &MetalBuffer,
        selected_blocks: &MetalBuffer,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        n_blocks: usize,
        block_topk: usize,
    ) {
        self.encode_q4_qsa_select_topk_at_offset(
            q_idx_f32,
            0,
            idx_block_k,
            scores_scratch,
            selected_blocks,
            seq_len,
            start_pos,
            n_heads,
            head_dim,
            compress_ratio,
            n_blocks,
            block_topk,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_qsa_select_topk_at_offset(
        &self,
        q_idx_f32: &MetalBuffer,
        q_idx_byte_offset: usize,
        idx_block_k: &MetalBuffer,
        scores_scratch: &MetalBuffer,
        selected_blocks: &MetalBuffer,
        seq_len: usize,
        start_pos: usize,
        n_heads: usize,
        head_dim: usize,
        compress_ratio: usize,
        n_blocks: usize,
        block_topk: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4QsaSelectParams {
            seq_len: u32,
            start_pos: u32,
            n_heads: u32,
            head_dim: u32,
            compress_ratio: u32,
            n_blocks: u32,
            block_topk: u32,
        }
        let params = Q4QsaSelectParams {
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            compress_ratio: compress_ratio as u32,
            n_blocks: n_blocks as u32,
            block_topk: block_topk as u32,
        };
        let p1 = self.ctx.lazy_pso("q4_qsa_score_blocks");
        self.encoder.setComputePipelineState(&p1);
        self.set_buf_with_extra_offset(q_idx_f32, q_idx_byte_offset, 0);
        self.set_buf(idx_block_k, 1);
        self.set_buf(scores_scratch, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_blocks.div_ceil(4), height: seq_len.div_ceil(4), depth: 1 },
            MTLSize { width: 128, height: 1, depth: 1 },
        );
        self.barrier();

        let p2 = self.ctx.lazy_pso("q4_qsa_topk_blocks");
        self.encoder.setComputePipelineState(&p2);
        self.set_buf(scores_scratch, 0);
        self.set_buf(selected_blocks, 1);
        self.set_bytes(&params, 2);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: seq_len, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_sdpa_sparse_indexed(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        sel_blocks: &MetalBuffer,
        out: &MetalBuffer,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
        num_sel_blocks: usize,
        compress_ratio: usize,
    ) {
        self.encode_q4_sdpa_sparse_indexed_at_offset(
            q,
            0,
            k_cache,
            v_cache,
            sel_blocks,
            out,
            0,
            num_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            seq_len,
            max_seq_len,
            num_sel_blocks,
            compress_ratio,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_sdpa_sparse_indexed_at_offset(
        &self,
        q: &MetalBuffer,
        q_byte_offset: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        sel_blocks: &MetalBuffer,
        out: &MetalBuffer,
        out_byte_offset: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
        num_sel_blocks: usize,
        compress_ratio: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4SparseSdpaParams {
            num_heads: u32,
            num_kv_heads: u32,
            head_dim: u32,
            start_pos: u32,
            seq_len: u32,
            max_seq_len: u32,
            num_sel_blocks: u32,
            compress_ratio: u32,
            scale: f32,
        }
        let params = Q4SparseSdpaParams {
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
            num_sel_blocks: num_sel_blocks as u32,
            compress_ratio: compress_ratio as u32,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let gqa = num_heads / num_kv_heads;
        if gqa <= 8 && head_dim <= 256 && head_dim.is_multiple_of(4) {
            let pipe = self.ctx.lazy_pso("q4_sdpa_sparse_indexed_gqa");
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf_with_extra_offset(q, q_byte_offset, 0);
            self.set_buf(k_cache, 1);
            self.set_buf(v_cache, 2);
            self.set_buf(sel_blocks, 3);
            self.set_buf_with_extra_offset(out, out_byte_offset, 4);
            self.set_bytes(&params, 5);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: num_kv_heads, height: seq_len, depth: 1 },
                MTLSize { width: gqa * 32, height: 1, depth: 1 },
            );
        } else {
            let pipe = self.ctx.lazy_pso("q4_sdpa_sparse_indexed");
            self.encoder.setComputePipelineState(&pipe);
            self.set_buf_with_extra_offset(q, q_byte_offset, 0);
            self.set_buf(k_cache, 1);
            self.set_buf(v_cache, 2);
            self.set_buf(sel_blocks, 3);
            self.set_buf_with_extra_offset(out, out_byte_offset, 4);
            self.set_bytes(&params, 5);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: num_heads, height: seq_len, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_sdpa_sparse_decode_splitkv(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        sel_blocks: &MetalBuffer,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
        num_sel_blocks: usize,
        compress_ratio: usize,
    ) {
        self.encode_q4_sdpa_sparse_decode_splitkv_at_offset(
            q, 0, k_cache, v_cache, sel_blocks, 0, partial_m, partial_l, partial_o, out, 0,
            n_heads, n_kv_heads, head_dim, start_pos, max_seq_len, num_sel_blocks, compress_ratio,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_q4_sdpa_sparse_decode_splitkv_at_offset(
        &self,
        q: &MetalBuffer,
        q_byte_offset: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        sel_blocks: &MetalBuffer,
        sel_byte_offset: usize,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        out_byte_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
        num_sel_blocks: usize,
        compress_ratio: usize,
    ) {
        let gqa = n_heads / n_kv_heads;
        if gqa > 8 || head_dim > 256 || !head_dim.is_multiple_of(4) {
            self.encode_q4_sdpa_sparse_indexed_at_offset(
                q, q_byte_offset, k_cache, v_cache, sel_blocks, out, out_byte_offset,
                n_heads, n_kv_heads, head_dim, start_pos, 1, max_seq_len, num_sel_blocks, compress_ratio,
            );
            return;
        }
        let num_splits = 32usize.min(num_sel_blocks.max(1));
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Q4SparseSplitParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            start_pos: u32,
            max_seq_len: u32,
            num_sel_blocks: u32,
            compress_ratio: u32,
            num_splits: u32,
            scale: f32,
        }
        let sp = Q4SparseSplitParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            num_sel_blocks: num_sel_blocks as u32,
            compress_ratio: compress_ratio as u32,
            num_splits: num_splits as u32,
            scale: (head_dim as f32).sqrt().recip(),
        };
        let pipe = self.ctx.lazy_pso("q4_sdpa_sparse_gqa_splitkv");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf_with_extra_offset(q, q_byte_offset, 0);
        self.set_buf(k_cache, 1);
        self.set_buf(v_cache, 2);
        self.set_buf_with_extra_offset(sel_blocks, sel_byte_offset, 3);
        self.set_buf(partial_m, 4);
        self.set_buf(partial_l, 5);
        self.set_buf(partial_o, 6);
        self.set_bytes(&sp, 7);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_kv_heads, height: num_splits, depth: 1 },
            MTLSize { width: gqa * 32, height: 1, depth: 1 },
        );
        self.barrier();

        let reduce_params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: (head_dim as f32).sqrt().recip(),
            num_splits: num_splits as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.p_sdpa_decode_reduce);
        self.set_buf(partial_m, 0);
        self.set_buf(partial_l, 1);
        self.set_buf(partial_o, 2);
        self.set_buf_with_extra_offset(out, out_byte_offset, 3);
        self.set_bytes(&reduce_params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_heads, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

}
