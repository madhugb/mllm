use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalStackedMoeWeights};

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_router_topk(
        &self,
        logits: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeRouterParams {
            seq_len: u32,
            num_experts: u32,
            top_k: u32,
            norm_topk_prob: u32,
        }
        let params = MoeRouterParams {
            seq_len: seq_len as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            norm_topk_prob: u32::from(norm_topk_prob),
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_moe_router_topk);
        self.set_buf(logits, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(topk_weights, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: seq_len,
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_q4_gate_up_swiglu(
        &self,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        gate_w: &MetalStackedMoeWeights,
        up_w: &MetalStackedMoeWeights,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: gate_w.out_features as u32,
            in_features: gate_w.in_features as u32,
            group_size: gate_w.group_size as u32,
        };
        let use_u4 = gate_w.bits == 4
            && gate_w.group_size == 64
            && gate_w.in_features >= 768
            && gate_w.in_features.is_multiple_of(32)
            && gate_w.out_features.is_multiple_of(2)
            && gate_w.weight.offset.is_multiple_of(16)
            && up_w.weight.offset.is_multiple_of(16);
        let lazy_pipe;
        let pipe = if gate_w.bits == 6 {
            lazy_pipe = if gate_w.scale_is_bf16 {
                self.ctx.lazy_pso("moe_q6_gate_up_swiglu_bf16")
            } else {
                self.ctx.lazy_pso("moe_q6_gate_up_swiglu")
            };
            &lazy_pipe
        } else {
            match (use_u4, gate_w.scale_is_bf16) {
                (true, true) => &self.ctx.q35().p_moe_q4_gate_up_swiglu_u4_bf16,
                (true, false) => &self.ctx.q35().p_moe_q4_gate_up_swiglu_u4,
                (false, true) => &self.ctx.q35().p_moe_q4_gate_up_swiglu_bf16,
                (false, false) => &self.ctx.q35().p_moe_q4_gate_up_swiglu,
            }
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(&gate_w.weight, 2);
        self.set_buf(&gate_w.scales, 3);
        self.set_buf(&gate_w.biases, 4);
        self.set_buf(&up_w.weight, 5);
        self.set_buf(&up_w.scales, 6);
        self.set_buf(&up_w.biases, 7);
        self.set_buf(out, 8);
        self.set_bytes(&params, 9);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: gate_w.out_features.div_ceil(8),
                height: top_k,
                depth: seq_len,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_q4_down_weighted(
        &self,
        x_slots: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        down_w: &MetalStackedMoeWeights,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: down_w.out_features as u32,
            in_features: down_w.in_features as u32,
            group_size: down_w.group_size as u32,
        };
        let lazy_pipe;
        let pipe = if down_w.bits == 6 {
            lazy_pipe = if down_w.scale_is_bf16 {
                self.ctx.lazy_pso("moe_q6_down_weighted_bf16")
            } else {
                self.ctx.lazy_pso("moe_q6_down_weighted")
            };
            &lazy_pipe
        } else if down_w.scale_is_bf16 {
            &self.ctx.q35().p_moe_q4_down_weighted_bf16
        } else {
            &self.ctx.q35().p_moe_q4_down_weighted
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x_slots, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(topk_weights, 2);
        self.set_buf(&down_w.weight, 3);
        self.set_buf(&down_w.scales, 4);
        self.set_buf(&down_w.biases, 5);
        self.set_buf(out, 6);
        self.set_bytes(&params, 7);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: down_w.out_features.div_ceil(16),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 128, // 4 simdgroups x 4 rows/sg = 16 rows/TG
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_moe_q4_down_weighted_add_shared_res(
        &self,
        x_slots: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        down_w: &MetalStackedMoeWeights,
        shared_out: &MetalBuffer,
        shared_gate: &MetalBuffer,
        hidden: &MetalBuffer,
        top_k: usize,
    ) -> bool {
        if !(down_w.bits == 4
            && down_w.in_features == 512
            && down_w.group_size == 64
            && down_w.out_features.is_multiple_of(2)
            && down_w.weight.offset.is_multiple_of(8))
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
        let params = MoeLinearParams {
            seq_len: 1,
            top_k: top_k as u32,
            out_features: down_w.out_features as u32,
            in_features: down_w.in_features as u32,
            group_size: down_w.group_size as u32,
        };
        let pipe = if down_w.scale_is_bf16 {
            &self.ctx.q35().p_moe_q4_down_weighted_k512_add_shared_res_bf16
        } else {
            &self.ctx.q35().p_moe_q4_down_weighted_k512_add_shared_res
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x_slots, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(topk_weights, 2);
        self.set_buf(&down_w.weight, 3);
        self.set_buf(&down_w.scales, 4);
        self.set_buf(&down_w.biases, 5);
        self.set_buf(shared_out, 6);
        self.set_buf(shared_gate, 7);
        self.set_buf(hidden, 8);
        self.set_bytes(&params, 9);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: down_w.out_features.div_ceil(8),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_q4_down_weighted_add_shared(
        &self,
        x_slots: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        down_w: &MetalStackedMoeWeights,
        shared_out: &MetalBuffer,
        shared_gate: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: down_w.out_features as u32,
            in_features: down_w.in_features as u32,
            group_size: down_w.group_size as u32,
        };
        let use_k512 = down_w.bits == 4
            && down_w.in_features == 512
            && down_w.group_size == 64
            && down_w.out_features.is_multiple_of(2)
            && down_w.weight.offset.is_multiple_of(8);
        let lazy_pipe;
        let pipe = if down_w.bits == 6 {
            lazy_pipe = if down_w.scale_is_bf16 {
                self.ctx.lazy_pso("moe_q6_down_weighted_add_shared_bf16")
            } else {
                self.ctx.lazy_pso("moe_q6_down_weighted_add_shared")
            };
            &lazy_pipe
        } else {
            match (use_k512, down_w.scale_is_bf16) {
                (true, true) => &self.ctx.q35().p_moe_q4_down_weighted_k512_add_shared_bf16,
                (true, false) => &self.ctx.q35().p_moe_q4_down_weighted_k512_add_shared,
                (false, true) => &self.ctx.q35().p_moe_q4_down_weighted_add_shared_bf16,
                (false, false) => &self.ctx.q35().p_moe_q4_down_weighted_add_shared,
            }
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x_slots, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(topk_weights, 2);
        self.set_buf(&down_w.weight, 3);
        self.set_buf(&down_w.scales, 4);
        self.set_buf(&down_w.biases, 5);
        self.set_buf(shared_out, 6);
        self.set_buf(shared_gate, 7);
        self.set_buf(out, 8);
        self.set_bytes(&params, 9);
        let rows_per_tg = if use_k512 { 8usize } else { 16usize };
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: down_w.out_features.div_ceil(rows_per_tg),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 128, // 4 simdgroups x 4 rows/sg = 16 rows/TG
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_add_sigmoid_gated_inplace(
        &self,
        dst: &MetalBuffer,
        src: &MetalBuffer,
        gate_scalar: &MetalBuffer,
        seq_len: usize,
        dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct AddGatedParams {
            seq_len: u32,
            dim: u32,
        }
        let params = AddGatedParams {
            seq_len: seq_len as u32,
            dim: dim as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_add_sigmoid_gated_inplace);
        self.set_buf(dst, 0);
        self.set_buf(src, 1);
        self.set_buf(gate_scalar, 2);
        self.set_bytes(&params, 3);
        let tg_x = dim.min(256);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: dim.div_ceil(tg_x),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_build_expert_tiles(
        &self,
        topk_ids: &MetalBuffer,
        sorted_pair_ids: &MetalBuffer,
        tile_expert_len: &MetalBuffer,
        tile_start: &MetalBuffer,
        total_tiles: &MetalBuffer,
        total_pairs: usize,
        num_experts: usize,
        bm: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeTileBuildParams {
            total_pairs: u32,
            num_experts: u32,
            bm: u32,
        }
        let params = MoeTileBuildParams {
            total_pairs: total_pairs as u32,
            num_experts: num_experts as u32,
            bm: bm as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_moe_build_expert_tiles);
        self.set_buf(topk_ids, 0);
        self.set_buf(sorted_pair_ids, 1);
        self.set_buf(tile_expert_len, 2);
        self.set_buf(tile_start, 3);
        self.set_buf(total_tiles, 4);
        self.set_bytes(&params, 5);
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

    #[cfg(mllm_metal4)]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gather_qmm_gate_up_swiglu(
        &self,
        x: &MetalBuffer,
        sorted_pairs: &MetalBuffer,
        tile_exp_len: &MetalBuffer,
        tile_start: &MetalBuffer,
        total_tiles: &MetalBuffer,
        gate_w: &MetalStackedMoeWeights,
        up_w: &MetalStackedMoeWeights,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
        max_tiles: usize,
        bm: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: gate_w.out_features as u32,
            in_features: gate_w.in_features as u32,
            group_size: gate_w.group_size as u32,
        };
        let lazy_pipe;
        let pipe = if gate_w.bits == 6 {
            lazy_pipe = match (bm == 32, gate_w.scale_is_bf16) {
                (true, true) => self.ctx.lazy_pso("moe_gather_qmm_q6_gate_up_swiglu_bm32_bf16"),
                (true, false) => self.ctx.lazy_pso("moe_gather_qmm_q6_gate_up_swiglu_bm32"),
                (false, true) => self.ctx.lazy_pso("moe_gather_qmm_q6_gate_up_swiglu_bf16"),
                (false, false) => self.ctx.lazy_pso("moe_gather_qmm_q6_gate_up_swiglu"),
            };
            &lazy_pipe
        } else if gate_w.scale_is_bf16 {
            &self.ctx.q35().p_moe_gather_qmm_gate_up_swiglu_bf16
        } else {
            &self.ctx.q35().p_moe_gather_qmm_gate_up_swiglu
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x, 0);
        self.set_buf(sorted_pairs, 1);
        self.set_buf(tile_exp_len, 2);
        self.set_buf(tile_start, 3);
        self.set_buf(total_tiles, 4);
        self.set_buf(&gate_w.weight, 5);
        self.set_buf(&gate_w.scales, 6);
        self.set_buf(&gate_w.biases, 7);
        self.set_buf(&up_w.weight, 8);
        self.set_buf(&up_w.scales, 9);
        self.set_buf(&up_w.biases, 10);
        self.set_buf(out, 11);
        self.set_bytes(&params, 12);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: gate_w.out_features.div_ceil(64),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[cfg(mllm_metal4)]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_gather_qmm_down(
        &self,
        x_slots: &MetalBuffer,
        sorted_pairs: &MetalBuffer,
        tile_exp_len: &MetalBuffer,
        tile_start: &MetalBuffer,
        total_tiles: &MetalBuffer,
        down_w: &MetalStackedMoeWeights,
        out_slots: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
        max_tiles: usize,
        bm: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeLinearParams {
            seq_len: u32,
            top_k: u32,
            out_features: u32,
            in_features: u32,
            group_size: u32,
        }
        let params = MoeLinearParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            out_features: down_w.out_features as u32,
            in_features: down_w.in_features as u32,
            group_size: down_w.group_size as u32,
        };
        let lazy_pipe;
        let pipe = if down_w.bits == 6 {
            lazy_pipe = match (bm == 32, down_w.scale_is_bf16) {
                (true, true) => self.ctx.lazy_pso("moe_gather_qmm_q6_down_bm32_bf16"),
                (true, false) => self.ctx.lazy_pso("moe_gather_qmm_q6_down_bm32"),
                (false, true) => self.ctx.lazy_pso("moe_gather_qmm_q6_down_bf16"),
                (false, false) => self.ctx.lazy_pso("moe_gather_qmm_q6_down"),
            };
            &lazy_pipe
        } else if down_w.scale_is_bf16 {
            &self.ctx.q35().p_moe_gather_qmm_down_bf16
        } else {
            &self.ctx.q35().p_moe_gather_qmm_down
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(x_slots, 0);
        self.set_buf(sorted_pairs, 1);
        self.set_buf(tile_exp_len, 2);
        self.set_buf(tile_start, 3);
        self.set_buf(total_tiles, 4);
        self.set_buf(&down_w.weight, 5);
        self.set_buf(&down_w.scales, 6);
        self.set_buf(&down_w.biases, 7);
        self.set_buf(out_slots, 8);
        self.set_bytes(&params, 9);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: down_w.out_features.div_ceil(64),
                height: max_tiles,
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
    pub fn encode_moe_reduce_add_shared(
        &self,
        down_slots: &MetalBuffer,
        topk_weights: &MetalBuffer,
        shared_out: &MetalBuffer,
        shared_gate: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
        dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeReduceSharedParams {
            seq_len: u32,
            top_k: u32,
            dim: u32,
        }
        let params = MoeReduceSharedParams {
            seq_len: seq_len as u32,
            top_k: top_k as u32,
            dim: dim as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_moe_reduce_add_shared);
        self.set_buf(down_slots, 0);
        self.set_buf(topk_weights, 1);
        self.set_buf(shared_out, 2);
        self.set_buf(shared_gate, 3);
        self.set_buf(out, 4);
        self.set_bytes(&params, 5);
        let tg_x = dim.min(256);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: dim.div_ceil(tg_x),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_moe_prefill_gather(
        &self,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        sorted_pairs: &MetalBuffer,
        tile_exp_len: &MetalBuffer,
        tile_start: &MetalBuffer,
        total_tiles: &MetalBuffer,
        gate_w: &MetalStackedMoeWeights,
        up_w: &MetalStackedMoeWeights,
        down_w: &MetalStackedMoeWeights,
        moe_hidden: &MetalBuffer,
        moe_down_slots: &MetalBuffer,
        shared_out: &MetalBuffer,
        shared_gate: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
    ) -> bool {
        #[cfg(mllm_metal4)]
        {
            if num_experts <= 512 && gate_w.group_size >= 32 && down_w.group_size >= 32 {
                let bm = if gate_w.bits == 6 && down_w.bits == 6 && seq_len >= 128 {
                    32usize
                } else {
                    16usize
                };
                let total_pairs = seq_len * top_k;
                let max_tiles = total_pairs.min(num_experts + total_pairs.div_ceil(bm));
                self.encode_moe_build_expert_tiles(
                    topk_ids,
                    sorted_pairs,
                    tile_exp_len,
                    tile_start,
                    total_tiles,
                    total_pairs,
                    num_experts,
                    bm,
                );
                self.barrier();

                self.encode_moe_gather_qmm_gate_up_swiglu(
                    x,
                    sorted_pairs,
                    tile_exp_len,
                    tile_start,
                    total_tiles,
                    gate_w,
                    up_w,
                    moe_hidden,
                    seq_len,
                    top_k,
                    max_tiles,
                    bm,
                );
                self.barrier();

                self.encode_moe_gather_qmm_down(
                    moe_hidden,
                    sorted_pairs,
                    tile_exp_len,
                    tile_start,
                    total_tiles,
                    down_w,
                    moe_down_slots,
                    seq_len,
                    top_k,
                    max_tiles,
                    bm,
                );
                self.barrier();

                self.encode_moe_reduce_add_shared(
                    moe_down_slots,
                    topk_weights,
                    shared_out,
                    shared_gate,
                    out,
                    seq_len,
                    top_k,
                    down_w.out_features,
                );
                return true;
            }
        }
        let _ = (
            x,
            topk_ids,
            topk_weights,
            sorted_pairs,
            tile_exp_len,
            tile_start,
            total_tiles,
            gate_w,
            up_w,
            down_w,
            moe_hidden,
            moe_down_slots,
            shared_out,
            shared_gate,
            out,
            seq_len,
            num_experts,
            top_k,
        );
        false
    }

}
