use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{MetalBuffer, MetalStackedMoeWeights, MetalWeightMatrix};
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layer_norm_residual(
        &self,
        hidden: &MetalBuffer,
        residual: &MetalBuffer,
        weight: &MetalBuffer,
        bias: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LayerNormParams {
            rows: u32,
            dim: u32,
            eps: f32,
        }
        let params = LayerNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_layer_norm_residual);
        self.set_buf(hidden, 0);
        self.set_buf(residual, 1);
        self.set_buf(weight, 2);
        self.set_buf(bias, 3);
        self.set_buf(out, 4);
        self.set_bytes(&params, 5);
        let tg = (dim.min(256).div_ceil(32) * 32).max(32);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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
    pub fn encode_layer_norm(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        bias: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LayerNormParams {
            rows: u32,
            dim: u32,
            eps: f32,
        }
        let params = LayerNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder.setComputePipelineState(&self.ctx.q35().p_layer_norm);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(bias, 2);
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

    /// Dense BF16 linear projection (uses Metal 4 native half x bfloat M5 Neural Accelerator GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear_bf16(
        &self,
        x: &MetalBuffer,
        weight_bf16: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        seq_len: usize,
        out_features: usize,
        in_features: usize,
    ) {
        let params = LinearDenseParams {
            seq_len: seq_len as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            dtype_tag: 2,
            has_linear_bias: u32::from(bias.is_some()),
        };
        let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);

        #[cfg(mllm_metal4)]
        if seq_len >= 8 {
            self.encoder
                .setComputePipelineState(&self.ctx.q35().p_gemm_f16_bf16_m4);
            self.set_buf(x, 0);
            self.set_buf(weight_bf16, 1);
            self.set_buf(bias_buf, 2);
            self.set_buf(out, 3);
            self.set_bytes(&params, 4);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: out_features.div_ceil(128),
                    height: seq_len.div_ceil(64),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }

        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("linear_dense"));
        self.set_buf(x, 0);
        self.set_buf(weight_bf16, 1);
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

    pub fn encode_vision_qkv_rope_inplace(
        &self,
        qkv: &MetalBuffer,
        cos_tbl: &MetalBuffer,
        sin_tbl: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VisionAttnParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            scale: f32,
        }
        let params = VisionAttnParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        let half_d = head_dim / 2;
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_vision_qkv_rope_inplace);
        self.set_buf(qkv, 0);
        self.set_buf(cos_tbl, 1);
        self.set_buf(sin_tbl, 2);
        self.set_bytes(&params, 3);
        let tg_x = half_d.min(64).max(1);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half_d.div_ceil(tg_x),
                height: num_heads,
                depth: seq_len,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_vision_sdpa_bidirectional(
        &self,
        qkv: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) {
        self.encode_vision_sdpa_bidirectional_with_scale(
            qkv,
            out,
            seq_len,
            num_heads,
            head_dim,
            1.0f32 / (head_dim as f32).sqrt(),
        );
    }

    pub fn encode_vision_sdpa_bidirectional_with_scale(
        &self,
        qkv: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VisionAttnParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            scale: f32,
        }
        let params = VisionAttnParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            scale,
        };
        #[cfg(mllm_metal4)]
        if head_dim <= 80 && seq_len >= 16 {
            self.encoder
                .setComputePipelineState(&self.ctx.q35().p_vision_flash_attn_m4);
            self.set_buf(qkv, 0);
            self.set_buf(out, 1);
            self.set_bytes(&params, 2);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: num_heads,
                    height: seq_len.div_ceil(32),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_vision_sdpa_bidirectional);
        self.set_buf(qkv, 0);
        self.set_buf(out, 1);
        self.set_bytes(&params, 2);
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

    pub fn encode_gelu_tanh_inplace(&self, x: &MetalBuffer, count: usize) {
        let count_u32 = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_gelu_tanh_inplace);
        self.set_buf(x, 0);
        self.set_bytes(&count_u32, 1);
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

    pub fn encode_gelu_exact_inplace(&self, x: &MetalBuffer, count: usize) {
        let count_u32 = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_gelu_exact_inplace);
        self.set_buf(x, 0);
        self.set_bytes(&count_u32, 1);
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

    pub fn encode_splice_vision_embeds(
        &self,
        hidden: &MetalBuffer,
        vis_embeds: &MetalBuffer,
        dst_positions: &MetalBuffer,
        num_vis_tokens: usize,
        hidden_size: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SpliceVisionParams {
            num_vis_tokens: u32,
            hidden_size: u32,
        }
        let params = SpliceVisionParams {
            num_vis_tokens: num_vis_tokens as u32,
            hidden_size: hidden_size as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.q35().p_splice_vision_embeds);
        self.set_buf(hidden, 0);
        self.set_buf(vis_embeds, 1);
        self.set_buf(dst_positions, 2);
        self.set_bytes(&params, 3);
        let tg_x = hidden_size.min(256);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: hidden_size.div_ceil(tg_x),
                height: num_vis_tokens,
                depth: 1,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
    }

    // ---- Gemma 4 Dispatch Methods ----

    pub fn encode_scale_f16_inplace(&self, buf: &MetalBuffer, count: usize, scale: f32) {
        let c = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_scale_f16_inplace);
        self.set_buf(buf, 0);
        self.set_bytes(&c, 1);
        self.set_bytes(&scale, 2);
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

    pub fn encode_geglu_f16_inplace(&self, gate: &MetalBuffer, up: &MetalBuffer, count: usize) {
        let c = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_geglu_f16_inplace);
        self.set_buf(gate, 0);
        self.set_buf(up, 1);
        self.set_bytes(&c, 2);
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

    pub fn encode_logit_softcap_f32_inplace(&self, logits: &MetalBuffer, count: usize, cap: f32) {
        let c = count as u32;
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_logit_softcap_f32_inplace);
        self.set_buf(logits, 0);
        self.set_bytes(&c, 1);
        self.set_bytes(&cap, 2);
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

    pub fn encode_rms_norm_no_scale(
        &self,
        x: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormParams {
            rows: u32,
            dim: u32,
            eps: f32,
        }
        let params = RmsNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_rms_norm_no_scale_f16);
        self.set_buf(x, 0);
        self.set_buf(out, 1);
        self.set_bytes(&params, 2);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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

    pub fn encode_gemma4_post_norm_add_scale(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        residual: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        layer_scalar: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4PostNormParams {
            rows: u32,
            dim: u32,
            eps: f32,
            layer_scalar: f32,
        }
        let params = Gemma4PostNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            layer_scalar,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_post_norm_add_scale_f16);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(residual, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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
    pub fn encode_gemma4_moe_post_combine(
        &self,
        h1: &MetalBuffer,
        h2: &MetalBuffer,
        w1: &MetalBuffer,
        w2: &MetalBuffer,
        w_post: &MetalBuffer,
        residual: &MetalBuffer,
        rows: usize,
        dim: usize,
        eps: f32,
        layer_scalar: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4PostNormParams {
            rows: u32,
            dim: u32,
            eps: f32,
            layer_scalar: f32,
        }
        let params = Gemma4PostNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps,
            layer_scalar,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_moe_post_combine_f16);
        self.set_buf(h1, 0);
        self.set_buf(h2, 1);
        self.set_buf(w1, 2);
        self.set_buf(w2, 3);
        self.set_buf(w_post, 4);
        self.set_buf(residual, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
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
    pub fn encode_gemma4_qkv_norm_rope_kv_write(
        &self,
        q: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        inv_freq: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
        has_kv: bool,
        k_eq_v: bool,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4QkvNormRopeParams {
            seq_len: u32,
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            start_pos: u32,
            max_seq_len: u32,
            has_kv: u32,
            k_eq_v: u32,
            eps: f32,
        }
        let params = Gemma4QkvNormRopeParams {
            seq_len: seq_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            has_kv: u32::from(has_kv),
            k_eq_v: u32::from(k_eq_v),
            eps,
        };
        let total_x = n_heads + if has_kv { n_kv_heads } else { 0 };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_qkv_norm_rope_kv_write);
        self.set_buf(q, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(q_norm_w, 3);
        self.set_buf(k_norm_w, 4);
        self.set_buf(inv_freq, 5);
        self.set_buf(k_cache, 6);
        self.set_buf(v_cache, 7);
        self.set_bytes(&params, 8);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: total_x,
                height: seq_len,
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
    pub fn encode_gemma4_sdpa_prefill(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        vis_block_ids: Option<&MetalBuffer>,
        out: &MetalBuffer,
        seq_len: usize,
        start_pos: usize,
        max_seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        sliding_window: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4SdpaParams {
            seq_len: u32,
            start_pos: u32,
            max_seq_len: u32,
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            scale: f32,
            num_splits: u32,
            sliding_window: u32,
            has_vis_mask: u32,
        }
        let params = Gemma4SdpaParams {
            seq_len: seq_len as u32,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
            num_splits: 1,
            sliding_window: sliding_window as u32,
            has_vis_mask: u32::from(vis_block_ids.is_some()),
        };
        #[cfg(mllm_metal4)]
        {
            let (pso, bq) = if head_dim == 512 {
                (&self.ctx.gemma4().p_gemma4_flash_attn_prefill_m4_d512, 16usize)
            } else {
                (&self.ctx.gemma4().p_gemma4_flash_attn_prefill_m4_d256, 32usize)
            };
            self.encoder.setComputePipelineState(pso);
            self.set_buf(q, 0);
            self.set_buf(k_cache, 1);
            self.set_buf(v_cache, 2);
            if let Some(vb) = vis_block_ids {
                self.set_buf(vb, 3);
            } else {
                self.set_buf(&self.ctx.dummy_buf, 3);
            }
            self.set_buf(out, 4);
            self.set_bytes(&params, 5);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: n_heads,
                    height: seq_len.div_ceil(bq),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemma4_sdpa_decode(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        start_pos: usize,
        max_seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        sliding_window: usize,
        max_splits: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4SdpaParams {
            seq_len: u32,
            start_pos: u32,
            max_seq_len: u32,
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            scale: f32,
            num_splits: u32,
            sliding_window: u32,
            has_vis_mask: u32,
        }
        let attend_end = start_pos + 1;
        let span = if sliding_window > 0 && attend_end > sliding_window {
            sliding_window
        } else {
            attend_end
        };
        let target_splits = if span <= 64 {
            1
        } else if span <= 256 {
            4
        } else {
            (span / 64).clamp(4, max_splits)
        };
        let num_splits = target_splits.min(max_splits).max(1);
        let params = Gemma4SdpaParams {
            seq_len: 1,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            scale,
            num_splits: num_splits as u32,
            sliding_window: sliding_window as u32,
            has_vis_mask: 0,
        };
        let gqa = (n_heads / n_kv_heads).max(1);

        // Stage 1: Split-KV
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_sdpa_decode_splitkv);
        self.set_buf(q, 0);
        self.set_buf(k_cache, 1);
        self.set_buf(v_cache, 2);
        self.set_buf(partial_m, 3);
        self.set_buf(partial_l, 4);
        self.set_buf(partial_o, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_kv_heads,
                height: num_splits,
                depth: 1,
            },
            MTLSize {
                width: gqa * 32,
                height: 1,
                depth: 1,
            },
        );

        // Stage 2: Reduce
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_sdpa_decode_reduce);
        self.set_buf(partial_m, 0);
        self.set_buf(partial_l, 1);
        self.set_buf(partial_o, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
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

    pub fn encode_gemma4_moe_router_topk(
        &self,
        logits: &MetalBuffer,
        per_expert_scale: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        seq_len: usize,
        num_experts: usize,
        top_k: usize,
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
            norm_topk_prob: 1,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_moe_router_topk);
        self.set_buf(logits, 0);
        self.set_buf(per_expert_scale, 1);
        self.set_buf(topk_ids, 2);
        self.set_buf(topk_weights, 3);
        self.set_bytes(&params, 4);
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

    /// Fused Q4 Gate+Up+GeGLU QMV for Gemma 4 dense MLP decode (`seq_len == 1`).
    pub fn try_encode_qmv_geglu(
        &self,
        x: &MetalBuffer,
        gate_proj: &MetalWeightMatrix,
        up_proj: &MetalWeightMatrix,
        out: &MetalBuffer,
    ) -> bool {
        if let (
            MetalWeightMatrix::Quantized {
                weight: wg,
                scales: sg,
                biases: bg,
                bits: 4,
                group_size: 64,
                out_features: og,
                in_features: ig,
                scale_is_bf16: bfg,
                bias_is_bf16: bbg,
                ..
            },
            MetalWeightMatrix::Quantized {
                weight: wu,
                scales: su,
                biases: bu,
                bits: 4,
                group_size: 64,
                out_features: ou,
                in_features: iu,
                scale_is_bf16: bfu,
                bias_is_bf16: bbu,
                ..
            },
        ) = (gate_proj, up_proj)
            && og == ou
            && ig == iu
            && bfg == bbg
            && bfu == bbu
            && bfg == bfu
            && og.is_multiple_of(2)
            && ig.is_multiple_of(64)
            && wg.offset.is_multiple_of(16)
            && wu.offset.is_multiple_of(16)
        {
            let params = LinearQuantParams {
                seq_len: 1,
                out_features: *og as u32,
                in_features: *ig as u32,
                group_size: 64,
                bits: 4,
                scale_is_bf16: *bfg,
                bias_is_bf16: *bbg,
                has_linear_bias: 0,
            };
            let pso = if *bfg != 0 {
                &self.ctx.gemma4().p_qmv_mlx_q4_geglu_2r_u4_bf16
            } else {
                &self.ctx.gemma4().p_qmv_mlx_q4_geglu_2r_u4
            };
            self.encoder.setComputePipelineState(pso);
            self.set_buf(x, 0);
            self.set_buf(wg, 1);
            self.set_buf(sg, 2);
            self.set_buf(bg, 3);
            self.set_buf(wu, 4);
            self.set_buf(su, 5);
            self.set_buf(bu, 6);
            self.set_buf(out, 7);
            self.set_bytes(&params, 8);
            let rows_per_tg = 4 * 2;
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: og.div_ceil(rows_per_tg),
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
        false
    }

    pub fn encode_gemma4_moe_q4_down_weighted(
        &self,
        x_slots: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        down: &MetalStackedMoeWeights,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
    ) {
        if down.in_features == 704
            && down.group_size == 64
            && down.out_features.is_multiple_of(2)
            && down.weight.offset.is_multiple_of(16)
        {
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
                out_features: down.out_features as u32,
                in_features: down.in_features as u32,
                group_size: down.group_size as u32,
            };
            let pso = if down.scale_is_bf16 {
                &self.ctx.gemma4().p_moe_q4_down_weighted_k704_bf16
            } else {
                &self.ctx.gemma4().p_moe_q4_down_weighted_k704
            };
            self.encoder.setComputePipelineState(pso);
            self.set_buf(x_slots, 0);
            self.set_buf(topk_ids, 1);
            self.set_buf(topk_weights, 2);
            self.set_buf(&down.weight, 3);
            self.set_buf(&down.scales, 4);
            self.set_buf(&down.biases, 5);
            self.set_buf(out, 6);
            self.set_bytes(&params, 7);
            let rows_per_tg = 4 * 2;
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: down.out_features.div_ceil(rows_per_tg),
                    height: seq_len,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        self.encode_moe_q4_down_weighted(x_slots, topk_ids, topk_weights, down, out, seq_len, top_k);
    }

    pub fn encode_moe_q4_gate_up_geglu(
        &self,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        gate: &MetalStackedMoeWeights,
        up: &MetalStackedMoeWeights,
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
            out_features: gate.out_features as u32,
            in_features: gate.in_features as u32,
            group_size: gate.group_size as u32,
        };
        let pso = if gate.scale_is_bf16 {
            &self.ctx.gemma4().p_moe_q4_gate_up_geglu_u4_bf16
        } else {
            &self.ctx.gemma4().p_moe_q4_gate_up_geglu_u4
        };
        self.encoder.setComputePipelineState(pso);
        self.set_buf(x, 0);
        self.set_buf(topk_ids, 1);
        self.set_buf(&gate.weight, 2);
        self.set_buf(&gate.scales, 3);
        self.set_buf(&gate.biases, 4);
        self.set_buf(&up.weight, 5);
        self.set_buf(&up.scales, 6);
        self.set_buf(&up.biases, 7);
        self.set_buf(out, 8);
        self.set_bytes(&params, 9);
        let rows_per_tg = 4 * 2;
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: gate.out_features.div_ceil(rows_per_tg),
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
    pub fn try_encode_gemma4_moe_prefill_gather(
        &self,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        gate: &MetalStackedMoeWeights,
        up: &MetalStackedMoeWeights,
        down: &MetalStackedMoeWeights,
        moe_hidden: &MetalBuffer,
        down_slots: &MetalBuffer,
        sorted_pairs: &MetalBuffer,
        tile_exp_len: &MetalBuffer,
        tile_start: &MetalBuffer,
        total_tiles: &MetalBuffer,
        out: &MetalBuffer,
        seq_len: usize,
        top_k: usize,
        num_experts: usize,
    ) -> bool {
        #[cfg(not(mllm_metal4))]
        {
            let _ = (
                x, topk_ids, topk_weights, gate, up, down, moe_hidden, down_slots, sorted_pairs,
                tile_exp_len, tile_start, total_tiles, out, seq_len, top_k, num_experts,
            );
            return false;
        }
        #[cfg(mllm_metal4)]
        {
            if seq_len < 4
                || gate.group_size != 64
                || !gate.in_features.is_multiple_of(64)
                || !down.in_features.is_multiple_of(64)
            {
                return false;
            }
            let use_bm32 = gate.scale_is_bf16
                && down.scale_is_bf16
                && (seq_len * top_k) >= num_experts * 20;
            let bm = if use_bm32 { 32usize } else { 16usize };
            self.encode_moe_build_expert_tiles(
                topk_ids,
                sorted_pairs,
                tile_exp_len,
                tile_start,
                total_tiles,
                seq_len * top_k,
                num_experts,
                bm,
            );
            let max_tiles = num_experts + (seq_len * top_k) / bm;

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MoeLinearParams {
                seq_len: u32,
                top_k: u32,
                out_features: u32,
                in_features: u32,
                group_size: u32,
            }
            let p_gu = MoeLinearParams {
                seq_len: seq_len as u32,
                top_k: top_k as u32,
                out_features: gate.out_features as u32,
                in_features: gate.in_features as u32,
                group_size: gate.group_size as u32,
            };
            let pso_gu = if use_bm32 {
                &self.ctx.gemma4().p_moe_gather_qmm_gate_up_geglu_bm32_bf16
            } else if gate.scale_is_bf16 {
                &self.ctx.gemma4().p_moe_gather_qmm_gate_up_geglu_bf16
            } else {
                &self.ctx.gemma4().p_moe_gather_qmm_gate_up_geglu
            };
            self.encoder.setComputePipelineState(pso_gu);
            self.set_buf(x, 0);
            self.set_buf(sorted_pairs, 1);
            self.set_buf(tile_exp_len, 2);
            self.set_buf(tile_start, 3);
            self.set_buf(total_tiles, 4);
            self.set_buf(&gate.weight, 5);
            self.set_buf(&gate.scales, 6);
            self.set_buf(&gate.biases, 7);
            self.set_buf(&up.weight, 8);
            self.set_buf(&up.scales, 9);
            self.set_buf(&up.biases, 10);
            self.set_buf(moe_hidden, 11);
            self.set_bytes(&p_gu, 12);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gate.out_features.div_ceil(64),
                    height: max_tiles,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

            if use_bm32 {
                let p_dn = MoeLinearParams {
                    seq_len: seq_len as u32,
                    top_k: top_k as u32,
                    out_features: down.out_features as u32,
                    in_features: down.in_features as u32,
                    group_size: down.group_size as u32,
                };
                self.encoder
                    .setComputePipelineState(&self.ctx.gemma4().p_moe_gather_qmm_down_bm32_bf16);
                self.set_buf(moe_hidden, 0);
                self.set_buf(sorted_pairs, 1);
                self.set_buf(tile_exp_len, 2);
                self.set_buf(tile_start, 3);
                self.set_buf(total_tiles, 4);
                self.set_buf(&down.weight, 5);
                self.set_buf(&down.scales, 6);
                self.set_buf(&down.biases, 7);
                self.set_buf(down_slots, 8);
                self.set_bytes(&p_dn, 9);
                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: down.out_features.div_ceil(64),
                        height: max_tiles,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                self.encode_moe_gather_qmm_down(
                    moe_hidden,
                    sorted_pairs,
                    tile_exp_len,
                    tile_start,
                    total_tiles,
                    down,
                    down_slots,
                    seq_len,
                    top_k,
                    max_tiles,
                    bm,
                );
            }

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MoeReduceSharedParams {
                seq_len: u32,
                top_k: u32,
                dim: u32,
            }
            let p_red = MoeReduceSharedParams {
                seq_len: seq_len as u32,
                top_k: top_k as u32,
                dim: down.out_features as u32,
            };
            self.encoder
                .setComputePipelineState(&self.ctx.gemma4().p_moe_reduce_weighted_f16);
            self.set_buf(down_slots, 0);
            self.set_buf(topk_weights, 1);
            self.set_buf(out, 2);
            self.set_bytes(&p_red, 3);
            let tg_x = down.out_features.min(256);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: down.out_features.div_ceil(tg_x),
                    height: seq_len,
                    depth: 1,
                },
                MTLSize {
                    width: tg_x,
                    height: 1,
                    depth: 1,
                },
            );
            true
        }
    }

    pub fn encode_gemma4_vision_add_pos_embed(
        &self,
        hidden: &MetalBuffer,
        pos_table: &MetalBuffer,
        positions: &MetalBuffer,
        num_patches: usize,
        hidden_size: usize,
        pos_table_len: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4VisPosParams {
            num_patches: u32,
            hidden_size: u32,
            pos_table_len: u32,
        }
        let params = Gemma4VisPosParams {
            num_patches: num_patches as u32,
            hidden_size: hidden_size as u32,
            pos_table_len: pos_table_len as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_vision_add_pos_embed);
        self.set_buf(hidden, 0);
        self.set_buf(pos_table, 1);
        self.set_buf(positions, 2);
        self.set_bytes(&params, 3);
        let tg_x = hidden_size.min(256);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: hidden_size.div_ceil(tg_x),
                height: num_patches,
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
    pub fn encode_gemma4_vision_qkv_norm_rope_pack(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        positions: &MetalBuffer,
        qkv_out: &MetalBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        rope_theta: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4VisQkvParams {
            seq_len: u32,
            num_heads: u32,
            head_dim: u32,
            eps: f32,
            rope_theta: f32,
        }
        let params = Gemma4VisQkvParams {
            seq_len: seq_len as u32,
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            eps,
            rope_theta,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_vision_qkv_norm_rope_pack);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(q_norm_w, 3);
        self.set_buf(k_norm_w, 4);
        self.set_buf(positions, 5);
        self.set_buf(qkv_out, 6);
        self.set_bytes(&params, 7);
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gemma4_vision_pool_std_norm(
        &self,
        hidden: &MetalBuffer,
        std_bias: &MetalBuffer,
        std_scale: &MetalBuffer,
        out: &MetalBuffer,
        patch_h: usize,
        patch_w: usize,
        pool_k: usize,
        hidden_size: usize,
        standardize: bool,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Gemma4VisPoolParams {
            patch_h: u32,
            patch_w: u32,
            pool_k: u32,
            hidden_size: u32,
            standardize: u32,
            root_hidden: f32,
            eps: f32,
        }
        let params = Gemma4VisPoolParams {
            patch_h: patch_h as u32,
            patch_w: patch_w as u32,
            pool_k: pool_k as u32,
            hidden_size: hidden_size as u32,
            standardize: u32::from(standardize),
            root_hidden: (hidden_size as f32).sqrt(),
            eps,
        };
        let out_tokens = (patch_h / pool_k) * (patch_w / pool_k);
        self.encoder
            .setComputePipelineState(&self.ctx.gemma4().p_gemma4_vision_pool_std_norm);
        self.set_buf(hidden, 0);
        self.set_buf(std_bias, 1);
        self.set_buf(std_scale, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_tokens,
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
