use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::MetalBuffer;
use crate::metal::params::*;

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_causal(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
        max_seq_len: usize,
    ) {
        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: 1,
        };

        // Metal 4 M5 Neural Accelerator Tiled FlashAttention-2 for prefill (seq_len >= 16)!
        #[cfg(mllm_metal4)]
        if seq_len >= 16 && (head_dim == 64 || head_dim == 128 || head_dim == 256) {
            let pipe = match head_dim {
                64 => &self.ctx.p_flash_attn_prefill_m4_d64,
                128 => &self.ctx.p_flash_attn_prefill_m4_d128,
                _ => &self.ctx.q35().p_flash_attn_prefill_m4_d256,
            };
            self.encoder.setComputePipelineState(pipe);
            self.set_buf(q, 0);
            self.set_buf(k_cache, 1);
            self.set_buf(v_cache, 2);
            self.set_buf(out, 3);
            self.set_bytes(&params, 4);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: n_heads,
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
            .setComputePipelineState(&self.ctx.p_sdpa_causal);
        self.set_buf(q, 0);
        self.set_buf(k_cache, 1);
        self.set_buf(v_cache, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);

        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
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

    /// GQA-Grouped Multi-Threadgroup Split-KV FlashDecoding for `seq_len == 1`.
    /// Loads each K/V tile ONCE per GQA group (cutting KV reads by 7x-8x on Qwen2.5!)
    /// while splitting KV across `num_splits` threadgroups to saturate all M5 GPU cores.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_splitkv(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        let gqa = n_heads / n_kv_heads;
        if gqa > 8 {
            // Fallback for extreme GQA ratios > 8
            self.encode_sdpa_causal(
                q,
                k_cache,
                v_cache,
                out,
                n_heads,
                n_kv_heads,
                head_dim,
                start_pos,
                1,
                max_seq_len,
            );
            return;
        }

        let attend_len = start_pos + 1;
        // Single-Pass 4x-unrolled FlashDecoding for short/medium contexts (<= 1024):
        // eliminates second reduce kernel + extra memoryBarrier + partial_m/l/o DRAM writes!
        if attend_len <= 1024 && head_dim <= 256 && head_dim.is_multiple_of(4) {
            let params = SdpaParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                start_pos: start_pos as u32,
                seq_len: 1,
                max_seq_len: max_seq_len as u32,
                scale: 1.0f32 / (head_dim as f32).sqrt(),
                num_splits: 1,
            };
            self.encoder
                .setComputePipelineState(&self.ctx.lazy_pso("sdpa_decode_1pass"));
            self.set_buf(q, 0);
            self.set_buf(k_cache, 1);
            self.set_buf(v_cache, 2);
            self.set_buf(out, 3);
            self.set_bytes(&params, 4);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: n_heads,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 256, // 8 simdgroups per head
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }

        let num_splits: usize = if attend_len >= 1024 {
            32
        } else if attend_len >= 256 {
            16
        } else {
            8
        };

        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: num_splits as u32,
        };

        // Stage 1: GQA-grouped Split-KV attention across (n_kv_heads x num_splits) threadgroups
        self.encoder
            .setComputePipelineState(&self.ctx.lazy_pso("sdpa_decode_gqa_splitkv"));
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

        self.barrier();

        // Stage 2: log-sum-exp combine across splits -> F16 out
        self.encoder
            .setComputePipelineState(&self.ctx.p_sdpa_decode_reduce);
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

    /// Fused RoPE(Q, K) + KV Cache Write + Single-Pass 4x-Unrolled Multi-Simdgroup FlashDecoding.
    /// Eliminates the separate `rope_qk_and_kv_write` dispatch and barrier on decode (`seq_len == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_1pass_rope(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: 1,
        };
        let pipe = if head_dim == 64 {
            &self.ctx.p_sdpa_decode_1pass_rope_d64
        } else {
            &self.ctx.p_sdpa_decode_1pass_rope
        };
        self.encoder.setComputePipelineState(pipe);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(k_cache, 3);
        self.set_buf(v_cache, 4);
        self.set_buf(inv_freq, 5);
        self.set_buf(out, 6);
        self.set_bytes(&params, 7);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256, // 8 simdgroups per head
                height: 1,
                depth: 1,
            },
        );
    }

    /// Fused Per-Head QK-RMSNorm + RoPE + KV Cache Write + Single-Pass Decode SDPA (`head_dim == 128`, `ctx <= 1024`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_1pass_qk_norm_rope_d128(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        start_pos: usize,
        max_seq_len: usize,
        eps: f32,
    ) {
        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: 128,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (128.0f32).sqrt(),
            num_splits: 1,
        };
        let pipe = self.ctx.lazy_pso("sdpa_decode_1pass_qk_norm_rope_d128");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(q_norm_w, 3);
        self.set_buf(k_norm_w, 4);
        self.set_buf(k_cache, 5);
        self.set_buf(v_cache, 6);
        self.set_buf(inv_freq, 7);
        self.set_buf(out, 8);
        self.set_bytes(&params, 9);
        self.set_bytes(&eps, 10);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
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

    /// Unified Paged KV Write + optional QK-Norm + RoPE for `n_tokens` tokens
    /// (works for both 1-sequence prefill and `B`-sequence continuous batching decode).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_paged_rope_qk_and_kv_write(
        &self,
        q_io: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        q_norm_w: Option<&MetalBuffer>,
        k_norm_w: Option<&MetalBuffer>,
        k_pool: &MetalBuffer,
        v_pool: &MetalBuffer,
        inv_freq: &MetalBuffer,
        positions: &MetalBuffer,
        slot_mapping: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        n_tokens: usize,
        eps: f32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PagedRopeWriteParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_tokens: u32,
            has_qk_norm: u32,
            eps: f32,
        }
        let has_qk = q_norm_w.is_some() && k_norm_w.is_some();
        let params = PagedRopeWriteParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            n_tokens: n_tokens as u32,
            has_qk_norm: u32::from(has_qk),
            eps,
        };
        let pipe = self.ctx.lazy_pso("paged_rope_qk_and_kv_write");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q_io, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(q_norm_w.unwrap_or(&self.ctx.dummy_buf), 3);
        self.set_buf(k_norm_w.unwrap_or(&self.ctx.dummy_buf), 4);
        self.set_buf(k_pool, 5);
        self.set_buf(v_pool, 6);
        self.set_buf(inv_freq, 7);
        self.set_buf(positions, 8);
        self.set_buf(slot_mapping, 9);
        self.set_bytes(&params, 10);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads + n_kv_heads,
                height: n_tokens,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Batched Paged Decode SDPA across `batch_size` concurrent active sequences.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_paged_batch(
        &self,
        q: &MetalBuffer,
        k_pool: &MetalBuffer,
        v_pool: &MetalBuffer,
        block_tables: &MetalBuffer,
        context_lens: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        batch_size: usize,
        max_blocks_per_seq: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PagedSdpaParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            batch_or_seq: u32,
            max_blocks_per_seq: u32,
            start_pos: u32,
            scale: f32,
        }
        let params = PagedSdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            batch_or_seq: batch_size as u32,
            max_blocks_per_seq: max_blocks_per_seq as u32,
            start_pos: 0,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        let pipe = self.ctx.lazy_pso("sdpa_decode_paged_batch");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q, 0);
        self.set_buf(k_pool, 1);
        self.set_buf(v_pool, 2);
        self.set_buf(block_tables, 3);
        self.set_buf(context_lens, 4);
        self.set_buf(out, 5);
        self.set_bytes(&params, 6);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
                height: batch_size,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Paged Causal Prefill SDPA for 1 sequence of `seq_len` tokens starting at `start_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_prefill_paged_causal(
        &self,
        q: &MetalBuffer,
        k_pool: &MetalBuffer,
        v_pool: &MetalBuffer,
        block_table: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        start_pos: usize,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PagedSdpaParams {
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            batch_or_seq: u32,
            max_blocks_per_seq: u32,
            start_pos: u32,
            scale: f32,
        }
        let params = PagedSdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            batch_or_seq: seq_len as u32,
            max_blocks_per_seq: 0,
            start_pos: start_pos as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        let pipe = self.ctx.lazy_pso("sdpa_prefill_paged_causal");
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q, 0);
        self.set_buf(k_pool, 1);
        self.set_buf(v_pool, 2);
        self.set_buf(block_table, 3);
        self.set_buf(out, 4);
        self.set_bytes(&params, 5);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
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

    /// Fused RoPE(Q,K) + KV Cache Write + GQA Split-KV FlashDecoding for `head_dim == 128`, `gqa <= 8`.
    /// Cuts redundant KV cache reads by `gqa` (8x on Qwen2.5-3B) while saturating all GPU cores!
    /// Zero-SRAM Register-RoPE + GQA Split-KV FlashDecoding (`head_dim == 128`, `n_heads <= 32`)
    /// with 1-TG 512-thread reduction and precomputed `rope_cs` (0 GPU trig instructions!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_gqa_turbo_split(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        rope_cs: &MetalBuffer,
        rope_cs_byte_offset: usize,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        let attend_len = start_pos + 1;
        let gqa = n_heads / n_kv_heads;
        let num_splits: usize = if attend_len >= 256 {
            if n_kv_heads == 2 { 20 } else { 16 }
        } else {
            4
        };
        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: num_splits as u32,
        };
        let p3b = self.ctx.packed3b();
        self.encoder.setComputePipelineState(&p3b.p_sdpa_gqa_turbo_split);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(k_cache, 3);
        self.set_buf(v_cache, 4);
        self.set_buf_with_extra_offset(rope_cs, rope_cs_byte_offset, 5);
        self.set_buf(partial_m, 6);
        self.set_buf(partial_l, 7);
        self.set_buf(partial_o, 8);
        self.set_bytes(&params, 9);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: n_kv_heads, height: num_splits, depth: 1 },
            MTLSize { width: gqa * 32, height: 1, depth: 1 },
        );
        self.barrier();

        self.encoder.setComputePipelineState(&p3b.p_sdpa_turbo_reduce_1tg);
        self.set_buf(partial_m, 0);
        self.set_buf(partial_l, 1);
        self.set_buf(partial_o, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: 1, height: 1, depth: 1 },
            MTLSize { width: n_heads * 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_gqa_rope_split(
        &self,
        q_in: &MetalBuffer,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        inv_freq: &MetalBuffer,
        partial_m: &MetalBuffer,
        partial_l: &MetalBuffer,
        partial_o: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        let attend_len = start_pos + 1;
        let gqa = n_heads / n_kv_heads;
        let num_splits: usize = if attend_len >= 256 {
            16
        } else {
            4
        };
        let params = SdpaParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: 1,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            num_splits: num_splits as u32,
        };
        self.encoder
            .setComputePipelineState(&self.ctx.p_sdpa_decode_gqa_rope_split);
        self.set_buf(q_in, 0);
        self.set_buf(k_in, 1);
        self.set_buf(v_in, 2);
        self.set_buf(k_cache, 3);
        self.set_buf(v_cache, 4);
        self.set_buf(inv_freq, 5);
        self.set_buf(partial_m, 6);
        self.set_buf(partial_l, 7);
        self.set_buf(partial_o, 8);
        self.set_bytes(&params, 9);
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

        self.barrier();

        self.encoder
            .setComputePipelineState(&self.ctx.p_sdpa_decode_reduce);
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

}
