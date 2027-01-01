use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputePipelineState;

// ============================================================================
// MetalContext: Device, CommandQueue, Precompiled Pipeline States
// ============================================================================

/// Lazily compiled Qwen 3.5 Hybrid & Vision Tower compute pipelines so dense models
/// (Qwen2.5 / Llama3 / Qwen3) don't pay pipeline compilation latency for unused shaders!
pub(super) struct Qwen35Pipelines {
    pub(super) p_qmv_mlx_q4_quad: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_quad_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_quad_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_quad_2r_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_quad_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_quad_rms_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_flash_attn_prefill_m4_d256: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_split_q_and_gate: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_mul_sigmoid_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_mrope_partial_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_mrope_k_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_q_split_norm_mrope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_k_norm_mrope_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_causal_conv1d_silu_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_l2_norm_qk_deltanet: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gated_delta_recurrence: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gated_delta_recurrence_packed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gated_delta_decode_fused: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_rms_norm_gated_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_router_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_swiglu_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_swiglu_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_add_shared_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k512_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k512_add_shared_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k512_add_shared_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k512_add_shared_res_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_add_sigmoid_gated_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_build_expert_tiles: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_gate_up_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_gate_up_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_down: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_down_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_reduce_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_layer_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_layer_norm_residual: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_gemm_f16_bf16_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_vision_qkv_rope_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_vision_sdpa_bidirectional: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_vision_flash_attn_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gelu_tanh_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gelu_exact_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_splice_vision_embeds: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

pub(super) struct Packed3BPsos {
    pub(super) p_rms_norm_1tg_k2048: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_packed_q4_qkv_k2048_2r_notg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_gqa_turbo_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_turbo_reduce_1tg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_packed_q4_k2048_2r_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_packed_q4_swiglu_k2048_notg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_packed_q4_1r_u4_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_packed_q4_argmax_k2048_2r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

pub(super) struct Gemma4Psos {
    pub(super) p_scale_f16_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_geglu_f16_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_logit_softcap_f32_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_rms_norm_no_scale_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_post_norm_add_scale_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_moe_post_combine_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_qkv_norm_rope_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_gemma4_flash_attn_prefill_m4_d256: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_gemma4_flash_attn_prefill_m4_d512: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_sdpa_decode_splitkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_sdpa_decode_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_moe_router_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_geglu_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_gate_up_geglu_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k704: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_q4_down_weighted_k704_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_geglu_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_geglu_2r_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_gate_up_geglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_gate_up_geglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_gate_up_geglu_bm32_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_moe_gather_qmm_down_bm32_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_moe_reduce_weighted_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_vision_add_pos_embed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_vision_qkv_norm_rope_pack: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_gemma4_vision_pool_std_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// Lazily compiled hot-path GGUF decode, QK-norm, and Paged KV batching pipelines.
pub(super) struct GgufPagedPsos {
    pub(super) p_qmv_gguf_q8_0: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q8_0_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k_batched: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k_batched_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k_batched: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k_batched_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_qkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q8_0_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q8_0_argmax: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q4_k_argmax: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_gguf_q6_k_argmax: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qk_norm_rope_kv_write_d128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_1pass_qk_norm_rope_d128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_paged_rope_qk_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_paged_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_prefill_paged_causal: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

