use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use dispatch2::DispatchData;
use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLEvent,
    MTLLibrary, MTLPipelineOption, MTLResourceOptions, MTLSize,
};

use crate::dtype::DType;
use crate::error::{CoreError, Result};
use crate::tensor::{Storage, Tensor, WeightMatrix};

const METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mllm.metallib"));

/// Default Apple Silicon buffer options: unified memory shared between CPU & GPU,
/// with automatic driver hazard tracking disabled (we place explicit memory barriers).
const SHARED_UNTRACKED: MTLResourceOptions = MTLResourceOptions(
    MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);

// ============================================================================
// C-ABI Parameter Structs (exact match to shaders/mllm.metal)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedQuantParams {
    seq_len: u32,
    hidden_size: u32,
    group_size: u32,
    bits: u32,
    scale_is_bf16: u32,
    bias_is_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedDenseParams {
    seq_len: u32,
    hidden_size: u32,
    dtype_tag: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormParams {
    rows: u32,
    dim: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeParams {
    n_heads: u32,
    head_dim: u32,
    start_pos: u32,
    seq_len: u32,
    max_seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LinearQuantParams {
    seq_len: u32,
    out_features: u32,
    in_features: u32,
    group_size: u32,
    bits: u32,
    scale_is_bf16: u32,
    bias_is_bf16: u32,
    has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkvQuantParams {
    q_out: u32,
    k_out: u32,
    v_out: u32,
    in_features: u32,
    group_size: u32,
    has_q_bias: u32,
    has_k_bias: u32,
    has_v_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LinearDenseParams {
    seq_len: u32,
    out_features: u32,
    in_features: u32,
    dtype_tag: u32,
    has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdpaParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    seq_len: u32,
    max_seq_len: u32,
    scale: f32,
    num_splits: u32,
}

// ============================================================================
// Metal Buffer & Weight Matrix Abstractions
// ============================================================================

/// A view `[offset .. offset + len]` into a Metal unified-memory buffer.
/// Keeps any backing `Arc<Mmap>` alive for the lifetime of the GPU buffer.
#[derive(Clone)]
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
    len: usize,
    _mmap_keepalive: Option<Arc<Mmap>>,
}

impl MetalBuffer {
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn slice(&self, byte_offset: usize, byte_len: usize) -> Self {
        debug_assert!(byte_offset + byte_len <= self.len);
        Self {
            raw: self.raw.clone(),
            offset: self.offset + byte_offset,
            len: byte_len,
            _mmap_keepalive: self._mmap_keepalive.clone(),
        }
    }

    #[inline]
    pub fn as_f32_slice(&self) -> &[f32] {
        let base = self.raw.contents().as_ptr() as *const u8;
        unsafe {
            let ptr = base.add(self.offset) as *const f32;
            std::slice::from_raw_parts(ptr, self.len / 4)
        }
    }

    #[inline]
    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            let ptr = base.add(self.offset) as *mut f32;
            std::slice::from_raw_parts_mut(ptr, self.len / 4)
        }
    }

    #[inline]
    pub fn to_f32_vec_from_f16(&self) -> Vec<f32> {
        let base = self.raw.contents().as_ptr() as *const u8;
        let slice = unsafe {
            let ptr = base.add(self.offset) as *const u16;
            std::slice::from_raw_parts(ptr, self.len / 2)
        };
        slice
            .iter()
            .map(|&bits| half::f16::from_bits(bits).to_f32())
            .collect()
    }

    #[inline]
    pub fn as_u16_slice(&self) -> &[u16] {
        let base = self.raw.contents().as_ptr() as *const u8;
        unsafe {
            let ptr = base.add(self.offset) as *const u16;
            std::slice::from_raw_parts(ptr, self.len / 2)
        }
    }

    #[inline]
    pub fn as_u16_slice_mut(&mut self) -> &mut [u16] {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            let ptr = base.add(self.offset) as *mut u16;
            std::slice::from_raw_parts_mut(ptr, self.len / 2)
        }
    }

    #[inline]
    pub fn as_u32_slice(&self) -> &[u32] {
        let base = self.raw.contents().as_ptr() as *const u8;
        unsafe {
            let ptr = base.add(self.offset) as *const u32;
            std::slice::from_raw_parts(ptr, self.len / 4)
        }
    }

    #[inline]
    pub fn as_u32_slice_mut(&mut self) -> &mut [u32] {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            let ptr = base.add(self.offset) as *mut u32;
            std::slice::from_raw_parts_mut(ptr, self.len / 4)
        }
    }

    #[inline]
    pub fn as_i32_slice_mut(&mut self) -> &mut [i32] {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            let ptr = base.add(self.offset) as *mut i32;
            std::slice::from_raw_parts_mut(ptr, self.len / 4)
        }
    }

    #[inline]
    pub fn zero_fill(&mut self) {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe {
            std::ptr::write_bytes(base.add(self.offset), 0, self.len);
        }
    }

    #[inline]
    pub fn copy_from_offset(&mut self, src: &MetalBuffer, src_byte_offset: usize, byte_len: usize) {
        assert!(byte_len <= self.len);
        assert!(src_byte_offset + byte_len <= src.len);
        let src_ptr = unsafe { (src.raw.contents().as_ptr() as *const u8).add(src.offset + src_byte_offset) };
        let dst_ptr = unsafe { (self.raw.contents().as_ptr() as *mut u8).add(self.offset) };
        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, byte_len);
        }
    }

    #[inline]
    pub fn write_f16_from_f32(&mut self, data: &[f32]) {
        assert!(data.len() * 2 <= self.len);
        let base = self.raw.contents().as_ptr() as *mut u8;
        let dst = unsafe {
            let ptr = base.add(self.offset) as *mut u16;
            std::slice::from_raw_parts_mut(ptr, data.len())
        };
        for (d, &v) in dst.iter_mut().zip(data.iter()) {
            *d = half::f16::from_f32(v).to_bits();
        }
    }
}

/// Stacked 3D MLX 4-bit quantized expert weight matrix `[num_experts, out_features, in_features]`.
pub struct MetalStackedMoeWeights {
    pub weight: MetalBuffer,
    pub scales: MetalBuffer,
    pub biases: MetalBuffer,
    pub num_experts: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub bits: u32,
    pub group_size: usize,
    pub scale_is_bf16: bool,
    pub byte_len: usize,
}

pub enum MetalWeightMatrix {
    Dense {
        weight: MetalBuffer,
        dtype_tag: u32,
        out_features: usize,
        in_features: usize,
        byte_len: usize,
    },
    Quantized {
        weight: MetalBuffer,
        scales: MetalBuffer,
        biases: MetalBuffer,
        bits: u32,
        group_size: usize,
        out_features: usize,
        in_features: usize,
        scale_is_bf16: u32,
        bias_is_bf16: u32,
        byte_len: usize,
    },
}

/// Byte stride per row for single-stream row-packed 4-bit (g=64, f16 scales/biases) weights.
#[inline]
pub const fn packed_q4_g64_row_bytes(in_features: usize) -> usize {
    ((in_features / 2 + in_features / 16) + 15) & !15
}

impl MetalWeightMatrix {
    pub fn is_packable_q4_g64_f16(&self) -> bool {
        matches!(
            self,
            MetalWeightMatrix::Quantized {
                weight,
                bits: 4,
                group_size: 64,
                in_features,
                scale_is_bf16: 0,
                bias_is_bf16: 0,
                ..
            } if in_features.is_multiple_of(64) && weight.offset.is_multiple_of(16)
        )
    }

    pub fn byte_len(&self) -> usize {
        match self {
            MetalWeightMatrix::Dense { byte_len, .. } => *byte_len,
            MetalWeightMatrix::Quantized { byte_len, .. } => *byte_len,
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        match self {
            MetalWeightMatrix::Dense {
                out_features,
                in_features,
                ..
            }
            | MetalWeightMatrix::Quantized {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        }
    }
}

// ============================================================================
// MetalContext: Device, CommandQueue, Precompiled Pipeline States
// ============================================================================

/// Lazily compiled Qwen 3.5 Hybrid & Vision Tower compute pipelines so dense models
/// (Qwen2.5 / Llama3 / Qwen3) don't pay pipeline compilation latency for unused shaders!
struct Qwen35Pipelines {
    p_qmv_mlx_q4_quad: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_quad_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_quad_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_quad_2r_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_quad_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_quad_rms_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d256: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_split_q_and_gate: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mul_sigmoid_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mrope_partial_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mrope_k_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_q_split_norm_mrope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_k_norm_mrope_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_causal_conv1d_silu_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_l2_norm_qk_deltanet: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gated_delta_recurrence: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gated_delta_recurrence_packed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gated_delta_decode_fused: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_gated_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_router_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_add_shared_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k512_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k512_add_shared_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k512_add_shared_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k512_add_shared_res_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add_sigmoid_gated_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_build_expert_tiles: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_gate_up_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_gate_up_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_down: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_down_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_reduce_add_shared: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_layer_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_layer_norm_residual: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_f16_bf16_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_vision_qkv_rope_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_vision_sdpa_bidirectional: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_vision_flash_attn_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gelu_tanh_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gelu_exact_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_splice_vision_embeds: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct Packed3BPsos {
    p_rms_norm_1tg_k2048: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_packed_q4_qkv_k2048_2r_notg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_gqa_turbo_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_turbo_reduce_1tg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_packed_q4_k2048_2r_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_packed_q4_swiglu_k2048_notg: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_packed_q4_1r_u4_res: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_packed_q4_argmax_k2048_2r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

struct Gemma4Psos {
    p_scale_f16_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_geglu_f16_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_logit_softcap_f32_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_no_scale_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_post_norm_add_scale_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_moe_post_combine_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_qkv_norm_rope_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemma4_flash_attn_prefill_m4_d256: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemma4_flash_attn_prefill_m4_d512: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_sdpa_decode_splitkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_sdpa_decode_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_moe_router_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_geglu_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_geglu_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k704: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_k704_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_geglu_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_geglu_2r_u4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_gate_up_geglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_gate_up_geglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_gate_up_geglu_bm32_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_moe_gather_qmm_down_bm32_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_reduce_weighted_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_vision_add_pos_embed: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_vision_qkv_norm_rope_pack: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gemma4_vision_pool_std_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    event_val: Cell<u64>,
    dummy_buf: MetalBuffer,

    // Hot eager PSOs (~25 kernels used on standard 4-bit F16 Qwen2.5/Llama3 prefill & decode).
    // All BF16-scale, f32-out, dense, Q8, and fallback PSOs compile lazily on first use!
    p_embedding_mlx_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_residual: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rope_qk_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_g64_1r: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_argmax_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_argmax_u4_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_argmax_rms_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_argmax_rms_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_qkv_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_qkv_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_qkv_rms_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu_1r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu_1r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu_2r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmm_mlx_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_quant_x_row_i8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_dq_q4_to_i8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_i8_m4_64x128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_i8_m4_64x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_causal: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_1pass_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_1pass_rope_d64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_gqa_rope_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_swiglu_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_stage2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    lazy_psos: RefCell<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    q35: OnceCell<Qwen35Pipelines>,
    packed3b: OnceCell<Packed3BPsos>,
    gemma4: OnceCell<Gemma4Psos>,
}

fn check_cmd_buf_status(cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>) {
    if cmd_buf.status() == MTLCommandBufferStatus::Error {
        let detail = cmd_buf
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| "unknown Metal GPU error".to_string());
        panic!("Metal GPU command buffer failed: {detail}");
    }
}

/// Handle to an asynchronously committed Metal command buffer for zero-bubble pipelining.
pub struct InFlightCmd {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl InFlightCmd {
    pub fn wait(self) {
        self.cmd_buf.waitUntilCompleted();
        check_cmd_buf_status(&self.cmd_buf);
    }
}

impl MetalContext {
    fn compile_pipeline_batch(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        kernel_names: &[&'static str],
    ) -> Result<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>> {
        struct SyncPtr<T>(*const T);
        impl<T> SyncPtr<T> {
            unsafe fn as_ref(&self) -> &T {
                unsafe { &*self.0 }
            }
        }
        unsafe impl<T> Send for SyncPtr<T> {}
        unsafe impl<T> Sync for SyncPtr<T> {}

        let dev_ptr = SyncPtr(device as *const ProtocolObject<dyn MTLDevice>);
        let lib_ptr = SyncPtr(library as *const ProtocolObject<dyn MTLLibrary>);
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(8);
        let chunk_sz = kernel_names.len().div_ceil(n_threads);

        let mut compiled = HashMap::with_capacity(kernel_names.len());
        let results: Vec<Result<Vec<(&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>)>>> =
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in kernel_names.chunks(chunk_sz) {
                    let dp = SyncPtr(dev_ptr.0);
                    let lp = SyncPtr(lib_ptr.0);
                    handles.push(s.spawn(move || {
                        let dev = unsafe { dp.as_ref() };
                        let lib = unsafe { lp.as_ref() };
                        let mut out = Vec::with_capacity(chunk.len());
                        for &name in chunk {
                            let ns_name = NSString::from_str(name);
                            let func = lib.newFunctionWithName(&ns_name).ok_or_else(|| {
                                CoreError::Metal(format!("Metal kernel function '{name}' not found"))
                            })?;
                            let desc = MTLComputePipelineDescriptor::new();
                            desc.setComputeFunction(Some(&func));
                            let simd_aligned = name.starts_with("qmv_packed_")
                                || name == "rms_norm_1tg_k2048"
                                || name == "sdpa_gqa_turbo_split"
                                || name == "sdpa_turbo_reduce_1tg";
                            if simd_aligned {
                                unsafe {
                                    desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
                                }
                            }
                            let pso = dev
                                .newComputePipelineStateWithDescriptor_options_reflection_error(
                                    &desc,
                                    MTLPipelineOption::None,
                                    None,
                                )
                                .map_err(|e| {
                                    CoreError::Metal(format!(
                                        "failed to create pipeline for '{name}': {e:?}"
                                    ))
                                })?;
                            out.push((name, pso));
                        }
                        Ok(out)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("pipeline init thread panicked"))
                    .collect()
            });
        for chunk_res in results {
            for (name, pso) in chunk_res? {
                compiled.insert(name, pso);
            }
        }
        Ok(compiled)
    }

    fn lazy_pso(&self, name: &'static str) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
        if let Some(p) = self.lazy_psos.borrow().get(name) {
            return p.clone();
        }
        let ns_name = NSString::from_str(name);
        let func = self
            .library
            .newFunctionWithName(&ns_name)
            .unwrap_or_else(|| panic!("Metal kernel function '{name}' not found"));
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .unwrap_or_else(|e| panic!("failed to create pipeline for '{name}': {e:?}"));
        self.lazy_psos.borrow_mut().insert(name, pso.clone());
        pso
    }

    fn q35(&self) -> &Qwen35Pipelines {
        self.q35.get_or_init(|| {
            let names: &[&'static str] = &[
                "qmv_mlx_q4_quad",
                "qmv_mlx_q4_quad_bf16",
                "qmv_mlx_q4_quad_2r_u4",
                "qmv_mlx_q4_quad_2r_u4_bf16",
                "qmv_mlx_q4_quad_rms",
                "qmv_mlx_q4_quad_rms_bf16",
                #[cfg(mllm_metal4)]
                "flash_attn_prefill_m4_d256",
                "split_q_and_gate",
                "mul_sigmoid_inplace",
                "mrope_partial_inplace",
                "mrope_k_and_kv_write",
                "q_split_norm_mrope",
                "k_norm_mrope_kv_write",
                "causal_conv1d_silu_split",
                "l2_norm_qk_deltanet",
                "gated_delta_recurrence",
                "gated_delta_recurrence_packed",
                "gated_delta_decode_fused",
                "rms_norm_gated_silu",
                "moe_router_topk",
                "moe_q4_gate_up_swiglu",
                "moe_q4_gate_up_swiglu_bf16",
                "moe_q4_gate_up_swiglu_u4",
                "moe_q4_gate_up_swiglu_u4_bf16",
                "moe_q4_down_weighted",
                "moe_q4_down_weighted_bf16",
                "moe_q4_down_weighted_add_shared",
                "moe_q4_down_weighted_add_shared_bf16",
                "moe_q4_down_weighted_k512_add_shared",
                "moe_q4_down_weighted_k512_add_shared_bf16",
                "moe_q4_down_weighted_k512_add_shared_res",
                "moe_q4_down_weighted_k512_add_shared_res_bf16",
                "add_sigmoid_gated_inplace",
                "moe_build_expert_tiles",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_gate_up_swiglu",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_gate_up_swiglu_bf16",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_down",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_down_bf16",
                "moe_reduce_add_shared",
                "layer_norm",
                "layer_norm_residual",
                #[cfg(mllm_metal4)]
                "gemm_f16_bf16_m4",
                "vision_qkv_rope_inplace",
                "vision_sdpa_bidirectional",
                #[cfg(mllm_metal4)]
                "vision_flash_attn_m4",
                "gelu_tanh_inplace",
                "gelu_exact_inplace",
                "splice_vision_embeds",
            ];
            let mut compiled = Self::compile_pipeline_batch(&self.device, &self.library, names)
                .expect("failed to compile Qwen 3.5 / Vision Metal pipelines");
            let mut take_pso = |name: &'static str| compiled.remove(name).expect("missing q35 pipeline");
            Qwen35Pipelines {
                p_qmv_mlx_q4_quad: take_pso("qmv_mlx_q4_quad"),
                p_qmv_mlx_q4_quad_bf16: take_pso("qmv_mlx_q4_quad_bf16"),
                p_qmv_mlx_q4_quad_2r_u4: take_pso("qmv_mlx_q4_quad_2r_u4"),
                p_qmv_mlx_q4_quad_2r_u4_bf16: take_pso("qmv_mlx_q4_quad_2r_u4_bf16"),
                p_qmv_mlx_q4_quad_rms: take_pso("qmv_mlx_q4_quad_rms"),
                p_qmv_mlx_q4_quad_rms_bf16: take_pso("qmv_mlx_q4_quad_rms_bf16"),
                #[cfg(mllm_metal4)]
                p_flash_attn_prefill_m4_d256: take_pso("flash_attn_prefill_m4_d256"),
                p_split_q_and_gate: take_pso("split_q_and_gate"),
                p_mul_sigmoid_inplace: take_pso("mul_sigmoid_inplace"),
                p_mrope_partial_inplace: take_pso("mrope_partial_inplace"),
                p_mrope_k_and_kv_write: take_pso("mrope_k_and_kv_write"),
                p_q_split_norm_mrope: take_pso("q_split_norm_mrope"),
                p_k_norm_mrope_kv_write: take_pso("k_norm_mrope_kv_write"),
                p_causal_conv1d_silu_split: take_pso("causal_conv1d_silu_split"),
                p_l2_norm_qk_deltanet: take_pso("l2_norm_qk_deltanet"),
                p_gated_delta_recurrence: take_pso("gated_delta_recurrence"),
                p_gated_delta_recurrence_packed: take_pso("gated_delta_recurrence_packed"),
                p_gated_delta_decode_fused: take_pso("gated_delta_decode_fused"),
                p_rms_norm_gated_silu: take_pso("rms_norm_gated_silu"),
                p_moe_router_topk: take_pso("moe_router_topk"),
                p_moe_q4_gate_up_swiglu: take_pso("moe_q4_gate_up_swiglu"),
                p_moe_q4_gate_up_swiglu_bf16: take_pso("moe_q4_gate_up_swiglu_bf16"),
                p_moe_q4_gate_up_swiglu_u4: take_pso("moe_q4_gate_up_swiglu_u4"),
                p_moe_q4_gate_up_swiglu_u4_bf16: take_pso("moe_q4_gate_up_swiglu_u4_bf16"),
                p_moe_q4_down_weighted: take_pso("moe_q4_down_weighted"),
                p_moe_q4_down_weighted_bf16: take_pso("moe_q4_down_weighted_bf16"),
                p_moe_q4_down_weighted_add_shared: take_pso("moe_q4_down_weighted_add_shared"),
                p_moe_q4_down_weighted_add_shared_bf16: take_pso("moe_q4_down_weighted_add_shared_bf16"),
                p_moe_q4_down_weighted_k512_add_shared: take_pso("moe_q4_down_weighted_k512_add_shared"),
                p_moe_q4_down_weighted_k512_add_shared_bf16: take_pso("moe_q4_down_weighted_k512_add_shared_bf16"),
                p_moe_q4_down_weighted_k512_add_shared_res: take_pso("moe_q4_down_weighted_k512_add_shared_res"),
                p_moe_q4_down_weighted_k512_add_shared_res_bf16: take_pso("moe_q4_down_weighted_k512_add_shared_res_bf16"),
                p_add_sigmoid_gated_inplace: take_pso("add_sigmoid_gated_inplace"),
                p_moe_build_expert_tiles: take_pso("moe_build_expert_tiles"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_gate_up_swiglu: take_pso("moe_gather_qmm_gate_up_swiglu"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_gate_up_swiglu_bf16: take_pso("moe_gather_qmm_gate_up_swiglu_bf16"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_down: take_pso("moe_gather_qmm_down"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_down_bf16: take_pso("moe_gather_qmm_down_bf16"),
                p_moe_reduce_add_shared: take_pso("moe_reduce_add_shared"),
                p_layer_norm: take_pso("layer_norm"),
                p_layer_norm_residual: take_pso("layer_norm_residual"),
                #[cfg(mllm_metal4)]
                p_gemm_f16_bf16_m4: take_pso("gemm_f16_bf16_m4"),
                p_vision_qkv_rope_inplace: take_pso("vision_qkv_rope_inplace"),
                p_vision_sdpa_bidirectional: take_pso("vision_sdpa_bidirectional"),
                #[cfg(mllm_metal4)]
                p_vision_flash_attn_m4: take_pso("vision_flash_attn_m4"),
                p_gelu_tanh_inplace: take_pso("gelu_tanh_inplace"),
                p_gelu_exact_inplace: take_pso("gelu_exact_inplace"),
                p_splice_vision_embeds: take_pso("splice_vision_embeds"),
            }
        })
    }

    pub fn new() -> Result<Self> {
        let mut empty = HashMap::new();
        Self::new_with_prewarm(&[], &mut empty)
    }

    /// Initializes the Metal context while overlapping aligned shard copies with PSO compilation!
    /// Eliminates ~25 ms of serial startup latency on Qwen2.5-0.5B and Qwen2.5-3B.
    pub fn new_with_prewarm(
        shards: &[Arc<Mmap>],
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| CoreError::Metal("no Metal GPU device found".into()))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| CoreError::Metal("failed to create MTLCommandQueue".into()))?;
        let event = device
            .newEvent()
            .ok_or_else(|| CoreError::Metal("failed to create MTLEvent".into()))?;

        let data = DispatchData::from_bytes(METALLIB_BYTES);
        let library = device
            .newLibraryWithData_error(&data)
            .map_err(|e| CoreError::Metal(format!("failed to load embedded metallib: {e:?}")))?;

        let kernel_names: &[&'static str] = &[
            "embedding_mlx_quant",
            "rms_norm",
            "rms_norm_residual",
            "add_inplace",
            "rope_qk_and_kv_write",
            "qmv_mlx_q4_g64_1r",
            "qmv_mlx_q4_2r_u4",
            "qmv_mlx_q4_argmax_u4",
            "qmv_mlx_q4_argmax_u4_k32",
            "qmv_mlx_q4_argmax_rms_u4",
            "qmv_mlx_q4_argmax_rms_k32",
            "qmv_mlx_q4_qkv_2r_u4",
            "qmv_mlx_q4_qkv_rms",
            "qmv_mlx_q4_qkv_rms_k32",
            "qmv_mlx_q4_swiglu_1r_u4",
            "qmv_mlx_q4_swiglu_2r_u4",
            "qmv_mlx_q4_swiglu_1r_rms",
            "qmv_mlx_q4_swiglu_2r_rms",
            "qmm_mlx_q4",
            #[cfg(mllm_metal4)]
            "quant_x_row_i8",
            #[cfg(mllm_metal4)]
            "dq_q4_to_i8",
            #[cfg(mllm_metal4)]
            "gemm_i8_m4_64x128",
            #[cfg(mllm_metal4)]
            "gemm_i8_m4_64x64",
            "sdpa_causal",
            #[cfg(mllm_metal4)]
            "flash_attn_prefill_m4_d64",
            #[cfg(mllm_metal4)]
            "flash_attn_prefill_m4_d128",
            "sdpa_decode_reduce",
            "sdpa_decode_1pass_rope",
            "sdpa_decode_1pass_rope_d64",
            "sdpa_decode_gqa_rope_split",
            "swiglu_inplace",
            "argmax_stage2",
        ];

        // Prepare any unaligned shard copy jobs so shard 0 copies concurrently with PSO compilation!
        struct PrewarmJob<'a> {
            aligned_key: usize,
            src: &'a [u8],
            dst_ptr: usize,
            raw: Retained<ProtocolObject<dyn MTLBuffer>>,
            payload_len: usize,
        }
        unsafe extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_SEQUENTIAL: i32 = 2;
        let max_buf = device.maxBufferLength() as usize;
        let mut jobs: Vec<PrewarmJob<'_>> = Vec::new();
        for mmap in shards {
            if mmap.len() < 8 {
                continue;
            }
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize.saturating_add(header_len);
            if data_base.is_multiple_of(8) || data_base >= mmap.len() {
                continue;
            }
            let payload_len = mmap.len() - data_base;
            if payload_len == 0 || payload_len > max_buf {
                continue;
            }
            let aligned_key = (mmap.as_ptr() as usize).wrapping_add(1);
            if shard_cache.contains_key(&aligned_key) {
                continue;
            }
            unsafe {
                let _ = madvise(mmap.as_ptr() as *mut c_void, mmap.len(), MADV_SEQUENTIAL);
            }
            let raw = device
                .newBufferWithLength_options(payload_len.max(16), SHARED_UNTRACKED)
                .ok_or_else(|| {
                    CoreError::Metal(format!(
                        "failed to allocate aligned shard Metal buffer ({payload_len} B)"
                    ))
                })?;
            let dst_ptr = raw.contents().as_ptr() as usize;
            jobs.push(PrewarmJob {
                aligned_key,
                src: &mmap[data_base..],
                dst_ptr,
                raw,
                payload_len,
            });
        }

        let mut compiled = if let Some(first) = jobs.first() {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(12))
                .unwrap_or(8);
            let src = first.src;
            let dst_base = first.dst_ptr;
            let len = first.payload_len;
            let n_chunks = if len >= 16 * 1024 * 1024 { n_threads } else { 1 };
            let chunk_size = len.div_ceil(n_chunks);
            let mut pso_res: Option<Result<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>> = None;
            std::thread::scope(|s| {
                for c in 0..n_chunks {
                    let start = c * chunk_size;
                    if start >= len {
                        break;
                    }
                    let end = (start + chunk_size).min(len);
                    let s_slice = &src[start..end];
                    let d_addr = dst_base + start;
                    s.spawn(move || {
                        let d_slice = unsafe {
                            std::slice::from_raw_parts_mut(d_addr as *mut u8, s_slice.len())
                        };
                        d_slice.copy_from_slice(s_slice);
                    });
                }
                pso_res = Some(Self::compile_pipeline_batch(&device, &library, kernel_names));
            });
            pso_res.unwrap()?
        } else {
            Self::compile_pipeline_batch(&device, &library, kernel_names)?
        };

        // Finish any remaining shards sequentially with 8 threads each.
        if jobs.len() > 1 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4);
            for job in &jobs[1..] {
                let src = job.src;
                let dst_base = job.dst_ptr;
                let len = job.payload_len;
                let n_chunks = if len >= 16 * 1024 * 1024 { n_threads } else { 1 };
                let chunk_size = len.div_ceil(n_chunks);
                std::thread::scope(|s| {
                    for c in 0..n_chunks {
                        let start = c * chunk_size;
                        if start >= len {
                            break;
                        }
                        let end = (start + chunk_size).min(len);
                        let s_slice = &src[start..end];
                        let d_addr = dst_base + start;
                        s.spawn(move || {
                            let d_slice = unsafe {
                                std::slice::from_raw_parts_mut(d_addr as *mut u8, s_slice.len())
                            };
                            d_slice.copy_from_slice(s_slice);
                        });
                    }
                });
            }
        }
        for job in jobs {
            shard_cache.insert(
                job.aligned_key,
                MetalBuffer {
                    raw: job.raw,
                    offset: 0,
                    len: job.payload_len,
                    _mmap_keepalive: None,
                },
            );
        }

        let mut take_pso = |name: &'static str| -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
            compiled.remove(name).expect("missing compiled pipeline")
        };

        let dummy_raw = device
            .newBufferWithLength_options(16, SHARED_UNTRACKED)
            .ok_or_else(|| CoreError::Metal("failed to allocate dummy buffer".into()))?;
        let dummy_buf = MetalBuffer {
            raw: dummy_raw,
            offset: 0,
            len: 16,
            _mmap_keepalive: None,
        };

        Ok(Self {
            p_embedding_mlx_quant: take_pso("embedding_mlx_quant"),
            p_rms_norm: take_pso("rms_norm"),
            p_rms_norm_residual: take_pso("rms_norm_residual"),
            p_add_inplace: take_pso("add_inplace"),
            p_rope_qk_and_kv_write: take_pso("rope_qk_and_kv_write"),
            p_qmv_mlx_q4_g64_1r: take_pso("qmv_mlx_q4_g64_1r"),
            p_qmv_mlx_q4_2r_u4: take_pso("qmv_mlx_q4_2r_u4"),
            p_qmv_mlx_q4_argmax_u4: take_pso("qmv_mlx_q4_argmax_u4"),
            p_qmv_mlx_q4_argmax_u4_k32: take_pso("qmv_mlx_q4_argmax_u4_k32"),
            p_qmv_mlx_q4_argmax_rms_u4: take_pso("qmv_mlx_q4_argmax_rms_u4"),
            p_qmv_mlx_q4_argmax_rms_k32: take_pso("qmv_mlx_q4_argmax_rms_k32"),
            p_qmv_mlx_q4_qkv_2r_u4: take_pso("qmv_mlx_q4_qkv_2r_u4"),
            p_qmv_mlx_q4_qkv_rms: take_pso("qmv_mlx_q4_qkv_rms"),
            p_qmv_mlx_q4_qkv_rms_k32: take_pso("qmv_mlx_q4_qkv_rms_k32"),
            p_qmv_mlx_q4_swiglu_1r_u4: take_pso("qmv_mlx_q4_swiglu_1r_u4"),
            p_qmv_mlx_q4_swiglu_2r_u4: take_pso("qmv_mlx_q4_swiglu_2r_u4"),
            p_qmv_mlx_q4_swiglu_1r_rms: take_pso("qmv_mlx_q4_swiglu_1r_rms"),
            p_qmv_mlx_q4_swiglu_2r_rms: take_pso("qmv_mlx_q4_swiglu_2r_rms"),
            p_qmm_mlx_q4: take_pso("qmm_mlx_q4"),
            #[cfg(mllm_metal4)]
            p_quant_x_row_i8: take_pso("quant_x_row_i8"),
            #[cfg(mllm_metal4)]
            p_dq_q4_to_i8: take_pso("dq_q4_to_i8"),
            #[cfg(mllm_metal4)]
            p_gemm_i8_m4_64x128: take_pso("gemm_i8_m4_64x128"),
            #[cfg(mllm_metal4)]
            p_gemm_i8_m4_64x64: take_pso("gemm_i8_m4_64x64"),
            p_sdpa_causal: take_pso("sdpa_causal"),
            #[cfg(mllm_metal4)]
            p_flash_attn_prefill_m4_d64: take_pso("flash_attn_prefill_m4_d64"),
            #[cfg(mllm_metal4)]
            p_flash_attn_prefill_m4_d128: take_pso("flash_attn_prefill_m4_d128"),
            p_sdpa_decode_reduce: take_pso("sdpa_decode_reduce"),
            p_sdpa_decode_1pass_rope: take_pso("sdpa_decode_1pass_rope"),
            p_sdpa_decode_1pass_rope_d64: take_pso("sdpa_decode_1pass_rope_d64"),
            p_sdpa_decode_gqa_rope_split: take_pso("sdpa_decode_gqa_rope_split"),
            p_swiglu_inplace: take_pso("swiglu_inplace"),
            p_argmax_stage2: take_pso("argmax_stage2"),
            lazy_psos: RefCell::new(HashMap::new()),
            q35: OnceCell::new(),
            packed3b: OnceCell::new(),
            gemma4: OnceCell::new(),
            device,
            library,
            queue,
            event,
            event_val: Cell::new(0),
            dummy_buf,
        })
    }

    #[inline]
    fn packed3b(&self) -> &Packed3BPsos {
        self.packed3b.get_or_init(|| {
            let names = [
                "rms_norm_1tg_k2048",
                "qmv_packed_q4_qkv_k2048_2r_notg",
                "sdpa_gqa_turbo_split",
                "sdpa_turbo_reduce_1tg",
                "qmv_packed_q4_k2048_2r_res",
                "qmv_packed_q4_swiglu_k2048_notg",
                "qmv_packed_q4_1r_u4_res",
                "qmv_packed_q4_argmax_k2048_2r_rms",
            ];
            let mut map = Self::compile_pipeline_batch(&self.device, &self.library, &names)
                .expect("failed to compile packed3b Metal pipelines");
            let mut take = |n: &str| map.remove(n).unwrap();
            Packed3BPsos {
                p_rms_norm_1tg_k2048: take("rms_norm_1tg_k2048"),
                p_qmv_packed_q4_qkv_k2048_2r_notg: take("qmv_packed_q4_qkv_k2048_2r_notg"),
                p_sdpa_gqa_turbo_split: take("sdpa_gqa_turbo_split"),
                p_sdpa_turbo_reduce_1tg: take("sdpa_turbo_reduce_1tg"),
                p_qmv_packed_q4_k2048_2r_res: take("qmv_packed_q4_k2048_2r_res"),
                p_qmv_packed_q4_swiglu_k2048_notg: take("qmv_packed_q4_swiglu_k2048_notg"),
                p_qmv_packed_q4_1r_u4_res: take("qmv_packed_q4_1r_u4_res"),
                p_qmv_packed_q4_argmax_k2048_2r_rms: take("qmv_packed_q4_argmax_k2048_2r_rms"),
            }
        })
    }

    pub fn warm_qwen35_pipelines(&self) {
        let _ = self.q35();
    }

    #[inline]
    fn gemma4(&self) -> &Gemma4Psos {
        self.gemma4.get_or_init(|| {
            let names: Vec<&str> = vec![
                "scale_f16_inplace",
                "geglu_f16_inplace",
                "logit_softcap_f32_inplace",
                "rms_norm_no_scale_f16",
                "gemma4_post_norm_add_scale_f16",
                "gemma4_moe_post_combine_f16",
                "gemma4_qkv_norm_rope_kv_write",
                #[cfg(mllm_metal4)]
                "gemma4_flash_attn_prefill_m4_d256",
                #[cfg(mllm_metal4)]
                "gemma4_flash_attn_prefill_m4_d512",
                "gemma4_sdpa_decode_splitkv",
                "gemma4_sdpa_decode_reduce",
                "gemma4_moe_router_topk",
                "moe_q4_gate_up_geglu_u4",
                "moe_q4_gate_up_geglu_u4_bf16",
                "moe_q4_down_weighted_k704",
                "moe_q4_down_weighted_k704_bf16",
                "qmv_mlx_q4_geglu_2r_u4",
                "qmv_mlx_q4_geglu_2r_u4_bf16",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_gate_up_geglu",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_gate_up_geglu_bf16",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_gate_up_geglu_bm32_bf16",
                #[cfg(mllm_metal4)]
                "moe_gather_qmm_down_bm32_bf16",
                "moe_reduce_weighted_f16",
                "gemma4_vision_add_pos_embed",
                "gemma4_vision_qkv_norm_rope_pack",
                "gemma4_vision_pool_std_norm",
            ];
            let mut map = Self::compile_pipeline_batch(&self.device, &self.library, &names)
                .expect("failed to compile Gemma 4 Metal pipelines");
            let mut take = |n: &str| map.remove(n).unwrap();
            Gemma4Psos {
                p_scale_f16_inplace: take("scale_f16_inplace"),
                p_geglu_f16_inplace: take("geglu_f16_inplace"),
                p_logit_softcap_f32_inplace: take("logit_softcap_f32_inplace"),
                p_rms_norm_no_scale_f16: take("rms_norm_no_scale_f16"),
                p_gemma4_post_norm_add_scale_f16: take("gemma4_post_norm_add_scale_f16"),
                p_gemma4_moe_post_combine_f16: take("gemma4_moe_post_combine_f16"),
                p_gemma4_qkv_norm_rope_kv_write: take("gemma4_qkv_norm_rope_kv_write"),
                #[cfg(mllm_metal4)]
                p_gemma4_flash_attn_prefill_m4_d256: take("gemma4_flash_attn_prefill_m4_d256"),
                #[cfg(mllm_metal4)]
                p_gemma4_flash_attn_prefill_m4_d512: take("gemma4_flash_attn_prefill_m4_d512"),
                p_gemma4_sdpa_decode_splitkv: take("gemma4_sdpa_decode_splitkv"),
                p_gemma4_sdpa_decode_reduce: take("gemma4_sdpa_decode_reduce"),
                p_gemma4_moe_router_topk: take("gemma4_moe_router_topk"),
                p_moe_q4_gate_up_geglu_u4: take("moe_q4_gate_up_geglu_u4"),
                p_moe_q4_gate_up_geglu_u4_bf16: take("moe_q4_gate_up_geglu_u4_bf16"),
                p_moe_q4_down_weighted_k704: take("moe_q4_down_weighted_k704"),
                p_moe_q4_down_weighted_k704_bf16: take("moe_q4_down_weighted_k704_bf16"),
                p_qmv_mlx_q4_geglu_2r_u4: take("qmv_mlx_q4_geglu_2r_u4"),
                p_qmv_mlx_q4_geglu_2r_u4_bf16: take("qmv_mlx_q4_geglu_2r_u4_bf16"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_gate_up_geglu: take("moe_gather_qmm_gate_up_geglu"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_gate_up_geglu_bf16: take("moe_gather_qmm_gate_up_geglu_bf16"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_gate_up_geglu_bm32_bf16: take("moe_gather_qmm_gate_up_geglu_bm32_bf16"),
                #[cfg(mllm_metal4)]
                p_moe_gather_qmm_down_bm32_bf16: take("moe_gather_qmm_down_bm32_bf16"),
                p_moe_reduce_weighted_f16: take("moe_reduce_weighted_f16"),
                p_gemma4_vision_add_pos_embed: take("gemma4_vision_add_pos_embed"),
                p_gemma4_vision_qkv_norm_rope_pack: take("gemma4_vision_qkv_norm_rope_pack"),
                p_gemma4_vision_pool_std_norm: take("gemma4_vision_pool_std_norm"),
            }
        })
    }

    pub fn warm_gemma4_pipelines(&self) {
        let _ = self.gemma4();
        let _ = self.q35();
        for name in [
            "qmm_mlx_q4_bf16",
            "qmv_mlx_q4_qkv_2r_u4_bf16",
            "qmv_mlx_q4_argmax_u4_bf16",
            "qmv_mlx_q8_f32out",
            "qmv_mlx_q4_2r_u4_bf16",
            "qmv_mlx_q4_4r_u4_bf16",
            "qmv_mlx_q4_g64_1r_bf16",
        ] {
            let _ = self.lazy_pso(name);
        }
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    pub fn alloc_bytes(&self, len: usize) -> Result<MetalBuffer> {
        let alloc_len = len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, SHARED_UNTRACKED)
            .ok_or_else(|| {
                CoreError::Metal(format!("failed to allocate Metal buffer ({alloc_len} B)"))
            })?;
        Ok(MetalBuffer {
            raw,
            offset: 0,
            len,
            _mmap_keepalive: None,
        })
    }

    pub fn alloc_tracked_bytes(&self, len: usize) -> Result<MetalBuffer> {
        let alloc_len = len.max(16);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                CoreError::Metal(format!("failed to allocate Metal buffer ({alloc_len} B)"))
            })?;
        Ok(MetalBuffer {
            raw,
            offset: 0,
            len,
            _mmap_keepalive: None,
        })
    }

    pub fn alloc_f32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_tracked_bytes(count * 4)
    }

    pub fn alloc_f16(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_tracked_bytes(count * 2)
    }

    pub fn alloc_u32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_tracked_bytes(count * 4)
    }

    pub fn alloc_i32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_tracked_bytes(count * 4)
    }

    pub fn from_i32_slice(&self, data: &[i32]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_i32(data.len())?;
        buf.as_i32_slice_mut().copy_from_slice(data);
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_stacked_q4_weights(
        &self,
        weight: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        group_size: usize,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<MetalStackedMoeWeights> {
        let mw = self.bind_tensor(weight, shard_cache)?;
        let ms = self.bind_tensor(scales, shard_cache)?;
        let mb = self.bind_tensor(biases, shard_cache)?;
        let byte_len = mw.len + ms.len + mb.len;
        let bits = if weight.shape().len() == 3 && in_features > 0 {
            ((weight.shape()[2] * 32) / in_features) as u32
        } else {
            4
        };
        Ok(MetalStackedMoeWeights {
            weight: mw,
            scales: ms,
            biases: mb,
            num_experts,
            out_features,
            in_features,
            bits,
            group_size,
            scale_is_bf16: scales.dtype() == DType::BF16,
            byte_len,
        })
    }

    pub fn from_f32_slice(&self, data: &[f32]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_f32(data.len())?;
        buf.as_f32_slice_mut().copy_from_slice(data);
        Ok(buf)
    }

    pub fn from_f16_of_f32_slice(&self, data: &[f32]) -> Result<MetalBuffer> {
        let buf = self.alloc_f16(data.len())?;
        let ptr = unsafe { (buf.raw.contents().as_ptr() as *mut u8).add(buf.offset) as *mut u16 };
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, data.len()) };
        for (d, &v) in dst.iter_mut().zip(data.iter()) {
            *d = half::f16::from_f32(v).to_bits();
        }
        Ok(buf)
    }

    pub fn from_u32_slice(&self, data: &[u32]) -> Result<MetalBuffer> {
        let mut buf = self.alloc_u32(data.len())?;
        buf.as_u32_slice_mut().copy_from_slice(data);
        Ok(buf)
    }

    /// Wraps a `Tensor` into a `MetalBuffer`.
    /// When backed by a memory-mapped Safetensors file and 8-byte aligned (required for
    /// `uint` / `uint2` / `float2` Metal shader loads), wraps the entire shard ONCE via
    /// Binds a `Tensor` into a Metal buffer.
    /// If the tensor is backed by an mmap shard and its offset is 16-byte aligned (suitable for
    /// 128-bit `uint4` vectorized loads), wraps the entire shard once via zero-copy
    /// `newBufferWithBytesNoCopy` and returns an offset view.
    /// If the tensor's file offset is not 16-byte aligned (e.g. unpadded Safetensors JSON header),
    /// copies the shard payload once into a 16KB-aligned Metal buffer via parallel memcpy.
    pub fn bind_tensor(
        &self,
        tensor: &Tensor,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<MetalBuffer> {
        match tensor.storage() {
            Storage::Mmap { mmap, offset, len } => {
                if offset.is_multiple_of(8) {
                    let key = mmap.as_ptr() as usize;
                    let shard_buf = if let Some(existing) = shard_cache.get(&key) {
                        existing.clone()
                    } else {
                        let wrapped = self.wrap_mmap_shard(Arc::clone(mmap))?;
                        shard_cache.insert(key, wrapped.clone());
                        wrapped
                    };
                    Ok(MetalBuffer {
                        raw: shard_buf.raw,
                        offset: shard_buf.offset + *offset,
                        len: *len,
                        _mmap_keepalive: shard_buf._mmap_keepalive,
                    })
                } else {
                    // When a Safetensors shard has an unpadded JSON header (data_base % 8 != 0)
                    // while all relative tensor offsets are 8/16-byte aligned (common in MLX checkpoints),
                    // copy the shard payload ONCE into a single 16KB-aligned Metal buffer using
                    // parallel memcpy instead of allocating hundreds/thousands of separate MTLBuffers!
                    if mmap.len() >= 8 {
                        let header_len =
                            u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
                        let data_base = 8usize.saturating_add(header_len);
                        if *offset >= data_base
                            && (*offset - data_base).is_multiple_of(8)
                            && data_base < mmap.len()
                        {
                            let payload_len = mmap.len() - data_base;
                            let max_buf = self.device.maxBufferLength() as usize;
                            if payload_len > 0 && payload_len <= max_buf {
                                let aligned_key = (mmap.as_ptr() as usize).wrapping_add(1);
                                let shard_buf = if let Some(existing) = shard_cache.get(&aligned_key) {
                                    existing.clone()
                                } else {
                                    let copied = self.copy_aligned_shard_payload(mmap, data_base)?;
                                    shard_cache.insert(aligned_key, copied.clone());
                                    copied
                                };
                                return Ok(MetalBuffer {
                                    raw: shard_buf.raw,
                                    offset: *offset - data_base,
                                    len: *len,
                                    _mmap_keepalive: None,
                                });
                            }
                        }
                    }

                    let slice = &mmap[*offset..*offset + *len];
                    let raw = unsafe {
                        let ptr = NonNull::new(slice.as_ptr() as *mut c_void).ok_or_else(|| {
                            CoreError::Metal("null pointer in mmap tensor slice".into())
                        })?;
                        self.device.newBufferWithBytes_length_options(
                            ptr,
                            slice.len().max(16),
                            SHARED_UNTRACKED,
                        )
                    }
                    .ok_or_else(|| {
                        CoreError::Metal("failed to allocate aligned Metal buffer for unaligned tensor".into())
                    })?;
                    Ok(MetalBuffer {
                        raw,
                        offset: 0,
                        len: *len,
                        _mmap_keepalive: None,
                    })
                }
            }
            Storage::Owned(bytes) => {
                let raw = unsafe {
                    let ptr = NonNull::new(bytes.as_ptr() as *mut c_void).ok_or_else(|| {
                        CoreError::Metal("null pointer in owned tensor buffer".into())
                    })?;
                    self.device
                        .newBufferWithBytes_length_options(ptr, bytes.len().max(16), SHARED_UNTRACKED)
                }
                .ok_or_else(|| CoreError::Metal("failed to create Metal buffer from bytes".into()))?;
                Ok(MetalBuffer {
                    raw,
                    offset: 0,
                    len: bytes.len(),
                    _mmap_keepalive: None,
                })
            }
        }
    }

    fn wrap_mmap_shard(&self, mmap: Arc<Mmap>) -> Result<MetalBuffer> {
        // Apple Silicon page size is 16 KB (16384 bytes).
        // `mmap` maps full OS pages, so rounding up the length to page_size stays strictly
        // inside the valid virtual mapping and satisfies Metal's page-alignment requirement.
        let page_size = 16384usize;
        let ptr_addr = mmap.as_ptr() as usize;
        let aligned_len = mmap.len().div_ceil(page_size) * page_size;

        if ptr_addr.is_multiple_of(page_size) && aligned_len > 0 {
            let maybe_nocopy = unsafe {
                let ptr = NonNull::new(mmap.as_ptr() as *mut c_void).unwrap();
                self.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        ptr,
                        aligned_len,
                        SHARED_UNTRACKED,
                        None,
                    )
            };
            if let Some(raw) = maybe_nocopy {
                return Ok(MetalBuffer {
                    raw,
                    offset: 0,
                    len: mmap.len(),
                    _mmap_keepalive: Some(mmap),
                });
            }
        }

        // Fallback: copy into a unified-memory Metal buffer if alignment didn't match.
        let raw = unsafe {
            let ptr = NonNull::new(mmap.as_ptr() as *mut c_void)
                .ok_or_else(|| CoreError::Metal("null mmap pointer".into()))?;
            self.device
                .newBufferWithBytes_length_options(ptr, mmap.len(), SHARED_UNTRACKED)
        }
        .ok_or_else(|| CoreError::Metal("failed to allocate Metal buffer for shard".into()))?;
        Ok(MetalBuffer {
            raw,
            offset: 0,
            len: mmap.len(),
            _mmap_keepalive: None,
        })
    }

    /// Pre-copies all unaligned (`data_base % 16 != 0`) Safetensors shards into 16KB-aligned
    /// unified-memory Metal buffers in parallel, overlapping with optional work like pipeline
    /// compilation. Populates `shard_cache` using the same keys checked by `bind_tensor`.
    pub fn prewarm_aligned_shards(
        &self,
        shards: &[Arc<Mmap>],
        shard_cache: &mut HashMap<usize, MetalBuffer>,
        warm_q35: bool,
    ) -> Result<()> {
        unsafe extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_SEQUENTIAL: i32 = 2;

        let max_buf = self.device.maxBufferLength() as usize;
        struct CopyJob<'a> {
            aligned_key: usize,
            src: &'a [u8],
            dst_ptr: usize,
            raw: Retained<ProtocolObject<dyn MTLBuffer>>,
            payload_len: usize,
        }

        let mut jobs: Vec<CopyJob<'_>> = Vec::new();
        for mmap in shards {
            if mmap.len() < 8 {
                continue;
            }
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize.saturating_add(header_len);
            if data_base.is_multiple_of(8) || data_base >= mmap.len() {
                continue;
            }
            let payload_len = mmap.len() - data_base;
            if payload_len == 0 || payload_len > max_buf {
                continue;
            }
            let aligned_key = (mmap.as_ptr() as usize).wrapping_add(1);
            if shard_cache.contains_key(&aligned_key) {
                continue;
            }
            unsafe {
                let _ = madvise(mmap.as_ptr() as *mut c_void, mmap.len(), MADV_SEQUENTIAL);
            }
            let raw = self
                .device
                .newBufferWithLength_options(payload_len.max(16), SHARED_UNTRACKED)
                .ok_or_else(|| {
                    CoreError::Metal(format!(
                        "failed to allocate aligned shard Metal buffer ({payload_len} B)"
                    ))
                })?;
            let dst_ptr = raw.contents().as_ptr() as usize;
            jobs.push(CopyJob {
                aligned_key,
                src: &mmap[data_base..],
                dst_ptr,
                raw,
                payload_len,
            });
        }

        if jobs.is_empty() {
            if warm_q35 {
                self.warm_qwen35_pipelines();
            }
            return Ok(());
        }

        // Copy shards sequentially one-by-one (preserving NVMe sequential read-ahead!) with
        // 8 threads per shard, while overlapping Qwen 3.5 pipeline compilation on the main thread
        // during the first shard!
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(12))
            .unwrap_or(8);
        for (idx, job) in jobs.iter().enumerate() {
            let src = job.src;
            let dst_base = job.dst_ptr;
            let len = job.payload_len;
            let n_chunks = if len >= 16 * 1024 * 1024 { n_threads } else { 1 };
            let chunk_size = len.div_ceil(n_chunks);
            std::thread::scope(|s| {
                for c in 0..n_chunks {
                    let start = c * chunk_size;
                    if start >= len {
                        break;
                    }
                    let end = (start + chunk_size).min(len);
                    let s_slice = &src[start..end];
                    let d_addr = dst_base + start;
                    s.spawn(move || {
                        let d_slice = unsafe {
                            std::slice::from_raw_parts_mut(d_addr as *mut u8, s_slice.len())
                        };
                        d_slice.copy_from_slice(s_slice);
                    });
                }
                if idx == 0 && warm_q35 {
                    self.warm_qwen35_pipelines();
                }
            });
        }

        for job in jobs {
            shard_cache.insert(
                job.aligned_key,
                MetalBuffer {
                    raw: job.raw,
                    offset: 0,
                    len: job.payload_len,
                    _mmap_keepalive: None,
                },
            );
        }
        Ok(())
    }

    fn copy_aligned_shard_payload(&self, mmap: &Mmap, data_base: usize) -> Result<MetalBuffer> {
        unsafe extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_SEQUENTIAL: i32 = 2;
        unsafe {
            let _ = madvise(mmap.as_ptr() as *mut c_void, mmap.len(), MADV_SEQUENTIAL);
        }
        let src = &mmap[data_base..];
        let payload_len = src.len();
        let raw = self
            .device
            .newBufferWithLength_options(payload_len.max(16), SHARED_UNTRACKED)
            .ok_or_else(|| {
                CoreError::Metal(format!(
                    "failed to allocate aligned shard Metal buffer ({payload_len} B)"
                ))
            })?;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(raw.contents().as_ptr() as *mut u8, payload_len)
        };
        if payload_len >= 16 * 1024 * 1024 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(12))
                .unwrap_or(8);
            let chunk_size = payload_len.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (d_chunk, s_chunk) in dst.chunks_mut(chunk_size).zip(src.chunks(chunk_size)) {
                    s.spawn(move || {
                        d_chunk.copy_from_slice(s_chunk);
                    });
                }
            });
        } else {
            dst.copy_from_slice(src);
        }
        Ok(MetalBuffer {
            raw,
            offset: 0,
            len: payload_len,
            _mmap_keepalive: None,
        })
    }

    pub fn bind_weight_matrix(
        &self,
        wm: &WeightMatrix,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<MetalWeightMatrix> {
        match wm {
            WeightMatrix::Dense(t) => {
                let (out_features, in_features) = wm.shape()?;
                let dtype_tag = match t.dtype() {
                    DType::F32 => 0,
                    DType::F16 => 1,
                    DType::BF16 => 2,
                    other => {
                        return Err(CoreError::InvalidDType(format!(
                            "unsupported dense Metal weight dtype {other:?}"
                        )));
                    }
                };
                let weight = self.bind_tensor(t, shard_cache)?;
                Ok(MetalWeightMatrix::Dense {
                    weight,
                    dtype_tag,
                    out_features,
                    in_features,
                    byte_len: wm.byte_len(),
                })
            }
            WeightMatrix::Quantized(qt) => {
                let weight = self.bind_tensor(&qt.weight, shard_cache)?;
                let scales = self.bind_tensor(&qt.scales, shard_cache)?;
                let biases = self.bind_tensor(&qt.biases, shard_cache)?;
                let scale_is_bf16 = match qt.scales.dtype() {
                    DType::F16 => 0,
                    DType::BF16 => 1,
                    other => {
                        return Err(CoreError::InvalidDType(format!(
                            "Metal quantized scales must be F16 or BF16, got {other:?}"
                        )));
                    }
                };
                let bias_is_bf16 = match qt.biases.dtype() {
                    DType::F16 => 0,
                    DType::BF16 => 1,
                    other => {
                        return Err(CoreError::InvalidDType(format!(
                            "Metal quantized biases must be F16 or BF16, got {other:?}"
                        )));
                    }
                };
                Ok(MetalWeightMatrix::Quantized {
                    weight,
                    scales,
                    biases,
                    bits: qt.bits,
                    group_size: qt.group_size,
                    out_features: qt.out_features,
                    in_features: qt.in_features,
                    scale_is_bf16,
                    bias_is_bf16,
                    byte_len: qt.byte_len(),
                })
            }
        }
    }

    pub fn begin_batch(&self) -> Result<MetalBatch<'_>> {
        self.begin_batch_with_event(false)
    }

    /// Starts a command buffer that optionally waits on the previous pipelined `MTLEvent`
    /// so back-to-back async command buffers share `HazardTrackingModeUntracked` scratchpads safely.
    pub fn begin_batch_with_event(&self, wait_prev: bool) -> Result<MetalBatch<'_>> {
        let cmd_buf = self
            .queue
            .commandBuffer()
            .ok_or_else(|| CoreError::Metal("failed to create MTLCommandBuffer".into()))?;
        if wait_prev {
            let prev = self.event_val.get();
            if prev > 0 {
                cmd_buf.encodeWaitForEvent_value(&self.event, prev);
            }
        }
        let encoder = cmd_buf
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .ok_or_else(|| CoreError::Metal("failed to create MTLComputeCommandEncoder".into()))?;
        Ok(MetalBatch {
            ctx: self,
            cmd_buf,
            encoder,
            is_serial: false,
        })
    }

    /// Copies a list of `(src, src_offset, dst, dst_offset, byte_len)` slices on GPU
    /// using a single `MTLBlitCommandEncoder` (250+ GB/s on Apple Silicon vs ~50 GB/s CPU memcpy!).
    pub fn blit_copy_many(
        &self,
        copies: &[(&MetalBuffer, usize, &MetalBuffer, usize, usize)],
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let cmd_buf = self
            .queue
            .commandBufferWithUnretainedReferences()
            .ok_or_else(|| CoreError::Metal("failed to create MTLCommandBuffer for blit".into()))?;
        let blit = cmd_buf
            .blitCommandEncoder()
            .ok_or_else(|| CoreError::Metal("failed to create MTLBlitCommandEncoder".into()))?;
        for &(src, src_off, dst, dst_off, len) in copies {
            if len == 0 {
                continue;
            }
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &src.raw,
                    src.offset + src_off,
                    &dst.raw,
                    dst.offset + dst_off,
                    len,
                );
            }
        }
        blit.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();
        check_cmd_buf_status(&cmd_buf);
        Ok(())
    }

    /// Starts a serial compute command buffer (`MTLDispatchType::Serial`) for sequential decode passes.
    /// Relies on Metal's same-queue FIFO ordering + Tracked scratch/KV buffers (0 `MTLEvent` & 0 `memoryBarrier`!).
    pub fn begin_serial_batch_with_event(&self, _wait_prev: bool) -> Result<MetalBatch<'_>> {
        let cmd_buf = self
            .queue
            .commandBufferWithUnretainedReferences()
            .ok_or_else(|| CoreError::Metal("failed to create MTLCommandBuffer".into()))?;
        let encoder = cmd_buf
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
            .ok_or_else(|| CoreError::Metal("failed to create MTLComputeCommandEncoder".into()))?;
        Ok(MetalBatch {
            ctx: self,
            cmd_buf,
            encoder,
            is_serial: true,
        })
    }
}

// ============================================================================
// MetalBatch: Single-Command-Buffer Compute Encoder
// ============================================================================

pub struct MetalBatch<'a> {
    ctx: &'a MetalContext,
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    is_serial: bool,
}

impl<'a> MetalBatch<'a> {
    #[inline]
    fn set_buf(&self, buf: &MetalBuffer, index: usize) {
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&*buf.raw), buf.offset, index);
        }
    }

    #[inline]
    fn set_buf_with_extra_offset(&self, buf: &MetalBuffer, extra_offset: usize, index: usize) {
        unsafe {
            self.encoder.setBuffer_offset_atIndex(
                Some(&*buf.raw),
                buf.offset + extra_offset,
                index,
            );
        }
    }

    #[inline]
    fn set_bytes<T: Copy>(&self, val: &T, index: usize) {
        unsafe {
            let ptr = NonNull::new(val as *const T as *mut c_void).unwrap();
            self.encoder
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    #[inline]
    pub fn barrier(&self) {
        if !self.is_serial {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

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

    pub fn commit_and_wait(self) {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        check_cmd_buf_status(&self.cmd_buf);
    }

    /// Commits asynchronously with an `MTLEvent` signal so the next command buffer can be
    /// encoded immediately without stalling the GPU (zero inter-token bubble!).
    pub fn commit_pipelined(self) -> InFlightCmd {
        self.encoder.endEncoding();
        if !self.is_serial {
            let next_val = self.ctx.event_val.get() + 1;
            self.ctx.event_val.set(next_val);
            self.cmd_buf
                .encodeSignalEvent_value(&self.ctx.event, next_val);
        }
        self.cmd_buf.commit();
        InFlightCmd {
            cmd_buf: self.cmd_buf,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_ops;
    use crate::tensor::QuantizedTensor;
    use half::f16;

    fn make_q4_weight(out_features: usize, in_features: usize, group_size: usize) -> WeightMatrix {
        let words_per_row = in_features / 8;
        let groups_per_row = in_features / group_size;
        let mut packed = Vec::with_capacity(out_features * words_per_row);
        for r in 0..out_features {
            for w in 0..words_per_row {
                let mut word = 0u32;
                for k in 0..8 {
                    let q = ((r * 13 + w * 7 + k * 5) % 16) as u32;
                    word |= q << (k * 4);
                }
                packed.push(word);
            }
        }
        let weight = Tensor::from_u32(&packed, vec![out_features, words_per_row]).unwrap();
        let mut s_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
        let mut b_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
        for i in 0..out_features * groups_per_row {
            let s = 0.05 + ((i % 7) as f32) * 0.03;
            let b = -0.25 + ((i % 5) as f32) * 0.1;
            s_bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
            b_bytes.extend_from_slice(&f16::from_f32(b).to_le_bytes());
        }
        let scales = Tensor::from_bytes(s_bytes, vec![out_features, groups_per_row], DType::F16).unwrap();
        let biases = Tensor::from_bytes(b_bytes, vec![out_features, groups_per_row], DType::F16).unwrap();
        WeightMatrix::Quantized(QuantizedTensor::new(weight, scales, biases, 4, group_size).unwrap())
    }

    #[test]
    fn test_metal_vs_cpu_qmv_and_qmm_parity() {
        let ctx = MetalContext::new().unwrap();
        let out_features = 73; // intentionally non-multiple of 32
        let in_features = 256;
        let group_size = 64;
        let wm = make_q4_weight(out_features, in_features, group_size);
        let mut cache = HashMap::new();
        let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();

        let bias: Vec<f32> = (0..out_features).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let m_bias = ctx.from_f32_slice(&bias).unwrap();

        // Test decode (seq_len=1 -> qmv_mlx_q4), speculative verify (seq_len=6 -> qmv_mlx_q4_batched),
        // edge prefill (seq_len=19), and multi-tile prefill (seq_len=133 -> full 128-row + edge tile)
        for seq_len in [1usize, 6usize, 19usize, 133usize] {
            let x: Vec<f32> = (0..seq_len * in_features)
                .map(|i| ((i as f32) * 0.073).sin() * 0.5)
                .collect();
            let mut y_cpu = vec![0.0f32; seq_len * out_features];
            cpu_ops::linear(&x, seq_len, &wm, Some(&bias), &mut y_cpu).unwrap();

            let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
            let m_y = ctx.alloc_f16(seq_len * out_features).unwrap();
            let batch = ctx.begin_batch().unwrap();
            batch.encode_linear(&m_x, seq_len, &m_wm, Some(&m_bias), &m_y);
            batch.commit_and_wait();

            let y_gpu = m_y.to_f32_vec_from_f16();
            let max_err = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-2,
                "seq_len={seq_len} q4 linear parity failed: max_err={max_err}"
            );

            if seq_len >= 128 {
                // Test chunked two-stage dequant+gemm_f16_m4 BOTH with bias (cT path)
                // and without bias (direct op.run(tA, tB, tC) fast path), with multi-chunk N!
                let dq_buf = ctx.alloc_f16(64 * in_features).unwrap();
                let m_y2 = ctx.alloc_f16(seq_len * out_features).unwrap();
                let batch2 = ctx.begin_batch().unwrap();
                batch2.encode_linear_with_scratch(&m_x, seq_len, &m_wm, Some(&m_bias), &m_y2, Some(&dq_buf));
                batch2.commit_and_wait();
                let y_gpu2 = m_y2.to_f32_vec_from_f16();
                let max_err2 = y_cpu
                    .iter()
                    .zip(y_gpu2.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err2 < 2e-2,
                    "seq_len={seq_len} two-stage (with bias) parity failed: max_err={max_err2}"
                );

                let mut y_cpu_nb = vec![0.0f32; seq_len * out_features];
                cpu_ops::linear(&x, seq_len, &wm, None, &mut y_cpu_nb).unwrap();
                let m_y3 = ctx.alloc_f16(seq_len * out_features).unwrap();
                let batch3 = ctx.begin_batch().unwrap();
                batch3.encode_linear_with_scratch(&m_x, seq_len, &m_wm, None, &m_y3, Some(&dq_buf));
                batch3.commit_and_wait();
                let y_gpu3 = m_y3.to_f32_vec_from_f16();
                let max_err3 = y_cpu_nb
                    .iter()
                    .zip(y_gpu3.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err3 < 2.5e-2,
                    "seq_len={seq_len} two-stage (no-bias direct tC) parity failed: max_err={max_err3}"
                );
            }
        }

        // Test GQA-Grouped Split-KV FlashDecoding parity vs CPU at long context (140 tokens, head_dim=128)
        let n_heads = 8;
        let n_kv_heads = 2;
        let head_dim = 128;
        let ctx_len = 140;
        let max_seq = 256;
        let q_vec: Vec<f32> = (0..n_heads * head_dim).map(|i| ((i as f32) * 0.04).sin()).collect();
        let kc_cpu: Vec<f32> = (0..n_kv_heads * max_seq * head_dim).map(|i| ((i as f32) * 0.017).cos() * 0.5).collect();
        let vc_cpu: Vec<f32> = (0..n_kv_heads * max_seq * head_dim).map(|i| ((i as f32) * 0.023).sin() * 0.5).collect();
        let mut out_cpu = vec![0.0f32; n_heads * head_dim];
        cpu_ops::sdpa_causal(&q_vec, &kc_cpu, &vc_cpu, n_heads, n_kv_heads, head_dim, ctx_len - 1, 1, max_seq, &mut out_cpu).unwrap();

        let kc_f16: Vec<u8> = kc_cpu.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let vc_f16: Vec<u8> = vc_cpu.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
        let m_q = ctx.from_f16_of_f32_slice(&q_vec).unwrap();
        let m_kc = ctx.bind_tensor(&Tensor::from_bytes(kc_f16, vec![n_kv_heads, max_seq, head_dim], DType::F16).unwrap(), &mut cache).unwrap();
        let m_vc = ctx.bind_tensor(&Tensor::from_bytes(vc_f16, vec![n_kv_heads, max_seq, head_dim], DType::F16).unwrap(), &mut cache).unwrap();
        let m_pm = ctx.alloc_f32(n_heads * 32).unwrap();
        let m_pl = ctx.alloc_f32(n_heads * 32).unwrap();
        let m_po = ctx.alloc_f32(n_heads * 32 * head_dim).unwrap();
        let m_out = ctx.alloc_f16(n_heads * head_dim).unwrap();

        let batch = ctx.begin_batch().unwrap();
        batch.encode_sdpa_decode_splitkv(&m_q, &m_kc, &m_vc, &m_pm, &m_pl, &m_po, &m_out, n_heads, n_kv_heads, head_dim, ctx_len - 1, max_seq);
        batch.commit_and_wait();

        let split_err = out_cpu.iter().zip(m_out.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(split_err < 3e-3, "gqa splitkv flashdecoding parity failed: max_err={split_err}");

        // Test Metal 4 FlashAttention-2 Prefill parity vs CPU (seq_len=45 non-multiple of 32, head_dim=128)
        let p_seq = 45;
        let q_pre: Vec<f32> = (0..p_seq * n_heads * head_dim).map(|i| ((i as f32) * 0.031).sin() * 0.6).collect();
        let mut out_pre_cpu = vec![0.0f32; p_seq * n_heads * head_dim];
        cpu_ops::sdpa_causal(&q_pre, &kc_cpu, &vc_cpu, n_heads, n_kv_heads, head_dim, 0, p_seq, max_seq, &mut out_pre_cpu).unwrap();

        let m_qpre = ctx.from_f16_of_f32_slice(&q_pre).unwrap();
        let m_opre = ctx.alloc_f16(p_seq * n_heads * head_dim).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_sdpa_causal(&m_qpre, &m_kc, &m_vc, &m_opre, n_heads, n_kv_heads, head_dim, 0, p_seq, max_seq);
        batch.commit_and_wait();

        let fa_err = out_pre_cpu.iter().zip(m_opre.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(fa_err < 3e-3, "flash_attn_prefill_m4 parity failed: max_err={fa_err}");
    }

    #[test]
    fn test_metal_vs_cpu_rms_rope_sdpa_swiglu_argmax() {
        let ctx = MetalContext::new().unwrap();

        // 1. RMSNorm + residual (F16 I/O)
        let mut hidden_cpu = vec![0.5f32, -1.2, 2.3, 0.7, -0.4, 1.1, 0.2, -0.8];
        let residual = vec![0.1f32, 0.3, -0.5, 0.2, 0.6, -0.1, 0.4, 0.2];
        let w = vec![1.0f32, 0.9, 1.1, 1.2, 0.8, 1.0, 1.05, 0.95];
        let m_hidden = ctx.from_f16_of_f32_slice(&hidden_cpu).unwrap();
        let m_res = ctx.from_f16_of_f32_slice(&residual).unwrap();
        let m_w = ctx.from_f32_slice(&w).unwrap();
        let m_out = ctx.alloc_f16(8).unwrap();

        cpu_ops::add_inplace(&mut hidden_cpu, &residual).unwrap();
        let mut out_cpu = vec![0.0f32; 8];
        cpu_ops::rms_norm(&hidden_cpu, &w, 1e-6, &mut out_cpu).unwrap();

        let batch = ctx.begin_batch().unwrap();
        batch.encode_rms_norm_residual(&m_hidden, &m_res, &m_w, &m_out, 1, 8, 1e-6);
        batch.commit_and_wait();
        for (a, b) in out_cpu.iter().zip(m_out.to_f32_vec_from_f16().iter()) {
            assert!((a - b).abs() < 3e-3, "rms_norm_residual mismatch: {a} vs {b}");
        }

        // 2. RoPE + KV write + Causal GQA SDPA (head_dim=64, n_heads=4, n_kv_heads=2, seq_len=3)
        let n_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 64;
        let seq_len = 3;
        let max_seq_len = 8;
        let inv_freq = cpu_ops::compute_rope_inv_freq(head_dim, 10000.0, None);

        let mut q_cpu: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let mut k_cpu: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let v_cpu: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();

        let m_q = ctx.from_f16_of_f32_slice(&q_cpu).unwrap();
        let m_k = ctx.from_f16_of_f32_slice(&k_cpu).unwrap();
        let m_v = ctx.from_f16_of_f32_slice(&v_cpu).unwrap();
        let m_inv = ctx.from_f32_slice(&inv_freq).unwrap();
        let m_kc = ctx.alloc_f16(n_kv_heads * max_seq_len * head_dim).unwrap();
        let m_vc = ctx.alloc_f16(n_kv_heads * max_seq_len * head_dim).unwrap();
        let m_attn = ctx.alloc_f16(seq_len * n_heads * head_dim).unwrap();

        cpu_ops::rope_inplace(&mut q_cpu, n_heads, head_dim, 0, seq_len, &inv_freq).unwrap();
        cpu_ops::rope_inplace(&mut k_cpu, n_kv_heads, head_dim, 0, seq_len, &inv_freq).unwrap();
        let mut kc_cpu = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
        let mut vc_cpu = vec![0.0f32; n_kv_heads * max_seq_len * head_dim];
        for t in 0..seq_len {
            for h in 0..n_kv_heads {
                let s = (t * n_kv_heads + h) * head_dim;
                let d = (h * max_seq_len + t) * head_dim;
                kc_cpu[d..d + head_dim].copy_from_slice(&k_cpu[s..s + head_dim]);
                vc_cpu[d..d + head_dim].copy_from_slice(&v_cpu[s..s + head_dim]);
            }
        }
        let mut attn_cpu = vec![0.0f32; seq_len * n_heads * head_dim];
        cpu_ops::sdpa_causal(
            &q_cpu,
            &kc_cpu,
            &vc_cpu,
            n_heads,
            n_kv_heads,
            head_dim,
            0,
            seq_len,
            max_seq_len,
            &mut attn_cpu,
        )
        .unwrap();

        let batch = ctx.begin_batch().unwrap();
        batch.encode_rope_inplace(&m_q, &m_inv, n_heads, head_dim, 0, seq_len);
        batch.encode_rope_k_and_kv_write(
            &m_k,
            &m_v,
            &m_kc,
            &m_vc,
            &m_inv,
            n_kv_heads,
            head_dim,
            0,
            seq_len,
            max_seq_len,
        );
        batch.barrier();
        batch.encode_sdpa_causal(
            &m_q,
            &m_kc,
            &m_vc,
            &m_attn,
            n_heads,
            n_kv_heads,
            head_dim,
            0,
            seq_len,
            max_seq_len,
        );
        batch.commit_and_wait();

        let max_attn_err = attn_cpu
            .iter()
            .zip(m_attn.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_attn_err < 3e-3, "sdpa parity failed: max_err={max_attn_err}");

        // 3. Fused qmv_mlx_q4_swiglu parity
        let wg = make_q4_weight(64, 128, 64);
        let wu = make_q4_weight(64, 128, 64);
        let mut cache = HashMap::new();
        let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
        let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
        let x_mlp: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
        let mut g_cpu = vec![0.0f32; 64];
        let mut u_cpu = vec![0.0f32; 64];
        cpu_ops::linear(&x_mlp, 1, &wg, None, &mut g_cpu).unwrap();
        cpu_ops::linear(&x_mlp, 1, &wu, None, &mut u_cpu).unwrap();
        cpu_ops::swiglu_inplace(&mut g_cpu, &u_cpu).unwrap();

        let m_xmlp = ctx.from_f16_of_f32_slice(&x_mlp).unwrap();
        let m_swiglu_out = ctx.alloc_f16(64).unwrap();
        let batch = ctx.begin_batch().unwrap();
        assert!(batch.try_encode_qmv_swiglu(&m_xmlp, &m_wg, &m_wu, &m_swiglu_out));
        batch.commit_and_wait();
        let max_swiglu_err = g_cpu
            .iter()
            .zip(m_swiglu_out.to_f32_vec_from_f16().iter())
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(max_swiglu_err < 5e-3, "qmv_swiglu parity failed: max_rel_err={max_swiglu_err}");

        // 4. Argmax
        let mut logits = vec![-2.0f32; 10000];
        logits[7321] = 12.5;
        let m_logits = ctx.from_f32_slice(&logits).unwrap();
        let m_pvals = ctx.alloc_f32(256).unwrap();
        let m_pidxs = ctx.alloc_u32(256).unwrap();
        let m_tok = ctx.alloc_u32(1).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.encode_argmax(&m_logits, &m_pvals, &m_pidxs, &m_tok, logits.len());
        batch.commit_and_wait();
        assert_eq!(m_tok.as_u32_slice()[0], 7321);
    }

    #[test]
    fn test_metal_qwen35_packed_deltanet_moe_gather_and_vision_flash_attn() {
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();

        // 1. Packed DeltaNet vs generic DeltaNet parity (seq_len=37, Hk=4, Hv=8, Dk=128, Dv=64)
        {
            let seq = 37usize;
            let hk = 4usize;
            let hv = 8usize;
            let dk = 128usize;
            let dv = 64usize;
            let q: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.031).sin() * 0.25).collect();
            let k: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.043).cos() * 0.25).collect();
            let v: Vec<f32> = (0..seq * hv * dv).map(|i| ((i as f32) * 0.029).sin() * 0.3).collect();
            let a_in: Vec<f32> = (0..seq * hv).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
            let b_in: Vec<f32> = (0..seq * hv).map(|i| ((i as f32) * 0.23).cos() * 0.5).collect();
            let a_log: Vec<f32> = (0..hv).map(|i| -1.5 + (i as f32) * 0.1).collect();
            let dt_bias: Vec<f32> = (0..hv).map(|i| 0.2 - (i as f32) * 0.05).collect();

            let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
            let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
            let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
            let mal = ctx.from_f32_slice(&a_log).unwrap();
            let mdt = ctx.from_f32_slice(&dt_bias).unwrap();

            // Run packed kernel (seq=37 > 1)
            let mut st_packed = ctx.alloc_f32(hv * dv * dk).unwrap();
            st_packed.zero_fill();
            let y_packed = ctx.alloc_f16(seq * hv * dv).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &st_packed, &y_packed, seq, hk, hv, dk, dv);
            b.commit_and_wait();

            // Reference: step token-by-token through generic kernel (seq=1)
            let mut st_ref = ctx.alloc_f32(hv * dv * dk).unwrap();
            st_ref.zero_fill();
            let mut y_ref_all = Vec::with_capacity(seq * hv * dv);
            for t in 0..seq {
                let qt = ctx.from_f16_of_f32_slice(&q[t * hk * dk..(t + 1) * hk * dk]).unwrap();
                let kt = ctx.from_f16_of_f32_slice(&k[t * hk * dk..(t + 1) * hk * dk]).unwrap();
                let vt = ctx.from_f16_of_f32_slice(&v[t * hv * dv..(t + 1) * hv * dv]).unwrap();
                let at = ctx.from_f16_of_f32_slice(&a_in[t * hv..(t + 1) * hv]).unwrap();
                let bt = ctx.from_f16_of_f32_slice(&b_in[t * hv..(t + 1) * hv]).unwrap();
                let yt = ctx.alloc_f16(hv * dv).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_gated_delta_recurrence(&qt, &kt, &vt, &at, &bt, &mal, &mdt, &st_ref, &yt, 1, hk, hv, dk, dv);
                b.commit_and_wait();
                y_ref_all.extend(yt.to_f32_vec_from_f16());
            }

            let y_err = y_ref_all
                .iter()
                .zip(y_packed.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let st_err = st_ref
                .as_f32_slice()
                .iter()
                .zip(st_packed.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(y_err < 2e-3, "packed deltanet y mismatch: max_err={y_err}");
            assert!(st_err < 2e-4, "packed deltanet state mismatch: max_err={st_err}");
        }

        // 2. Expert-Bucketed Metal 4 MoE Gather-QMM vs per-token MoE QMV parity
        //    (seq=73 -> skewed routing so some experts have >32 tokens, some have 0, some partial!)
        {
            let seq = 73usize;
            let num_experts = 16usize;
            let top_k = 4usize;
            let h = 256usize;
            let inter = 128usize;
            let gs = 64usize;

            let mut make_stacked = |out_f: usize, in_f: usize| -> MetalStackedMoeWeights {
                let wm = make_q4_weight(num_experts * out_f, in_f, gs);
                let m = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                match m {
                    MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                        MetalStackedMoeWeights {
                            weight, scales, biases, num_experts, out_features: out_f, in_features: in_f,
                            group_size: gs, bits: 4, scale_is_bf16: false, byte_len,
                        }
                    }
                    _ => unreachable!(),
                }
            };
            let w_gate = make_stacked(inter, h);
            let w_up = make_stacked(inter, h);
            let w_down = make_stacked(h, inter);

            let x: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.051).sin() * 0.35).collect();
            let shared_out: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.023).cos() * 0.25).collect();
            let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.13).sin()).collect();
            let mut topk_ids = Vec::with_capacity(seq * top_k);
            let mut topk_wts = Vec::with_capacity(seq * top_k);
            for t in 0..seq {
                // Skewed: expert 0 gets EVERY token (73 > 32 -> 3 tiles!), expert 15 gets 0!
                topk_ids.push(0u32);
                topk_ids.push(((t % 5) + 1) as u32);
                topk_ids.push(((t % 7) + 6) as u32);
                topk_ids.push(((t % 2) + 13) as u32);
                topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
            }

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mids = ctx.from_u32_slice(&topk_ids).unwrap();
            let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
            let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
            let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

            // Reference per-token MoE QMV
            let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let ref_out = ctx.alloc_f16(seq * h).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
            b.barrier();
            b.encode_moe_q4_down_weighted(&ref_hid, &mids, &mwts, &w_down, &ref_out, seq, top_k);
            b.barrier();
            b.encode_add_sigmoid_gated_inplace(&ref_out, &msh_out, &msh_gate, seq, h);
            b.commit_and_wait();

            // Gather-QMM MoE Prefill
            let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
            let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
            let total_tiles = ctx.alloc_u32(4).unwrap();
            let gat_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let gat_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
            let gat_out = ctx.alloc_f16(seq * h).unwrap();
            let b2 = ctx.begin_batch().unwrap();
            let ran = b2.try_encode_moe_prefill_gather(
                &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
                &w_gate, &w_up, &w_down, &gat_hid, &gat_slots, &msh_out, &msh_gate, &gat_out,
                seq, num_experts, top_k,
            );
            b2.commit_and_wait();
            assert!(ran, "expected Metal 4 gather MoE to execute");

            let max_rel_err = ref_out
                .to_f32_vec_from_f16()
                .iter()
                .zip(gat_out.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                max_rel_err < 5e-3,
                "moe_gather_qmm parity failed: max_rel_err={max_rel_err}"
            );
        }

        // 3. Vision Metal 4 FlashAttention-2 vs CPU bidirectional attention (seq=45, H=4, D=72)
        {
            let seq = 45usize;
            let nh = 4usize;
            let hd = 72usize;
            let dim = nh * hd;
            let qkv: Vec<f32> = (0..seq * 3 * dim).map(|i| ((i as f32) * 0.037).sin() * 0.4).collect();
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut out_cpu = vec![0.0f32; seq * dim];
            for h in 0..nh {
                for tq in 0..seq {
                    let qb = tq * 3 * dim + h * hd;
                    let mut scores = vec![0.0f32; seq];
                    let mut mx = f32::NEG_INFINITY;
                    for tk in 0..seq {
                        let kb = tk * 3 * dim + dim + h * hd;
                        let mut d = 0.0f32;
                        for i in 0..hd {
                            d += qkv[qb + i] * qkv[kb + i];
                        }
                        scores[tk] = d * scale;
                        mx = mx.max(scores[tk]);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let ob = tq * dim + h * hd;
                    for tk in 0..seq {
                        let w = scores[tk] / sum;
                        let vb = tk * 3 * dim + 2 * dim + h * hd;
                        for i in 0..hd {
                            out_cpu[ob + i] += w * qkv[vb + i];
                        }
                    }
                }
            }
            let mqkv = ctx.from_f16_of_f32_slice(&qkv).unwrap();
            let mout = ctx.alloc_f16(seq * dim).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_vision_sdpa_bidirectional(&mqkv, &mout, seq, nh, hd);
            b.commit_and_wait();
            let max_err = out_cpu
                .iter()
                .zip(mout.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 3e-3, "vision_flash_attn_m4 parity failed: max_err={max_err}");
        }

        // 4. Fused LM-Head Q4 Argmax vs separate linear_f32out + argmax parity
        {
            let vocab = 1031usize; // non-multiple of 256 & 4
            let h = 256usize;
            let wm = make_q4_weight(vocab, h, 64);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
            let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
            let m_logits = ctx.alloc_f32(vocab).unwrap();
            let m_pv = ctx.alloc_f32(256).unwrap();
            let m_pi = ctx.alloc_u32(256).unwrap();
            let m_tok_ref = ctx.alloc_u32(4).unwrap();
            let m_tok_fused = ctx.alloc_u32(4).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_linear_f32out(&m_x, 1, &m_wm, None, &m_logits);
            b.barrier();
            b.encode_argmax(&m_logits, &m_pv, &m_pi, &m_tok_ref, vocab);
            b.barrier();
            assert!(b.try_encode_qmv_lm_head_argmax(&m_x, &m_wm, &m_pv, &m_pi, &m_tok_fused, 4));
            b.commit_and_wait();
            assert_eq!(m_tok_ref.as_u32_slice()[0], m_tok_fused.as_u32_slice()[1]);
        }

        // 5. Metal 4 single-stage QMM (BM=128, BN=64, 4sg, uint4) & uint4/half4 QMV parity (K=1024, odd M=133)
        {
            let seq = 133usize;
            let h = 1024usize;
            let inter = 192usize;
            let wg = make_q4_weight(inter, h, 64);
            let wu = make_q4_weight(inter, h, 64);
            let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
            let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * h).map(|i| ((i as f32) * 0.047).sin() * 0.3).collect();
            let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
            let dq = ctx.alloc_f16(1024 * h).unwrap();

            let g_ref = ctx.alloc_f16(seq * inter).unwrap();
            let u_ref = ctx.alloc_f16(seq * inter).unwrap();
            let g_fused = ctx.alloc_f16(seq * inter).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_with_scratch(&m_x, seq, &m_wg, None, &g_ref, Some(&dq));
            b.encode_linear_with_scratch(&m_x, seq, &m_wu, None, &u_ref, Some(&dq));
            b.barrier();
            b.encode_swiglu_inplace(&g_ref, &u_ref, seq * inter);
            b.barrier();
            b.encode_linear_with_scratch(&m_x, seq, &m_wg, None, &g_fused, Some(&dq));
            b.barrier();
            assert!(b.try_encode_prefill_up_swiglu_fuse(&m_x, seq, &m_wu, &g_fused, Some(&dq)));
            b.commit_and_wait();

            let err = g_ref
                .to_f32_vec_from_f16()
                .iter()
                .zip(g_fused.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(err < 5e-3, "qmm_mlx_q4 parity failed: max_rel_err={err}");

            // Also verify uint4/FP32 QMV SwiGLU (seq=1, K=1024) vs exact FP32 CPU reference!
            let m_x0 = ctx.from_f16_of_f32_slice(&x[..h]).unwrap();
            let g0_qmv = ctx.alloc_f16(inter).unwrap();
            let b2 = ctx.begin_batch().unwrap();
            assert!(b2.try_encode_qmv_swiglu(&m_x0, &m_wg, &m_wu, &g0_qmv));
            b2.commit_and_wait();
            let x0_f16: Vec<f32> = x[..h].iter().map(|&v| f16::from_f32(v).to_f32()).collect();
            let mut g_cpu = vec![0.0f32; inter];
            let mut u_cpu = vec![0.0f32; inter];
            cpu_ops::linear(&x0_f16, 1, &wg, None, &mut g_cpu).unwrap();
            cpu_ops::linear(&x0_f16, 1, &wu, None, &mut u_cpu).unwrap();
            let swiglu_cpu: Vec<f32> = g_cpu
                .iter()
                .zip(u_cpu.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let qmv_err = swiglu_cpu
                .iter()
                .zip(g0_qmv.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(qmv_err < 1e-2, "qmv_mlx_q4_swiglu uint4 vs CPU parity failed: max_rel_err={qmv_err}");
        }
    }

    fn make_q6_weight(
        out_features: usize,
        in_features: usize,
        group_size: usize,
        use_bf16: bool,
    ) -> WeightMatrix {
        assert_eq!((in_features * 6) % 32, 0);
        let words_per_row = (in_features * 6) / 32;
        let groups_per_row = in_features / group_size;
        let mut packed = vec![0u32; out_features * words_per_row];
        for r in 0..out_features {
            let row = &mut packed[r * words_per_row..(r + 1) * words_per_row];
            for k in 0..in_features {
                let q = ((r * 17 + k * 11 + (k / 7) * 3) % 64) as u32;
                let bit_off = k * 6;
                let w = bit_off / 32;
                let sh = bit_off % 32;
                row[w] |= q << sh;
                if sh > 26 {
                    row[w + 1] |= q >> (32 - sh);
                }
            }
        }
        let weight = Tensor::from_u32(&packed, vec![out_features, words_per_row]).unwrap();
        let mut s_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
        let mut b_bytes = Vec::with_capacity(out_features * groups_per_row * 2);
        for i in 0..out_features * groups_per_row {
            let s = 0.008 + ((i % 7) as f32) * 0.004;
            let b = -0.25 + ((i % 5) as f32) * 0.1;
            if use_bf16 {
                s_bytes.extend_from_slice(&half::bf16::from_f32(s).to_le_bytes());
                b_bytes.extend_from_slice(&half::bf16::from_f32(b).to_le_bytes());
            } else {
                s_bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
                b_bytes.extend_from_slice(&f16::from_f32(b).to_le_bytes());
            }
        }
        let dt = if use_bf16 { DType::BF16 } else { DType::F16 };
        let scales = Tensor::from_bytes(s_bytes, vec![out_features, groups_per_row], dt).unwrap();
        let biases = Tensor::from_bytes(b_bytes, vec![out_features, groups_per_row], dt).unwrap();
        WeightMatrix::Quantized(QuantizedTensor::new(weight, scales, biases, 6, group_size).unwrap())
    }

    #[test]
    fn test_metal_vs_cpu_q6_embed_qmv_qmm_argmax_and_moe() {
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();

        for use_bf16 in [false, true] {
            // 1. 6-bit Embedding parity
            {
                let vocab = 37usize;
                let h = 256usize;
                let wm = make_q6_weight(vocab, h, 64, use_bf16);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let ids = vec![0u32, 7, 19, 36];
                let m_ids = ctx.from_u32_slice(&ids).unwrap();
                let m_out = ctx.alloc_f16(ids.len() * h).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_embedding(&m_wm, &m_ids, ids.len(), &m_out);
                b.commit_and_wait();
                let gpu = m_out.to_f32_vec_from_f16();
                let qt = match &wm {
                    WeightMatrix::Quantized(q) => q,
                    _ => unreachable!(),
                };
                for (i, &tok) in ids.iter().enumerate() {
                    let mut cpu_row = vec![0.0f32; h];
                    qt.dequantize_row(tok as usize, &mut cpu_row).unwrap();
                    let err = cpu_row
                        .iter()
                        .zip(&gpu[i * h..(i + 1) * h])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(err < 3e-3, "q6 embedding mismatch (bf16={use_bf16}): err={err}");
                }
            }

            // 2. 6-bit QMV (seq=1, seq=5, F16 & F32 out) and Metal 4 Prefill (seq=73) parity
            {
                let out_f = 128usize;
                let in_f = 256usize;
                let wm = make_q6_weight(out_f, in_f, 64, use_bf16);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let bias: Vec<f32> = (0..out_f).map(|i| (i as f32) * 0.01 - 0.5).collect();
                let m_bias = ctx.from_f32_slice(&bias).unwrap();
                let dq = ctx.alloc_f16(10 * 1024 * 1024).unwrap(); // 20 MB >= 16 MB

                for &seq_len in &[1usize, 5, 73] {
                    let x: Vec<f32> = (0..seq_len * in_f)
                        .map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.4).to_f32())
                        .collect();
                    let mut cpu_out = vec![0.0f32; seq_len * out_f];
                    cpu_ops::linear(&x, seq_len, &wm, Some(&bias), &mut cpu_out).unwrap();

                    let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
                    let m_out16 = ctx.alloc_f16(seq_len * out_f).unwrap();
                    let m_out32 = ctx.alloc_f32(seq_len * out_f).unwrap();
                    let b = ctx.begin_batch().unwrap();
                    b.encode_linear_with_scratch(&m_x, seq_len, &m_wm, Some(&m_bias), &m_out16, Some(&dq));
                    b.encode_linear_f32out(&m_x, seq_len, &m_wm, Some(&m_bias), &m_out32);
                    b.commit_and_wait();

                    let err16 = cpu_out
                        .iter()
                        .zip(m_out16.to_f32_vec_from_f16().iter())
                        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    let err32 = cpu_out
                        .iter()
                        .zip(m_out32.as_f32_slice().iter())
                        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    assert!(
                        err16 < 1e-2,
                        "q6 linear f16 mismatch (bf16={use_bf16}, seq={seq_len}): err={err16}"
                    );
                    assert!(
                        err32 < 1e-2,
                        "q6 linear f32 mismatch (bf16={use_bf16}, seq={seq_len}): err={err32}"
                    );
                }
            }

            // 3. 6-bit Fused LM-Head Argmax parity
            {
                let vocab = 1031usize;
                let h = 256usize;
                let wm = make_q6_weight(vocab, h, 64, use_bf16);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.19).sin() * 0.4).collect();
                let m_x = ctx.from_f16_of_f32_slice(&x).unwrap();
                let m_logits = ctx.alloc_f32(vocab).unwrap();
                let m_pv = ctx.alloc_f32(256).unwrap();
                let m_pi = ctx.alloc_u32(256).unwrap();
                let m_tok_ref = ctx.alloc_u32(4).unwrap();
                let m_tok_fused = ctx.alloc_u32(4).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_linear_f32out(&m_x, 1, &m_wm, None, &m_logits);
                b.barrier();
                b.encode_argmax(&m_logits, &m_pv, &m_pi, &m_tok_ref, vocab);
                b.barrier();
                assert!(b.try_encode_qmv_lm_head_argmax(&m_x, &m_wm, &m_pv, &m_pi, &m_tok_fused, 4));
                b.commit_and_wait();
                assert_eq!(
                    m_tok_ref.as_u32_slice()[0],
                    m_tok_fused.as_u32_slice()[1],
                    "q6 fused argmax mismatch (bf16={use_bf16})"
                );
            }

            // 4. 6-bit MoE Decode vs CPU & vs Metal 4 Gather-QMM Prefill parity
            {
                let seq = 73usize;
                let num_experts = 16usize;
                let top_k = 4usize;
                let h = 256usize;
                let inter = 128usize;
                let gs = 64usize;

                let mut make_stacked = |out_f: usize, in_f: usize| -> (WeightMatrix, MetalStackedMoeWeights) {
                    let wm = make_q6_weight(num_experts * out_f, in_f, gs, use_bf16);
                    let m = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                    let stacked = match m {
                        MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                            MetalStackedMoeWeights {
                                weight, scales, biases, num_experts, out_features: out_f, in_features: in_f,
                                group_size: gs, bits: 6, scale_is_bf16: use_bf16, byte_len,
                            }
                        }
                        _ => unreachable!(),
                    };
                    (wm, stacked)
                };
                let (wg_cpu, w_gate) = make_stacked(inter, h);
                let (wu_cpu, w_up) = make_stacked(inter, h);
                let (wd_cpu, w_down) = make_stacked(h, inter);

                let x: Vec<f32> = (0..seq * h)
                    .map(|i| f16::from_f32(((i as f32) * 0.051).sin() * 0.35).to_f32())
                    .collect();
                let shared_out: Vec<f32> = (0..seq * h)
                    .map(|i| f16::from_f32(((i as f32) * 0.023).cos() * 0.25).to_f32())
                    .collect();
                let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.13).sin()).collect();
                let mut topk_ids = Vec::with_capacity(seq * top_k);
                let mut topk_wts = Vec::with_capacity(seq * top_k);
                for t in 0..seq {
                    topk_ids.push(0u32);
                    topk_ids.push(((t % 5) + 1) as u32);
                    topk_ids.push(((t % 7) + 6) as u32);
                    topk_ids.push(((t % 2) + 13) as u32);
                    topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
                }

                // CPU reference for token 0
                let mut cpu_t0 = vec![0.0f32; h];
                let mut row_buf = vec![0.0f32; h.max(inter)];
                let qt_g = match &wg_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
                let qt_u = match &wu_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
                let qt_d = match &wd_cpu { WeightMatrix::Quantized(q) => q, _ => unreachable!() };
                for slot in 0..top_k {
                    let e = topk_ids[slot] as usize;
                    let wt = topk_wts[slot];
                    let mut hid = vec![0.0f32; inter];
                    for r in 0..inter {
                        qt_g.dequantize_row(e * inter + r, &mut row_buf[..h]).unwrap();
                        let g: f32 = row_buf[..h].iter().zip(&x[..h]).map(|(a, b)| a * b).sum();
                        qt_u.dequantize_row(e * inter + r, &mut row_buf[..h]).unwrap();
                        let u: f32 = row_buf[..h].iter().zip(&x[..h]).map(|(a, b)| a * b).sum();
                        hid[r] = (g / (1.0 + (-g).exp())) * u;
                    }
                    for r in 0..h {
                        qt_d.dequantize_row(e * h + r, &mut row_buf[..inter]).unwrap();
                        let d: f32 = row_buf[..inter].iter().zip(&hid).map(|(a, b)| a * b).sum();
                        cpu_t0[r] += wt * d;
                    }
                }
                let sg0 = 1.0f32 / (1.0 + (-shared_gate[0]).exp());
                for r in 0..h {
                    cpu_t0[r] += sg0 * shared_out[r];
                }

                let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
                let mids = ctx.from_u32_slice(&topk_ids).unwrap();
                let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
                let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
                let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

                // MoE Q6 decode path (gate_up_swiglu + down_weighted_add_shared)
                let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
                let ref_out = ctx.alloc_f16(seq * h).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
                b.barrier();
                b.encode_moe_q4_down_weighted_add_shared(
                    &ref_hid, &mids, &mwts, &w_down, &msh_out, &msh_gate, &ref_out, seq, top_k,
                );
                b.commit_and_wait();

                let ref_vec = ref_out.to_f32_vec_from_f16();
                let cpu_err = cpu_t0
                    .iter()
                    .zip(&ref_vec[..h])
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(cpu_err < 1e-2, "q6 MoE decode vs CPU failed (bf16={use_bf16}): err={cpu_err}");

                // Metal 4 Gather-QMM Q6 prefill path vs MoE Q6 decode path
                let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
                let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
                let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
                let total_tiles = ctx.alloc_u32(4).unwrap();
                let g_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
                let g_down_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
                let g_out = ctx.alloc_f16(seq * h).unwrap();

                let b2 = ctx.begin_batch().unwrap();
                let used = b2.try_encode_moe_prefill_gather(
                    &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
                    &w_gate, &w_up, &w_down, &g_hid, &g_down_slots, &msh_out, &msh_gate, &g_out,
                    seq, num_experts, top_k,
                );
                b2.commit_and_wait();
                if used {
                    let g_vec = g_out.to_f32_vec_from_f16();
                    let gather_err = ref_vec
                        .iter()
                        .zip(&g_vec)
                        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                        .fold(0.0f32, f32::max);
                    assert!(
                        gather_err < 1e-2,
                        "q6 MoE gather-QMM vs decode failed (bf16={use_bf16}): err={gather_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_metal_vs_cpu_qwen4_hc_ple_qsa_and_sigmoid_deltanet() {
        let ctx = MetalContext::new().unwrap();

        // 1. Qwen4 4-stream Hyper-Connection kernels vs FP32 CPU reference
        {
            let seq = 5usize;
            let hc = 4usize;
            let d = 256usize;
            let lowrank = 64usize;
            let eps = 1e-6f32;

            let x_in: Vec<f32> = (0..seq * d)
                .map(|i| f16::from_f32(((i as f32) * 0.031).sin() * 0.5).to_f32())
                .collect();
            let norm_w: Vec<f32> = (0..hc * d).map(|i| 0.8 + ((i % 13) as f32) * 0.04).collect();
            let down: Vec<f32> = (0..seq * (lowrank + hc))
                .map(|i| f16::from_f32(((i as f32) * 0.07).cos() * 1.2).to_f32())
                .collect();
            let w_up: Vec<f32> = (0..seq * hc * d)
                .map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.9).to_f32())
                .collect();
            let sub_out: Vec<f32> = (0..seq * d)
                .map(|i| f16::from_f32(((i as f32) * 0.053).cos() * 0.4).to_f32())
                .collect();

            let mx = ctx.from_f16_of_f32_slice(&x_in).unwrap();
            let mnw = ctx.from_f32_slice(&norm_w).unwrap();
            let mdown = ctx.from_f16_of_f32_slice(&down).unwrap();
            let mwup = ctx.from_f16_of_f32_slice(&w_up).unwrap();
            let msub = ctx.from_f16_of_f32_slice(&sub_out).unwrap();

            let m_hyper = ctx.alloc_f16(seq * hc * d).unwrap();
            let m_normed = ctx.alloc_f16(seq * hc * d).unwrap();
            let m_mid = ctx.alloc_f16(seq * lowrank).unwrap();
            let m_inj = ctx.alloc_f32(seq * hc).unwrap();
            let m_mixed = ctx.alloc_f16(seq * d).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_tile_streams(&mx, &m_hyper, seq, hc, d);
            b.barrier();
            b.encode_q4_group_rms_norm(&m_hyper, &mnw, &m_normed, seq, hc, d, eps);
            b.encode_q4_hc_silu_div_and_inject(&mdown, &m_mid, &m_inj, seq, lowrank, hc, true);
            b.barrier();
            b.encode_q4_hc_sigmoid_mix_mean(&mwup, &m_normed, &m_mixed, seq, hc, d);
            b.encode_q4_hc_inject_add(&m_hyper, &msub, &m_inj, seq, hc, d);
            b.commit_and_wait();

            let mut cpu_normed = vec![0.0f32; seq * hc * d];
            let mut cpu_mixed = vec![0.0f32; seq * d];
            let mut cpu_hyper = vec![0.0f32; seq * hc * d];
            for t in 0..seq {
                let mut inj = vec![0.0f32; hc];
                for c in 0..hc {
                    let v = down[t * (lowrank + hc) + lowrank + c] / (hc as f32);
                    inj[c] = 2.0 / (1.0 + (-v).exp());
                    let sq: f32 = x_in[t * d..(t + 1) * d].iter().map(|v| v * v).sum();
                    let inv = (sq / (d as f32) + eps).sqrt().recip();
                    for j in 0..d {
                        let idx = (t * hc + c) * d + j;
                        cpu_normed[idx] = x_in[t * d + j] * inv * norm_w[c * d + j];
                        cpu_hyper[idx] = x_in[t * d + j] + sub_out[t * d + j] * inj[c];
                    }
                }
                for j in 0..d {
                    let mut acc = 0.0f32;
                    for c in 0..hc {
                        let idx = (t * hc + c) * d + j;
                        let sig = 1.0 / (1.0 + (-w_up[idx]).exp());
                        acc += sig * cpu_normed[idx];
                    }
                    cpu_mixed[t * d + j] = acc / (hc as f32);
                }
            }
            let err_mix = cpu_mixed
                .iter()
                .zip(m_mixed.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_hyp = cpu_hyper
                .iter()
                .zip(m_hyper.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_mix < 3e-3, "q4 hc mixed mismatch: {err_mix}");
            assert!(err_hyp < 3e-3, "q4 hc inject mismatch: {err_hyp}");
        }

        // 2. Qwen4 PLE gate + causal dilated conv1d (prefill seq=7 vs incremental decode 1x7)
        {
            let seq = 7usize;
            let hc = 4usize;
            let d = 64usize;
            let hc_dim = hc * d;
            let k = 4usize;
            let dilation = 3usize;
            let state_len = (k - 1) * dilation;

            let key: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.07).sin() * 0.5).to_f32()).collect();
            let query: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.09).cos() * 0.5).to_f32()).collect();
            let val: Vec<f32> = (0..seq * d).map(|i| f16::from_f32(((i as f32) * 0.05).sin() * 0.6).to_f32()).collect();
            let conv_w: Vec<f32> = (0..hc_dim * k).map(|i| ((i as f32) * 0.13).cos() * 0.3).collect();
            let hyper0: Vec<f32> = (0..seq * hc_dim).map(|i| f16::from_f32(((i as f32) * 0.02).sin() * 0.2).to_f32()).collect();

            let m_cw = ctx.from_f32_slice(&conv_w).unwrap();
            let m_k = ctx.from_f16_of_f32_slice(&key).unwrap();
            let m_q = ctx.from_f16_of_f32_slice(&query).unwrap();
            let m_v = ctx.from_f16_of_f32_slice(&val).unwrap();
            let m_g = ctx.alloc_f16(seq * hc_dim).unwrap();
            let m_h_pf = ctx.from_f16_of_f32_slice(&hyper0).unwrap();
            let mut m_st_pf = ctx.alloc_f16(state_len * hc_dim).unwrap();
            m_st_pf.zero_fill();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_ple_gate(&m_k, &m_q, &m_v, &m_g, seq, hc, d);
            b.barrier();
            b.encode_q4_ple_dilated_conv_silu_add(&m_g, &m_g, &m_st_pf, &m_cw, &m_h_pf, seq, hc_dim, k, dilation);
            b.commit_and_wait();

            // Incremental 1-token-at-a-time must match prefill identically!
            let mut m_st_inc = ctx.alloc_f16(state_len * hc_dim).unwrap();
            m_st_inc.zero_fill();
            let mut inc_out = Vec::with_capacity(seq * hc_dim);
            for t in 0..seq {
                let tk = ctx.from_f16_of_f32_slice(&key[t * hc_dim..(t + 1) * hc_dim]).unwrap();
                let tq = ctx.from_f16_of_f32_slice(&query[t * hc_dim..(t + 1) * hc_dim]).unwrap();
                let tv = ctx.from_f16_of_f32_slice(&val[t * d..(t + 1) * d]).unwrap();
                let tg = ctx.alloc_f16(hc_dim).unwrap();
                let th = ctx.from_f16_of_f32_slice(&hyper0[t * hc_dim..(t + 1) * hc_dim]).unwrap();
                let b2 = ctx.begin_batch().unwrap();
                b2.encode_q4_ple_gate(&tk, &tq, &tv, &tg, 1, hc, d);
                b2.barrier();
                b2.encode_q4_ple_dilated_conv_silu_add(&tg, &tg, &m_st_inc, &m_cw, &th, 1, hc_dim, k, dilation);
                b2.commit_and_wait();
                inc_out.extend(th.to_f32_vec_from_f16());
            }
            let err_ple = m_h_pf
                .to_f32_vec_from_f16()
                .iter()
                .zip(inc_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_ple < 1e-3, "q4 PLE prefill vs incremental mismatch: {err_ple}");
        }

        // 3. Qwen4 QSA Indexer + Sparse SDPA parity (when block_topk covers all blocks, must match dense SDPA!)
        {
            let seq = 20usize;
            let n_heads = 4usize;
            let n_kv = 2usize;
            let hd = 64usize;
            let idx_nh = 4usize;
            let idx_hd = 128usize;
            let r = 4usize;
            let rotary_dim = 64usize;
            let eps = 1e-6f32;

            let qk_proj: Vec<f32> = (0..seq * (idx_nh + 1) * idx_hd)
                .map(|i| f16::from_f32(((i as f32) * 0.041).sin() * 0.5).to_f32())
                .collect();
            let qnw = vec![1.0f32; idx_hd];
            let knw = vec![1.0f32; idx_hd];
            let inv_f = cpu_ops::compute_rope_inv_freq(rotary_dim, 10_000_000.0, None);

            let mqk = ctx.from_f16_of_f32_slice(&qk_proj).unwrap();
            let mqnw = ctx.from_f32_slice(&qnw).unwrap();
            let mknw = ctx.from_f32_slice(&knw).unwrap();
            let minvf = ctx.from_f32_slice(&inv_f).unwrap();
            let mut m_rk = ctx.alloc_f16(seq * idx_hd).unwrap();
            let mut m_bk = ctx.alloc_f16(seq * idx_hd).unwrap();
            m_rk.zero_fill();
            m_bk.zero_fill();
            let m_qf = ctx.alloc_f32(seq * idx_nh * idx_hd).unwrap();
            let n_blocks = seq / r;
            let block_topk = n_blocks; // select ALL blocks -> sparse SDPA must equal dense causal SDPA!
            let m_scores = ctx.alloc_f32(seq * n_blocks).unwrap();
            let m_sel = ctx.alloc_u32(seq * (block_topk + 1)).unwrap();

            let q_full: Vec<f32> = (0..seq * n_heads * hd).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
            let kv_k: Vec<f32> = (0..n_kv * seq * hd).map(|i| ((i as f32) * 0.05).cos() * 0.3).collect();
            let kv_v: Vec<f32> = (0..n_kv * seq * hd).map(|i| ((i as f32) * 0.09).sin() * 0.3).collect();
            let mqf = ctx.from_f16_of_f32_slice(&q_full).unwrap();
            let mkk = ctx.from_f16_of_f32_slice(&kv_k).unwrap();
            let mkv = ctx.from_f16_of_f32_slice(&kv_v).unwrap();
            let out_dense = ctx.alloc_f16(seq * n_heads * hd).unwrap();
            let out_sparse = ctx.alloc_f16(seq * n_heads * hd).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_qsa_update_cache(&mqk, &mqnw, &mknw, &minvf, &m_rk, &m_bk, &m_qf, seq, 0, idx_nh, idx_hd, rotary_dim, r, seq, eps);
            b.barrier();
            b.encode_q4_qsa_select_topk(&m_qf, &m_bk, &m_scores, &m_sel, seq, 0, idx_nh, idx_hd, r, n_blocks, block_topk);
            b.barrier();
            b.encode_q4_sdpa_sparse_indexed(&mqf, &mkk, &mkv, &m_sel, &out_sparse, n_heads, n_kv, hd, 0, seq, seq, block_topk + 1, r);
            b.encode_sdpa_causal(&mqf, &mkk, &mkv, &out_dense, n_heads, n_kv, hd, 0, seq, seq);
            b.commit_and_wait();

            let err_qsa = out_dense
                .to_f32_vec_from_f16()
                .iter()
                .zip(out_sparse.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_qsa < 2e-3, "q4 QSA sparse SDPA vs dense SDPA mismatch: {err_qsa}");
        }

        // 4. Qwen4 Sigmoid-Gated DeltaNet fused decode vs recurrence + rms_norm_gated_sigmoid
        {
            let hk = 2usize;
            let hv = 4usize;
            let dk = 128usize;
            let dv = 128usize;
            let eps = 1e-6f32;
            let q: Vec<f32> = (0..hk * dk).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
            let k: Vec<f32> = (0..hk * dk).map(|i| ((i as f32) * 0.07).cos() * 0.4).collect();
            let v: Vec<f32> = (0..hv * dv).map(|i| ((i as f32) * 0.03).sin() * 0.4).collect();
            let z: Vec<f32> = (0..hv * dv).map(|i| ((i as f32) * 0.11).cos() * 1.2).collect();
            let a_in: Vec<f32> = (0..hv).map(|i| (i as f32) * 0.2 - 0.3).collect();
            let b_in: Vec<f32> = (0..hv).map(|i| (i as f32) * 0.15 + 0.1).collect();
            let a_log = vec![-1.5f32; hv];
            let dt_bias = vec![0.1f32; hv];
            let nw = vec![1.0f32; dv];

            let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mq2 = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk2 = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
            let mz = ctx.from_f16_of_f32_slice(&z).unwrap();
            let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
            let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
            let mal = ctx.from_f32_slice(&a_log).unwrap();
            let mdt = ctx.from_f32_slice(&dt_bias).unwrap();
            let mnw = ctx.from_f32_slice(&nw).unwrap();
            let mut st1 = ctx.alloc_f32(hv * dv * dk).unwrap();
            let mut st2 = ctx.alloc_f32(hv * dv * dk).unwrap();
            st1.zero_fill();
            st2.zero_fill();
            let out_fused = ctx.alloc_f16(hv * dv).unwrap();
            let y_tmp = ctx.alloc_f16(hv * dv).unwrap();
            let out_ref = ctx.alloc_f16(hv * dv).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_decode_fused_sigmoid(&mq, &mk, &mv, &mz, &ma, &mb, &mal, &mdt, &mnw, &st1, &out_fused, hk, hv, dk, eps);
            b.encode_l2_norm_qk_deltanet(&mq2, &mk2, 1, hk, dk);
            b.barrier();
            b.encode_gated_delta_recurrence(&mq2, &mk2, &mv, &ma, &mb, &mal, &mdt, &st2, &y_tmp, 1, hk, hv, dk, dv);
            b.barrier();
            b.encode_rms_norm_gated_sigmoid(&y_tmp, &mz, &mnw, &out_ref, 1, hv, dv, eps);
            b.commit_and_wait();

            let err_dn = out_fused
                .to_f32_vec_from_f16()
                .iter()
                .zip(out_ref.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_dn < 2e-3, "q4 sigmoid deltanet fused vs ref mismatch: {err_dn}");
        }

        // 5. Fused q4_hc_up_sigmoid_mix_q6 (half-simdgroup 16-lane, lowrank=256) vs separate linear + mix
        {
            let mut cache = HashMap::new();
            let hc = 4usize;
            let d = 128usize;
            let lowrank = 256usize;
            for use_bf16 in [false, true] {
                let wm = make_q6_weight(hc * d, lowrank, 64, use_bf16);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let w_mid: Vec<f32> = (0..lowrank).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
                let normed: Vec<f32> = (0..hc * d).map(|i| ((i as f32) * 0.03).cos() * 0.6).collect();
                let m_mid = ctx.from_f16_of_f32_slice(&w_mid).unwrap();
                let m_norm = ctx.from_f16_of_f32_slice(&normed).unwrap();
                let m_up = ctx.alloc_f16(hc * d).unwrap();
                let m_ref = ctx.alloc_f16(d).unwrap();
                let m_fused = ctx.alloc_f16(d).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_linear(&m_mid, 1, &m_wm, None, &m_up);
                b.barrier();
                b.encode_q4_hc_sigmoid_mix_mean(&m_up, &m_norm, &m_ref, 1, hc, d);
                assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6(&m_mid, &m_norm, &m_wm, &m_fused, hc, d, lowrank));
                b.commit_and_wait();
                let err = m_ref
                    .to_f32_vec_from_f16()
                    .iter()
                    .zip(m_fused.to_f32_vec_from_f16().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 3e-3, "q4_hc_up_sigmoid_mix_q6 mismatch (bf16={use_bf16}): {err}");
            }
        }

        // 6. Split-KV GQA Sparse SDPA decode (head_dim=256, n_heads=16, n_kv=2, 513 blocks) vs reference
        {
            let n_heads = 16usize;
            let n_kv = 2usize;
            let hd = 256usize;
            let max_seq = 2400usize;
            let start_pos = 2398usize; // partial tail block of 3 tokens
            let r = 4usize;
            let num_sel = 513usize;

            let q: Vec<f32> = (0..n_heads * hd).map(|i| ((i as f32) * 0.031).sin() * 0.35).collect();
            let k: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| ((i as f32) * 0.017).cos() * 0.35).collect();
            let v: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| ((i as f32) * 0.023).sin() * 0.35).collect();
            let mut sel = Vec::with_capacity(num_sel);
            for i in 0..512u32 {
                sel.push((i * 7) % 599);
            }
            sel.push((start_pos / r) as u32); // tail partial block

            let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
            let msel = ctx.from_u32_slice(&sel).unwrap();
            let pm = ctx.alloc_f32(n_heads * 32).unwrap();
            let pl = ctx.alloc_f32(n_heads * 32).unwrap();
            let po = ctx.alloc_f32(n_heads * 32 * hd).unwrap();
            let out_ref = ctx.alloc_f16(n_heads * hd).unwrap();
            let out_split = ctx.alloc_f16(n_heads * hd).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &out_ref, n_heads, n_kv, hd, start_pos, 1, max_seq, num_sel, r);
            b.encode_q4_sdpa_sparse_decode_splitkv(&mq, &mk, &mv, &msel, &pm, &pl, &po, &out_split, n_heads, n_kv, hd, start_pos, max_seq, num_sel, r);
            b.commit_and_wait();

            let err = out_ref
                .to_f32_vec_from_f16()
                .iter()
                .zip(out_split.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 2e-3, "q4_sdpa_sparse_gqa_splitkv mismatch: {err}");
        }
    }

    #[test]
    fn test_metal4_qwen4_prefill_optimizations() {
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();
        let dq_scratch = ctx.alloc_f16(1024 * 256).unwrap();

        // 1. Non-64-aligned Q6 Metal 4 prefill (out=260, in=256, seq=73, F16 & BF16 scales, F16 & F32 out)
        //    Matches Qwen 4 hcw.down [260, 8192] and shared_expert_gate [1, 2048].
        for (out_f, in_f, seq) in [(260usize, 256usize, 73usize), (32, 256, 73), (1, 256, 73)] {
            for use_bf16 in [false, true] {
                let wm = make_q6_weight(out_f, in_f, 64, use_bf16);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let x: Vec<f32> = (0..seq * in_f)
                    .map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.35).to_f32())
                    .collect();
                let mut cpu_out = vec![0.0f32; seq * out_f];
                crate::cpu_ops::linear(&x, seq, &wm, None, &mut cpu_out).unwrap();

                let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
                let mo_f16 = ctx.alloc_f16(seq * out_f).unwrap();
                let mo_f32 = ctx.alloc_f32(seq * out_f).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo_f16, Some(&dq_scratch));
                b.encode_linear_f32out_with_scratch(&mx, seq, &m_wm, None, &mo_f32, Some(&dq_scratch));
                b.commit_and_wait();

                let err_f16 = cpu_out
                    .iter()
                    .zip(mo_f16.to_f32_vec_from_f16().iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                let err_f32 = cpu_out
                    .iter()
                    .zip(mo_f32.as_f32_slice().iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    err_f16 < 5e-3 && err_f32 < 5e-3,
                    "unaligned Q6 Metal 4 prefill mismatch (out={out_f}, bf16={use_bf16}): f16={err_f16}, f32={err_f32}"
                );
            }
        }

        // 2. Dense BF16 Metal 4 prefill (out=256 and out=37, in=256, seq=73, F16 & F32 out)
        //    Matches Qwen 4 router_gate [256, 2048] BF16.
        for out_f in [256usize, 37usize] {
            let in_f = 256usize;
            let seq = 73usize;
            let w_bf16: Vec<half::bf16> = (0..out_f * in_f)
                .map(|i| half::bf16::from_f32(((i as f32) * 0.019).cos() * 0.25))
                .collect();
            let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let wm = WeightMatrix::Dense(
                crate::tensor::Tensor::from_bytes(raw, vec![out_f, in_f], DType::BF16).unwrap(),
            );
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * in_f)
                .map(|i| f16::from_f32(((i as f32) * 0.029).sin() * 0.4).to_f32())
                .collect();
            let mut cpu_out = vec![0.0f32; seq * out_f];
            crate::cpu_ops::linear(&x, seq, &wm, None, &mut cpu_out).unwrap();

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mo_f16 = ctx.alloc_f16(seq * out_f).unwrap();
            let mo_f32 = ctx.alloc_f32(seq * out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo_f16, Some(&dq_scratch));
            b.encode_linear_f32out_with_scratch(&mx, seq, &m_wm, None, &mo_f32, Some(&dq_scratch));
            b.commit_and_wait();

            let err_f16 = cpu_out
                .iter()
                .zip(mo_f16.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let err_f32 = cpu_out
                .iter()
                .zip(mo_f32.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                err_f16 < 5e-3 && err_f32 < 5e-3,
                "Dense BF16 Metal 4 prefill mismatch (out={out_f}): f16={err_f16}, f32={err_f32}"
            );
        }

        // 3. Q6 MoE Gather-QMM BM=32 (seq=160 >= 128, F16 & BF16 scales) vs per-token Q6 MoE decode
        {
            let seq = 160usize;
            let num_experts = 16usize;
            let top_k = 4usize;
            let h = 128usize;
            let inter = 128usize;
            let gs = 64usize;
            for use_bf16 in [false, true] {
                let mut make_stacked = |out_f: usize, in_f: usize| -> MetalStackedMoeWeights {
                    let wm = make_q6_weight(num_experts * out_f, in_f, gs, use_bf16);
                    match ctx.bind_weight_matrix(&wm, &mut cache).unwrap() {
                        MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                            MetalStackedMoeWeights {
                                weight, scales, biases, num_experts, out_features: out_f,
                                in_features: in_f, group_size: gs, bits: 6, scale_is_bf16: use_bf16, byte_len,
                            }
                        }
                        _ => unreachable!(),
                    }
                };
                let w_gate = make_stacked(inter, h);
                let w_up = make_stacked(inter, h);
                let w_down = make_stacked(h, inter);

                let x: Vec<f32> = (0..seq * h)
                    .map(|i| f16::from_f32(((i as f32) * 0.043).sin() * 0.3).to_f32())
                    .collect();
                let shared_out: Vec<f32> = (0..seq * h)
                    .map(|i| f16::from_f32(((i as f32) * 0.021).cos() * 0.25).to_f32())
                    .collect();
                let shared_gate: Vec<f32> = (0..seq).map(|i| ((i as f32) * 0.11).sin()).collect();
                let mut topk_ids = Vec::with_capacity(seq * top_k);
                let mut topk_wts = Vec::with_capacity(seq * top_k);
                for t in 0..seq {
                    // Skewed: expert 0 gets all 160 tokens (5 full BM=32 tiles!), expert 15 gets 0!
                    topk_ids.push(0u32);
                    topk_ids.push(((t % 5) + 1) as u32);
                    topk_ids.push(((t % 7) + 6) as u32);
                    topk_ids.push(((t % 2) + 13) as u32);
                    topk_wts.extend_from_slice(&[0.4f32, 0.3, 0.2, 0.1]);
                }

                let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
                let mids = ctx.from_u32_slice(&topk_ids).unwrap();
                let mwts = ctx.from_f32_slice(&topk_wts).unwrap();
                let msh_out = ctx.from_f16_of_f32_slice(&shared_out).unwrap();
                let msh_gate = ctx.from_f32_slice(&shared_gate).unwrap();

                let ref_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
                let ref_out = ctx.alloc_f16(seq * h).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &w_gate, &w_up, &ref_hid, seq, top_k);
                b.barrier();
                b.encode_moe_q4_down_weighted_add_shared(
                    &ref_hid, &mids, &mwts, &w_down, &msh_out, &msh_gate, &ref_out, seq, top_k,
                );
                b.commit_and_wait();

                let sorted_pairs = ctx.alloc_u32(seq * top_k).unwrap();
                let tile_exp_len = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
                let tile_start = ctx.alloc_u32(num_experts + (seq * top_k).div_ceil(16) + 16).unwrap();
                let total_tiles = ctx.alloc_u32(4).unwrap();
                let g_hid = ctx.alloc_f16(seq * top_k * inter).unwrap();
                let g_down_slots = ctx.alloc_f16(seq * top_k * h).unwrap();
                let g_out = ctx.alloc_f16(seq * h).unwrap();

                let b2 = ctx.begin_batch().unwrap();
                let used = b2.try_encode_moe_prefill_gather(
                    &mx, &mids, &mwts, &sorted_pairs, &tile_exp_len, &tile_start, &total_tiles,
                    &w_gate, &w_up, &w_down, &g_hid, &g_down_slots, &msh_out, &msh_gate, &g_out,
                    seq, num_experts, top_k,
                );
                b2.commit_and_wait();
                assert!(used, "expected Metal 4 Q6 MoE BM=32 gather to run");

                let err = ref_out
                    .to_f32_vec_from_f16()
                    .iter()
                    .zip(g_out.to_f32_vec_from_f16().iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-2, "Q6 MoE gather BM=32 mismatch (bf16={use_bf16}): err={err}");
            }
        }

        // 4. 4x4 tiled QSA block scoring + GQA sparse SDPA prefill (seq=37, n_heads=16, n_kv=2, hd=128, n_blocks=25)
        {
            let seq = 37usize;
            let start_pos = 62usize; // total_len = 99, n_blocks = 24 complete + 1 partial -> test n_blocks=25
            let max_seq = 128usize;
            let n_heads = 16usize;
            let n_kv = 2usize;
            let hd = 128usize;
            let r = 4usize;
            let idx_heads = 4usize;
            let idx_dim = 128usize;
            let topk_blocks = 12usize;
            let n_blocks = (start_pos + seq) / r; // 24 complete blocks
            let num_sel = topk_blocks + 1;

            let q_idx: Vec<f32> = (0..seq * idx_heads * idx_dim).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
            let block_k: Vec<f32> = (0..max_seq * idx_dim).map(|i| f16::from_f32(((i as f32) * 0.017).cos() * 0.4).to_f32()).collect();
            let q: Vec<f32> = (0..seq * n_heads * hd).map(|i| f16::from_f32(((i as f32) * 0.027).sin() * 0.35).to_f32()).collect();
            let k: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| f16::from_f32(((i as f32) * 0.019).cos() * 0.35).to_f32()).collect();
            let v: Vec<f32> = (0..n_kv * max_seq * hd).map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.35).to_f32()).collect();

            let mq_idx = ctx.from_f32_slice(&q_idx).unwrap();
            let mblock_k = ctx.from_f16_of_f32_slice(&block_k).unwrap();
            let mscores = ctx.alloc_f32(seq * n_blocks).unwrap();
            let msel = ctx.alloc_u32(seq * num_sel).unwrap();
            let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
            let mout = ctx.alloc_f16(seq * n_heads * hd).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_qsa_select_topk(
                &mq_idx, &mblock_k, &mscores, &msel,
                seq, start_pos, idx_heads, idx_dim, r, n_blocks, topk_blocks,
            );
            b.barrier();
            b.encode_q4_sdpa_sparse_indexed(
                &mq, &mk, &mv, &msel, &mout,
                n_heads, n_kv, hd, start_pos, seq, max_seq, num_sel, r,
            );
            b.commit_and_wait();

            // Verify 4x4 tiled QSA scores against CPU reference
            let scores_gpu = mscores.as_f32_slice();
            let inv_sqrt_idx = 1.0f32 / (idx_dim as f32).sqrt();
            let mut max_score_err = 0.0f32;
            for t in 0..seq {
                let n_complete = (start_pos + t + 1) / r;
                for blk in 0..n_blocks {
                    let gpu_s = scores_gpu[t * n_blocks + blk];
                    if blk >= n_complete {
                        assert!(gpu_s < -1e20, "expected masked score at t={t}, blk={blk}, got {gpu_s}");
                    } else {
                        let kb_row = blk * r + (r - 1);
                        let mut cpu_s = 0.0f32;
                        for ih in 0..idx_heads {
                            let qb = (t * idx_heads + ih) * idx_dim;
                            let kb = kb_row * idx_dim;
                            let mut dot = 0.0f32;
                            for d in 0..idx_dim {
                                dot += q_idx[qb + d] * block_k[kb + d];
                            }
                            if dot > 0.0 {
                                cpu_s += dot;
                            }
                        }
                        cpu_s *= inv_sqrt_idx;
                        max_score_err = max_score_err.max((cpu_s - gpu_s).abs());
                    }
                }
            }
            assert!(max_score_err < 2e-3, "q4_qsa_score_blocks 4x4 tiled mismatch: {max_score_err}");

            // Verify GQA sparse SDPA prefill output against CPU reference
            let sel_gpu = msel.as_u32_slice();
            let out_gpu = mout.to_f32_vec_from_f16();
            let scale = 1.0f32 / (hd as f32).sqrt();
            let gqa = n_heads / n_kv;
            let mut max_sdpa_err = 0.0f32;
            for t in 0..seq {
                let abs_pos = start_pos + t;
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qb = (t * n_heads + h) * hd;
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    let mut acc = vec![0.0f32; hd];
                    for bi in 0..num_sel {
                        let blk = sel_gpu[t * num_sel + bi];
                        if blk == u32::MAX {
                            continue;
                        }
                        let pos0 = (blk as usize) * r;
                        for off in 0..r {
                            let pos = pos0 + off;
                            if pos > abs_pos {
                                break;
                            }
                            let kb = (kvh * max_seq + pos) * hd;
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += q[qb + d] * k[kb + d];
                            }
                            let s = dot * scale;
                            let mn = m.max(s);
                            let alpha = if m.is_finite() { (m - mn).exp() } else { 0.0 };
                            let beta = (s - mn).exp();
                            l = l * alpha + beta;
                            for d in 0..hd {
                                acc[d] = acc[d] * alpha + beta * v[kb + d];
                            }
                            m = mn;
                        }
                    }
                    let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                    for d in 0..hd {
                        let diff = (acc[d] * inv_l - out_gpu[qb + d]).abs();
                        if diff > max_sdpa_err {
                            max_sdpa_err = diff;
                        }
                    }
                }
            }
            assert!(
                max_sdpa_err < 3e-3,
                "q4_sdpa_sparse_indexed_gqa prefill mismatch: {max_sdpa_err}"
            );
        }
    }

    #[test]
    fn test_qwen4_decode_fusion_and_wy_deltanet() {
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();

        // 1. Fused qmv_mlx_q6_swiglu (F16 & BF16 scales) vs separate linear + swiglu
        for use_bf16 in [false, true] {
            let out_f = 512usize;
            let in_f = 256usize;
            let wg = make_q6_weight(out_f, in_f, 64, use_bf16);
            let wu = make_q6_weight(out_f, in_f, 64, use_bf16);
            let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
            let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
            let x: Vec<f32> = (0..in_f).map(|i| f16::from_f32(((i as f32) * 0.037).sin() * 0.4).to_f32()).collect();
            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mg = ctx.alloc_f16(out_f).unwrap();
            let mu = ctx.alloc_f16(out_f).unwrap();
            let m_fused = ctx.alloc_f16(out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, 1, &m_wg, None, &mg);
            b.encode_linear(&mx, 1, &m_wu, None, &mu);
            b.barrier();
            b.encode_swiglu_inplace(&mg, &mu, out_f);
            assert!(b.try_encode_qmv_swiglu(&mx, &m_wg, &m_wu, &m_fused));
            b.commit_and_wait();
            let err = mg
                .to_f32_vec_from_f16()
                .iter()
                .zip(m_fused.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(err < 3e-3, "qmv_mlx_q6_swiglu mismatch (bf16={use_bf16}): {err}");
        }

        // 2. High-occupancy Split-K q4_hc_down_silu_div_q6 (F16 & BF16) vs linear + silu_div_and_inject
        for use_bf16 in [false, true] {
            let hc = 4usize;
            let d = 512usize;
            let lowrank = 256usize;
            let out_f = lowrank + hc;
            let wd = make_q6_weight(out_f, hc * d, 64, use_bf16);
            let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
            let x: Vec<f32> = (0..hc * d).map(|i| f16::from_f32(((i as f32) * 0.023).sin() * 0.35).to_f32()).collect();
            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let m_down = ctx.alloc_f16(out_f).unwrap();
            let m_mid_ref = ctx.alloc_f16(lowrank).unwrap();
            let m_inj_ref = ctx.alloc_f32(hc).unwrap();
            let m_mid_f = ctx.alloc_f16(lowrank).unwrap();
            let m_inj_f = ctx.alloc_f32(hc).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, 1, &m_wd, None, &m_down);
            b.barrier();
            b.encode_q4_hc_silu_div_and_inject(&m_down, &m_mid_ref, &m_inj_ref, 1, lowrank, hc, true);
            assert!(b.try_encode_q4_hc_down_silu_div_q6(&mx, &m_wd, &m_mid_f, &m_inj_f, lowrank, hc, true));
            b.commit_and_wait();
            let err_m = m_mid_ref
                .to_f32_vec_from_f16()
                .iter()
                .zip(m_mid_f.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let err_i = m_inj_ref
                .as_f32_slice()
                .iter()
                .zip(m_inj_f.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_m < 3e-3 && err_i < 3e-3, "q4_hc_down_silu_div_q6 mismatch (bf16={use_bf16}): mid={err_m}, inj={err_i}");
        }

        // 3. Fused q4_hc_inject_and_group_rms_norm_at_offset vs separate inject_add + group_rms_norm
        {
            let seq = 5usize;
            let hc = 4usize;
            let d = 512usize;
            let eps = 1e-6f32;
            let hyper: Vec<f32> = (0..seq * hc * d).map(|i| f16::from_f32(((i as f32) * 0.019).sin() * 0.5).to_f32()).collect();
            let x: Vec<f32> = (0..seq * d).map(|i| f16::from_f32(((i as f32) * 0.031).cos() * 0.4).to_f32()).collect();
            let inj: Vec<f32> = (0..seq * hc).map(|i| 0.5 + 0.3 * ((i as f32) * 0.17).sin()).collect();
            let w: Vec<f32> = (0..hc * d).map(|i| 0.8 + 0.4 * ((i as f32) * 0.013).cos()).collect();

            let m_h_ref = ctx.from_f16_of_f32_slice(&hyper).unwrap();
            let m_h_fus = ctx.from_f16_of_f32_slice(&hyper).unwrap();
            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let minj = ctx.from_f32_slice(&inj).unwrap();
            let mw = ctx.from_f32_slice(&w).unwrap();
            let mo_ref = ctx.alloc_f16(seq * hc * d).unwrap();
            let mo_fus = ctx.alloc_f16(seq * hc * d).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_q4_hc_inject_add(&m_h_ref, &mx, &minj, seq, hc, d);
            b.barrier();
            b.encode_q4_group_rms_norm_at_offset(&m_h_ref, 0, &mw, &mo_ref, seq, hc, d, eps);
            b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&m_h_fus, 0, &mx, 0, &minj, 0, &mw, &mo_fus, seq, hc, d, eps);
            b.commit_and_wait();

            let err_h = m_h_ref.to_f32_vec_from_f16().iter().zip(m_h_fus.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let err_o = mo_ref.to_f32_vec_from_f16().iter().zip(mo_fus.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err_h < 1e-3 && err_o < 2e-3, "q4_hc_inject_and_group_rms_norm mismatch: h={err_h}, o={err_o}");
        }

        // 4. 3-Stage Metal 4 Chunked WY DeltaNet Prefill (seq=137, 4 full chunks + 9-tok tail, non-zero init state!)
        //    vs gated_delta_recurrence_packed (checks BOTH y_out AND final state_io!)
        {
            let seq = 137usize;
            let hk = 4usize;
            let hv = 8usize;
            let dk = 128usize;
            let dv = 128usize;
            // L2-normalized q & k (matches real DeltaNet after encode_l2_norm_qk_deltanet!)
            let mut q: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.031).sin()).collect();
            let mut k: Vec<f32> = (0..seq * hk * dk).map(|i| ((i as f32) * 0.023).cos()).collect();
            for t in 0..seq * hk {
                let qn = q[t * dk..(t + 1) * dk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let kn = k[t * dk..(t + 1) * dk].iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                for d in 0..dk {
                    q[t * dk + d] = f16::from_f32(q[t * dk + d] / qn).to_f32();
                    k[t * dk + d] = f16::from_f32(k[t * dk + d] / kn).to_f32();
                }
            }
            let v: Vec<f32> = (0..seq * hv * dv).map(|i| f16::from_f32(((i as f32) * 0.017).sin() * 0.35).to_f32()).collect();
            let a_in: Vec<f32> = (0..seq * hv).map(|i| f16::from_f32(((i as f32) * 0.07).sin() * 0.5 - 0.5).to_f32()).collect();
            let b_in: Vec<f32> = (0..seq * hv).map(|i| f16::from_f32(((i as f32) * 0.09).cos() * 0.8 - 1.0).to_f32()).collect();
            let a_log: Vec<f32> = (0..hv).map(|i| -2.5 - 0.2 * (i as f32)).collect();
            let dt_bias: Vec<f32> = (0..hv).map(|i| -0.3 + 0.1 * (i as f32)).collect();
            let init_st: Vec<f32> = (0..hv * dv * dk).map(|i| ((i as f32) * 0.011).sin() * 0.15).collect();

            let mq = ctx.from_f16_of_f32_slice(&q).unwrap();
            let mk = ctx.from_f16_of_f32_slice(&k).unwrap();
            let mv = ctx.from_f16_of_f32_slice(&v).unwrap();
            let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
            let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
            let mal = ctx.from_f32_slice(&a_log).unwrap();
            let mdt = ctx.from_f32_slice(&dt_bias).unwrap();
            let mst_ref = ctx.from_f32_slice(&init_st).unwrap();
            let mst_wy = ctx.from_f32_slice(&init_st).unwrap();
            let my_ref = ctx.alloc_f16(seq * hv * dv).unwrap();
            let my_wy = ctx.alloc_f16(seq * hv * dv).unwrap();
            let mwy_u = ctx.alloc_f16(seq * hv * dv).unwrap();
            let mwy_w = ctx.alloc_f16(seq * hv * dk).unwrap();
            let mwy_g = ctx.alloc_f32(seq * hv).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst_ref, &my_ref, seq, hk, hv, dk, dv);
            let used = b.try_encode_gated_delta_recurrence_wy(
                &mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst_wy, &my_wy, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv,
            );
            b.commit_and_wait();
            assert!(used, "expected Metal 4 3-stage WY DeltaNet to run");

            let err_y = my_ref
                .to_f32_vec_from_f16()
                .iter()
                .zip(my_wy.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_st = mst_ref
                .as_f32_slice()
                .iter()
                .zip(mst_wy.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_y < 5e-3 && err_st < 5e-3,
                "3-stage WY DeltaNet vs packed recurrence mismatch: y={err_y}, state={err_st}"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_qwen4_hotspots() {
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();

        // 1. Q6 QMV throughput on Qwen4 decode shapes:
        //    - hcw.down [260, 8192] (x80/tok)
        //    - in_proj_qkv [8192, 2048] (x30/tok)
        //    - lm_head [248320, 2048] (x1/tok, argmax)
        for (name, out_f, in_f, reps_per_tok) in [
            ("hcw.down [260,8192]", 260usize, 8192usize, 80usize),
            ("in_proj_qkv [8192,2048]", 8192, 2048, 30),
            ("out_proj [2048,4096]", 2048, 4096, 40),
            ("lm_head [248320,2048]", 248320, 2048, 1),
        ] {
            let wm = make_q6_weight(out_f, in_f, 64, true);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let mx = ctx.alloc_f16(in_f).unwrap();
            let mo = ctx.alloc_f16(out_f).unwrap();
            // warmup
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, 1, &m_wm, None, &mo);
            b.commit_and_wait();

            let iters = if out_f > 50_000 { 20 } else { 200 };
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                b.encode_linear(&mx, 1, &m_wm, None, &mo);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes = (out_f * in_f) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
            let gbs = bytes / (us * 1e3);
            let tok_ms = us * reps_per_tok as f64 / 1000.0;
            println!("{name:26}: {us:7.1} us | {gbs:6.1} GB/s | x{reps_per_tok:2} = {tok_ms:5.2} ms/tok");
        }

        // 2. Q6 MoE decode (256 experts -> simulate 16 distinct experts, top_k=8, h=2048, inter=512)
        {
            let ne = 16usize;
            let top_k = 8usize;
            let h = 2048usize;
            let inter = 512usize;
            let mut make_st = |o: usize, i: usize| -> MetalStackedMoeWeights {
                let wm = make_q6_weight(ne * o, i, 64, true);
                match ctx.bind_weight_matrix(&wm, &mut cache).unwrap() {
                    MetalWeightMatrix::Quantized { weight, scales, biases, byte_len, .. } => {
                        MetalStackedMoeWeights {
                            weight, scales, biases, num_experts: ne, out_features: o, in_features: i,
                            group_size: 64, bits: 6, scale_is_bf16: true, byte_len,
                        }
                    }
                    _ => unreachable!(),
                }
            };
            let wg = make_st(inter, h);
            let wu = make_st(inter, h);
            let wd = make_st(h, inter);
            let mx = ctx.alloc_f16(h).unwrap();
            let mids = ctx.from_u32_slice(&[0, 2, 4, 6, 8, 10, 12, 14]).unwrap();
            let mwts = ctx.from_f32_slice(&[0.125; 8]).unwrap();
            let mhid = ctx.alloc_f16(top_k * inter).unwrap();
            let msh = ctx.alloc_f16(h).unwrap();
            let mshg = ctx.from_f32_slice(&[0.5]).unwrap();
            let mout = ctx.alloc_f16(h).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &wg, &wu, &mhid, 1, top_k);
            b.barrier();
            b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &wd, &msh, &mshg, &mout, 1, top_k);
            b.commit_and_wait();

            let iters = 200;
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &wg, &wu, &mhid, 1, top_k);
                b.barrier();
            }
            b.commit_and_wait();
            let us_gu = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes_gu = (2 * top_k * inter * h) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
            println!("moe_q6_gate_up_swiglu     : {us_gu:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", bytes_gu / (us_gu * 1e3), us_gu * 40.0 / 1000.0);

            let t1 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &wd, &msh, &mshg, &mout, 1, top_k);
                b.barrier();
            }
            b.commit_and_wait();
            let us_dn = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes_dn = (top_k * h * inter) as f64 * (6.0 / 8.0 + 4.0 / 64.0);
            println!("moe_q6_down_add_shared    : {us_dn:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", bytes_dn / (us_dn * 1e3), us_dn * 40.0 / 1000.0);
        }

        // 3. DeltaNet prefill packed recurrence (seq=5000, hk=16, hv=32, dk=128, dv=128, x30 layers)
        {
            let seq = 5000usize;
            let hk = 16usize;
            let hv = 32usize;
            let dk = 128usize;
            let dv = 128usize;
            let mq = ctx.alloc_f16(seq * hk * dk).unwrap();
            let mk = ctx.alloc_f16(seq * hk * dk).unwrap();
            let mv = ctx.alloc_f16(seq * hv * dv).unwrap();
            let ma = ctx.alloc_f16(seq * hv).unwrap();
            let mb = ctx.alloc_f16(seq * hv).unwrap();
            let mal = ctx.alloc_f32(hv).unwrap();
            let mdt = ctx.alloc_f32(hv).unwrap();
            let mut mst = ctx.alloc_f32(hv * dv * dk).unwrap();
            mst.zero_fill();
            let my = ctx.alloc_f16(seq * hv * dv).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, seq, hk, hv, dk, dv);
            b.commit_and_wait();

            let iters = 10;
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                b.encode_gated_delta_recurrence(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, seq, hk, hv, dk, dv);
                b.barrier();
            }
            b.commit_and_wait();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("deltanet_packed (seq=5000): {ms:7.2} ms/layer | x30 = {:6.1} ms total!", ms * 30.0);

            // Compare 3-Stage Metal 4 Chunked WY DeltaNet (seq=5000)
            let mwy_u = ctx.alloc_f16(seq * hv * dv).unwrap();
            let mwy_w = ctx.alloc_f16(seq * hv * dk).unwrap();
            let mwy_g = ctx.alloc_f32(seq * hv).unwrap();
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_gated_delta_recurrence_wy(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv));
            b.commit_and_wait();
            let t1 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..iters {
                b.try_encode_gated_delta_recurrence_wy(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &mwy_u, &mwy_w, &mwy_g, seq, hk, hv, dk, dv);
                b.barrier();
            }
            b.commit_and_wait();
            let ms_wy = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            println!("NEW deltanet_wy_m4 (5000) : {ms_wy:7.2} ms/layer | x30 = {:6.1} ms total!", ms_wy * 30.0);

            // Stage-by-stage breakdown of deltanet_wy_m4 (seq=5000)
            #[repr(C)] #[derive(Clone, Copy)]
            struct DP { seq_len: u32, num_k_heads: u32, num_v_heads: u32, head_k_dim: u32, head_v_dim: u32 }
            let dp = DP { seq_len: seq as u32, num_k_heads: hk as u32, num_v_heads: hv as u32, head_k_dim: dk as u32, head_v_dim: dv as u32 };
            let nc = seq.div_ceil(32);
            for (sname, pso, gx, gy) in [
                ("  WY stage1 prep ", "gated_delta_wy_prep_m4", nc, hv),
                ("  WY stage2 state", "gated_delta_wy_state_m4", dv / 32, hv),
                ("  WY stage3 intra", "gated_delta_wy_intra_m4", nc, hv),
            ] {
                let t = Instant::now();
                let b = ctx.begin_batch().unwrap();
                let pipe = ctx.lazy_pso(pso);
                for _ in 0..iters {
                    b.encoder.setComputePipelineState(&pipe);
                    if sname.contains("stage1") {
                        b.set_buf(&mk, 0); b.set_buf(&mv, 1); b.set_buf(&ma, 2); b.set_buf(&mb, 3);
                        b.set_buf(&mal, 4); b.set_buf(&mdt, 5); b.set_buf(&mwy_u, 6); b.set_buf(&mwy_w, 7); b.set_buf(&mwy_g, 8); b.set_bytes(&dp, 9);
                    } else if sname.contains("stage2") {
                        b.set_buf(&mq, 0); b.set_buf(&mk, 1); b.set_buf(&mwy_u, 2); b.set_buf(&mwy_w, 3);
                        b.set_buf(&mwy_g, 4); b.set_buf(&mst, 5); b.set_buf(&my, 6); b.set_bytes(&dp, 7);
                    } else {
                        b.set_buf(&mq, 0); b.set_buf(&mk, 1); b.set_buf(&mwy_u, 2); b.set_buf(&mwy_g, 3); b.set_buf(&my, 4); b.set_bytes(&dp, 5);
                    }
                    b.encoder.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: gx, height: gy, depth: 1 }, MTLSize { width: 128, height: 1, depth: 1 });
                    b.barrier();
                }
                b.commit_and_wait();
                println!("{sname}: {:6.2} ms/layer", t.elapsed().as_secs_f64() * 1e3 / iters as f64);
            }
        }

        // 4. Remaining Qwen4 decode hotspots: router_gate [256,2048] BF16, q4_hc_up_sigmoid_mix_q6, q4_hc_inject+norm+silu, shared_gate+up
        {
            // router_gate [256, 2048] BF16
            let w_bf16: Vec<half::bf16> = vec![half::bf16::from_f32(0.01); 256 * 2048];
            let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let wm_rg = WeightMatrix::Dense(crate::tensor::Tensor::from_bytes(raw, vec![256, 2048], DType::BF16).unwrap());
            let m_rg = ctx.bind_weight_matrix(&wm_rg, &mut cache).unwrap();
            let mx = ctx.alloc_f16(2048).unwrap();
            let mo_f32 = ctx.alloc_f32(256).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_f32out(&mx, 1, &m_rg, None, &mo_f32);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.encode_linear_f32out(&mx, 1, &m_rg, None, &mo_f32);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            println!("router_gate [256,2048]BF16: {us:7.1} us | {:6.1} GB/s | x40 = {:5.2} ms/tok", (256.0 * 2048.0 * 2.0) / (us * 1e3), us * 40.0 / 1000.0);

            // q4_hc_up_sigmoid_mix_q6 [8192, 256] x80
            let wm_up = make_q6_weight(8192, 256, 64, true);
            let m_up = ctx.bind_weight_matrix(&wm_up, &mut cache).unwrap();
            let mmid = ctx.alloc_f16(256).unwrap();
            let mnorm = ctx.alloc_f16(8192).unwrap();
            let mmix = ctx.alloc_f16(2048).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.try_encode_q4_hc_up_sigmoid_mix_q6(&mmid, &mnorm, &m_up, &mmix, 4, 2048, 256);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.try_encode_q4_hc_up_sigmoid_mix_q6(&mmid, &mnorm, &m_up, &mmix, 4, 2048, 256);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            let bytes = (8192.0 * 256.0) * (6.0 / 8.0 + 4.0 / 64.0);
            println!("q4_hc_up_sigmoid_mix_q6   : {us:7.1} us | {:6.1} GB/s | x80 = {:5.2} ms/tok", bytes / (us * 1e3), us * 80.0 / 1000.0);

            // q4_hc_inject_add + q4_group_rms_norm + q4_hc_silu_div_and_inject (the 3 glue kernels x80)
            let mhyp = ctx.alloc_f16(8192).unwrap();
            let mproj = ctx.alloc_f16(2048).unwrap();
            let minj = ctx.alloc_f32(4).unwrap();
            let mhcw = ctx.alloc_f32(2048).unwrap();
            let mdown = ctx.alloc_f16(260).unwrap();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.encode_q4_hc_inject_add(&mhyp, &mproj, &minj, 1, 4, 2048);
                b.barrier();
                b.encode_q4_group_rms_norm_at_offset(&mhyp, 0, &mhcw, &mnorm, 1, 4, 2048, 1e-6);
                b.barrier();
                b.encode_q4_hc_silu_div_and_inject(&mdown, &mmid, &minj, 1, 256, 4, true);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            println!("hc glue (3 kerns+3 barr)  : {us:7.1} us | x80 = {:5.2} ms/tok", us * 80.0 / 1000.0);

            // NEW fused q4_hc_down_silu_div_q6 [260, 8192] x80
            let wm_dn = make_q6_weight(260, 8192, 64, true);
            let m_dn = ctx.bind_weight_matrix(&wm_dn, &mut cache).unwrap();
            let b = ctx.begin_batch().unwrap();
            assert!(b.try_encode_q4_hc_down_silu_div_q6(&mnorm, &m_dn, &mmid, &minj, 256, 4, true));
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.try_encode_q4_hc_down_silu_div_q6(&mnorm, &m_dn, &mmid, &minj, 256, 4, true);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            let bytes = (260.0 * 8192.0) * (6.0 / 8.0 + 4.0 / 64.0);
            println!("NEW q4_hc_down_silu_div_q6: {us:7.1} us | {:6.1} GB/s | x80 = {:5.2} ms/tok", bytes / (us * 1e3), us * 80.0 / 1000.0);

            // NEW fused q4_hc_inject_and_group_rms_norm x80
            let mhcw4 = ctx.alloc_f32(8192).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&mhyp, 0, &mproj, 0, &minj, 0, &mhcw4, &mnorm, 1, 4, 2048, 1e-6);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.encode_q4_hc_inject_and_group_rms_norm_at_offset(&mhyp, 0, &mproj, 0, &minj, 0, &mhcw4, &mnorm, 1, 4, 2048, 1e-6);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            println!("NEW q4_hc_inject+rms_norm : {us:7.1} us | x80 = {:5.2} ms/tok", us * 80.0 / 1000.0);

            // small projections: in_proj_a/b [32,2048] x60, shared_expert_gate [1,2048] x40
            let wm_32 = make_q6_weight(32, 2048, 64, true);
            let m_32 = ctx.bind_weight_matrix(&wm_32, &mut cache).unwrap();
            let mo_32 = ctx.alloc_f16(32).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, 1, &m_32, None, &mo_32);
            b.commit_and_wait();
            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..200 {
                b.encode_linear(&mx, 1, &m_32, None, &mo_32);
                b.barrier();
            }
            b.commit_and_wait();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
            println!("in_proj_a/b [32,2048] Q6  : {us:7.1} us | x60 = {:5.2} ms/tok", us * 60.0 / 1000.0);
        }

        // 5. Prefill seq=4976 breakdown: dense Q6 M4 GEMM, MoE gather Q6 BM=32, QSA topk + sparse SDPA
        {
            let seq = 4976usize;
            let dq = ctx.alloc_f16(4096 * 8192).unwrap();
            // Dense M4 GEMM representative: [8192, 2048] Q6 (x30 in_proj_qkv) + [260, 8192] (x80 hcw.down)
            for (name, out_f, in_f, reps) in [
                ("PF in_proj_qkv [8192,2048]", 8192usize, 2048usize, 30usize),
                ("PF hcw.down [260,8192]", 260, 8192, 80),
                ("PF hcw.up [8192,256]", 8192, 256, 80),
            ] {
                let wm = make_q6_weight(out_f, in_f, 64, true);
                let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
                let mx = ctx.alloc_f16(seq * in_f).unwrap();
                let mo = ctx.alloc_f16(seq * out_f).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..5 {
                    b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
                println!("{name:26}: {ms:7.2} ms | x{reps:2} = {:6.1} ms", ms * reps as f64);
            }

            // QSA select_topk + sparse SDPA (seq=4976, 10 attention layers, n_blocks=1244, topk=512)
            let n_blocks = seq / 4;
            let topk = 512usize;
            let mq_idx = ctx.alloc_f32(seq * 4 * 128).unwrap();
            let mbk = ctx.alloc_f16(seq * 128).unwrap();
            let msc = ctx.alloc_f32(seq * n_blocks).unwrap();
            let msel = ctx.alloc_u32(seq * (topk + 1)).unwrap();
            let mq = ctx.alloc_f16(seq * 16 * 256).unwrap();
            let mk = ctx.alloc_f16(2 * seq * 256).unwrap();
            let mv = ctx.alloc_f16(2 * seq * 256).unwrap();
            let mout = ctx.alloc_f16(seq * 16 * 256).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_q4_qsa_select_topk(&mq_idx, &mbk, &msc, &msel, seq, 0, 4, 128, 4, n_blocks, topk);
            b.barrier();
            b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &mout, 16, 2, 256, 0, seq, seq, topk + 1, 4);
            b.commit_and_wait();

            let t0 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..5 {
                b.encode_q4_qsa_select_topk(&mq_idx, &mbk, &msc, &msel, seq, 0, 4, 128, 4, n_blocks, topk);
                b.barrier();
            }
            b.commit_and_wait();
            let ms_sel = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            println!("PF qsa_select_topk (5K)   : {ms_sel:7.2} ms | x10 = {:6.1} ms", ms_sel * 10.0);

            let t1 = Instant::now();
            let b = ctx.begin_batch().unwrap();
            for _ in 0..5 {
                b.encode_q4_sdpa_sparse_indexed(&mq, &mk, &mv, &msel, &mout, 16, 2, 256, 0, seq, seq, topk + 1, 4);
                b.barrier();
            }
            b.commit_and_wait();
            let ms_sdpa = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
            println!("PF sparse_sdpa_gqa (5K)   : {ms_sdpa:7.2} ms | x10 = {:6.1} ms", ms_sdpa * 10.0);
        }
    }

    fn make_q8_weight(out_f: usize, in_f: usize, group_size: usize, bf16_sb: bool) -> WeightMatrix {
        let mut raw_w = Vec::with_capacity(out_f * in_f);
        let mut scales = Vec::with_capacity(out_f * (in_f / group_size));
        let mut biases = Vec::with_capacity(out_f * (in_f / group_size));
        for r in 0..out_f {
            for g in 0..(in_f / group_size) {
                scales.push(0.004 + 0.002 * (((r * 11 + g * 7) % 13) as f32 / 13.0));
                biases.push(-0.5 + 0.1 * (((r * 5 + g * 3) % 9) as f32 / 9.0));
            }
            for c in 0..in_f {
                raw_w.push(((r * 37 + c * 19 + 5) & 0xFF) as u8);
            }
        }
        let w_t = Tensor::from_bytes(raw_w, vec![out_f, in_f / 4], DType::U32).unwrap();
        let (s_t, b_t) = if bf16_sb {
            let sb: Vec<u8> = scales.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
            let bb: Vec<u8> = biases.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
            (
                Tensor::from_bytes(sb, vec![out_f, in_f / group_size], DType::BF16).unwrap(),
                Tensor::from_bytes(bb, vec![out_f, in_f / group_size], DType::BF16).unwrap(),
            )
        } else {
            let sb: Vec<u8> = scales.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
            let bb: Vec<u8> = biases.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
            (
                Tensor::from_bytes(sb, vec![out_f, in_f / group_size], DType::F16).unwrap(),
                Tensor::from_bytes(bb, vec![out_f, in_f / group_size], DType::F16).unwrap(),
            )
        };
        WeightMatrix::Quantized(QuantizedTensor::new(w_t, s_t, b_t, 8, group_size).unwrap())
    }

    #[test]
    fn test_qwen4_mtp_and_verify_kernels() {
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();

        // 1. Small-batch Q6 and Q8 verification GEMM (`seq_len = 2, 4`, F16 & BF16 scales, F16 & F32 out)
        for seq in [2usize, 4usize] {
        for (bits, use_bf16) in [(6u32, false), (6, true), (8, false), (8, true)] {
            let out_f = 132usize;
            let in_f = 256usize;
            let wm = if bits == 6 {
                make_q6_weight(out_f, in_f, 64, use_bf16)
            } else {
                make_q8_weight(out_f, in_f, 64, use_bf16)
            };
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * in_f)
                .map(|i| f16::from_f32(((i as f32) * 0.029).sin() * 0.45).to_f32())
                .collect();
            let mut ref_out = vec![0.0f32; seq * out_f];
            crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mo16 = ctx.alloc_f16(seq * out_f).unwrap();
            let mo32 = ctx.alloc_f32(seq * out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, seq, &m_wm, None, &mo16);
            b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32);
            b.commit_and_wait();

            let err16 = ref_out
                .iter()
                .zip(mo16.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let err32 = ref_out
                .iter()
                .zip(mo32.as_f32_slice().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                err16 < 3e-3 && err32 < 2e-3,
                "qmm_mlx_q{bits}_small mismatch (seq={seq}, bf16={use_bf16}): err16={err16}, err32={err32}"
            );
        }
        }
        // 1b. Small-batch Dense BF16 -> F32 (`linear_dense_bf16_small_f32out`)
        {
            let seq = 3usize;
            let out_f = 256usize;
            let in_f = 256usize;
            let w_bf16: Vec<half::bf16> = (0..out_f * in_f)
                .map(|i| half::bf16::from_f32(((i as f32) * 0.013).sin() * 0.3))
                .collect();
            let raw: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let wm = WeightMatrix::Dense(Tensor::from_bytes(raw, vec![out_f, in_f], DType::BF16).unwrap());
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * in_f).map(|i| f16::from_f32(((i as f32) * 0.021).cos() * 0.4).to_f32()).collect();
            let mut ref_out = vec![0.0f32; seq * out_f];
            crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();
            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mo = ctx.alloc_f32(seq * out_f).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo);
            b.commit_and_wait();
            let err = ref_out.iter().zip(mo.as_f32_slice().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(err < 2e-3, "linear_dense_bf16_small_f32out mismatch: {err}");
        }

        // 2. Metal 4 Q8 prefill (`dequant_q8_to_f16` + M4 tensorop GEMM, `seq_len = 73`, BF16 scales)
        {
            let seq = 73usize;
            let out_f = 192usize;
            let in_f = 256usize;
            let wm = make_q8_weight(out_f, in_f, 64, true);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * in_f)
                .map(|i| f16::from_f32(((i as f32) * 0.017).cos() * 0.4).to_f32())
                .collect();
            let mut ref_out = vec![0.0f32; seq * out_f];
            crate::cpu_ops::linear(&x, seq, &wm, None, &mut ref_out).unwrap();

            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let mo = ctx.alloc_f16(seq * out_f).unwrap();
            let dq = ctx.alloc_f16(8 * 1024 * 1024).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_with_scratch(&mx, seq, &m_wm, None, &mo, Some(&dq));
            b.commit_and_wait();
            let err = ref_out
                .iter()
                .zip(mo.to_f32_vec_from_f16().iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(err < 4e-3, "dequant_q8_to_f16 prefill GEMM mismatch: {err}");
        }

        // 3. Per-token snapshot verify kernels (conv1d + gated delta recurrence + PLE conv1d)
        // Verify that snapshot[t] from a 4-token batched call matches running (t+1) single-token steps!
        {
            let seq = 4usize;
            let qk_dim = 256usize;
            let v_dim = 512usize;
            let conv_dim = 2 * qk_dim + v_dim;
            let k_conv = 4usize;

            let qkv_in: Vec<f32> = (0..seq * conv_dim)
                .map(|i| f16::from_f32(((i as f32) * 0.031).sin() * 0.5).to_f32())
                .collect();
            let cw: Vec<f32> = (0..conv_dim * k_conv)
                .map(|i| 0.25 * ((i as f32) * 0.07).cos())
                .collect();
            let init_cs: Vec<f32> = (0..conv_dim * (k_conv - 1))
                .map(|i| 0.1 * ((i as f32) * 0.05).sin())
                .collect();

            let m_qkv = ctx.from_f16_of_f32_slice(&qkv_in).unwrap();
            let m_cw = ctx.from_f32_slice(&cw).unwrap();
            let m_cs_batch = ctx.from_f16_of_f32_slice(&init_cs).unwrap();
            let m_cs_snaps = ctx.alloc_f16(seq * conv_dim * (k_conv - 1)).unwrap();
            let mq = ctx.alloc_f16(seq * qk_dim).unwrap();
            let mk = ctx.alloc_f16(seq * qk_dim).unwrap();
            let mv = ctx.alloc_f16(seq * v_dim).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_causal_conv1d_silu_split_snap(
                &m_qkv, &m_cs_batch, &m_cw, &mq, &mk, &mv, &m_cs_snaps,
                seq, conv_dim, qk_dim, v_dim, k_conv,
            );
            b.commit_and_wait();

            let m_cs_step = ctx.from_f16_of_f32_slice(&init_cs).unwrap();
            let mq1 = ctx.alloc_f16(qk_dim).unwrap();
            let mk1 = ctx.alloc_f16(qk_dim).unwrap();
            let mv1 = ctx.alloc_f16(v_dim).unwrap();
            let cs_stride = conv_dim * (k_conv - 1);
            let cs_snaps_vec = m_cs_snaps.to_f32_vec_from_f16();
            let cs_final_vec = m_cs_batch.to_f32_vec_from_f16();
            for t in 0..seq {
                let m_in1 = ctx.from_f16_of_f32_slice(&qkv_in[t * conv_dim..(t + 1) * conv_dim]).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_causal_conv1d_silu_split(&m_in1, &m_cs_step, &m_cw, &mq1, &mk1, &mv1, 1, conv_dim, qk_dim, v_dim, k_conv);
                b.commit_and_wait();
                let snap_t = if t + 1 < seq {
                    &cs_snaps_vec[t * cs_stride..(t + 1) * cs_stride]
                } else {
                    &cs_final_vec[..]
                };
                let step_t = m_cs_step.to_f32_vec_from_f16();
                let err = snap_t.iter().zip(step_t.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-3, "causal_conv1d_silu_split_snap mismatch at t={t}: {err}");
            }

            // Gated DeltaNet packed recurrence snapshot parity (head_k=128, head_v=128)
            let num_k_heads = 2usize;
            let num_v_heads = 4usize;
            let head_k = 128usize;
            let head_v = 128usize;
            let ssm_elems = num_v_heads * head_k * head_v;
            let a_in: Vec<f32> = (0..seq * num_v_heads).map(|i| -0.5 + 0.1 * ((i as f32) * 0.2).sin()).collect();
            let b_in: Vec<f32> = (0..seq * num_v_heads).map(|i| 0.3 * ((i as f32) * 0.3).cos()).collect();
            let a_log: Vec<f32> = (0..num_v_heads).map(|i| -1.0 - 0.2 * i as f32).collect();
            let dt_b: Vec<f32> = (0..num_v_heads).map(|i| 0.1 * i as f32).collect();
            let init_ssm: Vec<f32> = (0..ssm_elems).map(|i| 0.05 * ((i as f32) * 0.013).sin()).collect();

            let ma = ctx.from_f16_of_f32_slice(&a_in).unwrap();
            let mb = ctx.from_f16_of_f32_slice(&b_in).unwrap();
            let mal = ctx.from_f32_slice(&a_log).unwrap();
            let mdt = ctx.from_f32_slice(&dt_b).unwrap();
            let m_ssm_batch = ctx.from_f32_slice(&init_ssm).unwrap();
            let m_ssm_snaps = ctx.alloc_f32(seq * ssm_elems).unwrap();
            let my_batch = ctx.alloc_f16(seq * num_v_heads * head_v).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_gated_delta_recurrence_snap(
                &mq, &mk, &mv, &ma, &mb, &mal, &mdt, &m_ssm_batch, &my_batch, &m_ssm_snaps,
                seq, num_k_heads, num_v_heads, head_k, head_v,
            );
            b.commit_and_wait();

            let m_ssm_step = ctx.from_f32_slice(&init_ssm).unwrap();
            let my1 = ctx.alloc_f16(num_v_heads * head_v).unwrap();
            let q_vec = mq.to_f32_vec_from_f16();
            let k_vec = mk.to_f32_vec_from_f16();
            let v_vec = mv.to_f32_vec_from_f16();
            for t in 0..seq {
                let mq_t = ctx.from_f16_of_f32_slice(&q_vec[t * qk_dim..(t + 1) * qk_dim]).unwrap();
                let mk_t = ctx.from_f16_of_f32_slice(&k_vec[t * qk_dim..(t + 1) * qk_dim]).unwrap();
                let mv_t = ctx.from_f16_of_f32_slice(&v_vec[t * v_dim..(t + 1) * v_dim]).unwrap();
                let ma_t = ctx.from_f16_of_f32_slice(&a_in[t * num_v_heads..(t + 1) * num_v_heads]).unwrap();
                let mb_t = ctx.from_f16_of_f32_slice(&b_in[t * num_v_heads..(t + 1) * num_v_heads]).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_gated_delta_recurrence(
                    &mq_t, &mk_t, &mv_t, &ma_t, &mb_t, &mal, &mdt, &m_ssm_step, &my1,
                    1, num_k_heads, num_v_heads, head_k, head_v,
                );
                b.commit_and_wait();
                let snap_t = if t + 1 < seq {
                    &m_ssm_snaps.as_f32_slice()[t * ssm_elems..(t + 1) * ssm_elems]
                } else {
                    m_ssm_batch.as_f32_slice()
                };
                let err_s = snap_t.iter().zip(m_ssm_step.as_f32_slice().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let yb_t = &my_batch.to_f32_vec_from_f16()[t * v_dim..(t + 1) * v_dim];
                let err_y = yb_t.iter().zip(my1.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err_s < 1e-4 && err_y < 2e-3, "gated_delta_recurrence_snap mismatch at t={t}: s={err_s}, y={err_y}");
            }

            // PLE dilated conv1d snapshot parity
            let d_ple = 128usize;
            let k_ple = 3usize;
            let dil = 2usize;
            let hist = (k_ple - 1) * dil;
            let ple_in: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.041).sin() * 0.4).to_f32()).collect();
            let ple_ng: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.027).cos() * 0.35).to_f32()).collect();
            let ple_w: Vec<f32> = (0..d_ple * k_ple).map(|i| 0.3 * ((i as f32) * 0.09).cos()).collect();
            let ple_st: Vec<f32> = (0..d_ple * hist).map(|i| 0.1 * ((i as f32) * 0.03).sin()).collect();
            let base_out: Vec<f32> = (0..seq * d_ple).map(|i| f16::from_f32(((i as f32) * 0.02).cos() * 0.2).to_f32()).collect();

            let m_pin = ctx.from_f16_of_f32_slice(&ple_in).unwrap();
            let m_png = ctx.from_f16_of_f32_slice(&ple_ng).unwrap();
            let m_pw = ctx.from_f32_slice(&ple_w).unwrap();
            let m_pst_b = ctx.from_f16_of_f32_slice(&ple_st).unwrap();
            let m_pst_snaps = ctx.alloc_f16(seq * d_ple * hist).unwrap();
            let m_pout_b = ctx.from_f16_of_f32_slice(&base_out).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_q4_ple_dilated_conv_silu_add_snap(&m_pin, &m_png, &m_pst_b, &m_pw, &m_pout_b, &m_pst_snaps, seq, d_ple, k_ple, dil);
            b.commit_and_wait();

            let m_pst_s = ctx.from_f16_of_f32_slice(&ple_st).unwrap();
            let ple_snaps_vec = m_pst_snaps.to_f32_vec_from_f16();
            let ple_final_vec = m_pst_b.to_f32_vec_from_f16();
            for t in 0..seq {
                let m_in1 = ctx.from_f16_of_f32_slice(&ple_in[t * d_ple..(t + 1) * d_ple]).unwrap();
                let m_ng1 = ctx.from_f16_of_f32_slice(&ple_ng[t * d_ple..(t + 1) * d_ple]).unwrap();
                let m_out1 = ctx.from_f16_of_f32_slice(&base_out[t * d_ple..(t + 1) * d_ple]).unwrap();
                let b = ctx.begin_batch().unwrap();
                b.encode_q4_ple_dilated_conv_silu_add(&m_in1, &m_ng1, &m_pst_s, &m_pw, &m_out1, 1, d_ple, k_ple, dil);
                b.commit_and_wait();
                let snap_t = if t + 1 < seq {
                    &ple_snaps_vec[t * d_ple * hist..(t + 1) * d_ple * hist]
                } else {
                    &ple_final_vec[..]
                };
                let step_t = m_pst_s.to_f32_vec_from_f16();
                let err_st = snap_t.iter().zip(step_t.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let out_b = &m_pout_b.to_f32_vec_from_f16()[t * d_ple..(t + 1) * d_ple];
                let err_o = out_b.iter().zip(m_out1.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err_st < 1e-3 && err_o < 2e-3, "q4_ple_dilated_conv_snap mismatch at t={t}: st={err_st}, out={err_o}");
            }
        }

        // 4. q4_mtp_combine_eh parity
        {
            let seq = 3usize;
            let hc = 4usize;
            let h = 128usize;
            let e: Vec<f32> = (0..seq * h).map(|i| f16::from_f32(((i as f32) * 0.03).sin()).to_f32()).collect();
            let hp: Vec<f32> = (0..seq * hc * h).map(|i| f16::from_f32(((i as f32) * 0.05).cos()).to_f32()).collect();
            let me = ctx.from_f16_of_f32_slice(&e).unwrap();
            let mhp = ctx.from_f16_of_f32_slice(&hp).unwrap();
            let mout = ctx.alloc_f16(seq * hc * h).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_q4_mtp_combine_eh(&me, &mhp, &mout, seq, hc, h);
            b.commit_and_wait();
            let got = mout.to_f32_vec_from_f16();
            let mut max_err = 0.0f32;
            for t in 0..seq {
                for c in 0..hc {
                    for j in 0..h {
                        let exp = e[t * h + j] + hp[(t * hc + c) * h + j];
                        let g = got[(t * hc + c) * h + j];
                        max_err = max_err.max((exp - g).abs());
                    }
                }
            }
            assert!(max_err < 2e-3, "q4_mtp_combine_eh mismatch: {max_err}");
        }

        // 5. Fused small-batch (seq=2..=4) verify kernels: HC down, HC up, SwiGLU, LM-head argmax, Coalesced MoE Q6
        for seq in 2..=4usize {
            // 5a. q4_hc_down_silu_div_q6_small
            let hc = 4usize;
            let d = 256usize;
            let lr = 256usize;
            let wd = make_q6_weight(lr + hc, hc * d, 64, true);
            let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
            let x: Vec<f32> = (0..seq * hc * d).map(|i| f16::from_f32(((i as f32) * 0.017).sin() * 0.4).to_f32()).collect();
            let mx = ctx.from_f16_of_f32_slice(&x).unwrap();
            let m_dn = ctx.alloc_f16(seq * (lr + hc)).unwrap();
            let m_mid_ref = ctx.alloc_f16(seq * lr).unwrap();
            let m_inj_ref = ctx.alloc_f32(seq * hc).unwrap();
            let m_mid_f = ctx.alloc_f16(seq * lr).unwrap();
            let m_inj_f = ctx.alloc_f32(seq * hc).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mx, seq, &m_wd, None, &m_dn);
            b.barrier();
            b.encode_q4_hc_silu_div_and_inject(&m_dn, &m_mid_ref, &m_inj_ref, seq, lr, hc, true);
            assert!(b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &m_mid_f, &m_inj_f, seq, lr, hc, true));
            b.commit_and_wait();
            let em = m_mid_ref.to_f32_vec_from_f16().iter().zip(m_mid_f.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
            let ei = m_inj_ref.as_f32_slice().iter().zip(m_inj_f.as_f32_slice().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(em < 3e-3 && ei < 3e-3, "q4_hc_down_silu_div_q6_small mismatch (seq={seq}): mid={em} inj={ei}");

            // 5b. q4_hc_up_sigmoid_mix_q6_small
            let wu = make_q6_weight(hc * d, lr, 64, true);
            let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
            let m_up_ref = ctx.alloc_f16(seq * hc * d).unwrap();
            let m_mix_ref = ctx.alloc_f16(seq * d).unwrap();
            let m_mix_f = ctx.alloc_f16(seq * d).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&m_mid_f, seq, &m_wu, None, &m_up_ref);
            b.barrier();
            b.encode_q4_hc_sigmoid_mix_mean(&m_up_ref, &mx, &m_mix_ref, seq, hc, d);
            assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&m_mid_f, &mx, &m_wu, &m_mix_f, seq, hc, d, lr));
            b.commit_and_wait();
            let eu = m_mix_ref.to_f32_vec_from_f16().iter().zip(m_mix_f.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(eu < 3e-3, "q4_hc_up_sigmoid_mix_q6_small mismatch (seq={seq}): {eu}");

            // 5c. qmm_mlx_q6_swiglu_small
            let wg = make_q6_weight(128, 256, 64, true);
            let wup = make_q6_weight(128, 256, 64, true);
            let m_wg = ctx.bind_weight_matrix(&wg, &mut cache).unwrap();
            let m_wup = ctx.bind_weight_matrix(&wup, &mut cache).unwrap();
            let mxs = ctx.from_f16_of_f32_slice(&x[..seq * 256]).unwrap();
            let mg = ctx.alloc_f16(seq * 128).unwrap();
            let mu = ctx.alloc_f16(seq * 128).unwrap();
            let mf = ctx.alloc_f16(seq * 128).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear(&mxs, seq, &m_wg, None, &mg);
            b.encode_linear(&mxs, seq, &m_wup, None, &mu);
            b.barrier();
            b.encode_swiglu_inplace(&mg, &mu, seq * 128);
            assert!(b.try_encode_qmm_swiglu_small(&mxs, seq, &m_wg, &m_wup, &mf));
            b.commit_and_wait();
            let es = mg.to_f32_vec_from_f16().iter().zip(mf.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(es < 3e-3, "qmm_mlx_q6_swiglu_small mismatch (seq={seq}): {es}");

            // 5d. qmm_mlx_q6_small_argmax
            let wlm = make_q6_weight(1024, 256, 64, true);
            let m_wlm = ctx.bind_weight_matrix(&wlm, &mut cache).unwrap();
            let m_logits = ctx.alloc_f32(seq * 1024).unwrap();
            let m_pv = ctx.alloc_f32(seq * 256).unwrap();
            let m_pi = ctx.alloc_u32(seq * 256).unwrap();
            let m_ao = ctx.alloc_u32(seq).unwrap();
            let b = ctx.begin_batch().unwrap();
            b.encode_linear_f32out(&mxs, seq, &m_wlm, None, &m_logits);
            assert!(b.try_encode_qmm_lm_head_argmax_small(&mxs, seq, &m_wlm, &m_pv, &m_pi, &m_ao));
            b.commit_and_wait();
            let l_all = m_logits.as_f32_slice();
            let ao = m_ao.as_u32_slice();
            for t in 0..seq {
                let row = &l_all[t * 1024..(t + 1) * 1024];
                let exp_i = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
                assert_eq!(ao[t], exp_i, "qmm_mlx_q6_small_argmax mismatch (seq={seq}, t={t})");
            }

            // 5e. moe_q6_small_coalesced (with realistic shared + unique experts!)
            let ne = 16usize;
            let inter = 128usize;
            let h = 256usize;
            let top_k = 4usize;
            let mut make_moe = |out_f: usize, in_f: usize| {
                let mut raw_w = Vec::with_capacity(ne * out_f * (in_f * 6 / 8));
                let mut sc = Vec::with_capacity(ne * out_f * (in_f / 64));
                let mut bi = Vec::with_capacity(ne * out_f * (in_f / 64));
                for e in 0..ne {
                    for r in 0..out_f {
                        for g in 0..(in_f / 64) {
                            sc.push(half::bf16::from_f32(0.01 + 0.005 * (((e * 7 + r + g) % 5) as f32)));
                            bi.push(half::bf16::from_f32(-0.3 + 0.05 * (((e + r * 3 + g) % 7) as f32)));
                        }
                        for c in 0..(in_f * 6 / 8) {
                            raw_w.push(((e * 17 + r * 11 + c * 5) & 0xFF) as u8);
                        }
                    }
                }
                let wt = Tensor::from_bytes(raw_w, vec![ne, out_f, in_f * 6 / 32], DType::U32).unwrap();
                let st = Tensor::from_bytes(sc.iter().flat_map(|v| v.to_le_bytes()).collect(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
                let bt = Tensor::from_bytes(bi.iter().flat_map(|v| v.to_le_bytes()).collect(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
                ctx.bind_stacked_q4_weights(&wt, &st, &bt, ne, out_f, in_f, 64, &mut cache).unwrap()
            };
            let sw_g = make_moe(inter, h);
            let sw_u = make_moe(inter, h);
            let sw_d = make_moe(h, inter);
            let ids: Vec<u32> = (0..seq as u32).flat_map(|t| [1u32, 3u32, (t * 2 + 5) % 16, (t * 3 + 7) % 16]).collect();
            let wts: Vec<f32> = (0..seq * top_k).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
            let sh_out: Vec<f32> = (0..seq * h).map(|i| f16::from_f32(((i as f32) * 0.02).cos() * 0.3).to_f32()).collect();
            let sh_g: Vec<f32> = (0..seq).map(|t| 0.4 - 0.1 * t as f32).collect();

            let mids = ctx.from_u32_slice(&ids).unwrap();
            let mwts = ctx.from_f32_slice(&wts).unwrap();
            let msh = ctx.from_f16_of_f32_slice(&sh_out).unwrap();
            let msg = ctx.from_f32_slice(&sh_g).unwrap();
            let mhid_ref = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let mout_ref = ctx.alloc_f16(seq * h).unwrap();
            let mhid_c = ctx.alloc_f16(seq * top_k * inter).unwrap();
            let mslots_c = ctx.alloc_f16(seq * top_k * h).unwrap();
            let mcoal = ctx.alloc_u32(641).unwrap();
            let mout_c = ctx.alloc_f16(seq * h).unwrap();

            let b = ctx.begin_batch().unwrap();
            b.encode_moe_q4_gate_up_swiglu(&mxs, &mids, &sw_g, &sw_u, &mhid_ref, seq, top_k);
            b.barrier();
            b.encode_moe_q4_down_weighted_add_shared(&mhid_ref, &mids, &mwts, &sw_d, &msh, &msg, &mout_ref, seq, top_k);
            assert!(b.try_encode_moe_q6_small_coalesced(&mxs, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid_c, &mslots_c, &msh, &msg, &mout_c, seq, top_k));
            b.commit_and_wait();
            let emoe = mout_ref.to_f32_vec_from_f16().iter().zip(mout_c.to_f32_vec_from_f16().iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
            assert!(emoe < 4e-3, "moe_q6_small_coalesced mismatch (seq={seq}): {emoe}");
        }
    }

    #[test]
    #[ignore]
    fn bench_mtp_verify_breakdown() {
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let mut cache = HashMap::new();
        println!("\n=== MTP VERIFY BREAKDOWN (seq = 1, 2, 3, 4) ===");

        // 1. Dense Q6 projections across seq=1..4
        for (name, out_f, in_f, reps, f32out) in [
            ("in_proj_qkv [8192,2048]", 8192usize, 2048usize, 30usize, false),
            ("hc_down     [260,8192] ", 260, 8192, 80, false),
            ("hc_up       [8192,256] ", 8192, 256, 80, false),
            ("lm_head  [248320,2048] ", 248320, 2048, 1, true),
        ] {
            let wm = make_q6_weight(out_f, in_f, 64, true);
            let m_wm = ctx.bind_weight_matrix(&wm, &mut cache).unwrap();
            let mx = ctx.alloc_f16(4 * in_f).unwrap();
            let mo16 = ctx.alloc_f16(4 * out_f).unwrap();
            let mo32 = ctx.alloc_f32(4 * out_f).unwrap();
            print!("{name}:");
            for seq in 1..=4 {
                let iters = if out_f > 100_000 { 10 } else { 40 };
                let b = ctx.begin_batch().unwrap();
                if f32out { b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32); } else { b.encode_linear(&mx, seq, &m_wm, None, &mo16); }
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..iters {
                    if f32out { b.encode_linear_f32out(&mx, seq, &m_wm, None, &mo32); } else { b.encode_linear(&mx, seq, &m_wm, None, &mo16); }
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                print!("  s{seq}={:5.2}ms(x{reps}={:5.2}ms)", ms, ms * reps as f64);
            }
            println!();
        }

        // 1b. NEW fused HC down / HC up / lm_head argmax at seq=2..4
        {
            let wd = make_q6_weight(260, 8192, 64, true);
            let m_wd = ctx.bind_weight_matrix(&wd, &mut cache).unwrap();
            let mx = ctx.alloc_f16(4 * 8192).unwrap();
            let mmid = ctx.alloc_f16(4 * 256).unwrap();
            let minj = ctx.alloc_f32(4 * 4).unwrap();
            print!("NEW hc_down_small (x80):");
            for seq in 2..=4 {
                let b = ctx.begin_batch().unwrap();
                assert!(b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &mmid, &minj, seq, 256, 4, true));
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..40 {
                    b.try_encode_q4_hc_down_silu_div_q6_small(&mx, &m_wd, &mmid, &minj, seq, 256, 4, true);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
                print!("  s{seq}={:5.2}ms(x80={:5.2}ms)", ms, ms * 80.0);
            }
            println!();

            let wu = make_q6_weight(8192, 256, 64, true);
            let m_wu = ctx.bind_weight_matrix(&wu, &mut cache).unwrap();
            let mmix = ctx.alloc_f16(4 * 2048).unwrap();
            print!("NEW hc_up_small   (x80):");
            for seq in 2..=4 {
                let b = ctx.begin_batch().unwrap();
                assert!(b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&mmid, &mx, &m_wu, &mmix, seq, 4, 2048, 256));
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..40 {
                    b.try_encode_q4_hc_up_sigmoid_mix_q6_small(&mmid, &mx, &m_wu, &mmix, seq, 4, 2048, 256);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
                print!("  s{seq}={:5.2}ms(x80={:5.2}ms)", ms, ms * 80.0);
            }
            println!();

            let wlm = make_q6_weight(248320, 2048, 64, true);
            let m_wlm = ctx.bind_weight_matrix(&wlm, &mut cache).unwrap();
            let mxl = ctx.alloc_f16(4 * 2048).unwrap();
            let mpv = ctx.alloc_f32(4 * 256).unwrap();
            let mpi = ctx.alloc_u32(4 * 256).unwrap();
            let mao = ctx.alloc_u32(4).unwrap();
            print!("NEW lm_head argmax (x1):");
            for seq in 2..=4 {
                let b = ctx.begin_batch().unwrap();
                assert!(b.try_encode_qmm_lm_head_argmax_small(&mxl, seq, &m_wlm, &mpv, &mpi, &mao));
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..10 {
                    b.try_encode_qmm_lm_head_argmax_small(&mxl, seq, &m_wlm, &mpv, &mpi, &mao);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
                print!("  s{seq}={:5.2}ms", ms);
            }
            println!();
        }

        // 2. MoE Q6 routed experts (256 experts, top_k=8, inter=512, hidden=2048) x40
        {
            let ne = 256usize;
            let inter = 512usize;
            let h = 2048usize;
            let mut make_moe_q6 = |out_f: usize, in_f: usize| {
                let raw_w = vec![0x55u8; ne * out_f * (in_f * 6 / 8)];
                let sb = vec![0x3Cu8; ne * out_f * (in_f / 64) * 2];
                let wt = Tensor::from_bytes(raw_w, vec![ne, out_f, in_f * 6 / 32], DType::U32).unwrap();
                let st = Tensor::from_bytes(sb.clone(), vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
                let bt = Tensor::from_bytes(sb, vec![ne, out_f, in_f / 64], DType::BF16).unwrap();
                ctx.bind_stacked_q4_weights(&wt, &st, &bt, ne, out_f, in_f, 64, &mut cache).unwrap()
            };
            let sw_g = make_moe_q6(inter, h);
            let sw_u = make_moe_q6(inter, h);
            let sw_d = make_moe_q6(h, inter);
            let mx = ctx.alloc_f16(4 * h).unwrap();
            let mhid = ctx.alloc_f16(4 * 8 * inter).unwrap();
            let msh = ctx.alloc_f16(4 * h).unwrap();
            let msg = ctx.alloc_f32(4).unwrap();
            let mout = ctx.alloc_f16(4 * h).unwrap();
            // Realistic: ~50% overlap across consecutive tokens (e.g. 4 shared + 4 fresh per tok)
            let ids_vec: Vec<u32> = (0..4u32).flat_map(|t| (0..8u32).map(move |k| if k < 4 { k * 7 } else { (t * 4 + k) * 9 % 256 })).collect();
            let wts_vec = vec![0.125f32; 4 * 8];
            let mids = ctx.from_u32_slice(&ids_vec).unwrap();
            let mwts = ctx.from_f32_slice(&wts_vec).unwrap();
            print!("MoE Q6 (g+u+d, x40)    :");
            for seq in 1..=4 {
                let b = ctx.begin_batch().unwrap();
                b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &sw_g, &sw_u, &mhid, seq, 8);
                b.barrier();
                b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &sw_d, &msh, &msg, &mout, seq, 8);
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..20 {
                    b.encode_moe_q4_gate_up_swiglu(&mx, &mids, &sw_g, &sw_u, &mhid, seq, 8);
                    b.barrier();
                    b.encode_moe_q4_down_weighted_add_shared(&mhid, &mids, &mwts, &sw_d, &msh, &msg, &mout, seq, 8);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
                print!("  s{seq}={:5.2}ms(x40={:5.2}ms)", ms, ms * 40.0);
            }
            println!();

            let mcoal = ctx.alloc_u32(641).unwrap();
            let mslots = ctx.alloc_f16(4 * 8 * h).unwrap();
            print!("NEW MoE coalesced (x40):");
            for seq in 2..=4 {
                let b = ctx.begin_batch().unwrap();
                assert!(b.try_encode_moe_q6_small_coalesced(&mx, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid, &mslots, &msh, &msg, &mout, seq, 8));
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..20 {
                    b.try_encode_moe_q6_small_coalesced(&mx, &mids, &mwts, &mcoal, &sw_g, &sw_u, &sw_d, &mhid, &mslots, &msh, &msg, &mout, seq, 8);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
                print!("  s{seq}={:5.2}ms(x40={:5.2}ms)", ms, ms * 40.0);
            }
            println!();
        }

        // 3. DeltaNet packed_snap (Hv=32, Hk=16, Dk=128, Dv=128) x30
        {
            let mq = ctx.alloc_f16(4 * 16 * 128).unwrap();
            let mk = ctx.alloc_f16(4 * 16 * 128).unwrap();
            let mv = ctx.alloc_f16(4 * 32 * 128).unwrap();
            let ma = ctx.alloc_f16(4 * 32).unwrap();
            let mb = ctx.alloc_f16(4 * 32).unwrap();
            let mal = ctx.alloc_f32(32).unwrap();
            let mdt = ctx.alloc_f32(32).unwrap();
            let mst = ctx.alloc_f32(32 * 128 * 128).unwrap();
            let msn = ctx.alloc_f32(4 * 32 * 128 * 128).unwrap();
            let my = ctx.alloc_f16(4 * 32 * 128).unwrap();
            print!("DeltaNet snap (x30)    :");
            for seq in 1..=4 {
                let b = ctx.begin_batch().unwrap();
                b.encode_gated_delta_recurrence_snap(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &msn, seq, 16, 32, 128, 128);
                b.commit_and_wait();
                let t0 = Instant::now();
                let b = ctx.begin_batch().unwrap();
                for _ in 0..30 {
                    b.encode_gated_delta_recurrence_snap(&mq, &mk, &mv, &ma, &mb, &mal, &mdt, &mst, &my, &msn, seq, 16, 32, 128, 128);
                    b.barrier();
                }
                b.commit_and_wait();
                let ms = t0.elapsed().as_secs_f64() * 1e3 / 30.0;
                print!("  s{seq}={:5.2}ms(x30={:5.2}ms)", ms, ms * 30.0);
            }
            println!();
        }
    }
}
