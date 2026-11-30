use std::cell::Cell;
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
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLEvent, MTLLibrary, MTLResourceOptions, MTLSize,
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

impl MetalWeightMatrix {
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

pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    event: Retained<ProtocolObject<dyn MTLEvent>>,
    event_val: Cell<u64>,
    dummy_buf: MetalBuffer,

    p_embedding_mlx_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_embedding_dense: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_residual: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rope_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rope_k_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_bf16_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_qkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_qkv_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_batched: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_batched_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_batched_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_batched_bf16_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q4_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmv_mlx_q8_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmm_mlx_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmm_mlx_q4_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmm_mlx_q4_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_qmm_mlx_q4_bf16_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_dequant_q4_to_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_dequant_q4_to_f16_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_f16_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_f16_m4_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_linear_dense: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_linear_dense_f32out: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_causal: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_flash_attn_prefill_m4_d256: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_gqa_splitkv: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_sdpa_decode_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_swiglu_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_stage1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_argmax_stage2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    // Qwen 3.5 Hybrid (Gated Attention + M-RoPE + DeltaNet + Sparse MoE + Vision Tower)
    p_split_q_and_gate: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mul_sigmoid_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mrope_partial_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_mrope_k_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_causal_conv1d_silu_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_l2_norm_qk_deltanet: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gated_delta_recurrence: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_rms_norm_gated_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_router_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_gate_up_swiglu_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_moe_q4_down_weighted_bf16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_add_sigmoid_gated_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_layer_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    p_gemm_f16_bf16_m4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_vision_qkv_rope_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_vision_sdpa_bidirectional: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gelu_tanh_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_gelu_exact_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    p_splice_vision_embeds: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// Handle to an asynchronously committed Metal command buffer for zero-bubble pipelining.
pub struct InFlightCmd {
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl InFlightCmd {
    pub fn wait(self) {
        self.cmd_buf.waitUntilCompleted();
    }
}

impl MetalContext {
    pub fn new() -> Result<Self> {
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

        let make_pipeline = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            let ns_name = NSString::from_str(name);
            let func = library.newFunctionWithName(&ns_name).ok_or_else(|| {
                CoreError::Metal(format!("Metal kernel function '{name}' not found"))
            })?;
            device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    CoreError::Metal(format!("failed to create pipeline for '{name}': {e:?}"))
                })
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
            p_embedding_mlx_quant: make_pipeline("embedding_mlx_quant")?,
            p_embedding_dense: make_pipeline("embedding_dense")?,
            p_rms_norm: make_pipeline("rms_norm")?,
            p_rms_norm_residual: make_pipeline("rms_norm_residual")?,
            p_rms_norm_inplace: make_pipeline("rms_norm_inplace")?,
            p_add_inplace: make_pipeline("add_inplace")?,
            p_rope_inplace: make_pipeline("rope_inplace")?,
            p_rope_k_and_kv_write: make_pipeline("rope_k_and_kv_write")?,
            p_qmv_mlx_q4: make_pipeline("qmv_mlx_q4")?,
            p_qmv_mlx_q4_bf16: make_pipeline("qmv_mlx_q4_bf16")?,
            p_qmv_mlx_q4_f32out: make_pipeline("qmv_mlx_q4_f32out")?,
            p_qmv_mlx_q4_bf16_f32out: make_pipeline("qmv_mlx_q4_bf16_f32out")?,
            p_qmv_mlx_q4_qkv: make_pipeline("qmv_mlx_q4_qkv")?,
            p_qmv_mlx_q4_qkv_bf16: make_pipeline("qmv_mlx_q4_qkv_bf16")?,
            p_qmv_mlx_q4_batched: make_pipeline("qmv_mlx_q4_batched")?,
            p_qmv_mlx_q4_batched_bf16: make_pipeline("qmv_mlx_q4_batched_bf16")?,
            p_qmv_mlx_q4_batched_f32out: make_pipeline("qmv_mlx_q4_batched_f32out")?,
            p_qmv_mlx_q4_batched_bf16_f32out: make_pipeline("qmv_mlx_q4_batched_bf16_f32out")?,
            p_qmv_mlx_q4_swiglu: make_pipeline("qmv_mlx_q4_swiglu")?,
            p_qmv_mlx_q4_swiglu_bf16: make_pipeline("qmv_mlx_q4_swiglu_bf16")?,
            p_qmv_mlx_q8: make_pipeline("qmv_mlx_q8")?,
            p_qmv_mlx_q8_f32out: make_pipeline("qmv_mlx_q8_f32out")?,
            p_qmm_mlx_q4: make_pipeline("qmm_mlx_q4")?,
            p_qmm_mlx_q4_bf16: make_pipeline("qmm_mlx_q4_bf16")?,
            p_qmm_mlx_q4_f32out: make_pipeline("qmm_mlx_q4_f32out")?,
            p_qmm_mlx_q4_bf16_f32out: make_pipeline("qmm_mlx_q4_bf16_f32out")?,
            #[cfg(mllm_metal4)]
            p_dequant_q4_to_f16: make_pipeline("dequant_q4_to_f16")?,
            #[cfg(mllm_metal4)]
            p_dequant_q4_to_f16_bf16: make_pipeline("dequant_q4_to_f16_bf16")?,
            #[cfg(mllm_metal4)]
            p_gemm_f16_m4: make_pipeline("gemm_f16_m4")?,
            #[cfg(mllm_metal4)]
            p_gemm_f16_m4_f32out: make_pipeline("gemm_f16_m4_f32out")?,
            p_linear_dense: make_pipeline("linear_dense")?,
            p_linear_dense_f32out: make_pipeline("linear_dense_f32out")?,
            p_sdpa_causal: make_pipeline("sdpa_causal")?,
            #[cfg(mllm_metal4)]
            p_flash_attn_prefill_m4_d64: make_pipeline("flash_attn_prefill_m4_d64")?,
            #[cfg(mllm_metal4)]
            p_flash_attn_prefill_m4_d128: make_pipeline("flash_attn_prefill_m4_d128")?,
            #[cfg(mllm_metal4)]
            p_flash_attn_prefill_m4_d256: make_pipeline("flash_attn_prefill_m4_d256")?,
            p_sdpa_decode_gqa_splitkv: make_pipeline("sdpa_decode_gqa_splitkv")?,
            p_sdpa_decode_reduce: make_pipeline("sdpa_decode_reduce")?,
            p_swiglu_inplace: make_pipeline("swiglu_inplace")?,
            p_argmax_stage1: make_pipeline("argmax_stage1")?,
            p_argmax_stage2: make_pipeline("argmax_stage2")?,
            p_split_q_and_gate: make_pipeline("split_q_and_gate")?,
            p_mul_sigmoid_inplace: make_pipeline("mul_sigmoid_inplace")?,
            p_mrope_partial_inplace: make_pipeline("mrope_partial_inplace")?,
            p_mrope_k_and_kv_write: make_pipeline("mrope_k_and_kv_write")?,
            p_causal_conv1d_silu_split: make_pipeline("causal_conv1d_silu_split")?,
            p_l2_norm_qk_deltanet: make_pipeline("l2_norm_qk_deltanet")?,
            p_gated_delta_recurrence: make_pipeline("gated_delta_recurrence")?,
            p_rms_norm_gated_silu: make_pipeline("rms_norm_gated_silu")?,
            p_moe_router_topk: make_pipeline("moe_router_topk")?,
            p_moe_q4_gate_up_swiglu: make_pipeline("moe_q4_gate_up_swiglu")?,
            p_moe_q4_gate_up_swiglu_bf16: make_pipeline("moe_q4_gate_up_swiglu_bf16")?,
            p_moe_q4_down_weighted: make_pipeline("moe_q4_down_weighted")?,
            p_moe_q4_down_weighted_bf16: make_pipeline("moe_q4_down_weighted_bf16")?,
            p_add_sigmoid_gated_inplace: make_pipeline("add_sigmoid_gated_inplace")?,
            p_layer_norm: make_pipeline("layer_norm")?,
            #[cfg(mllm_metal4)]
            p_gemm_f16_bf16_m4: make_pipeline("gemm_f16_bf16_m4")?,
            p_vision_qkv_rope_inplace: make_pipeline("vision_qkv_rope_inplace")?,
            p_vision_sdpa_bidirectional: make_pipeline("vision_sdpa_bidirectional")?,
            p_gelu_tanh_inplace: make_pipeline("gelu_tanh_inplace")?,
            p_gelu_exact_inplace: make_pipeline("gelu_exact_inplace")?,
            p_splice_vision_embeds: make_pipeline("splice_vision_embeds")?,
            device,
            queue,
            event,
            event_val: Cell::new(0),
            dummy_buf,
        })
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

    pub fn alloc_f32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_bytes(count * 4)
    }

    pub fn alloc_f16(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_bytes(count * 2)
    }

    pub fn alloc_u32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_bytes(count * 4)
    }

    pub fn alloc_i32(&self, count: usize) -> Result<MetalBuffer> {
        self.alloc_bytes(count * 4)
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
        Ok(MetalStackedMoeWeights {
            weight: mw,
            scales: ms,
            biases: mb,
            num_experts,
            out_features,
            in_features,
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
    /// zero-copy `newBufferWithBytesNoCopy` and returns an offset view.
    /// If the tensor's file offset is not 8-byte aligned (e.g. unpadded Safetensors JSON header),
    /// copies that tensor into a 256-byte-aligned unified-memory Metal buffer.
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
            .computeCommandEncoder()
            .ok_or_else(|| CoreError::Metal("failed to create MTLComputeCommandEncoder".into()))?;
        Ok(MetalBatch {
            ctx: self,
            cmd_buf,
            encoder,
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
        self.encoder
            .memoryBarrierWithScope(MTLBarrierScope::Buffers);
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
                let pack_factor = 32 / (*bits as usize);
                let words_per_row = *in_features / pack_factor;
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

                let tg_x = 64usize.min(words_per_row.max(1));
                let grid = MTLSize {
                    width: words_per_row.div_ceil(tg_x),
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
                    .setComputePipelineState(&self.ctx.p_embedding_dense);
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

        let tg_size = 256usize;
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
                width: 256,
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
            .setComputePipelineState(&self.ctx.p_rms_norm_inplace);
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
            .setComputePipelineState(&self.ctx.p_rope_inplace);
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
            .setComputePipelineState(&self.ctx.p_rope_k_and_kv_write);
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
                if *bits == 4 && seq_len >= 128 {
                    if let Some(w_f16) = dequant_scratch {
                        let max_rows_in_scratch = w_f16.len / (in_features * 2);
                        // Align chunk height to 64 rows so every interior tile is full BN=64
                        let chunk_rows = if max_rows_in_scratch >= *out_features {
                            *out_features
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

                            let dq_pipe = if *scale_is_bf16 != 0 {
                                &self.ctx.p_dequant_q4_to_f16_bf16
                            } else {
                                &self.ctx.p_dequant_q4_to_f16
                            };
                            let gemm_pipe = if out_f32 {
                                &self.ctx.p_gemm_f16_m4_f32out
                            } else {
                                &self.ctx.p_gemm_f16_m4
                            };
                            let quads_per_row = in_features / 32;

                            let mut n_offset = 0usize;
                            while n_offset < *out_features {
                                let n_len = (*out_features - n_offset).min(chunk_rows);
                                let cparams = DequantChunkParams {
                                    n_offset: n_offset as u32,
                                    n_len: n_len as u32,
                                };

                                // Stage 1: Coalesced 4-bit -> L2-resident FP16 strip (32 weights/thread)
                                self.encoder.setComputePipelineState(dq_pipe);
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

                                // Stage 2: Single-shot K=dynamic_extent M5 Neural Accelerator GEMM (64x64, 4sg)
                                self.encoder.setComputePipelineState(gemm_pipe);
                                self.set_buf(x, 0);
                                self.set_buf(w_f16, 1);
                                self.set_buf(bias_buf, 2);
                                self.set_buf(out, 3);
                                self.set_bytes(&params, 4);
                                self.set_bytes(&cparams, 5);
                                self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                                    MTLSize {
                                        width: n_len.div_ceil(64),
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
                            return;
                        }
                    }
                }

                if *bits == 4 && seq_len > 8 {
                    let pipe = match (*scale_is_bf16 != 0, out_f32) {
                        (false, false) => &self.ctx.p_qmm_mlx_q4,
                        (true, false) => &self.ctx.p_qmm_mlx_q4_bf16,
                        (false, true) => &self.ctx.p_qmm_mlx_q4_f32out,
                        (true, true) => &self.ctx.p_qmm_mlx_q4_bf16_f32out,
                    };
                    self.encoder.setComputePipelineState(pipe);
                    self.set_buf(x, 0);
                    self.set_buf(weight, 1);
                    self.set_buf(scales, 2);
                    self.set_buf(biases, 3);
                    self.set_buf(bias_buf, 4);
                    self.set_buf(out, 5);
                    self.set_bytes(&params, 6);

                    let (tile_m, tile_n, threads) = if cfg!(mllm_metal4) {
                        (128usize, 64usize, 256usize)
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
                        (false, false) => &self.ctx.p_qmv_mlx_q4_batched,
                        (true, false) => &self.ctx.p_qmv_mlx_q4_batched_bf16,
                        (false, true) => &self.ctx.p_qmv_mlx_q4_batched_f32out,
                        (true, true) => &self.ctx.p_qmv_mlx_q4_batched_bf16_f32out,
                    };
                    self.encoder.setComputePipelineState(pipe);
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
                    let pipe = match (*scale_is_bf16 != 0, out_f32) {
                        (false, false) => &self.ctx.p_qmv_mlx_q4,
                        (true, false) => &self.ctx.p_qmv_mlx_q4_bf16,
                        (false, true) => &self.ctx.p_qmv_mlx_q4_f32out,
                        (true, true) => &self.ctx.p_qmv_mlx_q4_bf16_f32out,
                    };
                    self.encoder.setComputePipelineState(pipe);
                    self.set_buf(x, 0);
                    self.set_buf(weight, 1);
                    self.set_buf(scales, 2);
                    self.set_buf(biases, 3);
                    self.set_buf(bias_buf, 4);
                    self.set_buf(out, 5);
                    self.set_bytes(&params, 6);

                    let simds_per_tg = if *out_features >= 2048 { 4usize } else { 2usize };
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
                } else {
                    let pipe = if out_f32 {
                        &self.ctx.p_qmv_mlx_q8_f32out
                    } else {
                        &self.ctx.p_qmv_mlx_q8
                    };
                    self.encoder.setComputePipelineState(pipe);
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
                let pipe = if out_f32 {
                    &self.ctx.p_linear_dense_f32out
                } else {
                    &self.ctx.p_linear_dense
                };
                self.encoder.setComputePipelineState(pipe);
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
            && oq.is_multiple_of(2)
            && ok.is_multiple_of(2)
            && ov.is_multiple_of(2)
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
            let pipe = if *bfq != 0 {
                &self.ctx.p_qmv_mlx_q4_qkv_bf16
            } else {
                &self.ctx.p_qmv_mlx_q4_qkv
            };
            self.encoder.setComputePipelineState(pipe);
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
            let rows_per_tg = simds_per_tg * 2;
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
                _ => &self.ctx.p_flash_attn_prefill_m4_d256,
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
        let num_splits: usize = if attend_len >= 512 {
            32
        } else if attend_len >= 128 {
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
            .setComputePipelineState(&self.ctx.p_sdpa_decode_gqa_splitkv);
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

    /// Tries to encode fused `out = silu(x @ W_gate^T) * (x @ W_up^T)` for `seq_len == 1`
    /// when both weights are 4-bit MLX quantized with matching group_size & scale dtype.
    /// Returns `true` if fused kernel was encoded, `false` if caller should fall back to separate ops.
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
            let pipe = if *bf_g != 0 {
                &self.ctx.p_qmv_mlx_q4_swiglu_bf16
            } else {
                &self.ctx.p_qmv_mlx_q4_swiglu
            };
            self.encoder.setComputePipelineState(pipe);
            self.set_buf(x, 0);
            self.set_buf(wg, 1);
            self.set_buf(sg, 2);
            self.set_buf(bg, 3);
            self.set_buf(wu, 4);
            self.set_buf(su, 5);
            self.set_buf(bu, 6);
            self.set_buf(out, 7);
            self.set_bytes(&params, 8);

            let simds_per_tg = 4usize;
            let rows_per_tg = simds_per_tg; // 1 row per simdgroup (gate + up)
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
            .setComputePipelineState(&self.ctx.p_argmax_stage1);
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
            .setComputePipelineState(&self.ctx.p_split_q_and_gate);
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
            .setComputePipelineState(&self.ctx.p_mul_sigmoid_inplace);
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
            .setComputePipelineState(&self.ctx.p_mrope_partial_inplace);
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
            .setComputePipelineState(&self.ctx.p_mrope_k_and_kv_write);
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
            .setComputePipelineState(&self.ctx.p_causal_conv1d_silu_split);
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
            .setComputePipelineState(&self.ctx.p_l2_norm_qk_deltanet);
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
        self.encoder
            .setComputePipelineState(&self.ctx.p_gated_delta_recurrence);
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
            .setComputePipelineState(&self.ctx.p_rms_norm_gated_silu);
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
            .setComputePipelineState(&self.ctx.p_moe_router_topk);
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
        let pipe = if gate_w.scale_is_bf16 {
            &self.ctx.p_moe_q4_gate_up_swiglu_bf16
        } else {
            &self.ctx.p_moe_q4_gate_up_swiglu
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
                width: gate_w.out_features.div_ceil(4),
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
        let pipe = if down_w.scale_is_bf16 {
            &self.ctx.p_moe_q4_down_weighted_bf16
        } else {
            &self.ctx.p_moe_q4_down_weighted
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
                width: down_w.out_features.div_ceil(4),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 128,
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
            .setComputePipelineState(&self.ctx.p_add_sigmoid_gated_inplace);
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
        self.encoder.setComputePipelineState(&self.ctx.p_layer_norm);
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
                .setComputePipelineState(&self.ctx.p_gemm_f16_bf16_m4);
            self.set_buf(x, 0);
            self.set_buf(weight_bf16, 1);
            self.set_buf(bias_buf, 2);
            self.set_buf(out, 3);
            self.set_bytes(&params, 4);
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: out_features.div_ceil(64),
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
            .setComputePipelineState(&self.ctx.p_linear_dense);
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
            .setComputePipelineState(&self.ctx.p_vision_qkv_rope_inplace);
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
        self.encoder
            .setComputePipelineState(&self.ctx.p_vision_sdpa_bidirectional);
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
            .setComputePipelineState(&self.ctx.p_gelu_tanh_inplace);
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
            .setComputePipelineState(&self.ctx.p_gelu_exact_inplace);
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
            .setComputePipelineState(&self.ctx.p_splice_vision_embeds);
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

    pub fn commit_and_wait(self) {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
    }

    /// Commits asynchronously with an `MTLEvent` signal so the next command buffer can be
    /// encoded immediately without stalling the GPU (zero inter-token bubble!).
    pub fn commit_pipelined(self) -> InFlightCmd {
        self.encoder.endEncoding();
        let next_val = self.ctx.event_val.get() + 1;
        self.ctx.event_val.set(next_val);
        self.cmd_buf
            .encodeSignalEvent_value(&self.ctx.event, next_val);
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
}
