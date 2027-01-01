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
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLEvent, MTLLibrary,
    MTLPipelineOption, MTLResourceOptions,
};

use crate::dtype::DType;
use crate::error::{CoreError, Result};
use crate::tensor::{Storage, Tensor, WeightMatrix};

use super::batch::MetalBatch;
use super::buffer::{MetalBuffer, MetalStackedMoeWeights, MetalWeightMatrix};
use super::pipelines::{Gemma4Psos, GgufPagedPsos, Packed3BPsos, Qwen35Pipelines};
use super::{METALLIB_BYTES, SHARED_UNTRACKED};

pub struct MetalContext {
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(super) library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub(super) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub(super) event: Retained<ProtocolObject<dyn MTLEvent>>,
    pub(super) event_val: Cell<u64>,
    pub(super) dummy_buf: MetalBuffer,

    // Hot eager PSOs (~25 kernels used on standard 4-bit F16 Qwen2.5/Llama3 prefill & decode).
    // All BF16-scale, f32-out, dense, Q8, and fallback PSOs compile lazily on first use!
    pub(super) p_embedding_mlx_quant: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_rms_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_rms_norm_residual: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_add_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_rope_qk_and_kv_write: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_g64_1r: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_argmax_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_argmax_u4_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_argmax_rms_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_argmax_rms_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_qkv_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_qkv_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_qkv_rms_k32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_swiglu_1r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_swiglu_2r_u4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_swiglu_1r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmv_mlx_q4_swiglu_2r_rms: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_qmm_mlx_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_quant_x_row_i8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_dq_q4_to_i8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_gemm_i8_m4_64x128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_gemm_i8_m4_64x64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_causal: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_flash_attn_prefill_m4_d64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    #[cfg(mllm_metal4)]
    pub(super) p_flash_attn_prefill_m4_d128: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_1pass_rope: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_1pass_rope_d64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_sdpa_decode_gqa_rope_split: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_swiglu_inplace: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) p_argmax_stage2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,

    pub(super) lazy_psos: RefCell<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    pub(super) q35: OnceCell<Qwen35Pipelines>,
    pub(super) packed3b: OnceCell<Packed3BPsos>,
    pub(super) gemma4: OnceCell<Gemma4Psos>,
    pub(super) gguf_paged: OnceCell<GgufPagedPsos>,
}

pub(super) fn check_cmd_buf_status(cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>) {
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
    pub(super) cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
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

    pub(super) fn lazy_pso(&self, name: &'static str) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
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

    pub(super) fn q35(&self) -> &Qwen35Pipelines {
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
            gguf_paged: OnceCell::new(),
            device,
            library,
            queue,
            event,
            event_val: Cell::new(0),
            dummy_buf,
        })
    }

    #[inline]
    pub(super) fn gguf_paged(&self) -> &GgufPagedPsos {
        self.gguf_paged.get_or_init(|| {
            let names = [
                "qmv_gguf_q8_0",
                "qmv_gguf_q8_0_f32out",
                "qmv_gguf_q4_k",
                "qmv_gguf_q4_k_f32out",
                "qmv_gguf_q6_k",
                "qmv_gguf_q6_k_f32out",
                "qmv_gguf_q4_k_batched",
                "qmv_gguf_q4_k_batched_f32out",
                "qmv_gguf_q6_k_batched",
                "qmv_gguf_q6_k_batched_f32out",
                "qmv_gguf_qkv",
                "qmv_gguf_q8_0_swiglu",
                "qmv_gguf_q4_k_swiglu",
                "qmv_gguf_q6_k_swiglu",
                "qmv_gguf_q8_0_argmax",
                "qmv_gguf_q4_k_argmax",
                "qmv_gguf_q6_k_argmax",
                "qk_norm_rope_kv_write_d128",
                "sdpa_decode_1pass_qk_norm_rope_d128",
                "paged_rope_qk_and_kv_write",
                "sdpa_decode_paged_batch",
                "sdpa_prefill_paged_causal",
            ];
            let mut map = Self::compile_pipeline_batch(&self.device, &self.library, &names)
                .expect("failed to compile gguf_paged Metal pipelines");
            let mut take = |n: &str| map.remove(n).unwrap();
            GgufPagedPsos {
                p_qmv_gguf_q8_0: take("qmv_gguf_q8_0"),
                p_qmv_gguf_q8_0_f32out: take("qmv_gguf_q8_0_f32out"),
                p_qmv_gguf_q4_k: take("qmv_gguf_q4_k"),
                p_qmv_gguf_q4_k_f32out: take("qmv_gguf_q4_k_f32out"),
                p_qmv_gguf_q6_k: take("qmv_gguf_q6_k"),
                p_qmv_gguf_q6_k_f32out: take("qmv_gguf_q6_k_f32out"),
                p_qmv_gguf_q4_k_batched: take("qmv_gguf_q4_k_batched"),
                p_qmv_gguf_q4_k_batched_f32out: take("qmv_gguf_q4_k_batched_f32out"),
                p_qmv_gguf_q6_k_batched: take("qmv_gguf_q6_k_batched"),
                p_qmv_gguf_q6_k_batched_f32out: take("qmv_gguf_q6_k_batched_f32out"),
                p_qmv_gguf_qkv: take("qmv_gguf_qkv"),
                p_qmv_gguf_q8_0_swiglu: take("qmv_gguf_q8_0_swiglu"),
                p_qmv_gguf_q4_k_swiglu: take("qmv_gguf_q4_k_swiglu"),
                p_qmv_gguf_q6_k_swiglu: take("qmv_gguf_q6_k_swiglu"),
                p_qmv_gguf_q8_0_argmax: take("qmv_gguf_q8_0_argmax"),
                p_qmv_gguf_q4_k_argmax: take("qmv_gguf_q4_k_argmax"),
                p_qmv_gguf_q6_k_argmax: take("qmv_gguf_q6_k_argmax"),
                p_qk_norm_rope_kv_write_d128: take("qk_norm_rope_kv_write_d128"),
                p_sdpa_decode_1pass_qk_norm_rope_d128: take("sdpa_decode_1pass_qk_norm_rope_d128"),
                p_paged_rope_qk_and_kv_write: take("paged_rope_qk_and_kv_write"),
                p_sdpa_decode_paged_batch: take("sdpa_decode_paged_batch"),
                p_sdpa_prefill_paged_causal: take("sdpa_prefill_paged_causal"),
            }
        })
    }

    #[inline]
    pub(super) fn packed3b(&self) -> &Packed3BPsos {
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
    pub(super) fn gemma4(&self) -> &Gemma4Psos {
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

    pub fn current_allocated_bytes(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }

    pub fn memory_budget(&self) -> crate::memory::MemoryBudgetSnapshot {
        let alloc = self.current_allocated_bytes();
        let max_ws = self.recommended_max_working_set_bytes();
        let avail = crate::memory::proc_available_memory_bytes();
        crate::memory::MemoryBudgetSnapshot {
            metal_allocated_bytes: alloc,
            metal_recommended_max_bytes: max_ws,
            proc_available_bytes: avail,
            pressure: crate::memory::classify_memory_pressure(alloc, max_ws, avail),
        }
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

    /// Zero-copy binds a `[offset .. offset + len]` byte range from an `Arc<Mmap>` (e.g. a
    /// GGUF file) directly into unified Metal memory using page-aligned `newBufferWithBytesNoCopy`.
    pub fn bind_mmap_slice(
        &self,
        mmap: &Arc<Mmap>,
        offset: usize,
        len: usize,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<MetalBuffer> {
        if offset.saturating_add(len) > mmap.len() {
            return Err(CoreError::OutOfBounds(format!(
                "mmap slice [{offset}..{}] exceeds file length {}",
                offset.saturating_add(len),
                mmap.len()
            )));
        }
        let base_addr = mmap.as_ptr() as usize;
        if let Some(base_buf) = shard_cache.get(&base_addr) {
            return Ok(base_buf.slice(offset, len));
        }
        if let Ok(base_buf) = self.wrap_mmap_shard(Arc::clone(mmap)) {
            let view = base_buf.slice(offset, len);
            shard_cache.insert(base_addr, base_buf);
            return Ok(view);
        }
        // Fallback copy if file is not page-aligned/mappable.
        let mut buf = self.alloc_bytes(len)?;
        buf.as_bytes_mut()
            .copy_from_slice(&mmap[offset..offset + len]);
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

