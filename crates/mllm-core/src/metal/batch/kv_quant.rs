use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::MetalBuffer;

#[repr(C)]
#[derive(Clone, Copy)]
struct KvQuantParams {
    n_kv_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
    start_pos: u32,
    seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdpaKvQuantParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    max_seq_len: u32,
    scale: f32,
}

/// Supported KV cache precision modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    #[default]
    F16,
    /// Per-group (32) symmetric int8 quantization (~1.88x memory reduction).
    Q8,
    /// Per-group (32) affine uint4 quantization (~3.20x memory reduction).
    Q4,
}

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_quantize_q8(
        &self,
        src_f16: &MetalBuffer,
        dst_q: &MetalBuffer,
        dst_scales: &MetalBuffer,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32), "kv_quantize_q8 requires head_dim % 32 == 0");
        let pipe = self.ctx.lazy_pso("kv_quantize_q8_0");
        let params = KvQuantParams {
            n_kv_heads: n_kv_heads as u32,
            max_seq_len: max_seq_len as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(src_f16, 0);
        self.set_buf(dst_q, 1);
        self.set_buf(dst_scales, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim / 32,
                height: seq_len,
                depth: n_kv_heads,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_dequantize_q8(
        &self,
        src_q: &MetalBuffer,
        src_scales: &MetalBuffer,
        dst_f16: &MetalBuffer,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32), "kv_dequantize_q8 requires head_dim % 32 == 0");
        let pipe = self.ctx.lazy_pso("kv_dequantize_q8_0");
        let params = KvQuantParams {
            n_kv_heads: n_kv_heads as u32,
            max_seq_len: max_seq_len as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(src_q, 0);
        self.set_buf(src_scales, 1);
        self.set_buf(dst_f16, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim / 32,
                height: seq_len,
                depth: n_kv_heads,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_quantize_q4(
        &self,
        src_f16: &MetalBuffer,
        dst_q: &MetalBuffer,
        dst_scales: &MetalBuffer,
        dst_biases: &MetalBuffer,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32), "kv_quantize_q4 requires head_dim % 32 == 0");
        let pipe = self.ctx.lazy_pso("kv_quantize_q4_0");
        let params = KvQuantParams {
            n_kv_heads: n_kv_heads as u32,
            max_seq_len: max_seq_len as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(src_f16, 0);
        self.set_buf(dst_q, 1);
        self.set_buf(dst_scales, 2);
        self.set_buf(dst_biases, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim / 32,
                height: seq_len,
                depth: n_kv_heads,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_dequantize_q4(
        &self,
        src_q: &MetalBuffer,
        src_scales: &MetalBuffer,
        src_biases: &MetalBuffer,
        dst_f16: &MetalBuffer,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        start_pos: usize,
        seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32), "kv_dequantize_q4 requires head_dim % 32 == 0");
        let pipe = self.ctx.lazy_pso("kv_dequantize_q4_0");
        let params = KvQuantParams {
            n_kv_heads: n_kv_heads as u32,
            max_seq_len: max_seq_len as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            seq_len: seq_len as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(src_q, 0);
        self.set_buf(src_scales, 1);
        self.set_buf(src_biases, 2);
        self.set_buf(dst_f16, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: head_dim / 32,
                height: seq_len,
                depth: n_kv_heads,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_kv_q8(
        &self,
        q: &MetalBuffer,
        k_q: &MetalBuffer,
        k_scales: &MetalBuffer,
        v_q: &MetalBuffer,
        v_scales: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32) && head_dim <= 512);
        let pipe = self.ctx.lazy_pso("sdpa_decode_kv_q8_0");
        let params = SdpaKvQuantParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q, 0);
        self.set_buf(k_q, 1);
        self.set_buf(k_scales, 2);
        self.set_buf(v_q, 3);
        self.set_buf(v_scales, 4);
        self.set_buf(out, 5);
        self.set_bytes(&params, 6);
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

    #[allow(clippy::too_many_arguments)]
    pub fn encode_sdpa_decode_kv_q4(
        &self,
        q: &MetalBuffer,
        k_q: &MetalBuffer,
        k_scales: &MetalBuffer,
        k_biases: &MetalBuffer,
        v_q: &MetalBuffer,
        v_scales: &MetalBuffer,
        v_biases: &MetalBuffer,
        out: &MetalBuffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
        max_seq_len: usize,
    ) {
        assert!(head_dim.is_multiple_of(32) && head_dim <= 512);
        let pipe = self.ctx.lazy_pso("sdpa_decode_kv_q4_0");
        let params = SdpaKvQuantParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: start_pos as u32,
            max_seq_len: max_seq_len as u32,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(q, 0);
        self.set_buf(k_q, 1);
        self.set_buf(k_scales, 2);
        self.set_buf(k_biases, 3);
        self.set_buf(v_q, 4);
        self.set_buf(v_scales, 5);
        self.set_buf(v_biases, 6);
        self.set_buf(out, 7);
        self.set_bytes(&params, 8);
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
}
