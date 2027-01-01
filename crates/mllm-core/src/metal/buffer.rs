use std::sync::Arc;

use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

// ============================================================================
// Metal Buffer & Weight Matrix Abstractions
// ============================================================================

/// A view `[offset .. offset + len]` into a Metal unified-memory buffer.
/// Keeps any backing `Arc<Mmap>` alive for the lifetime of the GPU buffer.
#[derive(Clone)]
pub struct MetalBuffer {
    pub(super) raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) offset: usize,
    pub(super) len: usize,
    pub(super) _mmap_keepalive: Option<Arc<Mmap>>,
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
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let base = self.raw.contents().as_ptr() as *mut u8;
        unsafe { std::slice::from_raw_parts_mut(base.add(self.offset), self.len) }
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

/// GGUF quantized tensor formats supported directly on Apple Silicon Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlQuantType {
    /// GGML Q4_0 (32 weights / 18 bytes)
    Q4_0,
    /// GGML Q8_0 (32 weights / 34 bytes)
    Q8_0,
    /// GGML Q2_K (256 weights / 84 bytes)
    Q2K,
    /// GGML Q3_K (256 weights / 110 bytes)
    Q3K,
    /// GGML Q4_K (256 weights / 144 bytes)
    Q4K,
    /// GGML Q5_K (256 weights / 176 bytes)
    Q5K,
    /// GGML Q6_K (256 weights / 210 bytes)
    Q6K,
    /// GGML IQ4_NL (32 weights / 18 bytes)
    IQ4NL,
    /// GGML IQ4_XS (256 weights / 136 bytes)
    IQ4XS,
}

impl GgmlQuantType {
    /// Returns true if this quant format has dedicated fused QKV / SwiGLU / argmax shaders.
    #[inline]
    pub const fn has_fused_kernels(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q4K | Self::Q6K)
    }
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
    Gguf {
        weight: MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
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
            MetalWeightMatrix::Dense { byte_len, .. }
            | MetalWeightMatrix::Quantized { byte_len, .. }
            | MetalWeightMatrix::Gguf { byte_len, .. } => *byte_len,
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
            }
            | MetalWeightMatrix::Gguf {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        }
    }
}

