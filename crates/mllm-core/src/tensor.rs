use std::sync::Arc;

use memmap2::Mmap;

use crate::dtype::{DType, read_bf16_le, read_f16_le, read_f32_le, read_scalar_f32, read_u32_le};
use crate::error::{CoreError, Result};

/// Backing byte storage for a Tensor.
/// Supports zero-copy memory-mapped files as well as owned buffers.
#[derive(Clone)]
pub enum Storage {
    Owned(Arc<Vec<u8>>),
    Mmap {
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
    },
}

impl Storage {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Storage::Owned(v) => v.as_slice(),
            Storage::Mmap { mmap, offset, len } => &mmap[*offset..*offset + *len],
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Storage::Owned(v) => v.len(),
            Storage::Mmap { len, .. } => *len,
        }
    }
}

#[derive(Clone)]
pub struct Tensor {
    storage: Storage,
    shape: Vec<usize>,
    dtype: DType,
}

impl Tensor {
    pub fn from_bytes(bytes: Vec<u8>, shape: Vec<usize>, dtype: DType) -> Result<Self> {
        let expected = numel_checked(&shape)? * dtype.byte_size();
        if bytes.len() != expected {
            return Err(CoreError::InvalidShape(format!(
                "byte length mismatch: got {}, expected {} for shape {:?} ({:?})",
                bytes.len(),
                expected,
                shape,
                dtype
            )));
        }
        Ok(Self {
            storage: Storage::Owned(Arc::new(bytes)),
            shape,
            dtype,
        })
    }

    pub fn from_f32(data: &[f32], shape: Vec<usize>) -> Result<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_bytes(bytes, shape, DType::F32)
    }

    pub fn from_u32(data: &[u32], shape: Vec<usize>) -> Result<Self> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_bytes(bytes, shape, DType::U32)
    }

    pub fn from_mmap(
        mmap: Arc<Mmap>,
        offset: usize,
        len: usize,
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<Self> {
        let expected = numel_checked(&shape)? * dtype.byte_size();
        if len != expected {
            return Err(CoreError::InvalidShape(format!(
                "mmap byte length mismatch: got {len}, expected {expected} for shape {shape:?} ({dtype:?})"
            )));
        }
        if offset.checked_add(len).is_none_or(|end| end > mmap.len()) {
            return Err(CoreError::OutOfBounds(format!(
                "mmap slice [{offset}..+{len}] exceeds file size {}",
                mmap.len()
            )));
        }
        Ok(Self {
            storage: Storage::Mmap { mmap, offset, len },
            shape,
            dtype,
        })
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.storage.byte_len()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.storage.as_bytes()
    }

    #[inline]
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let n = self.numel();
        let bytes = self.as_bytes();
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            DType::F32 => {
                for i in 0..n {
                    out.push(read_f32_le(bytes, i));
                }
            }
            DType::F16 => {
                for i in 0..n {
                    out.push(read_f16_le(bytes, i));
                }
            }
            DType::BF16 => {
                for i in 0..n {
                    out.push(read_bf16_le(bytes, i));
                }
            }
            other => {
                return Err(CoreError::InvalidDType(format!(
                    "cannot convert tensor of dtype {other:?} to Vec<f32>"
                )));
            }
        }
        Ok(out)
    }

    /// Reads a single row of a 2D dense float tensor `[rows, cols]` into `out[0..cols]`.
    pub fn read_f32_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if self.shape.len() != 2 {
            return Err(CoreError::InvalidShape(format!(
                "expected 2D tensor, got {:?}",
                self.shape
            )));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        if row >= rows {
            return Err(CoreError::OutOfBounds(format!(
                "row {row} out of bounds for rows={rows}"
            )));
        }
        if out.len() != cols {
            return Err(CoreError::InvalidShape(format!(
                "output slice len {} != cols {cols}",
                out.len()
            )));
        }
        let bytes = self.as_bytes();
        let base = row * cols;
        match self.dtype {
            DType::F32 => {
                for (c, dst) in out.iter_mut().enumerate() {
                    *dst = read_f32_le(bytes, base + c);
                }
            }
            DType::F16 => {
                for (c, dst) in out.iter_mut().enumerate() {
                    *dst = read_f16_le(bytes, base + c);
                }
            }
            DType::BF16 => {
                for (c, dst) in out.iter_mut().enumerate() {
                    *dst = read_bf16_le(bytes, base + c);
                }
            }
            other => {
                return Err(CoreError::InvalidDType(format!(
                    "cannot read f32 row from dtype {other:?}"
                )));
            }
        }
        Ok(())
    }
}

/// MLX affine-quantized 2D matrix `[out_features, in_features]`.
/// Packed weights are stored as `U32` with little-endian bit packing:
///   - `bits = 4`: 8 weights per `u32`, `q = (word >> (i * 4)) & 0xF`
///   - `bits = 5`: 32 weights per 5 `u32` words (little-endian bitstream)
///   - `bits = 6`: 16 weights per 3 `u32` words (little-endian bitstream)
///   - `bits = 8`: 4 weights per `u32`, `q = (word >> (i * 8)) & 0xFF`
/// Dequantization: `w = q * scale + bias` per group of `group_size` input elements.
#[derive(Clone)]
pub struct QuantizedTensor {
    pub weight: Tensor,
    pub scales: Tensor,
    pub biases: Tensor,
    pub bits: u32,
    pub group_size: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl QuantizedTensor {
    pub fn new(
        weight: Tensor,
        scales: Tensor,
        biases: Tensor,
        bits: u32,
        group_size: usize,
    ) -> Result<Self> {
        if !matches!(bits, 4 | 5 | 6 | 8) {
            return Err(CoreError::UnsupportedQuant { bits, group_size });
        }
        if group_size == 0 || !(group_size * bits as usize).is_multiple_of(32) {
            return Err(CoreError::UnsupportedQuant { bits, group_size });
        }
        if weight.dtype() != DType::U32 {
            return Err(CoreError::InvalidDType(format!(
                "quantized weight must be U32, got {:?}",
                weight.dtype()
            )));
        }
        if weight.shape().len() != 2 || scales.shape().len() != 2 || biases.shape().len() != 2 {
            return Err(CoreError::InvalidShape(format!(
                "expected 2D quantized tensors, got weight={:?}, scales={:?}, biases={:?}",
                weight.shape(),
                scales.shape(),
                biases.shape()
            )));
        }
        let out_features = weight.shape()[0];
        let packed_cols = weight.shape()[1];
        let total_bits = packed_cols * 32;
        if !total_bits.is_multiple_of(bits as usize) {
            return Err(CoreError::InvalidShape(format!(
                "packed weight cols {packed_cols} not divisible for bits={bits}"
            )));
        }
        let in_features = total_bits / bits as usize;
        let groups_per_row = in_features / group_size;

        if !in_features.is_multiple_of(group_size)
            || scales.shape() != [out_features, groups_per_row]
            || biases.shape() != [out_features, groups_per_row]
        {
            return Err(CoreError::InvalidShape(format!(
                "quantized tensor shape mismatch: weight={:?} (in_features={in_features}, group_size={group_size}), scales={:?}, biases={:?}",
                weight.shape(),
                scales.shape(),
                biases.shape()
            )));
        }

        Ok(Self {
            weight,
            scales,
            biases,
            bits,
            group_size,
            out_features,
            in_features,
        })
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.weight.byte_len() + self.scales.byte_len() + self.biases.byte_len()
    }

    /// Dequantizes a single row `[0..in_features]` into `out`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.out_features {
            return Err(CoreError::OutOfBounds(format!(
                "row {row} out of bounds for out_features={}",
                self.out_features
            )));
        }
        if out.len() != self.in_features {
            return Err(CoreError::InvalidShape(format!(
                "output slice len {} != in_features {}",
                out.len(),
                self.in_features
            )));
        }

        let words_per_row = (self.in_features * self.bits as usize) / 32;
        let groups_per_row = self.in_features / self.group_size;

        let w_bytes = self.weight.as_bytes();
        let s_bytes = self.scales.as_bytes();
        let b_bytes = self.biases.as_bytes();
        let s_dtype = self.scales.dtype();
        let b_dtype = self.biases.dtype();

        let sb_row_base = row * groups_per_row;
        let mask: u32 = (1u32 << self.bits) - 1;

        if self.bits == 4 || self.bits == 8 {
            let pack_factor = 32 / self.bits as usize;
            let words_per_group = self.group_size / pack_factor;
            let w_row_base = row * words_per_row;
            for g in 0..groups_per_row {
                let scale = read_scalar_f32(s_bytes, s_dtype, sb_row_base + g)?;
                let bias = read_scalar_f32(b_bytes, b_dtype, sb_row_base + g)?;
                let out_base = g * self.group_size;
                let w_group_base = w_row_base + g * words_per_group;

                for wi in 0..words_per_group {
                    let mut word = read_u32_le(w_bytes, w_group_base + wi);
                    let elem_base = out_base + wi * pack_factor;
                    for k in 0..pack_factor {
                        let q = (word & mask) as f32;
                        out[elem_base + k] = q * scale + bias;
                        word >>= self.bits;
                    }
                }
            }
        } else {
            let row_byte_offset = row * words_per_row * 4;
            let row_bytes = &w_bytes[row_byte_offset..row_byte_offset + words_per_row * 4];
            let bits = self.bits as usize;
            for g in 0..groups_per_row {
                let scale = read_scalar_f32(s_bytes, s_dtype, sb_row_base + g)?;
                let bias = read_scalar_f32(b_bytes, b_dtype, sb_row_base + g)?;
                let out_base = g * self.group_size;
                for k in 0..self.group_size {
                    let bit_pos = (out_base + k) * bits;
                    let byte_idx = bit_pos >> 3;
                    let bit_off = bit_pos & 7;
                    let lo = row_bytes[byte_idx] as u32;
                    let hi = if byte_idx + 1 < row_bytes.len() {
                        row_bytes[byte_idx + 1] as u32
                    } else {
                        0
                    };
                    let q = (((lo | (hi << 8)) >> bit_off) & mask) as f32;
                    out[out_base + k] = q * scale + bias;
                }
            }
        }
        Ok(())
    }
}

/// Unified weight matrix abstraction supporting both dense float tensors and MLX quantized tensors.
#[derive(Clone)]
pub enum WeightMatrix {
    Dense(Tensor),
    Quantized(QuantizedTensor),
}

impl WeightMatrix {
    pub fn shape(&self) -> Result<(usize, usize)> {
        match self {
            WeightMatrix::Dense(t) => {
                if t.shape().len() != 2 {
                    return Err(CoreError::InvalidShape(format!(
                        "expected 2D weight tensor, got {:?}",
                        t.shape()
                    )));
                }
                Ok((t.shape()[0], t.shape()[1]))
            }
            WeightMatrix::Quantized(q) => Ok((q.out_features, q.in_features)),
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            WeightMatrix::Dense(t) => t.byte_len(),
            WeightMatrix::Quantized(q) => q.byte_len(),
        }
    }
}

fn numel_checked(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| CoreError::InvalidShape(format!("shape overflow: {shape:?}")))
    })
}
