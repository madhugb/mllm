use crate::error::{CoreError, Result};
use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    U32,
    U8,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::U32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::U8 => 1,
        }
    }

    pub fn from_safetensors(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "U32" => Ok(DType::U32),
            "U8" => Ok(DType::U8),
            other => Err(CoreError::InvalidDType(format!(
                "unsupported safetensors dtype '{other}'"
            ))),
        }
    }
}

#[inline]
pub fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
pub fn read_f16_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline]
pub fn read_bf16_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    bf16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline]
pub fn read_u32_le(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
pub fn read_scalar_f32(bytes: &[u8], dtype: DType, idx: usize) -> Result<f32> {
    match dtype {
        DType::F32 => Ok(read_f32_le(bytes, idx)),
        DType::F16 => Ok(read_f16_le(bytes, idx)),
        DType::BF16 => Ok(read_bf16_le(bytes, idx)),
        other => Err(CoreError::InvalidDType(format!(
            "cannot convert {other:?} to f32"
        ))),
    }
}
