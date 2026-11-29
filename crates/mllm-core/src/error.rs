use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid shape: {0}")]
    InvalidShape(String),

    #[error("invalid dtype: {0}")]
    InvalidDType(String),

    #[error("unsupported quantization config: bits={bits}, group_size={group_size}")]
    UnsupportedQuant { bits: u32, group_size: usize },

    #[error("out of bounds: {0}")]
    OutOfBounds(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("device not yet implemented: {0}")]
    UnsupportedDevice(String),

    #[error("metal error: {0}")]
    Metal(String),
}

pub type Result<T> = std::result::Result<T, CoreError>;
