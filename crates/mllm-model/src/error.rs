use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("core error: {0}")]
    Core(#[from] mllm_core::CoreError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid safetensors file: {0}")]
    InvalidSafetensors(String),

    #[error("missing tensor: {0}")]
    MissingTensor(String),

    #[error("invalid config: {0}")]
    InvalidConfig(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;
