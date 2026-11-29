pub mod config;
pub mod error;
pub mod kv_cache;
#[cfg(target_os = "macos")]
pub mod metal_transformer;
pub mod safetensors;
#[cfg(target_os = "macos")]
pub mod speculative;
pub mod tokenizer;
pub mod transformer;

pub use config::ModelConfig;
pub use error::{ModelError, Result};
pub use kv_cache::KvCache;
#[cfg(target_os = "macos")]
pub use metal_transformer::{MetalKvCache, MetalTransformerModel};
pub use safetensors::SafetensorsStore;
#[cfg(target_os = "macos")]
pub use speculative::{SpeculativeStrategy, generate_speculative};
pub use tokenizer::{BpeTokenizer, StreamDecoder};
pub use transformer::{TimeInfo, TransformerModel};
