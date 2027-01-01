pub mod arch;
pub mod config;
pub mod error;
pub mod gguf;
pub mod kv_cache;
#[cfg(target_os = "macos")]
pub mod gemma4_metal;
#[cfg(target_os = "macos")]
pub mod metal_common;
#[cfg(target_os = "macos")]
pub mod metal_transformer;
pub mod paged_kv;
pub mod prefix_cache;
#[cfg(target_os = "macos")]
pub mod qwen3_5_metal;
pub mod qwen4_ple;
pub mod safetensors;
#[cfg(target_os = "macos")]
pub mod speculative;
pub mod tokenizer;
pub mod tools;
pub mod transformer;
#[cfg(target_os = "macos")]
pub mod vision;

pub use arch::{
    ArchCapabilities, ArchFamily, EmbeddingPooling, describe_architecture,
    pool_and_normalize_hidden,
};
pub use config::ModelConfig;
pub use error::{ModelError, Result};
pub use gguf::{GgufStore, GgufTensorInfo, GgufType};
#[cfg(target_os = "macos")]
pub use gemma4_metal::{
    Gemma4KvSnapshot, Gemma4MetalModel, Gemma4MetalState, Gemma4PreprocessedImage,
    preprocess_gemma4_image_bytes, preprocess_gemma4_image_path,
};
pub use kv_cache::KvCache;
#[cfg(target_os = "macos")]
pub use metal_transformer::{DenseKvSnapshot, LayerShardSpec, MetalKvCache, MetalTransformerModel};
pub use paged_kv::{KV_BLOCK_SIZE, PagedKvStats, RadixBlockAllocator};
#[cfg(target_os = "macos")]
pub use paged_kv::{MetalPagedKvPool, MetalPagedLayerKv};
pub use prefix_cache::{PrefixCache, PrefixCacheStats, PrefixSnapshot};
#[cfg(target_os = "macos")]
pub use qwen3_5_metal::{Qwen35MetalModel, Qwen35MetalState, Qwen35StateSnapshot};
pub use safetensors::SafetensorsStore;
#[cfg(target_os = "macos")]
pub use speculative::{SpeculativeStrategy, generate_speculative};
pub use tokenizer::{BpeTokenizer, StreamDecoder};
pub use tools::{
    ChatMsg, FunctionCall, FunctionDefinition, JsonGrammarState, JsonSchemaSpec, ParsedCompletion,
    ResponseFormat, StreamEvent, StreamOutputParser, ToolCall, ToolDefinition, find_stop_sequence,
    format_gemma4_chat, format_qwen_chat, format_qwen_chat_with_checkpoints, parse_model_output,
    parse_model_output_with_thinking, pick_json_constrained_token,
};
pub use transformer::{TimeInfo, TransformerModel};
#[cfg(target_os = "macos")]
pub use vision::{PreprocessedImage, preprocess_image_bytes, preprocess_image_path};
