//! Pure-Rust zero-copy `mmap` GGUF v2/v3 parser and loader (`Q8_0`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F32`).
//!
//! Enables `mllm` to run existing Ollama, LM Studio, and HuggingFace `.gguf` checkpoints
//! directly on Apple Silicon unified memory without weight conversion or Python tooling.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
#[cfg(target_os = "macos")]
use mllm_core::metal::{GgmlQuantType, MetalBuffer, MetalContext, MetalWeightMatrix};
use serde_json::json;

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::tokenizer::BpeTokenizer;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor data type tags used in GGUF v2/v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    IQ4NL,
    IQ4XS,
    BF16,
    Other(u32),
}

impl GgufType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub fn block_size_and_bytes(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 | Self::IQ4NL => Some((32, 18)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::IQ4XS => Some((256, 136)),
            Self::Other(_) => None,
        }
    }

    #[cfg(target_os = "macos")]
    pub fn to_metal_quant(self) -> Option<GgmlQuantType> {
        match self {
            Self::Q4_0 => Some(GgmlQuantType::Q4_0),
            Self::Q8_0 => Some(GgmlQuantType::Q8_0),
            Self::Q2K => Some(GgmlQuantType::Q2K),
            Self::Q3K => Some(GgmlQuantType::Q3K),
            Self::Q4K => Some(GgmlQuantType::Q4K),
            Self::Q5K => Some(GgmlQuantType::Q5K),
            Self::Q6K => Some(GgmlQuantType::Q6K),
            Self::IQ4NL => Some(GgmlQuantType::IQ4NL),
            Self::IQ4XS => Some(GgmlQuantType::IQ4XS),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_string_vec(&self) -> Option<Vec<String>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(item.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    match *item {
                        Self::I32(v) => out.push(v),
                        Self::U32(v) => out.push(v as i32),
                        Self::I8(v) => out.push(v as i32),
                        Self::U8(v) => out.push(v as i32),
                        _ => return None,
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// Row-major dimensions (reversed from GGML's column-major order, e.g. `[out_features, in_features]`).
    pub shape: Vec<usize>,
    pub gguf_type: GgufType,
    /// Absolute byte offset into the `mmap` file.
    pub file_offset: usize,
    pub byte_len: usize,
}

/// Zero-copy `mmap`-backed GGUF v2/v3 file store.
pub struct GgufStore {
    mmap: Arc<Mmap>,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos.saturating_add(n) > self.data.len() {
            return Err(ModelError::InvalidSafetensors("unexpected EOF while parsing GGUF".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.take(1)?[0] as i8)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| ModelError::InvalidSafetensors(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::String(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1_000_000));
                for _ in 0..len {
                    arr.push(self.value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(ModelError::InvalidSafetensors(format!(
                "unsupported GGUF metadata value type: {other}"
            ))),
        }
    }
}

impl GgufStore {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let mut cur = Cursor::new(&mmap);

        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(ModelError::InvalidSafetensors(format!(
                "{} is not a GGUF file (bad magic)",
                path.display()
            )));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(ModelError::InvalidSafetensors(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let tensor_count = cur.u64()? as usize;
        let kv_count = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_ALIGNMENT)
            .max(1);

        struct RawInfo {
            name: String,
            shape: Vec<usize>,
            gguf_type: GgufType,
            rel_offset: usize,
        }
        let mut raw_infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()? as usize);
            }
            // GGML stores dimensions in column-major order [ne0, ne1, ...]; reverse to row-major.
            dims.reverse();
            let gguf_type = GgufType::from_u32(cur.u32()?);
            let rel_offset = cur.u64()? as usize;
            raw_infos.push(RawInfo {
                name,
                shape: dims,
                gguf_type,
                rel_offset,
            });
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 {
            cur.pos
        } else {
            cur.pos + (alignment - rem)
        };

        let mut tensors = HashMap::with_capacity(tensor_count);
        for info in raw_infos {
            let numel: usize = info.shape.iter().product();
            let byte_len = match info.gguf_type.block_size_and_bytes() {
                Some((bs, bb)) => numel.div_ceil(bs) * bb,
                None => 0,
            };
            let file_offset = data_offset + info.rel_offset;
            tensors.insert(
                info.name.clone(),
                GgufTensorInfo {
                    name: info.name,
                    shape: info.shape,
                    gguf_type: info.gguf_type,
                    file_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn mmap(&self) -> &Arc<Mmap> {
        &self.mmap
    }

    pub fn architecture(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("llama")
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.byte_len).sum()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let end = info.file_offset.saturating_add(info.byte_len);
        if end > self.mmap.len() {
            return Err(ModelError::InvalidSafetensors(format!(
                "GGUF tensor '{name}' out of file bounds"
            )));
        }
        Ok(&self.mmap[info.file_offset..end])
    }

    /// Loads a 1D norm/bias tensor (F32, F16, or BF16) as `Vec<f32>`.
    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let bytes = self.tensor_bytes(name)?;
        match info.gguf_type {
            GgufType::F32 => Ok(bytes
                .as_chunks::<4>().0.iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            GgufType::F16 => Ok(bytes
                .as_chunks::<2>().0.iter()
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            GgufType::BF16 => Ok(bytes
                .as_chunks::<2>().0.iter()
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => Err(ModelError::InvalidSafetensors(format!(
                "cannot load 1D vector '{name}' with GGUF type {other:?}"
            ))),
        }
    }

    /// Zero-copy binds a 2D GGUF weight matrix directly from the `mmap` file into a `MetalWeightMatrix`.
    #[cfg(target_os = "macos")]
    pub fn bind_metal_weight(
        &self,
        ctx: &MetalContext,
        name: &str,
        shard_cache: &mut HashMap<usize, MetalBuffer>,
    ) -> Result<MetalWeightMatrix> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        if info.shape.len() != 2 {
            return Err(ModelError::InvalidSafetensors(format!(
                "GGUF weight '{name}' expected 2D shape, got {:?}",
                info.shape
            )));
        }
        let (out_features, in_features) = (info.shape[0], info.shape[1]);
        let buf = ctx.bind_mmap_slice(&self.mmap, info.file_offset, info.byte_len, shard_cache)?;
        if let Some(qt) = info.gguf_type.to_metal_quant() {
            Ok(MetalWeightMatrix::Gguf {
                weight: buf,
                quant_type: qt,
                out_features,
                in_features,
                byte_len: info.byte_len,
            })
        } else {
            let dtype_tag = match info.gguf_type {
                GgufType::F32 => 0,
                GgufType::F16 => 1,
                GgufType::BF16 => 2,
                other => {
                    return Err(ModelError::InvalidSafetensors(format!(
                        "unsupported GGUF weight type {other:?} for '{name}' (supported: Q8_0, Q4_K, Q6_K, F16, BF16, F32)"
                    )));
                }
            };
            Ok(MetalWeightMatrix::Dense {
                weight: buf,
                dtype_tag,
                out_features,
                in_features,
                byte_len: info.byte_len,
            })
        }
    }

    /// Builds a [`ModelConfig`] directly from GGUF metadata (no external `config.json` needed).
    pub fn to_model_config(&self) -> Result<ModelConfig> {
        let arch = self.architecture();
        let get_u64 = |suffix: &str| -> Option<u64> {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_u64)
        };
        let get_f32 = |suffix: &str| -> Option<f32> {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(GgufValue::as_f32)
        };

        let hidden_size = get_u64("embedding_length")
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing {arch}.embedding_length in GGUF")))?
            as usize;
        let num_hidden_layers = get_u64("block_count")
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing {arch}.block_count in GGUF")))?
            as usize;
        let intermediate_size = get_u64("feed_forward_length")
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing {arch}.feed_forward_length in GGUF")))?
            as usize;
        let num_attention_heads = get_u64("attention.head_count")
            .ok_or_else(|| ModelError::InvalidConfig(format!("missing {arch}.attention.head_count in GGUF")))?
            as usize;
        let num_key_value_heads = get_u64("attention.head_count_kv")
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = get_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_theta = get_f32("rope.freq_base").unwrap_or(10000.0);
        let max_position_embeddings = get_u64("context_length").unwrap_or(32768) as usize;

        let vocab_size = self
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.shape.first().copied())
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        GgufValue::Array(a) => Some(a.len()),
                        _ => None,
                    })
            })
            .ok_or_else(|| ModelError::InvalidConfig("cannot determine vocab_size from GGUF".into()))?;

        let bos_token_id = self
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u64)
            .map(|v| v as u32);
        let eos_token_id = self
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .map(|v| v as u32);
        let tie_word_embeddings = !self.contains("output.weight");

        let cfg_json = json!({
            "model_type": arch,
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "head_dim": head_dim,
            "rms_norm_eps": rms_norm_eps,
            "rope_theta": rope_theta,
            "max_position_embeddings": max_position_embeddings,
            "tie_word_embeddings": tie_word_embeddings,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
        });
        let config: ModelConfig = serde_json::from_value(cfg_json)?;
        Ok(config)
    }

    /// Builds a [`BpeTokenizer`] directly from GGUF `tokenizer.ggml.*` metadata.
    pub fn to_tokenizer(&self) -> Result<BpeTokenizer> {
        let tokens = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_string_vec)
            .ok_or_else(|| ModelError::Tokenizer("missing tokenizer.ggml.tokens in GGUF".into()))?;
        let merges = self
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_string_vec)
            .unwrap_or_default();
        let token_types = self
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_i32_vec)
            .unwrap_or_default();

        let mut vocab = serde_json::Map::with_capacity(tokens.len());
        let mut added_tokens = Vec::new();
        for (i, tok) in tokens.into_iter().enumerate() {
            let is_special = token_types.get(i).copied() == Some(3); // GGML_TOKEN_TYPE_CONTROL
            if is_special {
                added_tokens.push(json!({
                    "id": i as u32,
                    "content": tok,
                    "special": true
                }));
            }
            vocab.insert(tok, json!(i as u32));
        }

        let is_spm = self
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("llama"));

        let tok_json = json!({
            "model": {
                "vocab": vocab,
                "merges": merges,
                "byte_fallback": is_spm
            },
            "added_tokens": added_tokens,
            "decoder": if is_spm { json!({ "type": "Metaspace" }) } else { serde_json::Value::Null }
        });
        BpeTokenizer::from_json_str(&tok_json.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_gguf_v3_mmap_parse_config_and_tokenizer() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&7u64.to_le_bytes()); // 7 metadata kvs

        // 1. general.architecture = "llama"
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "llama");
        // 2. llama.block_count = 2
        write_gguf_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // 3. llama.embedding_length = 256
        write_gguf_str(&mut buf, "llama.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        // 4. llama.feed_forward_length = 512
        write_gguf_str(&mut buf, "llama.feed_forward_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&512u32.to_le_bytes());
        // 5. llama.attention.head_count = 4
        write_gguf_str(&mut buf, "llama.attention.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        // 6. llama.attention.head_count_kv = 2
        write_gguf_str(&mut buf, "llama.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // 7. tokenizer.ggml.tokens = ["<unk>", "h", "i", "hi"]
        write_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        buf.extend_from_slice(&4u64.to_le_bytes());
        for tok in ["<unk>", "h", "i", "hi"] {
            write_gguf_str(&mut buf, tok);
        }

        // Tensor 0: token_embd.weight [256, 4] in GGML col-major -> row-major [4, 256], Q8_0 (4 * 8 * 34 = 1088 B)
        write_gguf_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes()); // ne0
        buf.extend_from_slice(&4u64.to_le_bytes());   // ne1
        buf.extend_from_slice(&8u32.to_le_bytes());   // Q8_0
        buf.extend_from_slice(&0u64.to_le_bytes());   // rel_offset = 0

        // Pad to 32-byte alignment
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend(std::iter::repeat_n(0u8, 4 * 8 * 34));

        let path = std::env::temp_dir().join(format!("mllm_test_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&buf).unwrap();
        }

        let store = GgufStore::open(&path).unwrap();
        assert_eq!(store.version, 3);
        assert_eq!(store.architecture(), "llama");
        let cfg = store.to_model_config().unwrap();
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.hidden_size, 256);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_kv_heads(), 2);
        assert_eq!(cfg.vocab_size, 4);

        let tok = store.to_tokenizer().unwrap();
        assert_eq!(tok.token_to_id("hi"), Some(3));
        assert_eq!(store.tensor_bytes("token_embd.weight").unwrap().len(), 4 * 8 * 34);

        let _ = std::fs::remove_file(&path);
    }
}
