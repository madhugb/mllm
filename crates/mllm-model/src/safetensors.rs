use std::collections::HashMap;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use mllm_core::{DType, QuantizedTensor, Tensor, WeightMatrix};
use serde::Deserialize;

use crate::error::{ModelError, Result};

#[derive(Debug, Deserialize)]
struct TensorHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

struct TensorLocation {
    shard_idx: usize,
    dtype: DType,
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

/// Zero-copy memory-mapped Safetensors store (supports single-file and sharded HuggingFace/MLX checkpoints).
pub struct SafetensorsStore {
    shards: Vec<Arc<Mmap>>,
    tensors: HashMap<String, TensorLocation>,
}

impl SafetensorsStore {
    pub fn open_dir(model_dir: &Path) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let mut shard_files: Vec<String> = if index_path.exists() {
            let text = fs::read_to_string(&index_path)?;
            let idx: SafetensorsIndex = serde_json::from_str(&text)?;
            let mut unique: Vec<String> = idx.weight_map.into_values().collect();
            unique.sort();
            unique.dedup();
            unique
        } else {
            let single = model_dir.join("model.safetensors");
            if single.exists() {
                vec!["model.safetensors".to_string()]
            } else {
                // Fallback: collect all *.safetensors sorted lexicographically
                let mut found: Vec<String> = fs::read_dir(model_dir)?
                    .filter_map(|e| e.ok())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|name| name.ends_with(".safetensors"))
                    .collect();
                found.sort();
                if found.is_empty() {
                    return Err(ModelError::InvalidSafetensors(format!(
                        "no .safetensors files found in {}",
                        model_dir.display()
                    )));
                }
                found
            }
        };

        if model_dir.join("mtp.safetensors").exists()
            && !shard_files.iter().any(|name| name == "mtp.safetensors")
        {
            shard_files.push("mtp.safetensors".to_owned());
        }

        let mut shards = Vec::with_capacity(shard_files.len());
        let mut tensors = HashMap::new();

        for (shard_idx, file_name) in shard_files.iter().enumerate() {
            let path = model_dir.join(file_name);
            let file = File::open(&path)?;
            // SAFETY: File is read-only and remains immutable for the lifetime of the Mmap.
            let mmap = unsafe { Mmap::map(&file)? };
            if mmap.len() < 8 {
                return Err(ModelError::InvalidSafetensors(format!(
                    "{} is smaller than 8 bytes",
                    path.display()
                )));
            }
            let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_base = 8usize.checked_add(header_len).ok_or_else(|| {
                ModelError::InvalidSafetensors("safetensors header length overflow".into())
            })?;
            if data_base > mmap.len() {
                return Err(ModelError::InvalidSafetensors(format!(
                    "header length {header_len} exceeds file size {} in {}",
                    mmap.len(),
                    path.display()
                )));
            }

            let header_json: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&mmap[8..data_base])?;

            for (name, val) in header_json {
                if name == "__metadata__" {
                    continue;
                }
                let entry: TensorHeaderEntry = serde_json::from_value(val)?;
                let dtype = DType::from_safetensors(&entry.dtype)?;
                let [start, end] = entry.data_offsets;
                if end < start || data_base + end > mmap.len() {
                    return Err(ModelError::InvalidSafetensors(format!(
                        "invalid offsets [{start}, {end}] for tensor '{name}'"
                    )));
                }
                tensors.insert(
                    name,
                    TensorLocation {
                        shard_idx,
                        dtype,
                        shape: entry.shape,
                        offset: data_base + start,
                        len: end - start,
                    },
                );
            }

            shards.push(Arc::new(mmap));
        }

        Ok(Self { shards, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shards(&self) -> &[Arc<Mmap>] {
        &self.shards
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    pub fn total_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.len).sum()
    }

    pub fn tensor_info(&self, name: &str) -> Option<(DType, &[usize], usize)> {
        self.tensors
            .get(name)
            .map(|t| (t.dtype, t.shape.as_slice(), t.len))
    }

    pub fn load_tensor(&self, name: &str) -> Result<Tensor> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        let mmap = Arc::clone(&self.shards[loc.shard_idx]);
        Ok(Tensor::from_mmap(
            mmap,
            loc.offset,
            loc.len,
            loc.shape.clone(),
            loc.dtype,
        )?)
    }

    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.load_tensor(name)?.to_f32_vec()?)
    }

    /// Loads either an MLX quantized matrix (`{prefix}.weight` + `.scales` + `.biases`)
    /// or a dense float matrix (`{prefix}.weight`).
    /// Infers `bits` and `group_size` automatically from `expected_in_features` when quantized
    /// (supporting mixed-bit MLX checkpoints where e.g. `lm_head` uses 8-bit while layers use 4-bit).
    pub fn load_weight_matrix(
        &self,
        prefix: &str,
        expected_in_features: usize,
        default_bits: u32,
        default_group_size: usize,
    ) -> Result<WeightMatrix> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");

        if self.contains(&s_name) && self.contains(&b_name) {
            let weight = self.load_tensor(&w_name)?;
            let scales = self.load_tensor(&s_name)?;
            let biases = self.load_tensor(&b_name)?;

            let (bits, group_size) = if weight.shape().len() == 2
                && scales.shape().len() == 2
                && weight.shape()[1] > 0
                && scales.shape()[1] > 0
                && expected_in_features > 0
                && (weight.shape()[1] * 32).is_multiple_of(expected_in_features)
                && expected_in_features.is_multiple_of(scales.shape()[1])
            {
                let inferred_bits = ((weight.shape()[1] * 32) / expected_in_features) as u32;
                let inferred_group = expected_in_features / scales.shape()[1];
                (inferred_bits, inferred_group)
            } else {
                (default_bits, default_group_size)
            };

            let qt = QuantizedTensor::new(weight, scales, biases, bits, group_size)?;
            Ok(WeightMatrix::Quantized(qt))
        } else {
            let weight = self.load_tensor(&w_name)?;
            Ok(WeightMatrix::Dense(weight))
        }
    }

    /// Loads a 3D stacked MLX MoE expert weight tensor `[num_experts, out_features, in_packed]`
    /// together with its `[num_experts, out_features, in_groups]` scales and biases.
    pub fn load_stacked_q4_tensors(
        &self,
        prefix: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<(Tensor, Tensor, Tensor, u32, usize)> {
        let weight = self.load_tensor(&format!("{prefix}.weight"))?;
        let scales = self.load_tensor(&format!("{prefix}.scales"))?;
        let biases = self.load_tensor(&format!("{prefix}.biases"))?;
        if weight.shape().len() != 3 || weight.shape()[0] != num_experts || weight.shape()[1] != out_features {
            return Err(ModelError::InvalidSafetensors(format!(
                "unexpected MoE weight shape {:?} for {prefix} (expected [{num_experts}, {out_features}, *])",
                weight.shape()
            )));
        }
        let bits = ((weight.shape()[2] * 32) / in_features.max(1)) as u32;
        let group_size = in_features / scales.shape()[2].max(1);
        Ok((weight, scales, biases, bits, group_size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_roundtrip_mmap() {
        let dir = std::env::temp_dir().join("mllm_test_safetensors");
        let _ = fs::create_dir_all(&dir);
        let file_path = dir.join("model.safetensors");

        let write_tensor = |path: &Path, name: &str| {
            let header =
                format!(r#"{{"{name}":{{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}}}"#);
            let mut buf = Vec::new();
            buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
            buf.extend_from_slice(header.as_bytes());
            for v in [1.0f32, 2.0, 3.0, 4.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(path, &buf).unwrap();
        };
        write_tensor(&file_path, "w");
        write_tensor(&dir.join("mtp.safetensors"), "mtp.fc_embedding.weight");

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let vals = store.load_f32_vec("w").unwrap();
        assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(store.load_f32_vec("mtp.fc_embedding.weight").unwrap(), vals);

        let _ = fs::remove_dir_all(&dir);
    }
}
