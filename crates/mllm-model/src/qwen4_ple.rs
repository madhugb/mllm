use half::f16;
use mllm_core::tensor::{QuantizedTensor, WeightMatrix};

use crate::config::ModelConfig;
use crate::error::{ModelError, Result};
use crate::safetensors::SafetensorsStore;

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

pub fn ngram_multipliers(vocab_size: usize, ngram_size: usize, seed: u64) -> Vec<u64> {
    let half = (((1u64 << 63) - 1) / (vocab_size.max(1) as u64) / 2).max(1);
    (0..ngram_size)
        .map(|i| {
            let s = seed.wrapping_add(GAMMA.wrapping_mul((i + 1) as u64));
            2 * (splitmix64(s) % half) + 1
        })
        .collect()
}

pub fn ngram_head_vocab_sizes(
    ngram_vocab_size_base: usize,
    ngram_heads: usize,
    ple_layer_index: usize,
) -> Vec<u64> {
    (0..ngram_heads)
        .map(|h| {
            let g = ple_layer_index * ngram_heads + h;
            nth_prime_after(ngram_vocab_size_base.saturating_sub(1) as u64, g + 1)
        })
        .collect()
}

/// CPU/mmap-backed N-gram hash embedding tables for Qwen 4 PLE layers.
/// Keeping the ~12-17 GB sparse tables mmap-backed on CPU avoids wiring them into GPU memory
/// while taking only ~5 us per decoded token (16 rows x 128 dims).
pub struct NGramPleTable {
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    head_dim: usize,
    eos_token_id: u32,
    mults: Vec<u64>,
    sizes: Vec<u64>,
    tables: Vec<QuantizedTensor>,
}

impl NGramPleTable {
    pub fn load(
        store: &SafetensorsStore,
        prefix: &str,
        cfg: &ModelConfig,
        ple_layer_index: usize,
        default_bits: u32,
        default_group: usize,
    ) -> Result<Self> {
        let ngram_size = cfg.ngram_size;
        let heads_per_ngram = cfg.heads_per_ngram;
        let ngram_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        if ngram_heads == 0 || cfg.ple_embed_dim % ngram_heads != 0 {
            return Err(ModelError::InvalidConfig(format!(
                "invalid Qwen4 PLE config: ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, ple_embed_dim={}",
                cfg.ple_embed_dim
            )));
        }
        let head_dim = cfg.ple_embed_dim / ngram_heads;
        let eos_token_id = cfg.qwen4_ngram_eos_id();
        let seed = cfg.seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
        let mults = ngram_multipliers(cfg.vocab_size, ngram_size, seed);
        let sizes = ngram_head_vocab_sizes(cfg.ngram_vocab_size_base, ngram_heads, ple_layer_index);

        let mut tables = Vec::with_capacity(ngram_heads);
        for (h, &expected_rows) in sizes.iter().enumerate() {
            let name = format!("{prefix}.ple_embedding.ngram_embedding.{h}");
            let wm = store.load_weight_matrix(&name, head_dim, default_bits, default_group)?;
            match wm {
                WeightMatrix::Quantized(qt) => {
                    if qt.out_features as u64 != expected_rows {
                        return Err(ModelError::InvalidConfig(format!(
                            "{name} row count {} != expected prime {expected_rows}",
                            qt.out_features
                        )));
                    }
                    tables.push(qt);
                }
                WeightMatrix::Dense(_) => {
                    return Err(ModelError::InvalidConfig(format!(
                        "dense (unquantized) PLE ngram table {name} is not supported yet"
                    )));
                }
            }
        }

        Ok(Self {
            ngram_size,
            heads_per_ngram,
            ngram_heads,
            head_dim,
            eos_token_id,
            mults,
            sizes,
            tables,
        })
    }

    pub fn history_len(&self) -> usize {
        self.ngram_size.saturating_sub(1)
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn embed_dim(&self) -> usize {
        self.ngram_heads * self.head_dim
    }

    /// Look up and dequantize N-gram embeddings for `tokens` into FP16 `out_f16`
    /// (`[tokens.len(), embed_dim]`), updating `prev_tokens` in-place.
    pub fn lookup_f16(
        &self,
        tokens: &[u32],
        prev_tokens: &mut Vec<u32>,
        out_f16: &mut [u16],
    ) -> Result<()> {
        let hist_len = self.history_len();
        if prev_tokens.len() != hist_len {
            prev_tokens.clear();
            prev_tokens.resize(hist_len, self.eos_token_id);
        }
        let seq = tokens.len();
        let embed_dim = self.embed_dim();
        debug_assert!(out_f16.len() >= seq * embed_dim);

        let mut history = Vec::with_capacity(hist_len + seq);
        history.extend_from_slice(prev_tokens);
        history.extend_from_slice(tokens);

        // Update prev_tokens to the last `hist_len` tokens of history
        let tail_start = history.len() - hist_len;
        prev_tokens.copy_from_slice(&history[tail_start..]);

        let eos = self.eos_token_id as u64;
        let lookup_chunk = |t_start: usize, dst_chunk: &mut [u16]| -> Result<()> {
            let chunk_seq = dst_chunk.len() / embed_dim;
            let mut row_f32 = vec![0.0f32; self.head_dim];
            let mut ngram_toks = vec![0u64; self.ngram_size];
            for local_t in 0..chunk_seq {
                let t = t_start + local_t;
                ngram_toks[0] = history[t + hist_len] as u64;
                if self.ngram_size > 1 {
                    ngram_toks[1] = history[t + hist_len - 1] as u64;
                }
                for s in 2..self.ngram_size {
                    let older = history[t + hist_len - s] as u64;
                    ngram_toks[s] = if ngram_toks[s - 1] == eos { eos } else { older };
                }

                let mut mixed = ngram_toks[0].wrapping_mul(self.mults[0]);
                let dst_tok = &mut dst_chunk[local_t * embed_dim..(local_t + 1) * embed_dim];
                for s in 1..self.ngram_size {
                    mixed ^= ngram_toks[s].wrapping_mul(self.mults[s]);
                    let lo = (s - 1) * self.heads_per_ngram;
                    for hh in 0..self.heads_per_ngram {
                        let h = lo + hh;
                        let row_idx = (mixed % self.sizes[h]) as usize;
                        self.tables[h]
                            .dequantize_row(row_idx, &mut row_f32)
                            .map_err(|e| ModelError::InvalidConfig(format!("PLE dequantize error: {e}")))?;
                        let dst_head = &mut dst_tok[h * self.head_dim..(h + 1) * self.head_dim];
                        for (dst, &val) in dst_head.iter_mut().zip(row_f32.iter()) {
                            *dst = f16::from_f32(val).to_bits();
                        }
                    }
                }
            }
            Ok(())
        };

        let out_slice = &mut out_f16[..seq * embed_dim];
        // Parallelize prefill PLE lookups across up to 16 threads so cold mmap page faults
        // run concurrently across the NVMe queue instead of stalling at queue-depth 1.
        if seq >= 32 {
            let num_threads = (seq / 16).clamp(2, 16);
            let chunk_tokens = seq.div_ceil(num_threads);
            let chunk_elems = chunk_tokens * embed_dim;
            let mut first_err: Option<ModelError> = None;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_threads);
                for (ci, dst_chunk) in out_slice.chunks_mut(chunk_elems).enumerate() {
                    let t_start = ci * chunk_tokens;
                    handles.push(s.spawn(move || lookup_chunk(t_start, dst_chunk)));
                }
                for h in handles {
                    if let Ok(Err(e)) = h.join() {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = first_err {
                return Err(e);
            }
        } else {
            lookup_chunk(0, out_slice)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qwen4_ngram_primes_and_multipliers() {
        let sizes = ngram_head_vocab_sizes(10_000_000, 16, 0);
        assert_eq!(sizes[0], 10_000_019);
        assert_eq!(sizes[1], 10_000_079);
        assert_eq!(sizes.len(), 16);
        assert!(sizes.iter().all(|&p| is_prime(p)));

        let mults = ngram_multipliers(248_320, 3, 1234);
        assert_eq!(mults, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        for &m in &mults {
            assert_eq!(m % 2, 1, "multiplier must be odd");
            assert!(
                (m as u128) * (248_320u128) < (1u128 << 63),
                "token * mult must fit in signed i64"
            );
        }
    }
}
