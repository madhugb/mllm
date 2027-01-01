use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::dtype::{DType, read_bf16_le, read_f16_le, read_f32_le, read_scalar_f32, read_u32_le};
use crate::error::{CoreError, Result};
use crate::tensor::{QuantizedTensor, Tensor, WeightMatrix};

#[derive(Debug, Clone)]
pub enum RopeScaling {
    Linear {
        factor: f32,
    },
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_max_position_embeddings: usize,
    },
}

/// Precomputes RoPE inverse frequencies `inv_freq[0..head_dim/2]`.
pub fn compute_rope_inv_freq(
    head_dim: usize,
    rope_theta: f32,
    scaling: Option<&RopeScaling>,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = (2 * i) as f32 / head_dim as f32;
        let mut freq = 1.0f32 / rope_theta.powf(exponent);
        if let Some(sc) = scaling {
            match *sc {
                RopeScaling::Linear { factor } => {
                    freq /= factor;
                }
                RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                } => {
                    let old_ctx = original_max_position_embeddings as f32;
                    let wavelen = 2.0 * std::f32::consts::PI / freq;
                    let low_freq_wavelen = old_ctx / low_freq_factor;
                    let high_freq_wavelen = old_ctx / high_freq_factor;
                    if wavelen > low_freq_wavelen {
                        freq /= factor;
                    } else if wavelen >= high_freq_wavelen {
                        let smooth = (old_ctx / wavelen - low_freq_factor)
                            / (high_freq_factor - low_freq_factor);
                        freq = (1.0 - smooth) * (freq / factor) + smooth * freq;
                    }
                }
            }
        }
        inv_freq.push(freq);
    }
    inv_freq
}

/// Looks up embedding rows for `token_ids` into `out` (`[token_ids.len(), hidden_size]`).
pub fn embedding_lookup(table: &WeightMatrix, token_ids: &[u32], out: &mut [f32]) -> Result<()> {
    let (vocab_size, hidden_size) = table.shape()?;
    if out.len() != token_ids.len() * hidden_size {
        return Err(CoreError::InvalidShape(format!(
            "embedding output len {} != {} * {}",
            out.len(),
            token_ids.len(),
            hidden_size
        )));
    }
    for (t, &tok) in token_ids.iter().enumerate() {
        let row = tok as usize;
        if row >= vocab_size {
            return Err(CoreError::OutOfBounds(format!(
                "token id {row} >= vocab_size {vocab_size}"
            )));
        }
        let dst = &mut out[t * hidden_size..(t + 1) * hidden_size];
        match table {
            WeightMatrix::Dense(tensor) => tensor.read_f32_row(row, dst)?,
            WeightMatrix::Quantized(qt) => qt.dequantize_row(row, dst)?,
        }
    }
    Ok(())
}

/// RMSNorm over rows of length `weight.len()`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    let dim = weight.len();
    if dim == 0 || !x.len().is_multiple_of(dim) || out.len() != x.len() {
        return Err(CoreError::InvalidShape(format!(
            "rms_norm shape mismatch: x={}, out={}, dim={dim}",
            x.len(),
            out.len()
        )));
    }
    let rows = x.len() / dim;
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sum_sq: f32 = src.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq / dim as f32 + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
    Ok(())
}

/// In-place RMSNorm over rows of length `weight.len()` (useful for per-head QK-Norm).
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) -> Result<()> {
    let dim = weight.len();
    if dim == 0 || !x.len().is_multiple_of(dim) {
        return Err(CoreError::InvalidShape(format!(
            "rms_norm_inplace shape mismatch: x={}, dim={dim}",
            x.len()
        )));
    }
    let rows = x.len() / dim;
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let sum_sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0f32 / (sum_sq / dim as f32 + eps).sqrt();
        for i in 0..dim {
            row[i] = row[i] * inv_rms * weight[i];
        }
    }
    Ok(())
}

/// Computes `out = x @ W^T + bias` where `x` is `[seq_len, in_features]` and `W` is `[out_features, in_features]`.
pub fn linear(
    x: &[f32],
    seq_len: usize,
    weight: &WeightMatrix,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    let (out_features, in_features) = weight.shape()?;
    if x.len() != seq_len * in_features {
        return Err(CoreError::InvalidShape(format!(
            "linear input len {} != seq_len({seq_len}) * in_features({in_features})",
            x.len()
        )));
    }
    if out.len() != seq_len * out_features {
        return Err(CoreError::InvalidShape(format!(
            "linear output len {} != seq_len({seq_len}) * out_features({out_features})",
            out.len()
        )));
    }
    if let Some(b) = bias
        && b.len() != out_features
    {
        return Err(CoreError::InvalidShape(format!(
            "linear bias len {} != out_features {out_features}",
            b.len()
        )));
    }

    match weight {
        WeightMatrix::Dense(t) => linear_dense(x, seq_len, t, bias, out),
        WeightMatrix::Quantized(qt) => linear_quantized(x, seq_len, qt, bias, out),
    }
}

fn linear_dense(
    x: &[f32],
    seq_len: usize,
    w: &Tensor,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    let out_features = w.shape()[0];
    let in_features = w.shape()[1];
    let w_bytes = w.as_bytes();
    let dtype = w.dtype();

    for t in 0..seq_len {
        let x_row = &x[t * in_features..(t + 1) * in_features];
        let y_row = &mut out[t * out_features..(t + 1) * out_features];
        match dtype {
            DType::F32 => {
                for (r, y_dst) in y_row.iter_mut().enumerate() {
                    let base = r * in_features;
                    let mut sum = 0.0f32;
                    for (c, &xv) in x_row.iter().enumerate() {
                        sum += xv * read_f32_le(w_bytes, base + c);
                    }
                    *y_dst = sum + bias.map_or(0.0, |b| b[r]);
                }
            }
            DType::F16 => {
                for (r, y_dst) in y_row.iter_mut().enumerate() {
                    let base = r * in_features;
                    let mut sum = 0.0f32;
                    for (c, &xv) in x_row.iter().enumerate() {
                        sum += xv * read_f16_le(w_bytes, base + c);
                    }
                    *y_dst = sum + bias.map_or(0.0, |b| b[r]);
                }
            }
            DType::BF16 => {
                for (r, y_dst) in y_row.iter_mut().enumerate() {
                    let base = r * in_features;
                    let mut sum = 0.0f32;
                    for (c, &xv) in x_row.iter().enumerate() {
                        sum += xv * read_bf16_le(w_bytes, base + c);
                    }
                    *y_dst = sum + bias.map_or(0.0, |b| b[r]);
                }
            }
            other => {
                return Err(CoreError::InvalidDType(format!(
                    "unsupported dense weight dtype {other:?}"
                )));
            }
        }
    }
    Ok(())
}

fn linear_quantized(
    x: &[f32],
    seq_len: usize,
    qt: &QuantizedTensor,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    let out_features = qt.out_features;
    let in_features = qt.in_features;
    let group_size = qt.group_size;
    let bits = qt.bits;
    let words_per_row = (in_features * bits as usize) / 32;
    let words_per_group = (group_size * bits as usize) / 32;
    let groups_per_row = in_features / group_size;

    let w_bytes = qt.weight.as_bytes();
    let s_bytes = qt.scales.as_bytes();
    let b_bytes = qt.biases.as_bytes();
    let s_dtype = qt.scales.dtype();
    let b_dtype = qt.biases.dtype();

    // Precompute per-group sums of x for each token so the affine bias term is O(groups) instead of O(in_features).
    let mut x_group_sums = vec![0.0f32; seq_len * groups_per_row];
    for t in 0..seq_len {
        let x_row = &x[t * in_features..(t + 1) * in_features];
        for g in 0..groups_per_row {
            let slice = &x_row[g * group_size..(g + 1) * group_size];
            x_group_sums[t * groups_per_row + g] = slice.iter().sum();
        }
    }

    for t in 0..seq_len {
        let x_row = &x[t * in_features..(t + 1) * in_features];
        let x_gsums = &x_group_sums[t * groups_per_row..(t + 1) * groups_per_row];
        let y_row = &mut out[t * out_features..(t + 1) * out_features];

        if bits == 4 {
            for (r, y_dst) in y_row.iter_mut().enumerate() {
                let w_row_base = r * words_per_row;
                let sb_row_base = r * groups_per_row;
                let mut acc = 0.0f32;

                for g in 0..groups_per_row {
                    let scale = read_scalar_f32(s_bytes, s_dtype, sb_row_base + g)?;
                    let qbias = read_scalar_f32(b_bytes, b_dtype, sb_row_base + g)?;
                    let x_base = g * group_size;
                    let w_group_base = w_row_base + g * words_per_group;

                    let mut q_dot = 0.0f32;
                    for wi in 0..words_per_group {
                        let word = read_u32_le(w_bytes, w_group_base + wi);
                        let xb = x_base + wi * 8;
                        q_dot += (word & 0xF) as f32 * x_row[xb]
                            + ((word >> 4) & 0xF) as f32 * x_row[xb + 1]
                            + ((word >> 8) & 0xF) as f32 * x_row[xb + 2]
                            + ((word >> 12) & 0xF) as f32 * x_row[xb + 3]
                            + ((word >> 16) & 0xF) as f32 * x_row[xb + 4]
                            + ((word >> 20) & 0xF) as f32 * x_row[xb + 5]
                            + ((word >> 24) & 0xF) as f32 * x_row[xb + 6]
                            + ((word >> 28) & 0xF) as f32 * x_row[xb + 7];
                    }
                    acc += scale * q_dot + qbias * x_gsums[g];
                }
                *y_dst = acc + bias.map_or(0.0, |b| b[r]);
            }
        } else if bits == 8 {
            // bits == 8
            for (r, y_dst) in y_row.iter_mut().enumerate() {
                let w_row_base = r * words_per_row;
                let sb_row_base = r * groups_per_row;
                let mut acc = 0.0f32;

                for g in 0..groups_per_row {
                    let scale = read_scalar_f32(s_bytes, s_dtype, sb_row_base + g)?;
                    let qbias = read_scalar_f32(b_bytes, b_dtype, sb_row_base + g)?;
                    let x_base = g * group_size;
                    let w_group_base = w_row_base + g * words_per_group;

                    let mut q_dot = 0.0f32;
                    for wi in 0..words_per_group {
                        let word = read_u32_le(w_bytes, w_group_base + wi);
                        let xb = x_base + wi * 4;
                        q_dot += (word & 0xFF) as f32 * x_row[xb]
                            + ((word >> 8) & 0xFF) as f32 * x_row[xb + 1]
                            + ((word >> 16) & 0xFF) as f32 * x_row[xb + 2]
                            + ((word >> 24) & 0xFF) as f32 * x_row[xb + 3];
                    }
                    acc += scale * q_dot + qbias * x_gsums[g];
                }
                *y_dst = acc + bias.map_or(0.0, |b| b[r]);
            }
        } else {
            // Generic little-endian bitstream (bits == 5 or 6)
            let mask: u32 = (1u32 << bits) - 1;
            let row_bytes_len = words_per_row * 4;
            let bits_u = bits as usize;
            for (r, y_dst) in y_row.iter_mut().enumerate() {
                let row_bytes = &w_bytes[r * row_bytes_len..(r + 1) * row_bytes_len];
                let sb_row_base = r * groups_per_row;
                let mut acc = 0.0f32;
                for g in 0..groups_per_row {
                    let scale = read_scalar_f32(s_bytes, s_dtype, sb_row_base + g)?;
                    let qbias = read_scalar_f32(b_bytes, b_dtype, sb_row_base + g)?;
                    let x_base = g * group_size;
                    let mut q_dot = 0.0f32;
                    for k in 0..group_size {
                        let bit_pos = (x_base + k) * bits_u;
                        let bi = bit_pos >> 3;
                        let bo = bit_pos & 7;
                        let lo = row_bytes[bi] as u32;
                        let hi = if bi + 1 < row_bytes_len {
                            row_bytes[bi + 1] as u32
                        } else {
                            0
                        };
                        let q = (((lo | (hi << 8)) >> bo) & mask) as f32;
                        q_dot += q * x_row[x_base + k];
                    }
                    acc += scale * q_dot + qbias * x_gsums[g];
                }
                *y_dst = acc + bias.map_or(0.0, |b| b[r]);
            }
        }
    }
    Ok(())
}

/// Applies NeoX/HuggingFace split-half RoPE in place to `x` of shape `[seq_len, n_heads, head_dim]`.
pub fn rope_inplace(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    start_pos: usize,
    seq_len: usize,
    inv_freq: &[f32],
) -> Result<()> {
    let half = head_dim / 2;
    if inv_freq.len() != half {
        return Err(CoreError::InvalidShape(format!(
            "inv_freq len {} != head_dim/2 ({half})",
            inv_freq.len()
        )));
    }
    if x.len() != seq_len * n_heads * head_dim {
        return Err(CoreError::InvalidShape(format!(
            "rope input len {} != {seq_len} * {n_heads} * {head_dim}",
            x.len()
        )));
    }
    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            let head = &mut x[base..base + head_dim];
            for i in 0..half {
                let (sin, cos) = (pos * inv_freq[i]).sin_cos();
                let x0 = head[i];
                let x1 = head[i + half];
                head[i] = x0 * cos - x1 * sin;
                head[i + half] = x1 * cos + x0 * sin;
            }
        }
    }
    Ok(())
}

/// Causal Grouped-Query Scaled Dot-Product Attention.
/// - `q`: `[seq_len, n_heads, head_dim]`
/// - `k_cache`, `v_cache`: `[n_kv_heads, max_seq_len, head_dim]` (populated up to `start_pos + seq_len`)
/// - `out`: `[seq_len, n_heads, head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn sdpa_causal(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    seq_len: usize,
    max_seq_len: usize,
    out: &mut [f32],
) -> Result<()> {
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(CoreError::InvalidInput(format!(
            "n_heads({n_heads}) must be divisible by n_kv_heads({n_kv_heads})"
        )));
    }
    if start_pos + seq_len > max_seq_len {
        return Err(CoreError::OutOfBounds(format!(
            "sequence length {} exceeds max_seq_len {max_seq_len}",
            start_pos + seq_len
        )));
    }
    let q_expected = seq_len * n_heads * head_dim;
    let kv_expected = n_kv_heads * max_seq_len * head_dim;
    if q.len() != q_expected || out.len() != q_expected {
        return Err(CoreError::InvalidShape(format!(
            "sdpa q/out shape mismatch: q={}, out={}, expected={q_expected}",
            q.len(),
            out.len()
        )));
    }
    if k_cache.len() != kv_expected || v_cache.len() != kv_expected {
        return Err(CoreError::InvalidShape(format!(
            "sdpa kv cache shape mismatch: k={}, v={}, expected={kv_expected}",
            k_cache.len(),
            v_cache.len()
        )));
    }

    let kv_group_size = n_heads / n_kv_heads;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; start_pos + seq_len];

    for t in 0..seq_len {
        let attend_len = start_pos + t + 1;
        for h in 0..n_heads {
            let kv_h = h / kv_group_size;
            let q_base = (t * n_heads + h) * head_dim;
            let q_vec = &q[q_base..q_base + head_dim];
            let kv_head_base = kv_h * max_seq_len * head_dim;

            // 1. Compute scaled dot products & track max for numerical stability.
            let mut max_score = f32::NEG_INFINITY;
            for (p, score_slot) in scores[..attend_len].iter_mut().enumerate() {
                let k_base = kv_head_base + p * head_dim;
                let k_vec = &k_cache[k_base..k_base + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let s = dot * scale;
                if s > max_score {
                    max_score = s;
                }
                *score_slot = s;
            }

            // 2. Softmax normalization.
            let mut sum_exp = 0.0f32;
            for s in &mut scores[..attend_len] {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = 1.0f32 / sum_exp;

            // 3. Weighted sum of V.
            let out_vec = &mut out[q_base..q_base + head_dim];
            out_vec.fill(0.0);
            for (p, &w_raw) in scores[..attend_len].iter().enumerate() {
                let w = w_raw * inv_sum;
                let v_base = kv_head_base + p * head_dim;
                let v_vec = &v_cache[v_base..v_base + head_dim];
                for d in 0..head_dim {
                    out_vec[d] += w * v_vec[d];
                }
            }
        }
    }
    Ok(())
}

/// Element-wise `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidShape(format!(
            "swiglu len mismatch: gate={}, up={}",
            gate.len(),
            up.len()
        )));
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        let silu = gv / (1.0f32 + (-gv).exp());
        *g = silu * u;
    }
    Ok(())
}

/// Element-wise `dst[i] += src[i]`.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(CoreError::InvalidShape(format!(
            "add_inplace len mismatch: dst={}, src={}",
            dst.len(),
            src.len()
        )));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
    Ok(())
}

/// Samples a token ID from logits using greedy argmax (`temperature <= 0.0`)
/// or Temperature + Top-P (nucleus) sampling.
pub fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng: &mut ChaCha8Rng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_t = 1.0f32 / temperature;
    let max_logit = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let p = ((v - max_logit) * inv_t).exp();
        sum += p;
        probs.push((i as u32, p));
    }
    let inv_sum = 1.0f32 / sum;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }

    // Sort descending by probability for Top-P cutoff.
    probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let cutoff_p = top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &probs {
        cum += p;
        keep += 1;
        if cum >= cutoff_p {
            break;
        }
    }

    let r: f32 = rng.random::<f32>() * cum;
    let mut acc = 0.0f32;
    for &(tok, p) in &probs[..keep] {
        acc += p;
        if r <= acc {
            return tok;
        }
    }
    probs[keep - 1].0
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use rand::SeedableRng;

    fn pack_mlx_q4(rows: &[Vec<u32>]) -> Tensor {
        let out_features = rows.len();
        let in_features = rows[0].len();
        assert_eq!(in_features % 8, 0);
        let words_per_row = in_features / 8;
        let mut packed = Vec::with_capacity(out_features * words_per_row);
        for row in rows {
            for chunk in row.as_chunks::<8>().0 {
                let mut w = 0u32;
                for (i, &q) in chunk.iter().enumerate() {
                    w |= (q & 0xF) << (i * 4);
                }
                packed.push(w);
            }
        }
        Tensor::from_u32(&packed, vec![out_features, words_per_row]).unwrap()
    }

    fn tensor_f16(vals: &[f32], shape: Vec<usize>) -> Tensor {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        Tensor::from_bytes(bytes, shape, DType::F16).unwrap()
    }

    #[test]
    fn test_mlx_q4_dequant_and_linear_match() {
        let out_features = 3;
        let in_features = 64;
        let group_size = 32;

        let mut q_rows = Vec::new();
        for r in 0..out_features {
            let row: Vec<u32> = (0..in_features).map(|c| ((r * 7 + c * 3) % 16) as u32).collect();
            q_rows.push(row);
        }
        let weight = pack_mlx_q4(&q_rows);
        let scales_v = vec![0.25, 0.5, 0.125, 0.75, 0.375, 0.25];
        let biases_v = vec![-1.0, 0.5, -0.25, 0.0, -0.5, 0.25];
        let scales = tensor_f16(&scales_v, vec![out_features, 2]);
        let biases = tensor_f16(&biases_v, vec![out_features, 2]);

        let qt = QuantizedTensor::new(weight, scales, biases, 4, group_size).unwrap();

        // Dequantize full matrix to dense F32 reference
        let mut dense = vec![0.0f32; out_features * in_features];
        for r in 0..out_features {
            qt.dequantize_row(r, &mut dense[r * in_features..(r + 1) * in_features])
                .unwrap();
        }
        let dense_w = WeightMatrix::Dense(
            Tensor::from_f32(&dense, vec![out_features, in_features]).unwrap(),
        );
        let quant_w = WeightMatrix::Quantized(qt);

        let x: Vec<f32> = (0..2 * in_features)
            .map(|i| ((i as f32) * 0.031 - 1.5).sin())
            .collect();
        let bias = vec![0.1, -0.2, 0.3];

        let mut y_dense = vec![0.0f32; 2 * out_features];
        let mut y_quant = vec![0.0f32; 2 * out_features];
        linear(&x, 2, &dense_w, Some(&bias), &mut y_dense).unwrap();
        linear(&x, 2, &quant_w, Some(&bias), &mut y_quant).unwrap();

        for (a, b) in y_dense.iter().zip(y_quant.iter()) {
            assert!((a - b).abs() < 1e-4, "mismatch: dense={a}, quant={b}");
        }
    }

    #[test]
    fn test_rms_norm_and_rope_and_sdpa() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let mut out = vec![0.0f32; 4];
        rms_norm(&x, &w, 1e-6, &mut out).unwrap();
        let rms = (30.0f32 / 4.0 + 1e-6).sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] / rms).abs() < 1e-5);
        }

        // RoPE at pos=0 is identity
        let inv_freq = compute_rope_inv_freq(4, 10000.0, None);
        let mut q = vec![1.0, 2.0, 3.0, 4.0];
        rope_inplace(&mut q, 1, 4, 0, 1, &inv_freq).unwrap();
        assert_eq!(q, vec![1.0, 2.0, 3.0, 4.0]);

        // Causal SDPA: 2 tokens, 2 heads, 1 kv head, head_dim=2
        let q = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let k_cache = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]; // max_seq=4
        let v_cache = vec![10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0];
        let mut attn = vec![0.0f32; 8];
        sdpa_causal(&q, &k_cache, &v_cache, 2, 1, 2, 0, 2, 4, &mut attn).unwrap();
        // Token 0 can only see pos 0 -> output must equal v[0] = [10, 20]
        assert!((attn[0] - 10.0).abs() < 1e-5);
        assert!((attn[1] - 20.0).abs() < 1e-5);

        // Greedy sample
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert_eq!(sample_token(&[-1.0, 5.5, 2.0], 0.0, 0.9, &mut rng), 1);
    }
}
