use crate::error::{ModelError, Result};

/// Pre-allocated contiguous KV cache for a single layer.
/// Layout: `[n_kv_heads, max_seq_len, head_dim]` so each head's sequence is contiguous in memory.
pub struct LayerKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Pre-allocated contiguous KV cache across all Transformer layers.
pub struct KvCache {
    layers: Vec<LayerKv>,
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    seq_len: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        let elems_per_layer = n_kv_heads * max_seq_len * head_dim;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(LayerKv {
                k: vec![0.0f32; elems_per_layer],
                v: vec![0.0f32; elems_per_layer],
            });
        }
        Self {
            layers,
            n_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
        }
    }

    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn advance(&mut self, delta: usize) {
        self.seq_len += delta;
    }

    pub fn layer(&self, idx: usize) -> &LayerKv {
        &self.layers[idx]
    }

    /// Writes `k_new` and `v_new` of shape `[tokens, n_kv_heads, head_dim]` into `layer_idx`
    /// starting at position `start_pos`.
    pub fn append_layer(
        &mut self,
        layer_idx: usize,
        start_pos: usize,
        tokens: usize,
        k_new: &[f32],
        v_new: &[f32],
    ) -> Result<()> {
        if start_pos + tokens > self.max_seq_len {
            return Err(ModelError::InvalidConfig(format!(
                "KV cache overflow: {} > max_seq_len {}",
                start_pos + tokens,
                self.max_seq_len
            )));
        }
        let layer = &mut self.layers[layer_idx];
        let kv_dim = self.n_kv_heads * self.head_dim;
        for t in 0..tokens {
            let pos = start_pos + t;
            for h in 0..self.n_kv_heads {
                let src_base = t * kv_dim + h * self.head_dim;
                let dst_base = (h * self.max_seq_len + pos) * self.head_dim;
                layer.k[dst_base..dst_base + self.head_dim]
                    .copy_from_slice(&k_new[src_base..src_base + self.head_dim]);
                layer.v[dst_base..dst_base + self.head_dim]
                    .copy_from_slice(&v_new[src_base..src_base + self.head_dim]);
            }
        }
        Ok(())
    }

    /// Approximate bytes read from KV cache per decode token at sequence length `pos`.
    pub fn bytes_per_decode_step(&self, pos: usize) -> usize {
        // K + V across all layers, F32 on CPU (4 bytes)
        self.layers.len() * 2 * self.n_kv_heads * pos * self.head_dim * 4
    }
}
