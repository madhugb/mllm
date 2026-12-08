//! Automatic Prefix Caching (APC) for Apple Silicon Unified Memory.
//!
//! Supports two state models:
//! - **Truncatable KV caches** (Dense Transformers: Llama 3 / Qwen 2.5 / Qwen 3, and Gemma 4):
//!   Any cached snapshot sharing a common prefix of length `L` with a new prompt can be
//!   truncated O(1) / copied up to `L.min(prompt.len() - 1)` tokens.
//! - **Hybrid recurrent + KV states** (Qwen 3.5 Gated DeltaNet + Full Attention):
//!   Recurrent conv1d/SSM states cannot be rewound backwards, so snapshots are matched
//!   only on strict prefixes (`entry.len() < prompt.len() && prompt.starts_with(entry)`).

/// Any compact KV or hybrid recurrent+KV state snapshot stored in a [`PrefixCache`].
pub trait PrefixSnapshot {
    /// Total heap memory footprint of this snapshot in bytes.
    fn byte_len(&self) -> usize;
}

/// Summary statistics for a [`PrefixCache`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefixCacheStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub total_cached_tokens_reused: u64,
}

struct CacheEntry<S> {
    tokens: Vec<u32>,
    snapshot: S,
    bytes: usize,
    last_used: u64,
}

/// Memory-bounded LRU prefix cache storing compact KV / recurrent state snapshots.
pub struct PrefixCache<S: PrefixSnapshot> {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: Vec<CacheEntry<S>>,
    hits: u64,
    misses: u64,
    total_cached_tokens_reused: u64,
}

impl<S: PrefixSnapshot> PrefixCache<S> {
    /// Creates a prefix cache with a byte budget (`0` disables snapshot caching).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            clock: 0,
            entries: Vec::new(),
            hits: 0,
            misses: 0,
            total_cached_tokens_reused: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            entries: self.entries.len(),
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            total_cached_tokens_reused: self.total_cached_tokens_reused,
        }
    }

    pub fn record_hit(&mut self, reused_tokens: usize) {
        self.hits += 1;
        self.total_cached_tokens_reused += reused_tokens as u64;
    }

    pub fn record_miss(&mut self) {
        self.misses += 1;
    }

    /// Finds the cached entry with the longest common prefix with `prompt_tokens`
    /// (clamped to `prompt_tokens.len() - 1` so at least the final prompt token is
    /// evaluated to produce exact next-token logits).
    pub fn lookup_truncatable(&mut self, prompt_tokens: &[u32]) -> Option<(&S, usize)> {
        if self.max_bytes == 0 || prompt_tokens.len() < 2 {
            return None;
        }
        let max_reuse = prompt_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;

        for (i, entry) in self.entries.iter().enumerate() {
            let lcp = common_prefix_len(&entry.tokens, prompt_tokens).min(max_reuse);
            if lcp > best_len {
                best_len = lcp;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            self.clock += 1;
            self.entries[idx].last_used = self.clock;
            Some((&self.entries[idx].snapshot, best_len))
        } else {
            None
        }
    }

    /// Restore the matching snapshot before inserting the outgoing session, which may evict it.
    pub(crate) fn restore_truncatable(
        &mut self,
        prompt_tokens: &[u32],
        outgoing: Option<(Vec<u32>, S)>,
        restore: impl FnOnce(&S, usize),
    ) -> Option<usize> {
        let restored = self
            .lookup_truncatable(prompt_tokens)
            .map(|(snapshot, len)| {
                restore(snapshot, len);
                len
            });
        if let Some((tokens, snapshot)) = outgoing {
            self.insert(tokens, snapshot);
        }
        restored
    }

    /// Finds the longest cached entry whose token sequence is a strict prefix of
    /// `prompt_tokens` (`entry.tokens.len() < prompt_tokens.len()`). Required for
    /// recurrent/hybrid architectures (Qwen 3.5 Gated DeltaNet) whose SSM state cannot
    /// be truncated backwards.
    pub fn lookup_exact_prefix(&mut self, prompt_tokens: &[u32]) -> Option<(&S, usize)> {
        if self.max_bytes == 0 || prompt_tokens.len() < 2 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;

        for (i, entry) in self.entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n > best_len && n < prompt_tokens.len() && prompt_tokens[..n] == entry.tokens[..] {
                best_len = n;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            self.clock += 1;
            self.entries[idx].last_used = self.clock;
            Some((&self.entries[idx].snapshot, best_len))
        } else {
            None
        }
    }

    /// Returns true if an entry with the exact `tokens` sequence is already cached.
    pub fn contains_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.as_slice() == tokens)
    }

    /// Inserts or updates a snapshot, evicting least-recently-used entries to stay
    /// within `max_bytes`.
    pub fn insert(&mut self, tokens: Vec<u32>, snapshot: S) {
        let bytes = snapshot.byte_len();
        if self.max_bytes == 0 || tokens.is_empty() || bytes == 0 || bytes > self.max_bytes {
            return;
        }

        // Replace existing exact match if present.
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            self.used_bytes = self.used_bytes.saturating_sub(self.entries[pos].bytes);
            self.entries.swap_remove(pos);
        }

        // Evict LRU entries until new snapshot fits.
        while self.used_bytes + bytes > self.max_bytes && !self.entries.is_empty() {
            if let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                let removed = self.entries.swap_remove(lru_idx);
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            } else {
                break;
            }
        }

        self.clock += 1;
        self.used_bytes += bytes;
        self.entries.push(CacheEntry {
            tokens,
            snapshot,
            bytes,
            last_used: self.clock,
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

/// Computes the longest common prefix length of two token slices.
#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Packs a strided `[n_kv_heads, max_seq_len, head_dim]` F16 KV buffer into a tight
/// `[n_kv_heads, copy_len, head_dim]` `Vec<u16>` snapshot.
pub fn pack_kv_f16(
    src: &[u16],
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    copy_len: usize,
) -> Vec<u16> {
    let mut dst = vec![0u16; n_kv_heads * copy_len * head_dim];
    let src_head_stride = max_seq_len * head_dim;
    let dst_head_stride = copy_len * head_dim;
    for h in 0..n_kv_heads {
        let s_off = h * src_head_stride;
        let d_off = h * dst_head_stride;
        dst[d_off..d_off + dst_head_stride]
            .copy_from_slice(&src[s_off..s_off + dst_head_stride]);
    }
    dst
}

/// Unpacks a tight `[n_kv_heads, src_len, head_dim]` `Vec<u16>` snapshot into a strided
/// `[n_kv_heads, max_seq_len, head_dim]` F16 KV buffer for the first `copy_len` tokens.
pub fn unpack_kv_f16(
    src: &[u16],
    src_len: usize,
    dst: &mut [u16],
    n_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    copy_len: usize,
) {
    let copy_elems = copy_len * head_dim;
    let src_head_stride = src_len * head_dim;
    let dst_head_stride = max_seq_len * head_dim;
    for h in 0..n_kv_heads {
        let s_off = h * src_head_stride;
        let d_off = h * dst_head_stride;
        dst[d_off..d_off + copy_elems].copy_from_slice(&src[s_off..s_off + copy_elems]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummySnap(usize);
    impl PrefixSnapshot for DummySnap {
        fn byte_len(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn test_truncatable_prefix_lookup_and_lru_eviction() {
        let mut cache = PrefixCache::new(250);
        cache.insert(vec![1, 2, 3, 4, 5], DummySnap(100));
        cache.insert(vec![1, 2, 9, 10], DummySnap(100));

        // Matches [1, 2, 3, 4] (clamped to prompt.len() - 1 = 4)
        let (_, lcp) = cache.lookup_truncatable(&[1, 2, 3, 4, 99]).unwrap();
        assert_eq!(lcp, 4);

        // Exact repeat clamps to prompt.len() - 1 so last token is re-evaluated for logits
        let (_, lcp_exact) = cache.lookup_truncatable(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(lcp_exact, 4);

        // Inserting a 3rd 100-byte entry evicts the LRU entry ([1, 2, 9, 10])
        cache.insert(vec![7, 8, 9], DummySnap(100));
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.contains_exact(&[1, 2, 3, 4, 5]));
        assert!(!cache.contains_exact(&[1, 2, 9, 10]));
    }

    #[test]
    fn restores_cached_prefix_before_outgoing_session_evicts_it() {
        let mut cache = PrefixCache::new(100);
        cache.insert(vec![1, 2, 3], DummySnap(100));
        let mut restored = None;

        let matched = cache.restore_truncatable(
            &[1, 2, 3, 4],
            Some((vec![5, 6, 7], DummySnap(100))),
            |snapshot, len| restored = Some((snapshot.0, len)),
        );

        assert_eq!(matched, Some(3));
        assert_eq!(restored, Some((100, 3)));
        assert!(!cache.contains_exact(&[1, 2, 3]));
        assert!(cache.contains_exact(&[5, 6, 7]));
    }

    #[test]
    fn test_exact_prefix_lookup_for_recurrent_states() {
        let mut cache = PrefixCache::new(1024);
        cache.insert(vec![1, 2, 3], DummySnap(64));
        cache.insert(vec![1, 2, 3, 4, 5], DummySnap(128));

        // Prompt diverged at index 3: cannot truncate [1,2,3,4,5], must match exact [1,2,3]
        let (_, matched) = cache.lookup_exact_prefix(&[1, 2, 3, 99, 100]).unwrap();
        assert_eq!(matched, 3);

        // Strict continuation of [1,2,3,4,5] matches length 5
        let (_, matched2) = cache.lookup_exact_prefix(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(matched2, 5);

        // Exact length match is not a strict prefix (need >= 1 suffix token for logits)
        let (_, matched3) = cache.lookup_exact_prefix(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(matched3, 3);
    }

    #[test]
    fn test_pack_unpack_kv_roundtrip() {
        let n_heads = 2;
        let max_seq = 8;
        let head_dim = 4;
        let mut src = vec![0u16; n_heads * max_seq * head_dim];
        for h in 0..n_heads {
            for t in 0..5 {
                for d in 0..head_dim {
                    src[(h * max_seq + t) * head_dim + d] = (h * 100 + t * 10 + d) as u16;
                }
            }
        }
        let packed = pack_kv_f16(&src, n_heads, max_seq, head_dim, 5);
        let mut dst = vec![0u16; n_heads * max_seq * head_dim];
        unpack_kv_f16(&packed, 5, &mut dst, n_heads, max_seq, head_dim, 3);
        for h in 0..n_heads {
            for t in 0..3 {
                for d in 0..head_dim {
                    assert_eq!(
                        dst[(h * max_seq + t) * head_dim + d],
                        (h * 100 + t * 10 + d) as u16
                    );
                }
            }
        }
    }
}
