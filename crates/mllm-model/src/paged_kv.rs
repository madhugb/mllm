use std::collections::HashMap;

use crate::error::{ModelError, Result};

#[cfg(target_os = "macos")]
use mllm_core::metal::{MetalBuffer, MetalContext};

/// Number of tokens stored in each physical KV cache block.
pub const KV_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
pub struct PagedKvStats {
    pub num_blocks: usize,
    pub free_blocks: usize,
    pub pinned_blocks: usize,
    pub cached_prefix_blocks: usize,
    pub bytes_per_block: usize,
    pub total_bytes: usize,
}

#[derive(Debug, Clone)]
struct BlockMeta {
    ref_count: u32,
    prefix_hash: Option<u64>,
    tokens: [u32; KV_BLOCK_SIZE],
    last_used_tick: u64,
}

/// Deterministic 64-bit chained hash for a 16-token KV block given its parent block's hash.
#[inline]
fn hash_block(parent_hash: u64, tokens: &[u32; KV_BLOCK_SIZE]) -> u64 {
    let mut h = parent_hash ^ 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
        h ^= h >> 33;
    }
    h
}

/// Platform-independent Paged KV block allocator with a shared Radix Prefix Tree
/// and ref-counted LRU eviction.
pub struct RadixBlockAllocator {
    blocks: Vec<BlockMeta>,
    free_list: Vec<u32>,
    /// Maps chained `prefix_hash` -> physical `block_id`s (Vec handles rare hash collisions).
    radix_map: HashMap<u64, Vec<u32>>,
    tick: u64,
    bytes_per_block: usize,
}

impl RadixBlockAllocator {
    pub fn new(num_blocks: usize, bytes_per_block: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            blocks.push(BlockMeta {
                ref_count: 0,
                prefix_hash: None,
                tokens: [0u32; KV_BLOCK_SIZE],
                last_used_tick: 0,
            });
            free_list.push((num_blocks - 1 - i) as u32);
        }
        Self {
            blocks,
            free_list,
            radix_map: HashMap::new(),
            tick: 1,
            bytes_per_block,
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Matches the longest full-block prefix of `tokens` in the Radix Tree, pinning matched blocks.
    /// Always leaves at least 1 uncached suffix token when `tokens` is non-empty so the caller
    /// can run at least 1 forward step to obtain next-token logits.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<u32>, usize) {
        if tokens.len() <= KV_BLOCK_SIZE {
            return (Vec::new(), 0);
        }
        // Leave at least 1 token uncached so logits are always produced for the last prompt token.
        let max_full_blocks = (tokens.len() - 1) / KV_BLOCK_SIZE;
        let mut matched = Vec::with_capacity(max_full_blocks);
        let mut parent_hash = 0u64;

        for blk_idx in 0..max_full_blocks {
            let start = blk_idx * KV_BLOCK_SIZE;
            let mut chunk = [0u32; KV_BLOCK_SIZE];
            chunk.copy_from_slice(&tokens[start..start + KV_BLOCK_SIZE]);
            let h = hash_block(parent_hash, &chunk);

            let found = self.radix_map.get(&h).and_then(|cands| {
                cands
                    .iter()
                    .copied()
                    .find(|&bid| self.blocks[bid as usize].tokens == chunk)
            });

            if let Some(bid) = found {
                let tick = self.next_tick();
                let meta = &mut self.blocks[bid as usize];
                meta.ref_count += 1;
                meta.last_used_tick = tick;
                matched.push(bid);
                parent_hash = h;
            } else {
                break;
            }
        }

        let matched_tokens = matched.len() * KV_BLOCK_SIZE;
        (matched, matched_tokens)
    }

    /// Allocates 1 physical block (from free list or by evicting the LRU zero-ref cached block).
    pub fn alloc_block(&mut self) -> Result<u32> {
        let tick = self.next_tick();
        if let Some(bid) = self.free_list.pop() {
            let meta = &mut self.blocks[bid as usize];
            meta.ref_count = 1;
            meta.prefix_hash = None;
            meta.last_used_tick = tick;
            return Ok(bid);
        }

        // Evict the least-recently-used unpinned cached block.
        let mut victim: Option<(u32, u64)> = None;
        for (idx, meta) in self.blocks.iter().enumerate() {
            if meta.ref_count == 0 {
                let replace = match victim {
                    None => true,
                    Some((_, best_tick)) => meta.last_used_tick < best_tick,
                };
                if replace {
                    victim = Some((idx as u32, meta.last_used_tick));
                }
            }
        }

        let Some((bid, _)) = victim else {
            return Err(ModelError::InvalidConfig(format!(
                "Paged KV pool exhausted ({} blocks all pinned by active sequences)",
                self.blocks.len()
            )));
        };

        if let Some(old_hash) = self.blocks[bid as usize].prefix_hash.take() {
            if let Some(cands) = self.radix_map.get_mut(&old_hash) {
                cands.retain(|&x| x != bid);
                if cands.is_empty() {
                    self.radix_map.remove(&old_hash);
                }
            }
        }
        let meta = &mut self.blocks[bid as usize];
        meta.ref_count = 1;
        meta.last_used_tick = tick;
        Ok(bid)
    }

    /// Ensures `block_table` has enough physical blocks to hold `total_tokens`.
    pub fn ensure_blocks_for_tokens(
        &mut self,
        block_table: &mut Vec<u32>,
        total_tokens: usize,
    ) -> Result<()> {
        let needed = total_tokens.div_ceil(KV_BLOCK_SIZE);
        while block_table.len() < needed {
            block_table.push(self.alloc_block()?);
        }
        Ok(())
    }

    /// Registers all complete 16-token blocks of `tokens` into the Radix Prefix Tree so
    /// concurrent and subsequent requests share them zero-copy.
    pub fn register_full_blocks(&mut self, tokens: &[u32], block_table: &[u32]) {
        let full_blocks = (tokens.len() / KV_BLOCK_SIZE).min(block_table.len());
        let mut parent_hash = 0u64;

        for blk_idx in 0..full_blocks {
            let start = blk_idx * KV_BLOCK_SIZE;
            let mut chunk = [0u32; KV_BLOCK_SIZE];
            chunk.copy_from_slice(&tokens[start..start + KV_BLOCK_SIZE]);
            let h = hash_block(parent_hash, &chunk);
            let bid = block_table[blk_idx];

            let already_registered = self
                .radix_map
                .get(&h)
                .is_some_and(|cands| cands.iter().any(|&b| self.blocks[b as usize].tokens == chunk));

            if !already_registered && self.blocks[bid as usize].prefix_hash.is_none() {
                let tick = self.next_tick();
                let meta = &mut self.blocks[bid as usize];
                meta.prefix_hash = Some(h);
                meta.tokens = chunk;
                meta.last_used_tick = tick;
                self.radix_map.entry(h).or_default().push(bid);
            }
            parent_hash = h;
        }
    }

    /// Decrements ref-counts on all blocks held by a finished sequence.
    /// Registered prefix blocks remain warm in the Radix Tree for LRU reuse;
    /// unregistered partial tail blocks return immediately to `free_list`.
    pub fn release_sequence(&mut self, block_table: &[u32]) {
        let tick = self.next_tick();
        for &bid in block_table {
            let meta = &mut self.blocks[bid as usize];
            meta.ref_count = meta.ref_count.saturating_sub(1);
            meta.last_used_tick = tick;
            if meta.ref_count == 0 && meta.prefix_hash.is_none() {
                self.free_list.push(bid);
            }
        }
    }

    pub fn stats(&self) -> PagedKvStats {
        let pinned_blocks = self.blocks.iter().filter(|b| b.ref_count > 0).count();
        let cached_prefix_blocks = self
            .blocks
            .iter()
            .filter(|b| b.prefix_hash.is_some())
            .count();
        PagedKvStats {
            num_blocks: self.blocks.len(),
            free_blocks: self.free_list.len(),
            pinned_blocks,
            cached_prefix_blocks,
            bytes_per_block: self.bytes_per_block,
            total_bytes: self.blocks.len() * self.bytes_per_block,
        }
    }
}

#[cfg(target_os = "macos")]
pub struct MetalPagedLayerKv {
    /// Physical K block pool: `[num_blocks, n_kv_heads, KV_BLOCK_SIZE, head_dim]` (F16)
    pub k: MetalBuffer,
    /// Physical V block pool: `[num_blocks, n_kv_heads, KV_BLOCK_SIZE, head_dim]` (F16)
    pub v: MetalBuffer,
}

#[cfg(target_os = "macos")]
pub struct MetalPagedKvPool {
    pub layers: Vec<MetalPagedLayerKv>,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub allocator: RadixBlockAllocator,
}

#[cfg(target_os = "macos")]
impl MetalPagedKvPool {
    pub fn new(
        ctx: &MetalContext,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_blocks: usize,
    ) -> Result<Self> {
        let elems_per_block_layer = n_kv_heads * KV_BLOCK_SIZE * head_dim;
        let elems_per_layer = num_blocks * elems_per_block_layer;
        let bytes_per_block = n_layers * 2 * elems_per_block_layer * 2;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(MetalPagedLayerKv {
                k: ctx.alloc_f16(elems_per_layer)?,
                v: ctx.alloc_f16(elems_per_layer)?,
            });
        }
        Ok(Self {
            layers,
            n_kv_heads,
            head_dim,
            allocator: RadixBlockAllocator::new(num_blocks, bytes_per_block),
        })
    }

    /// Sizes the pool to fit comfortably within `budget_bytes` (clamped to `[64, 4096]` blocks).
    pub fn with_budget(
        ctx: &MetalContext,
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        budget_bytes: usize,
    ) -> Result<Self> {
        let bytes_per_block = n_layers * 2 * n_kv_heads * KV_BLOCK_SIZE * head_dim * 2;
        let num_blocks = (budget_bytes / bytes_per_block.max(1)).clamp(64, 4096);
        Self::new(ctx, n_layers, n_kv_heads, head_dim, num_blocks)
    }

    pub fn stats(&self) -> PagedKvStats {
        self.allocator.stats()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_prefix_sharing_and_lru_eviction() {
        let mut alloc = RadixBlockAllocator::new(6, 1024);

        // Sequence A: 35 tokens -> 2 full blocks (0..16, 16..32) + 1 partial block (32..35)
        let seq_a: Vec<u32> = (1..=35).collect();
        let (mut bt_a, matched_a) = alloc.match_prefix(&seq_a);
        assert_eq!(matched_a, 0);
        alloc.ensure_blocks_for_tokens(&mut bt_a, seq_a.len()).unwrap();
        assert_eq!(bt_a.len(), 3);
        alloc.register_full_blocks(&seq_a, &bt_a);

        // Sequence B shares the first 32 tokens with Sequence A, diverges at token 33!
        let mut seq_b: Vec<u32> = (1..=32).collect();
        seq_b.extend_from_slice(&[900, 901, 902]);
        let (mut bt_b, matched_b) = alloc.match_prefix(&seq_b);
        assert_eq!(matched_b, 32);
        assert_eq!(&bt_b[..2], &bt_a[..2], "must share physical blocks zero-copy!");
        alloc.ensure_blocks_for_tokens(&mut bt_b, seq_b.len()).unwrap();
        assert_eq!(bt_b.len(), 3);
        assert_ne!(bt_b[2], bt_a[2], "diverged tail block must be private");

        // Release both sequences: the 2 shared prefix blocks remain warm in Radix Tree,
        // while the 2 private partial blocks return to free_list immediately.
        alloc.release_sequence(&bt_a);
        alloc.release_sequence(&bt_b);
        let st = alloc.stats();
        assert_eq!(st.pinned_blocks, 0);
        assert_eq!(st.cached_prefix_blocks, 2);
        assert_eq!(st.free_blocks, 4);

        // Allocate all 6 blocks for a brand new sequence: must evict the 2 unpinned cached blocks cleanly!
        let mut bt_c = Vec::new();
        alloc.ensure_blocks_for_tokens(&mut bt_c, 6 * KV_BLOCK_SIZE).unwrap();
        assert_eq!(bt_c.len(), 6);
        assert_eq!(alloc.stats().pinned_blocks, 6);
        assert_eq!(alloc.stats().cached_prefix_blocks, 0);

        // A 7th block while all 6 are pinned must error cleanly instead of panicking.
        assert!(alloc.alloc_block().is_err());
    }
}
