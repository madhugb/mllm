//! Automatic Prefix Caching (APC) for Apple Silicon Unified Memory.
//!
//! Supports two state models:
//! - **Truncatable KV caches** (Dense Transformers: Llama 3 / Qwen 2.5 / Qwen 3, and Gemma 4):
//!   Any cached snapshot sharing a common prefix of length `L` with a new prompt can be
//!   truncated O(1) / copied up to `L.min(prompt.len() - 1)` tokens.
//! - **Hybrid recurrent + KV states** (Qwen 3.5 Gated DeltaNet + Full Attention):
//!   Recurrent conv1d/SSM states cannot be rewound backwards, so snapshots are matched
//!   only on strict prefixes (`entry.len() < prompt.len() && prompt.starts_with(entry)`).

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

const CACHE_MAGIC: &[u8; 8] = b"MLLMPC01";

/// Fast little-endian binary reader over an `mmap` byte slice.
pub struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos.saturating_add(n) > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated prefix cache snapshot",
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn read_u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn read_i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn read_u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn read_usize(&mut self) -> io::Result<usize> {
        Ok(self.read_u64()? as usize)
    }

    pub fn read_u16_vec(&mut self) -> io::Result<Vec<u16>> {
        let len = self.read_usize()?;
        let bytes = self.take(len.saturating_mul(2))?;
        let mut out = vec![0u16; len];
        // Safe on little-endian Apple Silicon (and falls back cleanly via chunks).
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, ch) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = u16::from_le_bytes([ch[0], ch[1]]);
        }
        Ok(out)
    }

    pub fn read_u32_vec(&mut self) -> io::Result<Vec<u32>> {
        let len = self.read_usize()?;
        let bytes = self.take(len.saturating_mul(4))?;
        let mut out = vec![0u32; len];
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, ch) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        Ok(out)
    }

    pub fn read_f32_vec(&mut self) -> io::Result<Vec<f32>> {
        let len = self.read_usize()?;
        let bytes = self.take(len.saturating_mul(4))?;
        let mut out = vec![0.0f32; len];
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, ch) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        Ok(out)
    }
}

pub fn write_u8(w: &mut dyn Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

pub fn write_u32(w: &mut dyn Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn write_i32(w: &mut dyn Write, v: i32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn write_usize(w: &mut dyn Write, v: usize) -> io::Result<()> {
    w.write_all(&(v as u64).to_le_bytes())
}

pub fn write_u16_slice(w: &mut dyn Write, s: &[u16]) -> io::Result<()> {
    write_usize(w, s.len())?;
    #[cfg(target_endian = "little")]
    unsafe {
        let bytes = std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2);
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

pub fn write_u32_slice(w: &mut dyn Write, s: &[u32]) -> io::Result<()> {
    write_usize(w, s.len())?;
    #[cfg(target_endian = "little")]
    unsafe {
        let bytes = std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4);
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

pub fn write_f32_slice(w: &mut dyn Write, s: &[f32]) -> io::Result<()> {
    write_usize(w, s.len())?;
    #[cfg(target_endian = "little")]
    unsafe {
        let bytes = std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4);
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in s {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

/// Content-addressed 128-bit FNV-1a hash of `(model_key, tokens)` for SSD snapshot filenames.
fn content_hash_hex(model_key: &str, tokens: &[u32]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in model_key.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= (b as u64).rotate_left(3);
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    for &t in tokens {
        for b in t.to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= (b as u64).wrapping_add(0x9e);
            h2 = h2.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h1:016x}{h2:016x}")
}

fn sanitize_model_key(key: &str) -> String {
    key.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

/// Any compact KV or hybrid recurrent+KV state snapshot stored in a [`PrefixCache`].
pub trait PrefixSnapshot: Sized {
    /// Total heap memory footprint of this snapshot in bytes.
    fn byte_len(&self) -> usize;

    /// Serializes this snapshot to a binary writer for SSD-backed persistence.
    fn write_snapshot(&self, _w: &mut dyn Write) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "snapshot serialization not implemented",
        ))
    }

    /// Deserializes this snapshot from an `mmap`-backed byte slice.
    fn read_snapshot(_data: &[u8]) -> io::Result<Self> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "snapshot deserialization not implemented",
        ))
    }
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

/// Memory-bounded LRU prefix cache storing compact KV / recurrent state snapshots,
/// with optional content-addressed SSD persistence and fast `mmap` reload.
pub struct PrefixCache<S: PrefixSnapshot> {
    max_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: Vec<CacheEntry<S>>,
    hits: u64,
    misses: u64,
    total_cached_tokens_reused: u64,
    disk_dir: Option<PathBuf>,
    model_key: String,
}

impl<S: PrefixSnapshot> PrefixCache<S> {
    /// Creates an in-RAM prefix cache with a byte budget (`0` disables snapshot caching).
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            clock: 0,
            entries: Vec::new(),
            hits: 0,
            misses: 0,
            total_cached_tokens_reused: 0,
            disk_dir: None,
            model_key: String::new(),
        }
    }

    /// Creates a prefix cache backed by an SSD directory (`<disk_dir>/<model_key>/*.mllmcache`)
    /// and immediately reloads existing snapshots via `memmap2::Mmap`.
    pub fn with_disk_dir(max_bytes: usize, disk_dir: PathBuf, model_key: String) -> Self {
        let mut cache = Self::new(max_bytes);
        if max_bytes == 0 {
            return cache;
        }
        let model_dir = disk_dir.join(sanitize_model_key(&model_key));
        let _ = fs::create_dir_all(&model_dir);
        cache.disk_dir = Some(model_dir.clone());
        cache.model_key = model_key;
        let loaded = cache.load_from_disk_dir(&model_dir);
        if loaded > 0 {
            eprintln!(
                "[mllm-pcache] reloaded {} snapshot(s) ({:.1} MB) via mmap from {}",
                loaded,
                cache.used_bytes as f64 / (1024.0 * 1024.0),
                model_dir.display()
            );
        }
        cache
    }

    fn load_from_disk_dir(&mut self, dir: &Path) -> usize {
        let Ok(rd) = fs::read_dir(dir) else {
            return 0;
        };
        let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("mllmcache") {
                    return None;
                }
                let mtime = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                Some((mtime, p))
            })
            .collect();
        // Load most-recently-written snapshots first so LRU stays populated with fresh entries.
        files.sort_by_key(|b| std::cmp::Reverse(b.0));

        let mut loaded = 0usize;
        for (_, path) in files {
            if self.used_bytes >= self.max_bytes {
                break;
            }
            if let Ok((tokens, snap)) = self.read_disk_file(&path) {
                let bytes = snap.byte_len();
                if bytes > 0 && self.used_bytes + bytes <= self.max_bytes {
                    self.clock += 1;
                    self.used_bytes += bytes;
                    self.entries.push(CacheEntry {
                        tokens,
                        snapshot: snap,
                        bytes,
                        last_used: self.clock,
                    });
                    loaded += 1;
                }
            }
        }
        loaded
    }

    fn read_disk_file(&self, path: &Path) -> io::Result<(Vec<u32>, S)> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = BinReader::new(&mmap);
        let magic = r.take(8)?;
        if magic != CACHE_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
        }
        let key_len = r.read_u32()? as usize;
        let key_bytes = r.take(key_len)?;
        if key_bytes != self.model_key.as_bytes() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "model key mismatch"));
        }
        let tokens = r.read_u32_vec()?;
        let payload_len = r.read_usize()?;
        let payload = r.take(payload_len)?;
        let snap = S::read_snapshot(payload)?;
        Ok((tokens, snap))
    }

    fn persist_to_disk(&self, tokens: &[u32], snapshot: &S) {
        let Some(ref dir) = self.disk_dir else {
            return;
        };
        let hash = content_hash_hex(&self.model_key, tokens);
        let final_path = dir.join(format!("{hash}.mllmcache"));
        if final_path.is_file() {
            return;
        }
        let tmp_path = dir.join(format!("{hash}.mllmcache.tmp"));
        let mut payload = Vec::with_capacity(snapshot.byte_len().min(64 * 1024 * 1024));
        if snapshot.write_snapshot(&mut payload).is_err() {
            return;
        }
        let write_res = (|| -> io::Result<()> {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::new(file);
            w.write_all(CACHE_MAGIC)?;
            write_u32(&mut w, self.model_key.len() as u32)?;
            w.write_all(self.model_key.as_bytes())?;
            write_u32_slice(&mut w, tokens)?;
            write_usize(&mut w, payload.len())?;
            w.write_all(&payload)?;
            w.flush()?;
            Ok(())
        })();
        if write_res.is_ok() {
            let _ = fs::rename(&tmp_path, &final_path);
        } else {
            let _ = fs::remove_file(&tmp_path);
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    #[inline]
    pub fn is_disk_backed(&self) -> bool {
        self.disk_dir.is_some()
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

        self.persist_to_disk(&tokens, &snapshot);

        self.clock += 1;
        self.used_bytes += bytes;
        self.entries.push(CacheEntry {
            tokens,
            snapshot,
            bytes,
            last_used: self.clock,
        });
    }

    /// Proactively evicts least-recently-used entries until `used_bytes <= target_bytes`.
    /// Returns the number of bytes freed (used by Apple memory-pressure guards).
    pub fn evict_to_bytes(&mut self, target_bytes: usize) -> usize {
        let before = self.used_bytes;
        while self.used_bytes > target_bytes && !self.entries.is_empty() {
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
        before.saturating_sub(self.used_bytes)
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

    #[derive(Debug, PartialEq)]
    struct VecSnap(Vec<u16>);
    impl PrefixSnapshot for VecSnap {
        fn byte_len(&self) -> usize {
            self.0.len() * 2
        }
        fn write_snapshot(&self, w: &mut dyn Write) -> io::Result<()> {
            write_u16_slice(w, &self.0)
        }
        fn read_snapshot(data: &[u8]) -> io::Result<Self> {
            let mut r = BinReader::new(data);
            Ok(Self(r.read_u16_vec()?))
        }
    }

    #[test]
    fn test_ssd_mmap_prefix_cache_roundtrip_across_restart() {
        let dir = std::env::temp_dir().join(format!("mllm_pcache_ssd_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let key = "qwen4_test_model".to_string();

        {
            let mut cache = PrefixCache::with_disk_dir(4096, dir.clone(), key.clone());
            cache.insert(vec![10, 20, 30, 40], VecSnap(vec![1, 2, 3, 4, 5, 6]));
            assert_eq!(cache.stats().entries, 1);
        }

        // Simulate server restart: reload from disk via mmap
        let mut reloaded = PrefixCache::<VecSnap>::with_disk_dir(4096, dir.clone(), key);
        assert_eq!(reloaded.stats().entries, 1);
        let (snap, matched) = reloaded.lookup_truncatable(&[10, 20, 30, 40, 99]).unwrap();
        assert_eq!(matched, 4);
        assert_eq!(snap.0, vec![1, 2, 3, 4, 5, 6]);

        let _ = fs::remove_dir_all(&dir);
    }
}
