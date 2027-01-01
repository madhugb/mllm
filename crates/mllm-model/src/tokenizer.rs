use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::error::{ModelError, Result};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Joined(String),
    Pair([String; 2]),
}

#[derive(Debug, Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct TokenizerModelJson {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeEntry>,
    #[serde(default)]
    byte_fallback: bool,
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    model: TokenizerModelJson,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    decoder: Option<serde_json::Value>,
}

/// Pure-Rust HuggingFace BPE tokenizer supporting both GPT-2 Byte-Level BPE
/// (Qwen 2.5 / Qwen 3 / Qwen 3.5 / Llama 3) and Metaspace + ByteFallback BPE (Gemma 4).
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    special_token_ids: HashMap<u32, String>,
    /// Added/special token literals sorted longest-first for greedy matching prior to BPE.
    added_literals: Vec<(String, u32)>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// True for SentencePiece/Gemma-style `▁` metaspace + `<0xNN>` byte-fallback BPE.
    metaspace_mode: bool,
    unk_token_id: Option<u32>,
}

impl BpeTokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return crate::gguf::GgufStore::open(model_dir)?.to_tokenizer();
        }
        let path = model_dir.join("tokenizer.json");
        let text = fs::read_to_string(&path).map_err(|e| {
            ModelError::Tokenizer(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let parsed: TokenizerJson = serde_json::from_str(json)?;
        let mut vocab = parsed.model.vocab;
        let mut special_token_ids = HashMap::new();
        let mut added_literals = Vec::new();

        let mut max_id: usize = vocab.values().copied().max().unwrap_or(0) as usize;
        for at in parsed.added_tokens {
            vocab.insert(at.content.clone(), at.id);
            if at.id as usize > max_id {
                max_id = at.id as usize;
            }
            if at.special {
                special_token_ids.insert(at.id, at.content.clone());
            }
            added_literals.push((at.content, at.id));
        }

        // Longest literals first so e.g. `<|im_start|>` matches before shorter prefixes.
        added_literals.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
        }

        let mut merge_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                MergeEntry::Joined(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merge_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
                MergeEntry::Pair([a, b]) => {
                    merge_ranks.insert((a, b), rank);
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let norm_has_metaspace = parsed
            .normalizer
            .as_ref()
            .is_some_and(|v| v.to_string().contains('\u{2581}'));
        let dec_has_metaspace = parsed
            .decoder
            .as_ref()
            .is_some_and(|v| {
                let s = v.to_string();
                s.contains('\u{2581}') || s.contains("ByteFallback")
            });
        let metaspace_mode = parsed.model.byte_fallback || norm_has_metaspace || dec_has_metaspace;
        let unk_token_id = vocab.get("<unk>").copied();

        Ok(Self {
            vocab,
            id_to_token,
            special_token_ids,
            added_literals,
            merge_ranks,
            byte_to_char,
            char_to_byte,
            metaspace_mode,
            unk_token_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_token_ids.contains_key(&id)
    }

    /// Encodes `text` into token IDs, matching special/added tokens verbatim.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut cursor = 0;

        while cursor < text.len() {
            let rest = &text[cursor..];
            // Check for an exact added/special token match at the current position.
            let mut matched_added = None;
            for (lit, id) in &self.added_literals {
                if !lit.is_empty() && rest.starts_with(lit.as_str()) {
                    matched_added = Some((lit.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_added {
                ids.push(id);
                cursor += len;
                continue;
            }

            // Find the next position where any added token starts so we process the plain span in between.
            let first_len = rest.chars().next().map_or(1, char::len_utf8);
            let mut next_special = text.len();
            for (lit, _) in &self.added_literals {
                if !lit.is_empty()
                    && let Some(rel) = rest[first_len..].find(lit.as_str())
                {
                    let abs = cursor + first_len + rel;
                    if abs < next_special {
                        next_special = abs;
                    }
                }
            }

            let plain = &text[cursor..next_special];
            if self.metaspace_mode {
                self.encode_metaspace_span(plain, &mut ids);
            } else {
                for piece in pre_tokenize(plain) {
                    self.encode_piece(piece, &mut ids);
                }
            }
            cursor = next_special;
        }

        ids
    }

    fn encode_metaspace_span(&self, span: &str, out: &mut Vec<u32>) {
        if span.is_empty() {
            return;
        }
        let mut symbols: Vec<String> = Vec::with_capacity(span.len());
        for ch in span.chars() {
            let mapped = if ch == ' ' { '\u{2581}' } else { ch };
            let mut tmp = [0u8; 4];
            let s = mapped.encode_utf8(&mut tmp);
            if self.vocab.contains_key(s) {
                symbols.push(s.to_string());
            } else {
                // ByteFallback: encode raw UTF-8 bytes as `<0xNN>`.
                let mut orig = [0u8; 4];
                for &b in ch.encode_utf8(&mut orig).as_bytes() {
                    symbols.push(format!("<0x{b:02X}>"));
                }
            }
        }

        let n = symbols.len();
        if n == 0 {
            return;
        }
        if n >= 2 {
            // O(N log N) linked-list + min-heap BPE merging (tie-break leftmost).
            let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
            let mut next: Vec<Option<usize>> =
                (0..n).map(|i| if i + 1 < n { Some(i + 1) } else { None }).collect();
            let mut alive = vec![true; n];
            let mut version = vec![0u32; n];
            let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();

            for i in 0..n - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    heap.push(Reverse((rank, i, 0, 0)));
                }
            }

            while let Some(Reverse((_rank, left, v_left, v_right))) = heap.pop() {
                if !alive[left] || version[left] != v_left {
                    continue;
                }
                let Some(right) = next[left] else {
                    continue;
                };
                if !alive[right] || version[right] != v_right {
                    continue;
                }

                // Merge right into left.
                let right_sym = std::mem::take(&mut symbols[right]);
                symbols[left].push_str(&right_sym);
                alive[right] = false;
                version[left] += 1;

                let after = next[right];
                next[left] = after;
                if let Some(a) = after {
                    prev[a] = Some(left);
                }

                if let Some(p) = prev[left]
                    && let Some(&r) = self
                        .merge_ranks
                        .get(&(symbols[p].clone(), symbols[left].clone()))
                {
                    heap.push(Reverse((r, p, version[p], version[left])));
                }
                if let Some(a) = next[left]
                    && let Some(&r) = self
                        .merge_ranks
                        .get(&(symbols[left].clone(), symbols[a].clone()))
                {
                    heap.push(Reverse((r, left, version[left], version[a])));
                }
            }

            let mut cur = Some(0usize);
            while let Some(idx) = cur {
                if alive[idx] {
                    if let Some(&id) = self.vocab.get(&symbols[idx]) {
                        out.push(id);
                    } else if let Some(unk) = self.unk_token_id {
                        out.push(unk);
                    }
                }
                cur = next[idx];
            }
            return;
        }

        if let Some(&id) = self.vocab.get(&symbols[0]) {
            out.push(id);
        } else if let Some(unk) = self.unk_token_id {
            out.push(unk);
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut tokens: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if tokens.len() >= 2 {
            loop {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..tokens.len() - 1 {
                    if let Some(&rank) = self.merge_ranks.get(&(tokens[i].clone(), tokens[i + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", tokens[idx], tokens[idx + 1]);
                tokens[idx] = merged;
                tokens.remove(idx + 1);
                if tokens.len() < 2 {
                    break;
                }
            }
        }

        for tok in tokens {
            if let Some(&id) = self.vocab.get(&tok) {
                out.push(id);
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32, skip_special: bool) -> Vec<u8> {
        if let Some(special) = self.special_token_ids.get(&id) {
            if skip_special {
                return Vec::new();
            }
            return special.as_bytes().to_vec();
        }
        self.decode_non_special_token_bytes(id)
    }

    /// Decodes a token while skipping control/EOS special tokens, but preserving structural
    /// reasoning and tool-call tags (`<|channel>`, `<channel|>`, `<|tool_call>`, `<tool_call|>`,
    /// `<|"|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`).
    pub fn decode_token_bytes_preserving_markers(&self, id: u32) -> Vec<u8> {
        if let Some(special) = self.special_token_ids.get(&id) {
            if is_structural_marker(special) {
                return special.as_bytes().to_vec();
            }
            return Vec::new();
        }
        self.decode_non_special_token_bytes(id)
    }

    fn decode_non_special_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
        if self.metaspace_mode {
            if let Some(byte) = parse_byte_fallback_token(tok) {
                return vec![byte];
            }
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            return bytes;
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id, skip_special));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Formats a single-turn chat prompt using ChatML (Qwen) or Llama-3 chat templates.
    pub fn format_chat(&self, model_type: &str, system: Option<&str>, user: &str) -> String {
        let mut msgs: Vec<(&str, &str)> = Vec::new();
        if let Some(sys) = system {
            msgs.push(("system", sys));
        }
        msgs.push(("user", user));
        self.format_messages(model_type, &msgs)
    }

    /// Formats a multi-turn OpenAI-style message list `[(role, content)]`.
    pub fn format_messages(&self, model_type: &str, messages: &[(&str, &str)]) -> String {
        if model_type.starts_with("gemma4") && self.token_to_id("<|turn>").is_some() {
            return self.format_gemma4_messages(messages, false);
        }
        if model_type.contains("llama") && self.token_to_id("<|start_header_id|>").is_some() {
            let mut s = String::from("<|begin_of_text|>");
            for &(role, content) in messages {
                s.push_str("<|start_header_id|>");
                s.push_str(role);
                s.push_str("<|end_header_id|>\n\n");
                s.push_str(content);
                s.push_str("<|eot_id|>");
            }
            s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            s
        } else if self.token_to_id("<|im_start|>").is_some() {
            let mut s = String::new();
            for &(role, content) in messages {
                s.push_str("<|im_start|>");
                s.push_str(role);
                s.push('\n');
                s.push_str(content);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>assistant\n");
            if model_type.starts_with("qwen3_5") {
                s.push_str("<think>\n\n</think>\n\n");
            }
            s
        } else {
            messages
                .iter()
                .map(|(_, c)| *c)
                .collect::<Vec<_>>()
                .join("\n")
        }
    }

    /// Formats messages using Gemma 4's official `<|turn>` / `<turn|>` chat template.
    pub fn format_gemma4_messages(&self, messages: &[(&str, &str)], think: bool) -> String {
        let mut s = String::from("<bos>");
        let mut idx = 0usize;
        let has_system = messages
            .first()
            .is_some_and(|(role, _)| *role == "system" || *role == "developer");
        if think || has_system {
            s.push_str("<|turn>system\n");
            if think {
                s.push_str("<|think|>\n");
            }
            if has_system {
                s.push_str(messages[0].1.trim());
                idx = 1;
            }
            s.push_str("<turn|>\n");
        }
        for &(role, content) in &messages[idx..] {
            let mapped = if role == "assistant" { "model" } else { role };
            s.push_str("<|turn>");
            s.push_str(mapped);
            s.push('\n');
            s.push_str(content.trim());
            s.push_str("<turn|>\n");
        }
        s.push_str("<|turn>model\n");
        if !think {
            s.push_str("<|channel>thought\n<channel|>");
        }
        s
    }
}

fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    let bytes = tok.as_bytes();
    if bytes.len() == 6 && &bytes[0..3] == b"<0x" && bytes[5] == b'>' {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn is_structural_marker(tok: &str) -> bool {
    matches!(
        tok,
        "<|channel>"
            | "<channel|>"
            | "<|tool_call>"
            | "<tool_call|>"
            | "<|\"|>"
            | "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecialTokenMode {
    SkipAll,
    KeepAll,
    PreserveMarkers,
}

/// Buffers incomplete multi-byte UTF-8 sequences when streaming tokens one by one.
pub struct StreamDecoder<'a> {
    tokenizer: &'a BpeTokenizer,
    mode: SpecialTokenMode,
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tokenizer: &'a BpeTokenizer, skip_special: bool) -> Self {
        Self {
            tokenizer,
            mode: if skip_special {
                SpecialTokenMode::SkipAll
            } else {
                SpecialTokenMode::KeepAll
            },
            pending: Vec::new(),
        }
    }

    /// Streams decoded UTF-8 text while skipping control/EOS special tokens,
    /// but preserving structural thought & tool-call markers.
    pub fn new_preserving_markers(tokenizer: &'a BpeTokenizer) -> Self {
        Self {
            tokenizer,
            mode: SpecialTokenMode::PreserveMarkers,
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, token_id: u32) -> String {
        let bytes = match self.mode {
            SpecialTokenMode::SkipAll => self.tokenizer.decode_token_bytes(token_id, true),
            SpecialTokenMode::KeepAll => self.tokenizer.decode_token_bytes(token_id, false),
            SpecialTokenMode::PreserveMarkers => {
                self.tokenizer.decode_token_bytes_preserving_markers(token_id)
            }
        };
        self.pending.extend_from_slice(&bytes);

        match std::str::from_utf8(&self.pending) {
            Ok(valid) => {
                let out = valid.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..valid_up_to]).into_owned();
                if e.error_len().is_none() {
                    // Incomplete trailing UTF-8 sequence — keep in buffer for next token.
                    self.pending.drain(..valid_up_to);
                } else {
                    // Invalid byte sequence — flush lossily.
                    let rest = String::from_utf8_lossy(&self.pending[valid_up_to..]).into_owned();
                    self.pending.clear();
                    return format!("{out}{rest}");
                }
                out
            }
        }
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in 33u8..=126 {
        bs.push(b);
    }
    for b in 161u8..=172 {
        bs.push(b);
    }
    for b in 174u8..=255 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

#[inline]
fn is_unicode_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

#[inline]
fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_unicode_mark(c)
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Pure-Rust exact implementation of the Qwen 2.5 / Qwen 3 / Qwen 3.5 / Qwen 4 / Llama 3
/// cl100k pre-tokenizer regex:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < text.len() {
        let rest = &text[i..];

        // 1. English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if rest.starts_with('\'')
            && let Some(len) = match_contraction(rest)
        {
            pieces.push(&text[i..i + len]);
            i += len;
            continue;
        }

        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(ch) {
            let start = i;
            i += ch_len;
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if is_letter_or_mark(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }
        if !is_crlf(ch) && !ch.is_numeric() && i + ch_len < text.len() {
            let next_ch = text[i + ch_len..].chars().next().unwrap();
            if is_letter_or_mark(next_ch) {
                let start = i;
                i += ch_len + next_ch.len_utf8();
                while i < text.len() {
                    let c = text[i..].chars().next().unwrap();
                    if is_letter_or_mark(c) {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                pieces.push(&text[start..i]);
                continue;
            }
        }

        // 3. \p{N} (single Unicode digit)
        if ch.is_numeric() {
            pieces.push(&text[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric();
        if is_punct(ch)
            || (ch == ' '
                && i + 1 < text.len()
                && is_punct(text[i + 1..].chars().next().unwrap()))
        {
            let start = i;
            if ch == ' ' {
                i += 1;
            }
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if is_punct(c) {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            while i < text.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5/6/7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        let start = i;
        let mut ws_end = i;
        let mut last_crlf_end = None;
        let mut last_ws_start = start;
        let mut ws_count = 0usize;
        while ws_end < text.len() {
            let c = text[ws_end..].chars().next().unwrap();
            if !c.is_whitespace() {
                break;
            }
            last_ws_start = ws_end;
            ws_end += c.len_utf8();
            ws_count += 1;
            if is_crlf(c) {
                last_crlf_end = Some(ws_end);
            }
        }
        if let Some(end) = last_crlf_end {
            // 5. \s*[\r\n]+
            i = end;
        } else if ws_end < text.len() && ws_count >= 2 {
            // 6. \s+(?!\S) — stop one whitespace char before the next non-whitespace char
            i = last_ws_start;
        } else {
            // 6 (at EOF) or 7 (\s+)
            i = ws_end.max(start + ch_len);
        }
        pieces.push(&text[start..i]);
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() >= 3 {
        let pair = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&pair, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 {
        let ch = b[1].to_ascii_lowercase();
        if matches!(ch, b's' | b't' | b'm' | b'd') {
            return Some(2);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_encode_decode_and_special_tokens() {
        let json = r#"{
            "model": {
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6,
                    "Ġ": 7, "w": 8, "r": 9, "d": 10, "Ġworld": 11, "Ġw": 12, "or": 13, "ld": 14, "Ġwor": 15
                },
                "merges": [
                    "h e", "l l", "he ll", "hell o",
                    "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"
                ]
            },
            "added_tokens": [
                {"id": 16, "content": "<|im_start|>", "special": true},
                {"id": 17, "content": "<|im_end|>", "special": true}
            ]
        }"#;
        // Include intermediate "hell" token so merge completes
        let json = json.replace(r#""hello": 6,"#, r#""hell": 18, "hello": 6,"#);
        let tok = BpeTokenizer::from_json_str(&json).unwrap();
        let ids = tok.encode("<|im_start|>hello world<|im_end|>");
        assert_eq!(ids, vec![16, 6, 11, 17]);
        assert_eq!(tok.decode(&ids, true), "hello world");
        assert_eq!(tok.decode(&ids, false), "<|im_start|>hello world<|im_end|>");
    }

    #[test]
    fn test_metaspace_bpe_gemma4() {
        let json = r#"{
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"}
            ]},
            "model": {
                "byte_fallback": true,
                "vocab": {
                    "<bos>": 2,
                    "H": 10, "e": 11, "l": 12, "o": 13, "He": 14, "ll": 15, "Hell": 16, "Hello": 17,
                    ",": 18, "▁": 19, "w": 20, "r": 21, "d": 22, "▁w": 23, "or": 24, "ld": 25, "▁wor": 26, "▁world": 27,
                    "!": 28, "<0xF0>": 29, "<0x9F>": 30, "<0x9A>": 31, "<0x80>": 32
                },
                "merges": [
                    ["H", "e"], ["l", "l"], ["He", "ll"], ["Hell", "o"],
                    ["▁", "w"], ["o", "r"], ["l", "d"], ["▁w", "or"], ["▁wor", "ld"]
                ]
            },
            "added_tokens": [
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 105, "content": "<|turn>", "special": true}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        let ids = tok.encode("<bos><|turn>Hello, world!🚀");
        assert_eq!(ids, vec![2, 105, 17, 18, 27, 28, 29, 30, 31, 32]);
        assert_eq!(tok.decode(&ids, true), "Hello, world!🚀");
    }

    #[test]
    fn test_cl100k_qwen_pre_tokenize_paths_code_and_utf8() {
        assert_eq!(
            pre_tokenize("/Users/dev/code/demo/demo-server/src/index.ts"),
            vec!["/Users", "/dev", "/code", "/demo", "/demo", "-server", "/src", "/index", ".ts"]
        );
        assert_eq!(
            pre_tokenize("README.txt boxcli.py local_processor.py"),
            vec!["README", ".txt", " boxcli", ".py", " local", "_processor", ".py"]
        );
        assert_eq!(
            pre_tokenize("<function=read>\n<parameter=path>\n  foo.\n\nbar"),
            vec!["<function", "=read", ">\n", "<parameter", "=path", ">\n", " ", " foo", ".\n\n", "bar"]
        );
        assert_eq!(
            pre_tokenize("don't   123"),
            vec!["don", "'t", "  ", " ", "1", "2", "3"]
        );
        // Multi-byte UTF-8 right after an added token must not panic on char boundaries.
        let json = r#"{
            "model": {"vocab": {"h": 0}, "merges": []},
            "added_tokens": [{"id": 1, "content": "<|im_start|>", "special": true}]
        }"#;
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        let _ = tok.encode("<|im_start|>— hello <|im_start|>");
    }
}
