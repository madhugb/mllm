use std::collections::HashMap;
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
}

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    model: TokenizerModelJson,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

/// Pure-Rust HuggingFace Byte-Level BPE tokenizer (supports Qwen 2.5 / Qwen 3 / Llama 3).
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    special_token_ids: HashMap<u32, String>,
    /// Added/special token literals sorted longest-first for greedy matching prior to BPE.
    added_literals: Vec<(String, u32)>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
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

        Ok(Self {
            vocab,
            id_to_token,
            special_token_ids,
            added_literals,
            merge_ranks,
            byte_to_char,
            char_to_byte,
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
            let mut next_special = text.len();
            for (lit, _) in &self.added_literals {
                if !lit.is_empty()
                    && let Some(rel) = rest[1..].find(lit.as_str())
                {
                    let abs = cursor + 1 + rel;
                    if abs < next_special {
                        next_special = abs;
                    }
                }
            }

            let plain = &text[cursor..next_special];
            for piece in pre_tokenize(plain) {
                self.encode_piece(piece, &mut ids);
            }
            cursor = next_special;
        }

        ids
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
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return Vec::new();
        };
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
}

/// Buffers incomplete multi-byte UTF-8 sequences when streaming tokens one by one.
pub struct StreamDecoder<'a> {
    tokenizer: &'a BpeTokenizer,
    skip_special: bool,
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tokenizer: &'a BpeTokenizer, skip_special: bool) -> Self {
        Self {
            tokenizer,
            skip_special,
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, token_id: u32) -> String {
        let bytes = self.tokenizer.decode_token_bytes(token_id, self.skip_special);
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

/// Pure-Rust GPT-4 / Qwen2.5 / Llama-3 style pre-tokenizer (cl100k-like boundaries).
fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < text.len() {
        let rest = &text[i..];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if rest.starts_with('\'')
            && let Some(len) = match_contraction(rest)
        {
            pieces.push(&text[i..i + len]);
            i += len;
            continue;
        }

        let ch = rest.chars().next().unwrap();

        // 2. Newline runs (\r or \n)
        if ch == '\n' || ch == '\r' {
            let start = i;
            while i < text.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                i += 1;
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 3. Individual ASCII digits (matches Qwen2.5/Qwen3 `\p{N}`)
        if ch.is_ascii_digit() {
            pieces.push(&text[i..i + 1]);
            i += 1;
            continue;
        }

        // 4. Optional single leading non-newline space before letters or punctuation
        if ch == ' ' {
            let after_space = i + 1;
            if after_space < text.len() {
                let next_ch = text[after_space..].chars().next().unwrap();
                if next_ch.is_alphabetic() {
                    let start = i;
                    i = after_space;
                    while i < text.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                } else if !next_ch.is_whitespace() && !next_ch.is_ascii_digit() {
                    // Space + punctuation run
                    let start = i;
                    i = after_space;
                    while i < text.len() {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphabetic() && !c.is_ascii_digit() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
            // Standalone whitespace run (excluding newlines)
            let start = i;
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\n' && c != '\r' {
                    // Keep last space attached to following word if multiple spaces precede a word
                    let next_i = i + c.len_utf8();
                    if next_i < text.len() && i > start {
                        let peek = text[next_i..].chars().next().unwrap();
                        if !peek.is_whitespace() {
                            break;
                        }
                    }
                    i = next_i;
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 5. Letters run
        if ch.is_alphabetic() {
            let start = i;
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 6. Other whitespace (tabs, etc.)
        if ch.is_whitespace() {
            let start = i;
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\n' && c != '\r' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
            continue;
        }

        // 7. Punctuation / symbol run
        let start = i;
        while i < text.len() {
            let c = text[i..].chars().next().unwrap();
            if !c.is_whitespace() && !c.is_alphabetic() && !c.is_ascii_digit() {
                i += c.len_utf8();
            } else {
                break;
            }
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
}
