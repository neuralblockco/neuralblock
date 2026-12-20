//! The byte-level BPE tokenizer of a Hugging Face `tokenizer.json` (model type `BPE`, byte-level pre-tokenizer and
//! decoder: the Comma v0.1 tokenizer), plus the 128 reserved IDs of the NeuralHash rules by name.
//!
//! Encoding splits the text into pre-tokens with the GPT-2 rule (contractions, letter runs, digit runs, other symbol
//! runs, each optionally after one space, and whitespace runs), maps each pre-token's UTF-8 bytes to the byte-level
//! alphabet and applies the merges by rank. This rule is written out with Unicode character classes rather than taken
//! from the file's regular expression, so a few rare strings may split differently from the reference
//! implementation: the result is still a valid encoding of the same text (non-consensus). Decoding is exact.
//! Special tokens are never produced from text: they are inserted by ID.

use std::collections::HashMap;

use crate::json::{self, Json};

/// The vocabulary size of the chain's model: 64,000 Comma IDs plus 128 reserved.
pub const RESERVED_FIRST: u32 = 64_000;

/// Longest pre-token (in bytes) the merges are applied to; a longer one is encoded byte by byte (linear time).
pub const MAX_BPE_WORD: usize = 256;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    pieces: Vec<Option<String>>,
    merges: HashMap<(String, String), usize>,
    /// Byte-level alphabet: byte -> char, and back.
    b2c: [char; 256],
    c2b: HashMap<char, u8>,
    specials: HashMap<u32, String>,
}

/// GPT-2's map of the 256 byte values to printable characters.
fn byte_alphabet() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).expect("a Latin-1 character")
        } else {
            n += 1;
            char::from_u32(255 + n).expect("a character above U+00FF")
        };
    }
    out
}

impl Tokenizer {
    /// Loads a `tokenizer.json` text.
    pub fn from_json(text: &str) -> Result<Tokenizer, String> {
        let root = json::parse(text)?;
        let model = root.get("model").ok_or("no model in tokenizer.json")?;
        if model.get("type").and_then(Json::as_str).is_some_and(|t| t != "BPE") {
            return Err("only BPE tokenizers are supported".into());
        }
        let mut vocab = HashMap::new();
        for (k, v) in model.get("vocab").and_then(Json::as_obj).ok_or("no vocab in tokenizer.json")? {
            let id = v.as_f64().ok_or("a vocab id is not a number")?;
            vocab.insert(k.clone(), id as u32);
        }
        let mut merges = HashMap::new();
        for (rank, m) in
            model.get("merges").and_then(Json::as_arr).ok_or("no merges in tokenizer.json")?.iter().enumerate()
        {
            let pair = match m {
                Json::Str(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())),
                Json::Arr(a) if a.len() == 2 => match (a[0].as_str(), a[1].as_str()) {
                    (Some(x), Some(y)) => Some((x.to_string(), y.to_string())),
                    _ => None,
                },
                _ => None,
            };
            let pair = pair.ok_or("a merge is neither \"a b\" nor [a, b]")?;
            merges.entry(pair).or_insert(rank);
        }
        let mut specials = HashMap::new();
        if let Some(added) = root.get("added_tokens").and_then(Json::as_arr) {
            for t in added {
                let id = t.get("id").and_then(Json::as_f64);
                let content = t.get("content").and_then(Json::as_str);
                if let (Some(id), Some(content)) = (id, content)
                    && t.get("special").and_then(Json::as_bool).unwrap_or(true)
                {
                    specials.insert(id as u32, content.to_string());
                }
            }
        }
        // The reserved IDs (the NeuralHash rules), whatever the file says.
        let names = ["<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"];
        for i in 0..128u32 {
            let name = names.get(i as usize).map_or_else(|| format!("<|reserved_{i}|>"), |s| s.to_string());
            specials.insert(RESERVED_FIRST + i, name);
        }
        let size = vocab.values().copied().chain(specials.keys().copied()).max().map_or(0, |m| m as usize + 1);
        let mut pieces = vec![None; size];
        for (k, &v) in &vocab {
            pieces[v as usize] = Some(k.clone());
        }
        let b2c = byte_alphabet();
        let c2b = b2c.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer { vocab, pieces, merges, b2c, c2b, specials })
    }

    /// The number of IDs (the largest ID plus one).
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The token IDs of `text` (no special tokens).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in pretokenize(text) {
            let mapped: Vec<String> = piece.bytes().map(|b| self.b2c[b as usize].to_string()).collect();
            // The merge loop is quadratic in a word's length: a word longer than MAX_BPE_WORD bytes (no real word is)
            // is encoded as its byte symbols, in linear time (review 4: one long word could stall `askmodel`).
            let syms = if mapped.len() > MAX_BPE_WORD { mapped } else { self.bpe(mapped) };
            for sym in syms {
                if let Some(&id) = self.vocab.get(&sym) {
                    out.push(id);
                } else {
                    // Not in the vocabulary (a broken file): fall back to the single byte symbols.
                    out.extend(sym.chars().filter_map(|c| self.vocab.get(&c.to_string()).copied()));
                }
            }
        }
        out
    }

    fn bpe(&self, mut syms: Vec<String>) -> Vec<String> {
        while syms.len() > 1 {
            let best = (0..syms.len() - 1)
                .filter_map(|i| self.merges.get(&(syms[i].clone(), syms[i + 1].clone())).map(|&r| (r, i)))
                .min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        syms
    }

    /// The text of `ids`: byte-level tokens decoded exactly, special tokens by name, invalid UTF-8 replaced.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(name) = self.specials.get(&id) {
                bytes.extend_from_slice(name.as_bytes());
            } else if let Some(Some(p)) = self.pieces.get(id as usize) {
                bytes.extend(p.chars().filter_map(|c| self.c2b.get(&c).copied()));
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The UTF-8 length of the text of `ids` without special tokens (for bits per byte).
    pub fn byte_len(&self, ids: &[u32]) -> usize {
        ids.iter()
            .filter(|id| !self.specials.contains_key(id))
            .filter_map(|&id| self.pieces.get(id as usize).and_then(Option::as_ref))
            .map(|p| p.chars().filter(|c| self.c2b.contains_key(c)).count())
            .sum()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// GPT-2's pre-tokenizer rule (see the module comment).
fn pretokenize(text: &str) -> Vec<&str> {
    let s: Vec<(usize, char)> = text.char_indices().collect();
    let end = |k: usize| if k < s.len() { s[k].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i].1;
        // contractions
        if c == '\'' {
            let rest = &text[s[i].0..];
            if let Some(m) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].iter().find(|m| rest.starts_with(**m)) {
                out.push(&text[s[i].0..s[i].0 + m.len()]);
                i += m.chars().count();
                continue;
            }
        }
        // one optional space before a letter, digit or symbol run
        let (j, k) = if c == ' ' && i + 1 < s.len() && class(s[i + 1].1) != Class::Space { (i + 1, i) } else { (i, i) };
        let cl = class(s[j].1);
        if cl != Class::Space {
            let mut e = j + 1;
            while e < s.len() && class(s[e].1) == cl {
                e += 1;
            }
            out.push(&text[s[k].0..end(e)]);
            i = e;
            continue;
        }
        // whitespace: a run, leaving its last space to the next word when one follows
        let mut e = i + 1;
        while e < s.len() && class(s[e].1) == Class::Space {
            e += 1;
        }
        if e < s.len() && e - i > 1 && s[e - 1].1 == ' ' {
            e -= 1;
        }
        out.push(&text[s[i].0..end(e)]);
        i = e;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Tokenizer {
        // bytes h, e, l, o, space (as Ġ) and merges "h e", "l l", "he ll", "hell o", "Ġ h"
        let text = r#"{"model": {"type": "BPE", "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "he": 5,
            "ll": 6, "hell": 7, "hello": 8, "Ġh": 9},
            "merges": ["h e", "l l", "he ll", "hell o", "Ġ h"]},
            "added_tokens": [{"id": 10, "content": "<|end_of_text|>", "special": true}]}"#;
        Tokenizer::from_json(text).expect("toy tokenizer")
    }

    #[test]
    fn merges_apply_by_rank_and_decode_inverts() {
        let t = toy();
        assert_eq!(t.encode("hello"), vec![8]);
        // " hello" is Ġ h e l l o: "h e" (rank 0) first, so "Ġ h" (rank 4) never applies
        assert_eq!(t.encode("hello hello"), vec![8, 4, 8]);
        assert_eq!(t.encode("hell"), vec![7]);
        assert_eq!(t.decode(&[8, 9, 1, 6, 3]), "hello hello");
        assert_eq!(t.decode(&[8, crate::IM_END]), "hello<|im_end|>");
        assert_eq!(t.byte_len(&[8, crate::IM_END]), 5);
    }

    #[test]
    fn pretokens_follow_the_gpt2_rule() {
        assert_eq!(pretokenize("Hi there, it's 2026!"), vec!["Hi", " there", ",", " it", "'s", " 2026", "!"]);
        assert_eq!(pretokenize("a  b\n"), vec!["a", " ", " b", "\n"]);
    }
}
