//! BPE tokenizer with special-token handling.
//!
//! Implements the SentencePiece-style (`llama`-type) tokenizer used by llama.cpp's
//! `LLAMA_VOCAB_TYPE_SPM`, loaded from a GGUF file's `tokenizer.ggml.*` metadata.
//! Covers Mistral / Llama 2. No `unsafe`; needs no regex. See `CLAUDE.md`.
//!
//! **Status:** Milestone 4 — vocab loading + decode (M4a); SPM encode lands in M4b.
//! The gpt2/byte-level BPE family (Llama 3 / Qwen2) and special-token-aware parsing are
//! later milestones.

mod decode;
mod error;
mod vocab;

pub use error::{Result, TokenizerError};
pub use vocab::{TokenType, Vocab};

use crucible_gguf::GgufFile;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-tokenizer";

/// A loaded SentencePiece tokenizer: encode text ↔ decode token ids.
pub struct Tokenizer {
    vocab: Vocab,
}

impl Tokenizer {
    /// Loads a tokenizer from a GGUF file's tokenizer metadata.
    ///
    /// # Errors
    /// See [`Vocab::from_gguf`].
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        Ok(Self {
            vocab: Vocab::from_gguf(g)?,
        })
    }

    /// Decodes a token-id sequence back to text.
    ///
    /// # Errors
    /// [`TokenizerError::TokenOutOfRange`] if any id is `>= vocab_size`.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.vocab.decode(ids)
    }

    /// The vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.size()
    }

    /// The beginning-of-sequence token id, if declared.
    #[must_use]
    pub fn bos_id(&self) -> Option<u32> {
        self.vocab.bos_id()
    }

    /// The end-of-sequence token id, if declared.
    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.vocab.eos_id()
    }

    /// The unknown token id, if declared.
    #[must_use]
    pub fn unk_id(&self) -> Option<u32> {
        self.vocab.unk_id()
    }

    /// Borrows the underlying vocabulary.
    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Minimal little-endian GGUF builder + a toy SPM vocab for tokenizer tests.

    /// Id of the first byte-fallback token (`<0x00>`) in [`toy_spm_gguf`].
    pub(crate) const BYTE_BASE: u32 = 11;

    pub(crate) struct GgufBuilder {
        kv: Vec<u8>,
        kv_count: u64,
    }

    impl GgufBuilder {
        pub(crate) fn new() -> Self {
            Self {
                kv: Vec::new(),
                kv_count: 0,
            }
        }
        fn string(&mut self, s: &str) {
            self.kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
            self.kv.extend_from_slice(s.as_bytes());
        }
        pub(crate) fn kv_string(&mut self, key: &str, v: &str) {
            self.string(key);
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            self.string(v);
            self.kv_count += 1;
        }
        pub(crate) fn kv_u32(&mut self, key: &str, v: u32) {
            self.string(key);
            self.kv.extend_from_slice(&4u32.to_le_bytes());
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.kv_count += 1;
        }
        pub(crate) fn kv_bool(&mut self, key: &str, v: bool) {
            self.string(key);
            self.kv.extend_from_slice(&7u32.to_le_bytes());
            self.kv.push(u8::from(v));
            self.kv_count += 1;
        }
        pub(crate) fn kv_string_array(&mut self, key: &str, vals: &[String]) {
            self.string(key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&8u32.to_le_bytes()); // element STRING
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for v in vals {
                self.string(v);
            }
            self.kv_count += 1;
        }
        pub(crate) fn kv_f32_array(&mut self, key: &str, vals: &[f32]) {
            self.string(key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&6u32.to_le_bytes()); // element FLOAT32
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                self.kv.extend_from_slice(&x.to_le_bytes());
            }
            self.kv_count += 1;
        }
        pub(crate) fn kv_i32_array(&mut self, key: &str, vals: &[i32]) {
            self.string(key);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&5u32.to_le_bytes()); // element INT32
            self.kv
                .extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                self.kv.extend_from_slice(&(x as u32).to_le_bytes());
            }
            self.kv_count += 1;
        }
        pub(crate) fn build(self) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
            buf.extend_from_slice(&self.kv_count.to_le_bytes());
            buf.extend_from_slice(&self.kv);
            while !buf.len().is_multiple_of(32) {
                buf.push(0);
            }
            buf
        }
    }

    /// A toy SPM "llama" vocab: control/unk tokens, a few mergeable pieces (so
    /// `encode("hello") == [9, 10, 7]`), and the 256 `<0xNN>` byte-fallback tokens.
    pub(crate) fn toy_spm_gguf() -> Vec<u8> {
        // (piece, type_code, score)
        let mut entries: Vec<(String, i32, f32)> = vec![
            ("<unk>".into(), 2, 0.0),
            ("<s>".into(), 3, 0.0),
            ("</s>".into(), 3, 0.0),
            ("\u{2581}".into(), 1, -2.0),  // ▁
            ("\u{2581}h".into(), 1, -1.0), // ▁h
            ("e".into(), 1, -3.0),
            ("l".into(), 1, -3.0),
            ("o".into(), 1, -3.0),
            ("he".into(), 1, -0.5),
            ("\u{2581}he".into(), 1, -0.2), // ▁he
            ("ll".into(), 1, -0.8),
        ];
        debug_assert_eq!(entries.len() as u32, BYTE_BASE);
        for b in 0u16..256 {
            entries.push((format!("<0x{b:02X}>"), 6, -5.0));
        }

        let tokens: Vec<String> = entries.iter().map(|e| e.0.clone()).collect();
        let types: Vec<i32> = entries.iter().map(|e| e.1).collect();
        let scores: Vec<f32> = entries.iter().map(|e| e.2).collect();

        let mut b = GgufBuilder::new();
        b.kv_string("tokenizer.ggml.model", "llama");
        b.kv_string_array("tokenizer.ggml.tokens", &tokens);
        b.kv_f32_array("tokenizer.ggml.scores", &scores);
        b.kv_i32_array("tokenizer.ggml.token_type", &types);
        b.kv_u32("tokenizer.ggml.bos_token_id", 1);
        b.kv_u32("tokenizer.ggml.eos_token_id", 2);
        b.kv_u32("tokenizer.ggml.unknown_token_id", 0);
        b.kv_bool("tokenizer.ggml.add_space_prefix", true);
        b.build()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{toy_spm_gguf, GgufBuilder, BYTE_BASE};
    use super::{Tokenizer, TokenizerError};
    use crucible_gguf::GgufFile;

    fn toy() -> Tokenizer {
        let g = GgufFile::from_bytes(&toy_spm_gguf()).unwrap();
        Tokenizer::from_gguf(&g).unwrap()
    }

    fn byte_id(b: u8) -> u32 {
        BYTE_BASE + u32::from(b)
    }

    #[test]
    fn loads_vocab() {
        let t = toy();
        assert_eq!(t.vocab_size(), 267); // 11 + 256 byte tokens
        assert_eq!(t.bos_id(), Some(1));
        assert_eq!(t.eos_id(), Some(2));
        assert_eq!(t.unk_id(), Some(0));
    }

    #[test]
    fn decode_known_pieces() {
        let t = toy();
        // "▁he" + "ll" + "o" → " hello" → strip leading → "hello".
        assert_eq!(t.decode(&[9, 10, 7]).unwrap(), "hello");
        // control tokens (BOS/EOS) are invisible.
        assert_eq!(t.decode(&[1, 9, 10, 7, 2]).unwrap(), "hello");
        assert_eq!(t.decode(&[]).unwrap(), "");
    }

    #[test]
    fn decode_byte_tokens_reassemble_utf8() {
        let t = toy();
        // "▁" + bytes of 'é' (U+00E9 = C3 A9) → " é" → strip → "é".
        let ids = [3, byte_id(0xC3), byte_id(0xA9)];
        assert_eq!(t.decode(&ids).unwrap(), "é");
    }

    #[test]
    fn decode_rejects_out_of_range() {
        let t = toy();
        assert!(matches!(
            t.decode(&[9999]),
            Err(TokenizerError::TokenOutOfRange {
                id: 9999,
                vocab: 267
            })
        ));
    }

    #[test]
    fn rejects_non_llama_model() {
        let mut b = GgufBuilder::new();
        b.kv_string("tokenizer.ggml.model", "gpt2");
        let g = GgufFile::from_bytes(&b.build()).unwrap();
        assert!(matches!(
            Tokenizer::from_gguf(&g),
            Err(TokenizerError::UnsupportedModel(_))
        ));
    }

    #[test]
    fn rejects_missing_scores() {
        let mut b = GgufBuilder::new();
        b.kv_string("tokenizer.ggml.model", "llama");
        b.kv_string_array("tokenizer.ggml.tokens", &["a".to_string()]);
        b.kv_i32_array("tokenizer.ggml.token_type", &[1]);
        let g = GgufFile::from_bytes(&b.build()).unwrap();
        assert!(matches!(
            Tokenizer::from_gguf(&g),
            Err(TokenizerError::MissingMetadata("tokenizer.ggml.scores"))
        ));
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
