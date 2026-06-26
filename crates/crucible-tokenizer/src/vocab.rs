//! The SPM vocabulary: token data loaded from GGUF, plus lookup indexes.

use crate::error::{Result, TokenizerError};
use crucible_gguf::GgufFile;
use std::collections::HashMap;

/// SPM token classes (the `tokenizer.ggml.token_type` codes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// Ordinary mergeable piece (code 1).
    Normal,
    /// The unknown / `<unk>` token (code 2).
    Unknown,
    /// Control token, e.g. `<s>` / `</s>` — invisible in decoded text (code 3).
    Control,
    /// User-defined / added token (code 4).
    UserDefined,
    /// Unused slot (code 5).
    Unused,
    /// Single-byte token `<0xNN>` used for byte fallback (code 6).
    Byte,
}

impl TokenType {
    /// Maps a GGUF `token_type` code to a [`TokenType`].
    ///
    /// # Errors
    /// [`TokenizerError::UnknownTokenType`] for an unrecognized code.
    pub fn from_code(code: i32) -> Result<Self> {
        Ok(match code {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => return Err(TokenizerError::UnknownTokenType(other)),
        })
    }
}

/// Parses a byte-fallback token string `"<0xNN>"` into its raw byte value.
fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
        u8::from_str_radix(s.get(3..5)?, 16).ok()
    } else {
        None
    }
}

/// A loaded SentencePiece ("llama") vocabulary.
pub struct Vocab {
    pub(crate) tokens: Vec<String>,
    /// Merge scores. Read by SPM encode (M4b).
    #[expect(dead_code, reason = "read by SPM encode (M4b)")]
    pub(crate) scores: Vec<f32>,
    pub(crate) types: Vec<TokenType>,
    /// Exact piece → id, for bigram lookup. Read by SPM encode (M4b).
    #[expect(dead_code, reason = "read by SPM encode (M4b)")]
    pub(crate) token_to_id: HashMap<String, u32>,
    /// Raw byte 0..=255 → id of its `<0xNN>` token. Read by byte fallback (M4b).
    #[expect(dead_code, reason = "read by SPM encode (M4b)")]
    pub(crate) byte_to_id: [Option<u32>; 256],
    /// id → raw byte value, for BYTE-typed tokens (used by decode).
    pub(crate) byte_val: Vec<Option<u8>>,
    pub(crate) bos_id: Option<u32>,
    pub(crate) eos_id: Option<u32>,
    pub(crate) unk_id: Option<u32>,
    /// `unk_id` resolved to a concrete id (default 0) for panic-free fallback (M4b).
    #[expect(dead_code, reason = "read by SPM encode (M4b)")]
    pub(crate) unk_resolved: u32,
    /// Whether to prepend a leading `▁` on encode / strip it on decode.
    pub(crate) add_space_prefix: bool,
}

impl Vocab {
    /// Loads an SPM (`llama`) vocabulary from a GGUF file's tokenizer metadata.
    ///
    /// # Errors
    /// [`TokenizerError::UnsupportedModel`] unless `tokenizer.ggml.model == "llama"`;
    /// [`TokenizerError::MissingMetadata`] for an absent required array;
    /// [`TokenizerError::VocabLengthMismatch`] / [`TokenizerError::UnknownTokenType`].
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let md = g.metadata();
        let model = md
            .get_string("tokenizer.ggml.model")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.model"))?;
        if model != "llama" {
            return Err(TokenizerError::UnsupportedModel(model.to_owned()));
        }

        let tokens = md
            .get_string_array("tokenizer.ggml.tokens")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.tokens"))?;
        let scores = md
            .get_f32_array("tokenizer.ggml.scores")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.scores"))?;
        let type_codes = md
            .get_i32_array("tokenizer.ggml.token_type")
            .ok_or(TokenizerError::MissingMetadata("tokenizer.ggml.token_type"))?;

        if tokens.len() != scores.len() || tokens.len() != type_codes.len() {
            return Err(TokenizerError::VocabLengthMismatch {
                tokens: tokens.len(),
                scores: scores.len(),
                types: type_codes.len(),
            });
        }

        let mut types = Vec::with_capacity(type_codes.len());
        for &code in type_codes {
            types.push(TokenType::from_code(code)?);
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut byte_to_id = [None; 256];
        let mut byte_val = vec![None; tokens.len()];
        for (id, (piece, &ty)) in tokens.iter().zip(&types).enumerate() {
            let id = id as u32;
            // First id wins on duplicate pieces, for deterministic lookup.
            token_to_id.entry(piece.clone()).or_insert(id);
            if ty == TokenType::Byte {
                if let Some(b) = parse_byte_token(piece) {
                    byte_to_id[b as usize] = Some(id);
                    byte_val[id as usize] = Some(b);
                }
            }
        }

        let bos_id = md.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = md.get_u32("tokenizer.ggml.eos_token_id");
        let unk_id = md.get_u32("tokenizer.ggml.unknown_token_id");
        let add_space_prefix = md
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(true);

        Ok(Self {
            tokens: tokens.to_vec(),
            scores: scores.to_vec(),
            types,
            token_to_id,
            byte_to_id,
            byte_val,
            bos_id,
            eos_id,
            unk_id,
            unk_resolved: unk_id.unwrap_or(0),
            add_space_prefix,
        })
    }

    /// Number of tokens in the vocabulary.
    #[must_use]
    pub fn size(&self) -> usize {
        self.tokens.len()
    }

    /// The beginning-of-sequence token id, if declared.
    #[must_use]
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    /// The end-of-sequence token id, if declared.
    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// The unknown token id, if declared.
    #[must_use]
    pub fn unk_id(&self) -> Option<u32> {
        self.unk_id
    }

    /// The piece string for `id`, if in range.
    #[must_use]
    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The token type for `id`, if in range.
    #[must_use]
    pub fn token_type(&self, id: u32) -> Option<TokenType> {
        self.types.get(id as usize).copied()
    }
}
