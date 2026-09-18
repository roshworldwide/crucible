use crate::error::{Result, TokenizerError};
use crucible_gguf::GgufFile;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl TokenType {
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

fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && &b[..3] == b"<0x" && b[5] == b'>' {
        u8::from_str_radix(s.get(3..5)?, 16).ok()
    } else {
        None
    }
}

pub struct Vocab {
    pub(crate) tokens: Vec<String>,
    pub(crate) scores: Vec<f32>,
    pub(crate) types: Vec<TokenType>,
    pub(crate) token_to_id: HashMap<String, u32>,
    pub(crate) byte_to_id: [Option<u32>; 256],
    pub(crate) byte_val: Vec<Option<u8>>,
    pub(crate) bos_id: Option<u32>,
    pub(crate) eos_id: Option<u32>,
    pub(crate) unk_id: Option<u32>,
    pub(crate) unk_resolved: u32,
    pub(crate) add_space_prefix: bool,
}

impl Vocab {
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

    #[must_use]
    pub fn size(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    #[must_use]
    pub fn unk_id(&self) -> Option<u32> {
        self.unk_id
    }

    #[must_use]
    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    #[must_use]
    pub fn token_type(&self, id: u32) -> Option<TokenType> {
        self.types.get(id as usize).copied()
    }
}
