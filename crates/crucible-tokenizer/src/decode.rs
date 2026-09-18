use crate::error::{Result, TokenizerError};
use crate::vocab::{TokenType, Vocab};

pub(crate) const SPM_SPACE: char = '\u{2581}';

impl Vocab {
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut out: Vec<u8> = Vec::new();
        let mut first_visible = true;
        for &id in ids {
            let idx = id as usize;
            let ty = self
                .types
                .get(idx)
                .copied()
                .ok_or(TokenizerError::TokenOutOfRange {
                    id,
                    vocab: self.tokens.len(),
                })?;
            match ty {
                TokenType::Byte => {
                    if let Some(&Some(b)) = self.byte_val.get(idx) {
                        out.push(b);
                    }
                    first_visible = false;
                }
                TokenType::Control | TokenType::Unknown | TokenType::Unused => {}
                TokenType::Normal | TokenType::UserDefined => {
                    if let Some(piece) = self.tokens.get(idx) {
                        let piece: &str = if first_visible && self.add_space_prefix {
                            piece.strip_prefix(SPM_SPACE).unwrap_or(piece.as_str())
                        } else {
                            piece.as_str()
                        };
                        out.extend_from_slice(piece.replace(SPM_SPACE, " ").as_bytes());
                    }
                    first_visible = false;
                }
            }
        }

        let text = match String::from_utf8(out) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        };
        Ok(text)
    }
}
