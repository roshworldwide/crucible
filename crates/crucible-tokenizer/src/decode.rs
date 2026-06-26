//! Decoding token ids back to text.

use crate::error::{Result, TokenizerError};
use crate::vocab::{TokenType, Vocab};

/// The SentencePiece meta-space marker `▁` (U+2581) that stands in for a space.
pub(crate) const SPM_SPACE: char = '\u{2581}';

impl Vocab {
    /// Decodes a token-id sequence back to text.
    ///
    /// BYTE tokens contribute their raw byte (so multi-byte UTF-8 reassembles across
    /// several byte tokens); `▁` becomes a space; CONTROL/UNKNOWN/UNUSED tokens are
    /// invisible. If `add_space_prefix`, one leading space (the encoder's prefix) is
    /// stripped.
    ///
    /// # Errors
    /// [`TokenizerError::TokenOutOfRange`] if any id is `>= size()`.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut out: Vec<u8> = Vec::new();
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
                }
                TokenType::Control | TokenType::Unknown | TokenType::Unused => {}
                TokenType::Normal | TokenType::UserDefined => {
                    if let Some(piece) = self.tokens.get(idx) {
                        out.extend_from_slice(piece.replace(SPM_SPACE, " ").as_bytes());
                    }
                }
            }
        }

        // BYTE tokens can in principle form invalid UTF-8 (only via hand-crafted input);
        // fall back to lossy rather than erroring, so decode is total over encoder output.
        let mut text = match String::from_utf8(out) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        };
        if self.add_space_prefix && text.starts_with(' ') {
            text.remove(0);
        }
        Ok(text)
    }
}
