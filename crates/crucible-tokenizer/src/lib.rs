mod decode;
mod encode;
mod error;
mod vocab;

pub use error::{Result, TokenizerError};
pub use vocab::{TokenType, Vocab};

use crucible_gguf::GgufFile;

pub const CRATE_NAME: &str = "crucible-tokenizer";

pub struct Tokenizer {
    vocab: Vocab,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        Ok(Self {
            vocab: Vocab::from_gguf(g)?,
        })
    }

    #[must_use]
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        self.vocab.encode(text, add_bos, add_eos)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.vocab.decode(ids)
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.size()
    }

    #[must_use]
    pub fn bos_id(&self) -> Option<u32> {
        self.vocab.bos_id()
    }

    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.vocab.eos_id()
    }

    #[must_use]
    pub fn unk_id(&self) -> Option<u32> {
        self.vocab.unk_id()
    }

    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }
}

#[cfg(test)]
pub(crate) mod test_support {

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
            self.kv.extend_from_slice(&8u32.to_le_bytes());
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
            self.kv.extend_from_slice(&6u32.to_le_bytes());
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
            self.kv.extend_from_slice(&5u32.to_le_bytes());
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
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&self.kv_count.to_le_bytes());
            buf.extend_from_slice(&self.kv);
            while !buf.len().is_multiple_of(32) {
                buf.push(0);
            }
            buf
        }
    }

    pub(crate) fn toy_spm_gguf() -> Vec<u8> {
        let mut entries: Vec<(String, i32, f32)> = vec![
            ("<unk>".into(), 2, 0.0),
            ("<s>".into(), 3, 0.0),
            ("</s>".into(), 3, 0.0),
            ("\u{2581}".into(), 1, -2.0),
            ("\u{2581}h".into(), 1, -1.0),
            ("e".into(), 1, -3.0),
            ("l".into(), 1, -3.0),
            ("o".into(), 1, -3.0),
            ("he".into(), 1, -0.5),
            ("\u{2581}he".into(), 1, -0.2),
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
        assert_eq!(t.vocab_size(), 267);
        assert_eq!(t.bos_id(), Some(1));
        assert_eq!(t.eos_id(), Some(2));
        assert_eq!(t.unk_id(), Some(0));
    }

    #[test]
    fn decode_known_pieces() {
        let t = toy();
        assert_eq!(t.decode(&[9, 10, 7]).unwrap(), "hello");
        assert_eq!(t.decode(&[1, 9, 10, 7, 2]).unwrap(), "hello");
        assert_eq!(t.decode(&[]).unwrap(), "");
    }

    #[test]
    fn decode_byte_tokens_reassemble_utf8() {
        let t = toy();
        let ids = [3, byte_id(0xC3), byte_id(0xA9)];
        assert_eq!(t.decode(&ids).unwrap(), "é");
    }

    #[test]
    fn decode_preserves_leading_space_content() {
        let t = toy();
        assert_eq!(t.decode(&[byte_id(0x20)]).unwrap(), " ");
        assert_eq!(t.decode(&[byte_id(0x20), 5]).unwrap(), " e");
        assert_eq!(t.decode(&[9, 10, 7]).unwrap(), "hello");
        assert_eq!(t.decode(&t.encode(" e", false, false)).unwrap(), " e");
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
    fn encode_hello_matches_hand_trace() {
        let t = toy();
        assert_eq!(t.encode("hello", false, false), vec![9, 10, 7]);
        assert_eq!(t.encode("h", false, false), vec![4]);
        assert_eq!(t.encode("", false, false), vec![3]);
    }

    #[test]
    fn encode_with_bos_eos() {
        let t = toy();
        let ids = t.encode("hello", true, true);
        assert_eq!(ids.first(), Some(&1));
        assert_eq!(ids.last(), Some(&2));
        assert_eq!(&ids[1..ids.len() - 1], &[9, 10, 7]);
    }

    #[test]
    fn encode_byte_fallback_round_trips() {
        let t = toy();
        let ids = t.encode("é", false, false);
        assert!(ids.contains(&byte_id(0xC3)) && ids.contains(&byte_id(0xA9)));
        assert_eq!(t.decode(&ids).unwrap(), "é");
    }

    #[test]
    fn encode_is_deterministic() {
        let t = toy();
        assert_eq!(
            t.encode("hello well", false, false),
            t.encode("hello well", false, false)
        );
    }

    mod proptests {
        use super::toy;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn decode_encode_round_trips(
                s in any::<String>().prop_map(|s| s.replace('\u{2581}', ""))
            ) {
                let t = toy();
                let ids = t.encode(&s, false, false);
                prop_assert_eq!(t.decode(&ids).unwrap(), s);
            }

            #[test]
            fn encode_decode_is_idempotent(s in "[hel o]{0,40}") {
                let t = toy();
                let ids = t.encode(&s, false, false);
                let text = t.decode(&ids).unwrap();
                prop_assert_eq!(t.encode(&text, false, false), ids);
            }

            #[test]
            fn encode_never_panics(bytes in prop::collection::vec(any::<u8>(), 0..64)) {
                let t = toy();
                let _ = t.encode(&String::from_utf8_lossy(&bytes), false, false);
                prop_assert!(true);
            }
        }
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
