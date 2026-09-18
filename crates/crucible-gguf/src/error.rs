use crate::gtype::GgmlType;
use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GgufError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    #[error("mmap failed: {0}")]
    Mmap(#[source] std::io::Error),

    #[error("file is empty")]
    EmptyFile,

    #[error("bad magic: not a GGUF file")]
    BadMagic,

    #[error("unsupported GGUF version {0} (expected 2 or 3)")]
    UnsupportedVersion(u32),

    #[error("unexpected end of file at offset {offset}: needed {need} more byte(s), had {have}")]
    UnexpectedEof {
        offset: usize,
        need: usize,
        have: usize,
    },

    #[error("invalid UTF-8 in a GGUF string")]
    InvalidUtf8,

    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),

    #[error("unsupported metadata array element type {0}")]
    UnsupportedArrayElement(u32),

    #[error("unknown tensor type id {0}")]
    UnknownTensorType(u32),

    #[error("unsupported quantization {0:?}")]
    UnsupportedQuant(GgmlType),

    #[error("tensor element count {n_elems} is not a multiple of block size {block}")]
    UnalignedTensor {
        n_elems: usize,
        block: usize,
    },

    #[error("tensor shape/size overflow")]
    ShapeOverflow,

    #[error("invalid general.alignment value {0}")]
    BadAlignment(u64),

    #[error("tensor `{name}` data range ends at {end} but the file is only {file_len} bytes")]
    TensorOutOfBounds {
        name: String,
        end: usize,
        file_len: usize,
    },

    #[error("no tensor named `{0}`")]
    TensorNotFound(String),

    #[error("dequantize: expected {expected} raw bytes, got {actual}")]
    DataLengthMismatch {
        expected: usize,
        actual: usize,
    },
}

pub type Result<T> = core::result::Result<T, GgufError>;
