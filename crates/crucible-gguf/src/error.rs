//! Error types for `crucible-gguf`.
//!
//! Parsing operates on untrusted bytes, so every failure mode is an explicit variant
//! (no panics on malformed input — see the fuzz-style proptest in `lib.rs`).

use crate::gtype::GgmlType;
use thiserror::Error;

/// Errors returned while opening, parsing, or dequantizing a GGUF file.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GgufError {
    /// Underlying I/O error opening or reading the file.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// The `mmap` syscall failed.
    #[error("mmap failed: {0}")]
    Mmap(#[source] std::io::Error),

    /// The file was empty (nothing to map).
    #[error("file is empty")]
    EmptyFile,

    /// The first four bytes were not the ASCII magic `GGUF`.
    #[error("bad magic: not a GGUF file")]
    BadMagic,

    /// The GGUF version is not one this parser supports (2 or 3).
    #[error("unsupported GGUF version {0} (expected 2 or 3)")]
    UnsupportedVersion(u32),

    /// A read ran past the end of the buffer.
    #[error("unexpected end of file at offset {offset}: needed {need} more byte(s), had {have}")]
    UnexpectedEof {
        /// Cursor position where the read started.
        offset: usize,
        /// Bytes the read required.
        need: usize,
        /// Bytes actually remaining.
        have: usize,
    },

    /// A string field was not valid UTF-8.
    #[error("invalid UTF-8 in a GGUF string")]
    InvalidUtf8,

    /// A metadata value declared an unknown value-type tag.
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),

    /// A metadata array declared an element type this parser does not support
    /// (e.g. nested arrays).
    #[error("unsupported metadata array element type {0}")]
    UnsupportedArrayElement(u32),

    /// A tensor declared an unknown ggml type id.
    #[error("unknown tensor type id {0}")]
    UnknownTensorType(u32),

    /// A tensor uses a quantization this build cannot dequantize yet.
    #[error("unsupported quantization {0:?}")]
    UnsupportedQuant(GgmlType),

    /// A quantized tensor's element count is not a multiple of its block size.
    #[error("tensor element count {n_elems} is not a multiple of block size {block}")]
    UnalignedTensor {
        /// The tensor's total element count.
        n_elems: usize,
        /// The quantization block size in elements.
        block: usize,
    },

    /// An integer overflow occurred computing a tensor's size.
    #[error("tensor shape/size overflow")]
    ShapeOverflow,

    /// `general.alignment` was zero or otherwise invalid.
    #[error("invalid general.alignment value {0}")]
    BadAlignment(u64),

    /// A tensor's data range lies outside the file.
    #[error("tensor `{name}` data range ends at {end} but the file is only {file_len} bytes")]
    TensorOutOfBounds {
        /// The offending tensor's name.
        name: String,
        /// One-past-the-end byte offset of the tensor's data.
        end: usize,
        /// Total file length.
        file_len: usize,
    },

    /// No tensor with the requested name exists.
    #[error("no tensor named `{0}`")]
    TensorNotFound(String),

    /// The raw byte buffer passed to `dequantize` did not match the expected size.
    #[error("dequantize: expected {expected} raw bytes, got {actual}")]
    DataLengthMismatch {
        /// Bytes the element count + type implied.
        expected: usize,
        /// Bytes actually supplied.
        actual: usize,
    },
}

/// Convenience alias for fallible `crucible-gguf` operations.
pub type Result<T> = core::result::Result<T, GgufError>;
