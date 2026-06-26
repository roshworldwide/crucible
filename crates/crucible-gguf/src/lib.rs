// Permitted `unsafe` for memory-mapped file access (CLAUDE.md §2.3, §4). The only
// `unsafe` lives in `mmap.rs` (libc mmap/munmap), each block `// SAFETY:`-documented
// and listed in ARCHITECTURE.md.
#![allow(unsafe_code)]

//! GGUF binary parser, mmap-based loader, and dequantization (Q4_K_M/Q8_0/FP16/FP32).
//!
//! Part of the Crucible inference engine. The parser operates on a `&[u8]`; the loader
//! supplies that slice via a read-only `mmap` (unix) or `std::fs::read` (elsewhere). See
//! `CLAUDE.md` for the constitution and `ARCHITECTURE.md` for the `unsafe` inventory.
//!
//! **Status:** Milestone 2 — parser + mmap loader + dequant for FP32/FP16/Q8_0 (M2a)
//! and the K-quants Q4_K/Q6_K (M2b). Big-endian GGUF is not yet supported.

mod dequant;
mod error;
mod gtype;
mod half;
mod metadata;
#[cfg(unix)]
mod mmap;
mod reader;
mod tensor;

pub use dequant::dequantize;
pub use error::{GgufError, Result};
pub use gtype::GgmlType;
pub use half::f16_to_f32;
pub use metadata::{Metadata, MetadataArray, MetadataValue};
pub use tensor::TensorInfo;

use reader::Cursor;
use std::collections::BTreeMap;
use std::path::Path;

/// Canonical crate name, surfaced in audit logs and diagnostics.
pub const CRATE_NAME: &str = "crucible-gguf";

/// Default tensor-data alignment when `general.alignment` is absent (GGUF spec).
const DEFAULT_ALIGNMENT: u64 = 32;

/// Backing storage for a loaded GGUF image.
enum Store {
    #[cfg(unix)]
    Mapped(mmap::Mmap),
    Owned(Vec<u8>),
}

impl Store {
    fn bytes(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Store::Mapped(m) => m.as_slice(),
            Store::Owned(v) => v,
        }
    }
}

/// A parsed GGUF model file: metadata, a tensor directory, and the backing bytes.
pub struct GgufFile {
    store: Store,
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    data_offset: usize,
}

impl GgufFile {
    /// Opens and memory-maps a GGUF file from disk (read into a buffer on non-unix),
    /// then parses its header, metadata, and tensor directory.
    ///
    /// # Errors
    /// I/O or mmap failures, or any parse error (see [`GgufError`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        let store = Store::Mapped(mmap::Mmap::open(path)?);
        #[cfg(not(unix))]
        let store = Store::Owned(std::fs::read(path)?);
        Self::parse(store)
    }

    /// Parses a GGUF image already held in memory (used by tests and embedders).
    ///
    /// # Errors
    /// Any parse error (see [`GgufError`]).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::parse(Store::Owned(bytes.to_vec()))
    }

    fn parse(store: Store) -> Result<Self> {
        let (metadata, tensors, data_offset) = parse_image(store.bytes())?;
        Ok(Self {
            store,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// The file's metadata.
    #[must_use]
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The tensor directory.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up a tensor by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Borrows the raw, still-quantized bytes of a tensor.
    ///
    /// # Errors
    /// [`GgufError::TensorNotFound`], or a sizing/bounds error.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_owned()))?;
        let bytes = self.store.bytes();
        let (start, end) = self.data_range(info)?;
        bytes
            .get(start..end)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: name.to_owned(),
                end,
                file_len: bytes.len(),
            })
    }

    /// Dequantizes a tensor to a freshly-allocated `Vec<f32>`.
    ///
    /// # Errors
    /// [`GgufError::TensorNotFound`], [`GgufError::UnsupportedQuant`], or a sizing error.
    pub fn dequantize(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_owned()))?;
        let n = info.n_elements()?;
        let ty = info.ty;
        let raw = self.tensor_bytes(name)?;
        dequantize(ty, raw, n)
    }

    /// Absolute `[start, end)` byte range of a tensor's data within the backing buffer.
    fn data_range(&self, info: &TensorInfo) -> Result<(usize, usize)> {
        let n = info.n_elements()?;
        let blen = info.ty.byte_len(n)?;
        let off = usize::try_from(info.offset).map_err(|_| GgufError::ShapeOverflow)?;
        let start = self
            .data_offset
            .checked_add(off)
            .ok_or(GgufError::ShapeOverflow)?;
        let end = start.checked_add(blen).ok_or(GgufError::ShapeOverflow)?;
        Ok((start, end))
    }
}

/// Rounds `pos` up to a multiple of `align` (which must be non-zero).
fn align_up(pos: usize, align: usize) -> usize {
    pos.div_ceil(align) * align
}

/// Parses a whole GGUF image: header, metadata, tensor directory, and validates that
/// every tensor's data range lies within the file.
fn parse_image(bytes: &[u8]) -> Result<(Metadata, Vec<TensorInfo>, usize)> {
    let mut cur = Cursor::new(bytes);
    if cur.take(4)? != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = cur.read_u64()?;
    let kv_count = cur.read_u64()?;

    let mut map = BTreeMap::new();
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let vtype = cur.read_u32()?;
        let value = MetadataValue::read(&mut cur, vtype)?;
        map.insert(key, value);
    }
    let metadata = Metadata::from_map(map);

    let alignment = metadata
        .get_u32("general.alignment")
        .map_or(DEFAULT_ALIGNMENT, u64::from);
    if alignment == 0 {
        return Err(GgufError::BadAlignment(alignment));
    }
    let align = usize::try_from(alignment).map_err(|_| GgufError::ShapeOverflow)?;

    let mut tensors = Vec::new();
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let n_dims = cur.read_u32()?;
        let mut shape = Vec::new();
        for _ in 0..n_dims {
            shape.push(cur.read_u64()?);
        }
        let ty = GgmlType::from_u32(cur.read_u32()?)?;
        let offset = cur.read_u64()?;
        tensors.push(TensorInfo {
            name,
            shape,
            ty,
            offset,
        });
    }

    let data_offset = align_up(cur.pos(), align);

    for t in &tensors {
        let n = t.n_elements()?;
        let blen = t.ty.byte_len(n)?;
        let off = usize::try_from(t.offset).map_err(|_| GgufError::ShapeOverflow)?;
        let start = data_offset
            .checked_add(off)
            .ok_or(GgufError::ShapeOverflow)?;
        let end = start.checked_add(blen).ok_or(GgufError::ShapeOverflow)?;
        if end > bytes.len() {
            return Err(GgufError::TensorOutOfBounds {
                name: t.name.clone(),
                end,
                file_len: bytes.len(),
            });
        }
    }

    Ok((metadata, tensors, data_offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::MetadataArray;

    /// A minimal little-endian GGUF writer for tests.
    struct Writer {
        buf: Vec<u8>,
    }

    impl Writer {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }
        fn raw(&mut self, b: &[u8]) {
            self.buf.extend_from_slice(b);
        }
        fn u32(&mut self, v: u32) {
            self.raw(&v.to_le_bytes());
        }
        fn u64(&mut self, v: u64) {
            self.raw(&v.to_le_bytes());
        }
        fn f32(&mut self, v: f32) {
            self.raw(&v.to_le_bytes());
        }
        fn string(&mut self, s: &str) {
            self.u64(s.len() as u64);
            self.raw(s.as_bytes());
        }
        fn header(&mut self, tensors: u64, kvs: u64) {
            self.raw(b"GGUF");
            self.u32(3);
            self.u64(tensors);
            self.u64(kvs);
        }
        fn kv_u32(&mut self, key: &str, v: u32) {
            self.string(key);
            self.u32(4);
            self.u32(v);
        }
        fn kv_string(&mut self, key: &str, v: &str) {
            self.string(key);
            self.u32(8);
            self.string(v);
        }
        fn kv_f32_array(&mut self, key: &str, vals: &[f32]) {
            self.string(key);
            self.u32(9); // array
            self.u32(6); // f32 elements
            self.u64(vals.len() as u64);
            for &x in vals {
                self.f32(x);
            }
        }
        fn kv_i32_array(&mut self, key: &str, vals: &[i32]) {
            self.string(key);
            self.u32(9); // array
            self.u32(5); // i32 elements
            self.u64(vals.len() as u64);
            for &x in vals {
                self.u32(x as u32); // i32 little-endian bit pattern
            }
        }
        fn tensor_info(&mut self, name: &str, dims: &[u64], ty_id: u32, offset: u64) {
            self.string(name);
            self.u32(dims.len() as u32);
            for &d in dims {
                self.u64(d);
            }
            self.u32(ty_id);
            self.u64(offset);
        }
        fn pad_to(&mut self, align: usize) {
            while !self.buf.len().is_multiple_of(align) {
                self.buf.push(0);
            }
        }
        fn pad(&mut self, n: usize) {
            self.buf.extend(std::iter::repeat_n(0u8, n));
        }
    }

    /// A comprehensive sample: 3 metadata KVs + an F32 tensor and a Q8_0 tensor.
    fn build_sample() -> Vec<u8> {
        let mut w = Writer::new();
        w.header(2, 3);
        w.kv_u32("answer", 42);
        w.kv_string("name", "crucible");
        w.kv_f32_array("vec", &[1.0, 2.0, 3.0]);
        w.tensor_info("weights", &[4], 0, 0); // F32 [4] @ 0
        w.tensor_info("q", &[32], 8, 32); // Q8_0 [32] @ 32
        w.pad_to(32); // data section begins here
                      // weights data: [1,2,3,4]
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            w.f32(v);
        }
        w.pad(16); // pad relative 16..32
                   // q data: d=f16(2.0)=0x4000, qs = 1..=32
        w.raw(&0x4000u16.to_le_bytes());
        for q in 1..=32i8 {
            w.buf.push(q as u8);
        }
        w.buf
    }

    #[test]
    fn f32_and_i32_arrays_round_trip() {
        let mut w = Writer::new();
        w.header(0, 2);
        w.kv_f32_array("scores", &[-1.5, 0.0, 2.25]);
        w.kv_i32_array("types", &[1, 6, -2]);
        w.pad_to(32);
        let f = GgufFile::from_bytes(&w.buf).unwrap();
        assert_eq!(
            f.metadata().get_f32_array("scores"),
            Some(&[-1.5, 0.0, 2.25][..])
        );
        assert_eq!(f.metadata().get_i32_array("types"), Some(&[1, 6, -2][..]));
        assert_eq!(f.metadata().get_f32_array("missing"), None);
        assert_eq!(f.metadata().get_i32_array("scores"), None); // wrong element type
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let f = GgufFile::from_bytes(&build_sample()).unwrap();
        assert_eq!(f.metadata().get_u32("answer"), Some(42));
        assert_eq!(f.metadata().get_string("name"), Some("crucible"));
        assert!(matches!(
            f.metadata().get("vec"),
            Some(MetadataValue::Array(MetadataArray::F32(v))) if v == &[1.0, 2.0, 3.0]
        ));
        assert_eq!(f.tensors().len(), 2);
        assert_eq!(f.tensor("weights").unwrap().ty, GgmlType::F32);
        assert_eq!(f.tensor("weights").unwrap().shape, vec![4]);
        assert_eq!(f.tensor("q").unwrap().ty, GgmlType::Q8_0);
    }

    #[test]
    fn dequantizes_tensors() {
        let f = GgufFile::from_bytes(&build_sample()).unwrap();
        assert_eq!(f.dequantize("weights").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        let q = f.dequantize("q").unwrap();
        assert_eq!(q.len(), 32);
        assert_eq!(q[0], 2.0); // 2.0 * 1
        assert_eq!(q[31], 64.0); // 2.0 * 32
        assert!(f.dequantize("missing").is_err());
    }

    #[test]
    fn rejects_malformed_headers() {
        assert!(matches!(
            GgufFile::from_bytes(b"NOPEnope"),
            Err(GgufError::BadMagic)
        ));
        // Good magic, bad version.
        let mut w = Writer::new();
        w.raw(b"GGUF");
        w.u32(99);
        w.u64(0);
        w.u64(0);
        assert!(matches!(
            GgufFile::from_bytes(&w.buf),
            Err(GgufError::UnsupportedVersion(99))
        ));
        // Truncated header.
        assert!(GgufFile::from_bytes(b"GGUF\x03").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn mmap_open_matches_from_bytes() {
        use std::io::Write;
        let bytes = build_sample();
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        tmp.flush().unwrap();
        let mapped = GgufFile::open(tmp.path()).unwrap();
        let in_mem = GgufFile::from_bytes(&bytes).unwrap();
        assert_eq!(mapped.tensors(), in_mem.tensors());
        assert_eq!(
            mapped.dequantize("q").unwrap(),
            in_mem.dequantize("q").unwrap()
        );
    }

    // --- helpers shared with proptests ---

    fn gguf_with_u32(key: &str, val: u32) -> Vec<u8> {
        let mut w = Writer::new();
        w.header(0, 1);
        w.kv_u32(key, val);
        w.pad_to(32);
        w.buf
    }

    fn gguf_with_f32_tensor(name: &str, data: &[f32]) -> Vec<u8> {
        let mut w = Writer::new();
        w.header(1, 0);
        w.tensor_info(name, &[data.len() as u64], 0, 0);
        w.pad_to(32);
        for &v in data {
            w.f32(v);
        }
        w.buf
    }

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, env!("CARGO_PKG_NAME"));
    }

    mod proptests {
        use super::super::GgufFile;
        use super::{gguf_with_f32_tensor, gguf_with_u32};
        use proptest::prelude::*;

        proptest! {
            /// The parser must never panic on arbitrary bytes — only return Ok/Err.
            #[test]
            fn never_panics_on_random_bytes(bytes in prop::collection::vec(any::<u8>(), 0..2048)) {
                let _ = GgufFile::from_bytes(&bytes);
                prop_assert!(true);
            }

            /// A u32 metadata value round-trips through serialize → parse.
            #[test]
            fn u32_metadata_round_trips(key in "[a-z._]{1,24}", val in any::<u32>()) {
                let f = GgufFile::from_bytes(&gguf_with_u32(&key, val)).unwrap();
                prop_assert_eq!(f.metadata().get_u32(&key), Some(val));
            }

            /// An F32 tensor round-trips through serialize → parse → dequantize.
            #[test]
            fn f32_tensor_round_trips(data in prop::collection::vec(-1e3f32..1e3, 1..64)) {
                let f = GgufFile::from_bytes(&gguf_with_f32_tensor("t", &data)).unwrap();
                prop_assert_eq!(f.dequantize("t").unwrap(), data);
            }
        }
    }
}
