//! GGUF metadata key-value values and the parsed metadata map.

use crate::error::{GgufError, Result};
use crate::reader::Cursor;
use std::collections::BTreeMap;

/// A single GGUF metadata value (the 13 GGUF value types).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetadataValue {
    /// Unsigned 8-bit.
    U8(u8),
    /// Signed 8-bit.
    I8(i8),
    /// Unsigned 16-bit.
    U16(u16),
    /// Signed 16-bit.
    I16(i16),
    /// Unsigned 32-bit.
    U32(u32),
    /// Signed 32-bit.
    I32(i32),
    /// 32-bit float.
    F32(f32),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Homogeneous array.
    Array(MetadataArray),
    /// Unsigned 64-bit.
    U64(u64),
    /// Signed 64-bit.
    I64(i64),
    /// 64-bit float.
    F64(f64),
}

/// A homogeneous GGUF metadata array (nested arrays are not supported).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetadataArray {
    /// Array of `u8`.
    U8(Vec<u8>),
    /// Array of `i8`.
    I8(Vec<i8>),
    /// Array of `u16`.
    U16(Vec<u16>),
    /// Array of `i16`.
    I16(Vec<i16>),
    /// Array of `u32`.
    U32(Vec<u32>),
    /// Array of `i32`.
    I32(Vec<i32>),
    /// Array of `f32`.
    F32(Vec<f32>),
    /// Array of `bool`.
    Bool(Vec<bool>),
    /// Array of strings.
    String(Vec<String>),
    /// Array of `u64`.
    U64(Vec<u64>),
    /// Array of `i64`.
    I64(Vec<i64>),
    /// Array of `f64`.
    F64(Vec<f64>),
}

/// Reads `count` elements with `f`. Does not pre-allocate `count` (it is untrusted),
/// so a bogus length simply hits EOF instead of attempting a huge allocation.
fn read_vec<T>(count: usize, mut f: impl FnMut() -> Result<T>) -> Result<Vec<T>> {
    let mut v = Vec::new();
    for _ in 0..count {
        v.push(f()?);
    }
    Ok(v)
}

impl MetadataValue {
    /// Parses a value of the given GGUF value-type tag.
    pub(crate) fn read(cur: &mut Cursor, vtype: u32) -> Result<Self> {
        Ok(match vtype {
            0 => Self::U8(cur.read_u8()?),
            1 => Self::I8(cur.read_u8()? as i8),
            2 => Self::U16(cur.read_u16()?),
            3 => Self::I16(cur.read_i16()?),
            4 => Self::U32(cur.read_u32()?),
            5 => Self::I32(cur.read_i32()?),
            6 => Self::F32(cur.read_f32()?),
            7 => Self::Bool(cur.read_bool()?),
            8 => Self::String(cur.read_string()?),
            9 => Self::Array(read_array(cur)?),
            10 => Self::U64(cur.read_u64()?),
            11 => Self::I64(cur.read_i64()?),
            12 => Self::F64(cur.read_f64()?),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}

/// Parses a metadata array: element type tag, `u64` count, then the elements.
fn read_array(cur: &mut Cursor) -> Result<MetadataArray> {
    let elem_type = cur.read_u32()?;
    let count = usize::try_from(cur.read_u64()?).map_err(|_| GgufError::ShapeOverflow)?;
    Ok(match elem_type {
        0 => MetadataArray::U8(read_vec(count, || cur.read_u8())?),
        1 => MetadataArray::I8(read_vec(count, || Ok(cur.read_u8()? as i8))?),
        2 => MetadataArray::U16(read_vec(count, || cur.read_u16())?),
        3 => MetadataArray::I16(read_vec(count, || cur.read_i16())?),
        4 => MetadataArray::U32(read_vec(count, || cur.read_u32())?),
        5 => MetadataArray::I32(read_vec(count, || cur.read_i32())?),
        6 => MetadataArray::F32(read_vec(count, || cur.read_f32())?),
        7 => MetadataArray::Bool(read_vec(count, || cur.read_bool())?),
        8 => MetadataArray::String(read_vec(count, || cur.read_string())?),
        10 => MetadataArray::U64(read_vec(count, || cur.read_u64())?),
        11 => MetadataArray::I64(read_vec(count, || cur.read_i64())?),
        12 => MetadataArray::F64(read_vec(count, || cur.read_f64())?),
        other => return Err(GgufError::UnsupportedArrayElement(other)),
    })
}

/// The parsed GGUF metadata: an ordered key → value map with typed accessors.
#[derive(Debug, Clone, Default)]
pub struct Metadata(BTreeMap<String, MetadataValue>);

impl Metadata {
    /// Builds metadata from a key/value map (used by the parser).
    pub(crate) fn from_map(map: BTreeMap<String, MetadataValue>) -> Self {
        Self(map)
    }

    /// Returns the raw value for `key`, if present.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.0.get(key)
    }

    /// Number of metadata entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// True if there are no metadata entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates over the metadata keys in sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// Returns `key` as a `u32`, if present and of that type.
    #[must_use]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.0.get(key)? {
            MetadataValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns `key` as a `u64`, widening a stored `u32` if necessary.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.0.get(key)? {
            MetadataValue::U64(v) => Some(*v),
            MetadataValue::U32(v) => Some(u64::from(*v)),
            _ => None,
        }
    }

    /// Returns `key` as an `f32`, if present and of that type.
    #[must_use]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.0.get(key)? {
            MetadataValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns `key` as a `bool`, if present and of that type.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.0.get(key)? {
            MetadataValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns `key` as a string slice, if present and of that type.
    #[must_use]
    pub fn get_string(&self, key: &str) -> Option<&str> {
        match self.0.get(key)? {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns `key` as a `u32` slice, if present and an array of that type.
    #[must_use]
    pub fn get_u32_array(&self, key: &str) -> Option<&[u32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::U32(v)) => Some(v),
            _ => None,
        }
    }

    /// Returns `key` as a string slice array, if present and an array of strings.
    #[must_use]
    pub fn get_string_array(&self, key: &str) -> Option<&[String]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::String(v)) => Some(v),
            _ => None,
        }
    }

    /// Returns `key` as an `f32` slice, if present and an array of that type.
    #[must_use]
    pub fn get_f32_array(&self, key: &str) -> Option<&[f32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::F32(v)) => Some(v),
            _ => None,
        }
    }

    /// Returns `key` as an `i32` slice, if present and an array of that type.
    #[must_use]
    pub fn get_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::I32(v)) => Some(v),
            _ => None,
        }
    }
}
