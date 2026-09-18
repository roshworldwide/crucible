use crate::error::{GgufError, Result};
use crate::reader::Cursor;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(MetadataArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetadataArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

fn read_vec<T>(count: usize, mut f: impl FnMut() -> Result<T>) -> Result<Vec<T>> {
    let mut v = Vec::new();
    for _ in 0..count {
        v.push(f()?);
    }
    Ok(v)
}

impl MetadataValue {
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

#[derive(Debug, Clone, Default)]
pub struct Metadata(BTreeMap<String, MetadataValue>);

impl Metadata {
    pub(crate) fn from_map(map: BTreeMap<String, MetadataValue>) -> Self {
        Self(map)
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.0.get(key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    #[must_use]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.0.get(key)? {
            MetadataValue::U32(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.0.get(key)? {
            MetadataValue::U64(v) => Some(*v),
            MetadataValue::U32(v) => Some(u64::from(*v)),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.0.get(key)? {
            MetadataValue::F32(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.0.get(key)? {
            MetadataValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_string(&self, key: &str) -> Option<&str> {
        match self.0.get(key)? {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_u32_array(&self, key: &str) -> Option<&[u32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::U32(v)) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_string_array(&self, key: &str) -> Option<&[String]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::String(v)) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_f32_array(&self, key: &str) -> Option<&[f32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::F32(v)) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn get_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.0.get(key)? {
            MetadataValue::Array(MetadataArray::I32(v)) => Some(v),
            _ => None,
        }
    }
}
