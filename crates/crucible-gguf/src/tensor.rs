//! Tensor directory entries parsed from a GGUF file.

use crate::error::{GgufError, Result};
use crate::gtype::GgmlType;

/// One entry in a GGUF tensor directory: its name, shape, element type, and the byte
/// offset of its data relative to the start of the tensor-data section.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name (e.g. `blk.0.attn_q.weight`).
    pub name: String,
    /// Dimension sizes, GGUF order (innermost/fastest-varying first).
    pub shape: Vec<u64>,
    /// Element/quantization type.
    pub ty: GgmlType,
    /// Byte offset of this tensor's data within the tensor-data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Total number of elements (product of [`TensorInfo::shape`]; `1` for a scalar).
    ///
    /// # Errors
    /// [`GgufError::ShapeOverflow`] if the product overflows `usize`.
    pub fn n_elements(&self) -> Result<usize> {
        let mut n: u64 = 1;
        for &d in &self.shape {
            n = n.checked_mul(d).ok_or(GgufError::ShapeOverflow)?;
        }
        usize::try_from(n).map_err(|_| GgufError::ShapeOverflow)
    }
}
