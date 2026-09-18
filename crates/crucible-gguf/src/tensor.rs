use crate::error::{GgufError, Result};
use crate::gtype::GgmlType;

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> Result<usize> {
        let mut n: u64 = 1;
        for &d in &self.shape {
            n = n.checked_mul(d).ok_or(GgufError::ShapeOverflow)?;
        }
        usize::try_from(n).map_err(|_| GgufError::ShapeOverflow)
    }
}
