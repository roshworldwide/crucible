//! A minimal owned, row-major, `f32` tensor.
//!
//! This is a convenience wrapper for tests, fixtures, and callers that own their
//! data. The hot-path kernels in this crate ([`crate::gemm`], [`crate::simd`])
//! operate on `&[f32]` plus explicit dimensions, never on [`Tensor`], so weights
//! borrowed from mmap'd GGUF data need not be copied into one.

use crate::error::{CoreError, Result};

/// A row-major, owned, `f32` tensor: a flat buffer plus its shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Builds a tensor, validating that `data.len()` equals the product of `shape`.
    ///
    /// A rank-0 shape (`[]`) denotes a scalar and requires `data.len() == 1`.
    ///
    /// # Errors
    /// [`CoreError::LengthMismatch`] if the buffer length disagrees with `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = shape.iter().product::<usize>();
        if data.len() != expected {
            return Err(CoreError::LengthMismatch {
                expected,
                actual: data.len(),
                context: "Tensor::new",
            });
        }
        Ok(Self { shape, data })
    }

    /// Builds a zero-filled tensor of the given shape.
    #[must_use]
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n = shape.iter().product::<usize>();
        Self {
            shape,
            data: vec![0.0; n],
        }
    }

    /// The shape (dimension sizes), outermost first.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total element count (the product of [`Tensor::shape`]; `1` for a scalar).
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True if the tensor holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The flat row-major buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// The flat row-major buffer, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Interprets a rank-2 tensor as `(rows, cols)`.
    ///
    /// # Errors
    /// [`CoreError::DimMismatch`] if the tensor is not rank-2.
    pub fn dims2(&self) -> Result<(usize, usize)> {
        match self.shape.as_slice() {
            [rows, cols] => Ok((*rows, *cols)),
            other => Err(CoreError::DimMismatch {
                lhs: other.len(),
                rhs: 2,
                context: "Tensor::dims2: rank",
            }),
        }
    }

    /// Borrows row `r` of a rank-2 tensor as a contiguous slice.
    ///
    /// # Errors
    /// [`CoreError::DimMismatch`] if the tensor is not rank-2 or `r` is out of range.
    pub fn row(&self, r: usize) -> Result<&[f32]> {
        let (rows, cols) = self.dims2()?;
        if r >= rows {
            return Err(CoreError::DimMismatch {
                lhs: r,
                rhs: rows,
                context: "Tensor::row: index",
            });
        }
        let start = r * cols;
        match self.data.get(start..start + cols) {
            Some(slice) => Ok(slice),
            None => Err(CoreError::LengthMismatch {
                expected: start + cols,
                actual: self.data.len(),
                context: "Tensor::row",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Tensor;

    #[test]
    fn new_validates_length() {
        assert!(Tensor::new(vec![2, 3], vec![0.0; 6]).is_ok());
        assert!(Tensor::new(vec![2, 3], vec![0.0; 5]).is_err());
    }

    #[test]
    fn scalar_shape_is_one_element() {
        let t = Tensor::new(vec![], vec![7.0]).unwrap();
        assert_eq!(t.len(), 1);
        assert!(!t.is_empty());
    }

    #[test]
    fn zeros_and_accessors() {
        let mut t = Tensor::zeros(vec![2, 2]);
        assert_eq!(t.shape(), &[2, 2]);
        assert_eq!(t.as_slice(), &[0.0, 0.0, 0.0, 0.0]);
        t.as_mut_slice()[0] = 1.0;
        assert_eq!(t.as_slice()[0], 1.0);
    }

    #[test]
    fn dims2_and_row() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(t.dims2().unwrap(), (2, 3));
        assert_eq!(t.row(1).unwrap(), &[4.0, 5.0, 6.0]);
        assert!(t.row(2).is_err());
        assert!(Tensor::zeros(vec![4]).dims2().is_err());
    }
}
