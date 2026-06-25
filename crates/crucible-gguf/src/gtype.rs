//! GGML tensor element types and their block geometry.
//!
//! Only the types Crucible targets are modelled (CLAUDE.md §1: Q4_K_M / Q8_0 / FP16 /
//! FP32). A `Q4_K_M` file mixes Q4_K, Q6_K, and F32, so all five are recognised. Other
//! ggml types parse to [`GgufError::UnknownTensorType`]; supporting them is future work.

use crate::error::{GgufError, Result};

/// A GGML tensor element type, with the numeric id used in the GGUF format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GgmlType {
    /// 32-bit IEEE float (id 0).
    F32,
    /// 16-bit IEEE half (id 1).
    F16,
    /// 8-bit, 32-element blocks with one f16 scale (id 8).
    Q8_0,
    /// 4-bit K-quant, 256-element super-blocks (id 12).
    Q4K,
    /// 6-bit K-quant, 256-element super-blocks (id 14).
    Q6K,
}

impl GgmlType {
    /// Maps a GGUF tensor type id to a [`GgmlType`].
    ///
    /// # Errors
    /// [`GgufError::UnknownTensorType`] for any id this build does not model.
    pub fn from_u32(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            14 => Self::Q6K,
            other => return Err(GgufError::UnknownTensorType(other)),
        })
    }

    /// Number of weights encoded per block (1 for unquantized, 32 for Q8_0, 256 for K-quants).
    #[must_use]
    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Number of bytes one block occupies on disk.
    #[must_use]
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// Total byte length of `n_elems` weights of this type.
    ///
    /// # Errors
    /// [`GgufError::UnalignedTensor`] if `n_elems` is not a multiple of the block size;
    /// [`GgufError::ShapeOverflow`] if the byte count overflows `usize`.
    pub fn byte_len(self, n_elems: usize) -> Result<usize> {
        let block = self.block_elems();
        if !n_elems.is_multiple_of(block) {
            return Err(GgufError::UnalignedTensor { n_elems, block });
        }
        (n_elems / block)
            .checked_mul(self.block_bytes())
            .ok_or(GgufError::ShapeOverflow)
    }
}

#[cfg(test)]
mod tests {
    use super::GgmlType;

    #[test]
    fn ids_round_trip_to_geometry() {
        assert_eq!(GgmlType::from_u32(0).unwrap(), GgmlType::F32);
        assert_eq!(GgmlType::from_u32(8).unwrap(), GgmlType::Q8_0);
        assert_eq!(GgmlType::from_u32(12).unwrap(), GgmlType::Q4K);
        assert!(GgmlType::from_u32(99).is_err());
        // Q8_0: 32 weights -> 34 bytes.
        assert_eq!(GgmlType::Q8_0.byte_len(64).unwrap(), 68);
        // F32: 1 byte-block of 4.
        assert_eq!(GgmlType::F32.byte_len(10).unwrap(), 40);
        // Misaligned quantized count is rejected.
        assert!(GgmlType::Q4K.byte_len(255).is_err());
    }
}
