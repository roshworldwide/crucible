use crate::error::{GgufError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GgmlType {
    F32,
    F16,
    Q8_0,
    Q4K,
    Q6K,
}

impl GgmlType {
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

    #[must_use]
    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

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
        assert_eq!(GgmlType::Q8_0.byte_len(64).unwrap(), 68);
        assert_eq!(GgmlType::F32.byte_len(10).unwrap(), 40);
        assert!(GgmlType::Q4K.byte_len(255).is_err());
    }
}
