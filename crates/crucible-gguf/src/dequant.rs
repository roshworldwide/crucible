//! Dequantization of GGUF tensor data to `f32`.
//!
//! M2a implements the unquantized and simple-quant types (F32, F16, Q8_0). The K-quants
//! (Q4_K, Q6_K) land in M2b. Dequantization happens once at load time; keeping weights
//! quantized for on-the-fly dequant is a later performance milestone.

use crate::error::{GgufError, Result};
use crate::gtype::GgmlType;
use crate::half::f16_to_f32;

/// Dequantizes `raw` (the on-disk bytes of a tensor of type `ty` and `n_elems` weights)
/// into a freshly-allocated `Vec<f32>`.
///
/// # Errors
/// [`GgufError::DataLengthMismatch`] if `raw` is the wrong size for `(ty, n_elems)`;
/// [`GgufError::UnsupportedQuant`] for a type not yet implemented; or a sizing error
/// from [`GgmlType::byte_len`].
pub fn dequantize(ty: GgmlType, raw: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let expected = ty.byte_len(n_elems)?;
    if raw.len() != expected {
        return Err(GgufError::DataLengthMismatch {
            expected,
            actual: raw.len(),
        });
    }
    Ok(match ty {
        GgmlType::F32 => dequant_f32(raw),
        GgmlType::F16 => dequant_f16(raw),
        GgmlType::Q8_0 => dequant_q8_0(raw),
        GgmlType::Q4K | GgmlType::Q6K => return Err(GgufError::UnsupportedQuant(ty)),
    })
}

/// F32: little-endian passthrough.
fn dequant_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// F16: convert each half to f32.
fn dequant_f16(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

/// Q8_0: 32-element blocks of `{ f16 d; i8 qs[32] }`; weight = `d * qs[i]`.
fn dequant_q8_0(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / 34 * 32);
    for block in raw.chunks_exact(34) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &q in &block[2..] {
            out.push(d * f32::from(q as i8));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::dequantize;
    use crate::gtype::GgmlType;

    #[test]
    fn f32_passthrough() {
        let raw: Vec<u8> = [1.0f32, -2.0, 3.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            dequantize(GgmlType::F32, &raw, 3).unwrap(),
            vec![1.0, -2.0, 3.5]
        );
    }

    #[test]
    fn f16_converts() {
        // 1.0 (0x3C00), 2.0 (0x4000)
        let raw = [0x00u8, 0x3C, 0x00, 0x40];
        assert_eq!(dequantize(GgmlType::F16, &raw, 2).unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn q8_0_block() {
        // d = f16(2.0) = 0x4000; qs = 1..=32 → weights = 2*qs.
        let mut raw = vec![0x00u8, 0x40];
        raw.extend((1..=32i8).map(|q| q as u8));
        let out = dequantize(GgmlType::Q8_0, &raw, 32).unwrap();
        assert_eq!(out.len(), 32);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[31], 64.0);
    }

    #[test]
    fn wrong_length_is_rejected() {
        assert!(dequantize(GgmlType::F32, &[0, 0, 0], 1).is_err());
    }

    #[test]
    fn k_quants_unsupported_in_m2a() {
        let raw = vec![0u8; 144];
        assert!(dequantize(GgmlType::Q4K, &raw, 256).is_err());
    }
}
