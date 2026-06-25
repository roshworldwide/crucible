//! Dequantization of GGUF tensor data to `f32`.
//!
//! Supports F32, F16, Q8_0 (M2a) and the K-quants Q4_K, Q6_K (M2b). The K-quant
//! routines mirror ggml's `dequantize_row_q4_K` / `dequantize_row_q6_K` exactly and are
//! checked here against hand-traced values from that algorithm; **bit-exact parity vs
//! llama.cpp is an integration-level test with a real model** (a later milestone,
//! alongside greedy bit-identical decode — CLAUDE.md §2.5). Dequantization happens once
//! at load time; keeping weights quantized for on-the-fly dequant is a later perf milestone.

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
        GgmlType::Q4K => dequant_q4_k(raw),
        GgmlType::Q6K => dequant_q6_k(raw),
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

/// Unpacks the 6-bit scale (`d`) and min (`m`) for sub-block `j` (0..8) from a Q4_K
/// `scales[12]` array. Mirrors ggml's `get_scale_min_k4`.
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

/// Q4_K: 256-element super-blocks of `{ f16 d; f16 dmin; u8 scales[12]; u8 qs[128] }`.
/// Each of 8 sub-blocks (32 weights) has a 6-bit scale and min; weight =
/// `d*scale*nibble - dmin*min`. Mirrors ggml's `dequantize_row_q4_K`.
fn dequant_q4_k(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(raw.len() / 144 * 256);
    for block in raw.chunks_exact(144) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales = &block[4..16];
        let qs = &block[16..144];
        let mut is = 0usize;
        for chunk in 0..4 {
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (d1, off1) = (d * f32::from(sc1), dmin * f32::from(m1));
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let (d2, off2) = (d * f32::from(sc2), dmin * f32::from(m2));
            for &b in q {
                out.push(d1 * f32::from(b & 0xF) - off1);
            }
            for &b in q {
                out.push(d2 * f32::from(b >> 4) - off2);
            }
            is += 2;
        }
    }
    out
}

/// Q6_K: 256-element super-blocks of `{ u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }`.
/// Reconstructs signed 6-bit quants (low nibble of `ql` + 2 bits of `qh`, minus 32),
/// scaled by `d * scales[is]`. Mirrors ggml's `dequantize_row_q6_K`.
fn dequant_q6_k(raw: &[u8]) -> Vec<f32> {
    let nb = raw.len() / 210;
    let mut out = vec![0.0f32; nb * 256];
    for (bi, block) in raw.chunks_exact(210).enumerate() {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let base = bi * 256;
        for n in 0..2 {
            let ql = &ql_all[n * 64..n * 64 + 64];
            let qh = &qh_all[n * 32..n * 32 + 32];
            let sc = &sc_all[n * 8..n * 8 + 8];
            let ybase = base + n * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[ybase + l] = d * f32::from(sc[is] as i8) * q1 as f32;
                out[ybase + l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
                out[ybase + l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
                out[ybase + l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
            }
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
    fn q4_k_hand_traced() {
        // d=1.0 (0x3C00), dmin=0.0; scales[0]=2 (sub-block 0), scales[1]=3 (sub-block 1);
        // qs[0]=0x35 (low nibble 5, high 3), qs[1]=0x02 (low 2, high 0).
        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        blk[4] = 2;
        blk[5] = 3;
        blk[16] = 0x35;
        blk[17] = 0x02;
        let out = dequantize(GgmlType::Q4K, &blk, 256).unwrap();
        assert_eq!(out.len(), 256);
        assert_eq!(out[0], 10.0); // d*sc0*low(qs[0]) = 1*2*5
        assert_eq!(out[1], 4.0); //  1*2*2
        assert_eq!(out[32], 9.0); // sub-block 1: d*sc1*high(qs[0]) = 1*3*3
        assert_eq!(out[33], 0.0); // 1*3*0
    }

    #[test]
    fn q6_k_hand_traced() {
        // d=1.0; qh all 0; scales all 1; ql[0]=0x53 (low 3, high 5), ql[32]=0x71 (low 1, high 7).
        let mut blk = vec![0u8; 210];
        blk[0] = 0x53;
        blk[32] = 0x71;
        blk[192..208].fill(1);
        blk[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        let out = dequantize(GgmlType::Q6K, &blk, 256).unwrap();
        assert_eq!(out.len(), 256);
        assert_eq!(out[0], -29.0); // low(ql[0]) 3 - 32
        assert_eq!(out[32], -31.0); // low(ql[32]) 1 - 32
        assert_eq!(out[64], -27.0); // high(ql[0]) 5 - 32
        assert_eq!(out[96], -25.0); // high(ql[32]) 7 - 32
    }

    mod proptests {
        use super::dequantize;
        use crate::gtype::GgmlType;
        use proptest::prelude::*;

        proptest! {
            /// Any 144-byte buffer dequantizes to exactly 256 values without panicking
            /// (validates the K-quant index arithmetic is in-bounds for every byte pattern).
            #[test]
            fn q4_k_never_panics(raw in prop::collection::vec(any::<u8>(), 144)) {
                prop_assert_eq!(dequantize(GgmlType::Q4K, &raw, 256).unwrap().len(), 256);
            }

            /// Likewise for Q6_K's 210-byte blocks.
            #[test]
            fn q6_k_never_panics(raw in prop::collection::vec(any::<u8>(), 210)) {
                prop_assert_eq!(dequantize(GgmlType::Q6K, &raw, 256).unwrap().len(), 256);
            }
        }
    }
}
