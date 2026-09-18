use crate::error::{GgufError, Result};
use crate::gtype::GgmlType;
use crate::half::f16_to_f32;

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

fn dequant_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn dequant_f16(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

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

fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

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
        let raw = [0x00u8, 0x3C, 0x00, 0x40];
        assert_eq!(dequantize(GgmlType::F16, &raw, 2).unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn q8_0_block() {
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
        let mut blk = vec![0u8; 144];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        blk[4] = 2;
        blk[5] = 3;
        blk[16] = 0x35;
        blk[17] = 0x02;
        let out = dequantize(GgmlType::Q4K, &blk, 256).unwrap();
        assert_eq!(out.len(), 256);
        assert_eq!(out[0], 10.0);
        assert_eq!(out[1], 4.0);
        assert_eq!(out[32], 9.0);
        assert_eq!(out[33], 0.0);
    }

    #[test]
    fn q6_k_hand_traced() {
        let mut blk = vec![0u8; 210];
        blk[0] = 0x53;
        blk[32] = 0x71;
        blk[192..208].fill(1);
        blk[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        let out = dequantize(GgmlType::Q6K, &blk, 256).unwrap();
        assert_eq!(out.len(), 256);
        assert_eq!(out[0], -29.0);
        assert_eq!(out[32], -31.0);
        assert_eq!(out[64], -27.0);
        assert_eq!(out[96], -25.0);
    }

    mod proptests {
        use super::dequantize;
        use crate::gtype::GgmlType;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn q4_k_never_panics(raw in prop::collection::vec(any::<u8>(), 144)) {
                prop_assert_eq!(dequantize(GgmlType::Q4K, &raw, 256).unwrap().len(), 256);
            }

            #[test]
            fn q6_k_never_panics(raw in prop::collection::vec(any::<u8>(), 210)) {
                prop_assert_eq!(dequantize(GgmlType::Q6K, &raw, 256).unwrap().len(), 256);
            }
        }
    }
}
