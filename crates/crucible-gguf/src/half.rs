#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if (bits >> 15) & 1 == 1 {
        -1.0f32
    } else {
        1.0f32
    };
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x3ff;

    match exp {
        0 => {
            if mant == 0 {
                sign * 0.0
            } else {
                sign * f32::from(mant) * 2.0f32.powi(-24)
            }
        }
        0x1f => {
            if mant == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => {
            let e = i32::from(exp) - 15;
            sign * (1.0 + f32::from(mant) / 1024.0) * 2.0f32.powi(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-6 * b.abs().max(1.0)
    }

    #[test]
    fn known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000), 0.0);
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x3555), 1365.0 / 4096.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        assert!(approx(f16_to_f32(0x0001), 2.0f32.powi(-24)));
    }
}
