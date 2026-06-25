//! Hand-written IEEE-754 half-precision (`ggml_half`) to `f32` conversion.
//!
//! No external `half` crate (CLAUDE.md §2.1 minimalism) — the conversion is exact and
//! handles zero, subnormal, normal, infinity, and NaN.

/// Converts a 16-bit IEEE-754 half-precision value (as stored in a GGUF file) to `f32`.
///
/// The result is exact: every `f16` is representable in `f32`.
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
        // Zero or subnormal: value = sign * mant * 2^-24.
        0 => {
            if mant == 0 {
                sign * 0.0
            } else {
                sign * f32::from(mant) * 2.0f32.powi(-24)
            }
        }
        // Inf / NaN.
        0x1f => {
            if mant == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        // Normal: value = sign * (1 + mant/1024) * 2^(exp-15).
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
        assert_eq!(f16_to_f32(0x8000), 0.0); // -0.0 == 0.0
        assert!(f16_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        // 0x3555 is f16's nearest value to 1/3; exactly 1365/4096 = 0.333251953125.
        assert_eq!(f16_to_f32(0x3555), 1365.0 / 4096.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
        // Smallest positive subnormal = 2^-24.
        assert!(approx(f16_to_f32(0x0001), 2.0f32.powi(-24)));
    }
}
