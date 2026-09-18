#![allow(unsafe_code)]

pub mod error;
pub mod gemm;
pub mod rmsnorm;
pub mod simd;
pub mod softmax;
pub mod tensor;

pub use error::{CoreError, Result};
pub use gemm::{matmul, matmul_bt};
pub use rmsnorm::{rmsnorm, rmsnorm_in_place};
pub use simd::{dot, dot_checked};
pub use softmax::{softmax_in_place, softmax_rows};
pub use tensor::Tensor;

pub const CRATE_NAME: &str = "crucible-core";

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
