#![allow(unsafe_code)]

#[cfg(all(feature = "metal", target_os = "macos"))]
mod error;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod matmul;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub use error::MetalError;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use matmul::MetalContext;

pub const CRATE_NAME: &str = "crucible-metal";

pub const METAL_ENABLED: bool = cfg!(all(feature = "metal", target_os = "macos"));

#[cfg(test)]
mod tests {
    #[test]
    fn crate_name_matches_package() {
        assert_eq!(super::CRATE_NAME, env!("CARGO_PKG_NAME"));
    }
}
