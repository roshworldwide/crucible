//! Error types for `crucible-core` kernels.
//!
//! All variants describe *shape / dimension* contract violations detected at the
//! public API boundary. Once inputs validate, the kernels themselves are total.

use thiserror::Error;

/// Errors returned by `crucible-core` math kernels.
///
/// Every variant carries a `&'static str` `context` label (not an owned `String`)
/// so the type stays cheap to `Clone`/compare and never allocates on the error path.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// A buffer's length did not equal the product of its declared dimensions.
    #[error("buffer length {actual} does not match expected {expected} ({context})")]
    LengthMismatch {
        /// The length the declared dimensions implied.
        expected: usize,
        /// The buffer length actually supplied.
        actual: usize,
        /// Static label identifying which argument failed (e.g. `"matmul: a"`).
        context: &'static str,
    },

    /// Two operands disagreed on a shared dimension (e.g. `A`'s `k` ≠ `B`'s `k`).
    #[error("dimension mismatch: {lhs} != {rhs} ({context})")]
    DimMismatch {
        /// The left operand's view of the shared dimension.
        lhs: usize,
        /// The right operand's view of the shared dimension.
        rhs: usize,
        /// Static label identifying the operation (e.g. `"dot: a vs b"`).
        context: &'static str,
    },

    /// A zero dimension was supplied where a positive one is required.
    #[error("zero dimension not allowed ({context})")]
    ZeroDim {
        /// Static label identifying which dimension was zero (e.g. `"matmul: k"`).
        context: &'static str,
    },
}

/// Convenience alias for fallible `crucible-core` operations.
pub type Result<T> = core::result::Result<T, CoreError>;

#[cfg(test)]
mod tests {
    use super::CoreError;

    #[test]
    fn display_renders_context() {
        let e = CoreError::DimMismatch {
            lhs: 3,
            rhs: 4,
            context: "dot: a vs b",
        };
        assert_eq!(e.to_string(), "dimension mismatch: 3 != 4 (dot: a vs b)");
    }

    #[test]
    fn variants_are_comparable() {
        let a = CoreError::ZeroDim { context: "k" };
        let b = CoreError::ZeroDim { context: "k" };
        assert_eq!(a, b);
    }
}
