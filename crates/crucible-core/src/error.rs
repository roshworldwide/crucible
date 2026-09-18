use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum CoreError {
    #[error("buffer length {actual} does not match expected {expected} ({context})")]
    LengthMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },

    #[error("dimension mismatch: {lhs} != {rhs} ({context})")]
    DimMismatch {
        lhs: usize,
        rhs: usize,
        context: &'static str,
    },

    #[error("zero dimension not allowed ({context})")]
    ZeroDim {
        context: &'static str,
    },
}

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
