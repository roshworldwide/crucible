use crate::error::CacheError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    pub page_positions: usize,
    pub floats_per_position: usize,
    pub pages_per_tenant: usize,
}

impl CacheConfig {
    #[must_use]
    pub fn new(floats_per_position: usize, pages_per_tenant: usize) -> Self {
        Self {
            page_positions: 16,
            floats_per_position,
            pages_per_tenant,
        }
    }

    #[must_use]
    pub fn floats_per_page(&self) -> Option<usize> {
        self.page_positions.checked_mul(self.floats_per_position)
    }

    pub(crate) fn validate(&self) -> Result<usize, CacheError> {
        if self.page_positions == 0 {
            return Err(CacheError::InvalidConfig("page_positions must be > 0"));
        }
        if self.floats_per_position == 0 {
            return Err(CacheError::InvalidConfig("floats_per_position must be > 0"));
        }
        self.floats_per_page().ok_or(CacheError::CapacityExhausted)
    }
}
