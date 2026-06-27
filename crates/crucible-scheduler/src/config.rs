//! Scheduler policy parameters.

use crate::error::SchedulerError;

/// Immutable scheduler policy parameters, validated at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of (same-tenant) requests in one emitted batch. Must be `> 0`.
    pub max_batch_size: usize,
    /// Rounds of waiting that raise a tenant's effective priority by one level. Smaller =
    /// faster aging = tighter starvation bound. Must be `> 0`.
    pub aging_stride: u64,
}

impl SchedulerConfig {
    /// A config with the given batch size and unit aging stride (one round of waiting raises
    /// a tenant's effective priority by one level).
    #[must_use]
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            max_batch_size,
            aging_stride: 1,
        }
    }

    /// Sets the aging stride (rounds of waiting per effective-priority level).
    #[must_use]
    pub fn with_aging_stride(mut self, aging_stride: u64) -> Self {
        self.aging_stride = aging_stride;
        self
    }

    pub(crate) fn validate(&self) -> Result<(), SchedulerError> {
        if self.max_batch_size == 0 {
            return Err(SchedulerError::InvalidConfig("max_batch_size must be > 0"));
        }
        if self.aging_stride == 0 {
            return Err(SchedulerError::InvalidConfig("aging_stride must be > 0"));
        }
        Ok(())
    }
}
