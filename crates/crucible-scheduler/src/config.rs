use crate::error::SchedulerError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_batch_size: usize,
    pub aging_stride: u64,
}

impl SchedulerConfig {
    #[must_use]
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            max_batch_size,
            aging_stride: 1,
        }
    }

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
