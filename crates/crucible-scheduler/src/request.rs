//! Request handles, priorities, and lifecycle states.

/// A scheduler-assigned request handle. Opaque, `Copy`, and monotonically minted by
/// [`Scheduler::submit`](crate::Scheduler::submit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(u64);

impl RequestId {
    pub(crate) fn new(value: u64) -> Self {
        Self(value)
    }

    /// The raw counter value (for audit logs and diagnostics).
    #[must_use]
    pub fn get(self) -> u64 {
        self.0
    }
}

impl core::fmt::Display for RequestId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "req#{}", self.0)
    }
}

/// Discrete scheduling priority. A higher value is preferred — but only as an **aging rate**,
/// never an absolute veto: a flood of [`Priority::High`] work can *delay*, but never *starve*,
/// a lower-priority tenant (CLAUDE.md §7). See [`Scheduler`](crate::Scheduler).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    /// Lowest priority.
    Low = 0,
    /// Default priority.
    Normal = 1,
    /// Highest priority.
    High = 2,
}

impl Priority {
    /// The number of distinct priority levels (a factor in the no-starvation bound).
    pub const LEVELS: u64 = 3;

    /// The numeric rank of this priority (higher = more urgent).
    #[must_use]
    pub fn rank(self) -> u64 {
        self as u64
    }
}

/// The lifecycle state of a request, for introspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    /// Submitted and waiting to be scheduled.
    Queued,
    /// In the most recently emitted batch.
    Running,
    /// Completed normally (terminal).
    Finished,
    /// Cancelled (terminal).
    Cancelled,
}
