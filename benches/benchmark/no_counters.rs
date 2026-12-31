//! stand-ins for the counters on systems where there is no way to read them
#![expect(clippy::unused_self, reason = "the methods match the real ones")]

/// instructions and cycles
#[derive(Clone, Copy)]
pub struct Count {
    pub instructions: u64,
    pub cycles: u64,
}

/// counts that were never read
pub struct Snapshot;

impl Snapshot {
    /// return `None`, since there is nothing to compare
    pub fn since(&self, _start: &Self) -> Option<Count> {
        None
    }
}

/// counters that are never found
#[derive(Clone, Copy)]
pub struct Counters;

impl Counters {
    /// return `None`, since there are no counters
    pub fn find() -> Option<Self> {
        None
    }

    /// read nothing
    pub fn read(self) -> Snapshot {
        Snapshot
    }
}

/// do nothing
pub fn prefer_performance_cores() {}
