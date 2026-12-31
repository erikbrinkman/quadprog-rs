//! the instruction and cycle counters that macOS keeps for each thread, which don't need root

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::time::Duration;

/// room for more kinds of core than any processor has
const MAX_CORE_KINDS: usize = 8;

/// `THSC_CPI_PER_PERF_LEVEL` in xnu's `bsd/sys/resource_private.h`
const COUNTS_PER_CORE_KIND: c_int = 2;

/// `THREAD_TIME_CONSTRAINT_POLICY` in `mach/thread_policy.h`
const TIME_CONSTRAINT_POLICY: c_uint = 2;

/// the turn to ask the scheduler for, within the 50 ms it allows
const TURN: Duration = Duration::from_millis(10);

/// `RTLD_DEFAULT` in `dlfcn.h`, which is -2
const ANY_LIBRARY: *mut c_void = std::ptr::without_provenance_mut(usize::MAX - 1);

/// a function of the kind of counts to read, a buffer for them, and its size in bytes
type ThreadSelfCounts = unsafe extern "C" fn(c_int, *mut c_void, usize) -> c_int;

unsafe extern "C" {
    fn dlsym(library: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn mach_thread_self() -> c_uint;
    fn mach_timebase_info(info: *mut Timebase) -> c_int;
    fn thread_policy_set(
        thread: c_uint,
        flavor: c_uint,
        policy: *const TimeConstraint,
        count: c_uint,
    ) -> c_int;
}

/// the length of the scheduler's ticks in nanoseconds, as a fraction
#[derive(Default)]
#[repr(C)]
struct Timebase {
    numerator: u32,
    denominator: u32,
}

/// `thread_time_constraint_policy` in `mach/thread_policy.h`, with times in ticks
#[repr(C)]
struct TimeConstraint {
    period: u32,
    computation: u32,
    constraint: u32,
    preemptible: u32,
}

/// instructions and cycles, laid out like xnu's `struct thsc_cpi`
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Count {
    pub instructions: u64,
    pub cycles: u64,
}

/// the counts of this thread on each kind of core, fastest first
pub struct Snapshot([Count; MAX_CORE_KINDS]);

impl Snapshot {
    /// get the counts since `start`, or `None` if any were on a slower kind of core
    pub fn since(&self, start: &Self) -> Option<Count> {
        let [fastest, slower @ ..] = &self.0;
        let [fastest_start, slower_start @ ..] = &start.0;
        let stayed = slower
            .iter()
            .zip(slower_start)
            .all(|(end, start)| end.instructions == start.instructions);
        stayed.then(|| Count {
            instructions: fastest.instructions - fastest_start.instructions,
            cycles: fastest.cycles - fastest_start.cycles,
        })
    }
}

/// the counters of the current thread
#[derive(Clone, Copy)]
pub struct Counters(ThreadSelfCounts);

impl Counters {
    /// look up the counters, or return `None` if they are missing or stuck at zero
    pub fn find() -> Option<Self> {
        // SAFETY: the name is a C string. The function is private, so it is looked up here rather
        // than linked to, in case a later macOS lacks it.
        let address = unsafe { dlsym(ANY_LIBRARY, c"thread_selfcounts".as_ptr()) };
        if address.is_null() {
            None
        } else {
            // SAFETY: this is the signature in xnu's `libsyscall/wrappers/thread_counts.h`.
            let function = unsafe { std::mem::transmute::<*mut c_void, ThreadSelfCounts>(address) };
            let counters = Self(function);
            // the thread may not have been on a performance core yet
            let works = |count: &Count| count.instructions > 0 && count.cycles > 0;
            counters.read().0.iter().any(works).then_some(counters)
        }
    }

    /// read the counts so far, which are all zero if they can't be read
    pub fn read(self) -> Snapshot {
        let mut counts = [Count::default(); MAX_CORE_KINDS];
        // SAFETY: the kernel writes at most the given number of bytes, all of them integers.
        unsafe {
            (self.0)(
                COUNTS_PER_CORE_KIND,
                counts.as_mut_ptr().cast(),
                size_of_val(&counts),
            )
        };
        Snapshot(counts)
    }
}

/// ask for the scheduling that audio threads use, which keeps this thread on a performance core
pub fn prefer_performance_cores() {
    let mut timebase = Timebase::default();
    // SAFETY: the pointer is to a struct with the expected layout.
    unsafe { mach_timebase_info(&raw mut timebase) };
    let ticks =
        TURN.as_nanos() * u128::from(timebase.denominator) / u128::from(timebase.numerator.max(1));
    let turn = u32::try_from(ticks).unwrap_or(u32::MAX);
    let policy = TimeConstraint {
        period: 0,
        computation: turn,
        constraint: turn,
        preemptible: 1,
    };
    // SAFETY: this only changes how the current thread is scheduled, and the count is the size of
    // the policy in 32-bit words.
    unsafe {
        thread_policy_set(
            mach_thread_self(),
            TIME_CONSTRAINT_POLICY,
            &raw const policy,
            4,
        )
    };
}
