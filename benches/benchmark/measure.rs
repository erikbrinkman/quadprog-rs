//! counts of the instructions and cycles of a solve, or its time where counters are missing

use crate::counters::{Count, Counters, prefer_performance_cores};
use crate::problems::Problem;
use std::fmt::{Display, Formatter};
use std::str::{FromStr, SplitWhitespace};
use std::time::{Duration, Instant};

/// enough work to dwarf reading the counters, but often finish before the thread is interrupted
const TARGET_INSTRUCTIONS: f64 = 300_000.0;

/// about as much work as [`TARGET_INSTRUCTIONS`]
const TARGET_NANOSECONDS: f64 = 50_000.0;

/// the most values of `Q` to lay out for one sample, so that they fit in the fastest cache
const MAX_BATCH_VALUES: usize = 4096;

/// the fewest samples to take, however long they are
const MIN_SAMPLES: usize = 3;

/// how long to work before resting, since macOS slows down real-time threads that never do
const WORK_BEFORE_REST: Duration = Duration::from_millis(10);

/// how long to rest, after which macOS picks a core for the thread again
const REST: Duration = Duration::from_micros(100);

/// how long to wait for a performance core before giving up on the counters
const LONGEST_WAIT: Duration = Duration::from_secs(10);

/// the least that a solve was seen to cost
#[derive(Clone, Copy)]
pub enum Cost {
    /// counts from the processor
    Counted { instructions: f64, cycles: f64 },
    /// elapsed time, which other processes inflate
    Timed { nanoseconds: f64 },
}

impl Cost {
    /// apply `combine` to each metric of two costs, which have to be of the same kind
    fn zip_with(self, other: Self, combine: impl Fn(f64, f64) -> f64) -> Self {
        match (self, other) {
            (
                Self::Counted {
                    instructions,
                    cycles,
                },
                Self::Counted {
                    instructions: other_instructions,
                    cycles: other_cycles,
                },
            ) => Self::Counted {
                instructions: combine(instructions, other_instructions),
                cycles: combine(cycles, other_cycles),
            },
            (
                Self::Timed { nanoseconds },
                Self::Timed {
                    nanoseconds: other_nanoseconds,
                },
            ) => Self::Timed {
                nanoseconds: combine(nanoseconds, other_nanoseconds),
            },
            _ => panic!("counts can't be compared with times"),
        }
    }

    /// take the smaller of each metric
    fn min(self, other: Self) -> Self {
        self.zip_with(other, f64::min)
    }

    /// divide each metric by that of `other`
    pub fn ratio(self, other: Self) -> Self {
        self.zip_with(other, |numerator, denominator| numerator / denominator)
    }

    /// split a cost evenly over a number of solves
    fn per(self, solves: usize) -> Self {
        self.zip_with(self, |total, _| total / solves as f64)
    }
}

/// the result of sampling a problem
#[derive(Clone, Copy)]
pub struct Measurement {
    /// the number of solves in each sample
    pub batch: usize,
    /// the number of samples taken
    pub samples: usize,
    /// the number of samples that count, having run only on performance cores
    pub usable: usize,
    /// the least cost per solve over the usable samples, if there were any
    pub cost: Option<Cost>,
    /// the number of constraints added to the active set
    pub added: usize,
    /// the number of constraints active at the optimum
    pub active: usize,
    /// a hash of the problem
    pub fingerprint: u64,
}

impl Measurement {
    /// combine the samples of two measurements of the same problem
    pub fn merge(self, other: Self) -> Self {
        Self {
            samples: self.samples + other.samples,
            usable: self.usable + other.usable,
            cost: match (self.cost, other.cost) {
                (Some(first), Some(second)) => Some(first.min(second)),
                (first, second) => first.or(second),
            },
            ..self
        }
    }
}

impl Display for Measurement {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let Self {
            batch,
            samples,
            usable,
            cost,
            added,
            active,
            fingerprint,
        } = self;
        write!(
            formatter,
            "{batch} {samples} {usable} {added} {active} {fingerprint} "
        )?;
        match cost {
            Some(Cost::Counted {
                instructions,
                cycles,
            }) => write!(formatter, "counted {instructions} {cycles}"),
            Some(Cost::Timed { nanoseconds }) => write!(formatter, "timed {nanoseconds}"),
            None => write!(formatter, "none"),
        }
    }
}

impl FromStr for Measurement {
    type Err = String;

    /// parse what [`Display`] writes, which is how one executable reports to another
    fn from_str(line: &str) -> Result<Self, String> {
        fn next<Value: FromStr>(words: &mut SplitWhitespace<'_>) -> Result<Value, String> {
            words
                .next()
                .and_then(|word| word.parse().ok())
                .ok_or_else(|| "the measurement is garbled".to_owned())
        }
        let words = &mut line.split_whitespace();
        Ok(Self {
            batch: next(words)?,
            samples: next(words)?,
            usable: next(words)?,
            added: next(words)?,
            active: next(words)?,
            fingerprint: next(words)?,
            cost: match next::<String>(words)?.as_str() {
                "counted" => Some(Cost::Counted {
                    instructions: next(words)?,
                    cycles: next(words)?,
                }),
                "timed" => Some(Cost::Timed {
                    nanoseconds: next(words)?,
                }),
                _ => None,
            },
        })
    }
}

/// get the most solves whose matrices fit in the fastest cache, or one if not even that does
pub fn max_batch(problem: &Problem) -> usize {
    (MAX_BATCH_VALUES / problem.matrix_len()).max(1)
}

/// what samples are measured with
pub enum Meter {
    /// the counters, along with what reading them adds to each sample
    Counters(Counters, Count),
    /// the clock
    Clock,
}

impl Meter {
    /// schedule this thread for measuring, and pick the counters if they work or else the clock
    pub fn new() -> Self {
        prefer_performance_cores();
        if let Some(counters) = Counters::find() {
            let deadline = Instant::now() + LONGEST_WAIT;
            let mut empty_samples = Vec::new();
            while empty_samples.len() < 5_000 && Instant::now() < deadline {
                let start = counters.read();
                if let Some(count) = counters.read().since(&start) {
                    empty_samples.push(count);
                } else {
                    std::thread::sleep(REST);
                }
            }
            let instructions = empty_samples.iter().map(|count| count.instructions).min();
            let cycles = empty_samples.iter().map(|count| count.cycles).min();
            match (instructions, cycles) {
                (Some(instructions @ 1..), Some(cycles @ 1..)) => Self::Counters(
                    counters,
                    Count {
                        instructions,
                        cycles,
                    },
                ),
                _ => Self::Clock,
            }
        } else {
            Self::Clock
        }
    }

    /// get a word for what this measures with
    pub fn name(&self) -> &'static str {
        match self {
            Self::Counters(..) => "counters",
            Self::Clock => "clock",
        }
    }

    /// measure the total cost of `work`, or return `None` if it left the performance cores
    fn sample(&self, work: impl FnOnce()) -> Option<Cost> {
        match self {
            Self::Counters(counters, overhead) => {
                let start = counters.read();
                work();
                let count = counters.read().since(&start)?;
                Some(Cost::Counted {
                    instructions: count.instructions as f64 - overhead.instructions as f64,
                    cycles: count.cycles as f64 - overhead.cycles as f64,
                })
            }
            Self::Clock => {
                let start = Instant::now();
                work();
                Some(Cost::Timed {
                    nanoseconds: start.elapsed().as_nanos() as f64,
                })
            }
        }
    }

    /// find how many solves make a sample of about the target cost
    pub fn calibrate(&self, problem: &Problem) -> usize {
        let limit = max_batch(problem);
        let trial = self.measure(problem, limit.min(4), Duration::from_millis(5));
        let wanted = match trial.cost {
            Some(Cost::Counted { instructions, .. }) => TARGET_INSTRUCTIONS / instructions,
            Some(Cost::Timed { nanoseconds }) => TARGET_NANOSECONDS / nanoseconds,
            None => 1.0,
        };
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let batch = wanted as usize;
        batch.clamp(1, limit)
    }

    /// sample `batch` solves at a time for `duration`, or up to four times that if none is usable
    pub fn measure(&self, problem: &Problem, batch: usize, duration: Duration) -> Measurement {
        let mut samples = 0;
        let mut costs = Vec::new();
        let mut matrices = vec![0.0; batch * problem.matrix_len()];
        let start = Instant::now();
        let mut rested = start;
        while samples < MIN_SAMPLES
            || start.elapsed() < duration
            || (costs.is_empty() && start.elapsed() < 4 * duration)
        {
            if rested.elapsed() > WORK_BEFORE_REST {
                std::thread::sleep(REST);
                rested = Instant::now();
            }
            problem.refill(&mut matrices);
            let mut expected = 0;
            let cost = self.sample(|| expected = problem.solve_each(&mut matrices));
            assert_eq!(expected, batch, "a solve gave an unexpected answer");
            samples += 1;
            if let Some(cost) = cost {
                costs.push(cost);
            } else {
                std::thread::sleep(REST);
                rested = Instant::now();
            }
        }
        Measurement {
            batch,
            samples,
            usable: costs.len(),
            cost: costs
                .into_iter()
                .reduce(Cost::min)
                .map(|cost| cost.per(batch)),
            added: problem.outcome.added,
            active: problem.outcome.active,
            fingerprint: problem.fingerprint(),
        }
    }
}
