//! benchmarks that hold up when other processes compete for the processor
//!
//! see `benches/README.md` for how to run them
#![warn(clippy::pedantic)]
#![allow(clippy::cast_precision_loss)]

#[cfg(target_os = "macos")]
mod counters;
#[cfg(not(target_os = "macos"))]
#[path = "no_counters.rs"]
mod counters;
mod measure;
mod problems;

use measure::{Cost, Measurement, Meter};
use problems::{Case, Problem, matching_cases};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

const USAGE: &str = "\
usage: benchmark [options] [filter]...

runs the cases whose names contain any of the filters, or all of them.

options:
  --quick              take few samples, to check that everything works
  --against <path>     compare with another build of this benchmark
  --profile <case>     repeat one case for a profiler to attach to
  --seconds <number>   how long to profile for (default 30)
  --list               print the names of the cases
  --help               print this message";

/// the version of [`Worker`]'s requests that an executable understands
const GREETING: &str = "quadprog benchmark 1 with";

/// what to do with the matching cases
enum Mode {
    Run,
    Against(PathBuf),
    Profile(String),
    List,
    Help,
    /// measure what the parent process asks for
    Work,
}

/// the parsed command line
struct Options {
    mode: Mode,
    filters: Vec<String>,
    quick: bool,
    seconds: f64,
}

impl Options {
    /// parse the arguments after the name of the executable
    fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            mode: Mode::Run,
            filters: Vec::new(),
            quick: false,
            seconds: 30.0,
        };
        while let Some(argument) = arguments.next() {
            let mut value = || arguments.next().ok_or(format!("{argument} needs a value"));
            match argument.as_str() {
                // cargo always passes this
                "--bench" => {}
                "--quick" => options.quick = true,
                "--against" => options.mode = Mode::Against(value()?.into()),
                "--profile" => options.mode = Mode::Profile(value()?),
                "--seconds" => {
                    options.seconds = value()?
                        .parse()
                        .ok()
                        .filter(|seconds| (0.0..1e9).contains(seconds))
                        .ok_or("--seconds needs a number")?;
                }
                "--list" => options.mode = Mode::List,
                "--help" => options.mode = Mode::Help,
                "--work" => options.mode = Mode::Work,
                _ if argument.starts_with('-') => return Err(format!("unknown option {argument}")),
                _ => options.filters.push(argument),
            }
        }
        Ok(options)
    }

    /// get how long to sample each case for
    fn duration(&self) -> Duration {
        Duration::from_millis(if self.quick { 10 } else { 400 })
    }
}

fn main() -> ExitCode {
    let options = match Options::parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if cfg!(debug_assertions) {
        eprintln!("warning: this build is not optimized, so its results mean little");
    }

    let cases = matching_cases(&options.filters);
    let result = match &options.mode {
        Mode::Help => {
            println!("{USAGE}");
            Ok(())
        }
        _ if cases.is_empty() => Err("no case matches".to_owned()),
        Mode::Run => {
            run(&cases, options.duration());
            Ok(())
        }
        Mode::Against(other) => compare(&cases, other, options.duration()),
        Mode::Profile(name) => profile(name, Duration::from_secs_f64(options.seconds)),
        Mode::List => {
            for case in &cases {
                println!("{}", case.name);
            }
            Ok(())
        }
        Mode::Work => work(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// explain the results, with a warning if they are only times
fn print_preamble(has_counters: bool) {
    if has_counters {
        println!(
            "fewest instructions and cycles per solve, in samples that stayed on performance cores"
        );
    } else {
        println!(
            "warning: there are no hardware counters here, so these are the shortest elapsed \
             times, which other processes distort"
        );
    }
}

/// format a value with a decimal only if it is small enough to matter
fn format_cost(value: f64) -> String {
    if value < 10_000.0 {
        format!("{value:.1}")
    } else {
        format!("{value:.0}")
    }
}

/// measure each case
fn run(cases: &[Case], duration: Duration) {
    let meter = Meter::new();
    let has_counters = matches!(meter, Meter::Counters(..));
    print_preamble(has_counters);
    let metrics = if has_counters {
        format!("{:>14} {:>14}", "instructions", "cycles")
    } else {
        format!("{:>14}", "wall ns")
    };
    println!(
        "{:<22} {metrics} {:>6} {:>13} {:>6} {:>7}",
        "case", "batch", "usable", "added", "active"
    );
    for case in cases {
        let problem = case.build();
        let measurement = meter.measure(&problem, meter.calibrate(&problem), duration);
        let cost = match measurement.cost {
            Some(Cost::Counted {
                instructions,
                cycles,
            }) => format!(
                "{:>14} {:>14}",
                format_cost(instructions),
                format_cost(cycles)
            ),
            Some(Cost::Timed { nanoseconds }) => format!("{:>14}", format_cost(nanoseconds)),
            None => format!("{:>29}", "no usable sample"),
        };
        println!(
            "{:<22} {cost} {:>6} {:>13} {:>6} {:>7}",
            case.name,
            measurement.batch,
            format!("{}/{}", measurement.usable, measurement.samples),
            measurement.added,
            measurement.active,
        );
    }
}

/// solve one case over and over
fn profile(name: &str, duration: Duration) -> Result<(), String> {
    let cases = matching_cases(&[]);
    let case = cases
        .iter()
        .find(|case| case.name == name)
        .ok_or_else(|| format!("no case is named {name}; --list prints the names"))?;
    let problem = case.build();
    // enough solves between looks at the clock that those don't show up
    let batch = measure::max_batch(&problem);
    let mut matrices = vec![0.0; batch * problem.matrix_len()];
    println!(
        "solving {name} for {} s in process {}",
        duration.as_secs_f64(),
        std::process::id()
    );
    let start = Instant::now();
    let mut solves = 0;
    while start.elapsed() < duration {
        problem.refill(&mut matrices);
        assert_eq!(problem.solve_each(&mut matrices), batch);
        solves += batch;
    }
    println!("solved {solves} times");
    Ok(())
}

/// answer each request on standard input, for [`Worker`]
///
/// a request is a case name, a batch size or zero to pick one, and a number of milliseconds.
/// The answer is a measurement, `missing` or `failed`.
fn work() -> Result<(), String> {
    let meter = Meter::new();
    let cases = matching_cases(&[]);
    let mut latest: Option<(String, Problem)> = None;
    println!("{GREETING} {}", meter.name());
    for line in std::io::stdin().lines() {
        let line = line.map_err(|error| error.to_string())?;
        let mut words = line.split_whitespace();
        let (Some(name), Some(Ok(batch)), Some(Ok(milliseconds))) = (
            words.next(),
            words.next().map(str::parse::<usize>),
            words.next().map(str::parse),
        ) else {
            return Err(format!("can't understand the request {line:?}"));
        };
        let Some(case) = cases.iter().find(|case| case.name == name) else {
            println!("missing");
            continue;
        };
        let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let problem = match latest.take() {
                Some((built, problem)) if built == name => problem,
                _ => case.build(),
            };
            let batch = if batch == 0 {
                meter.calibrate(&problem)
            } else {
                batch
            };
            let measurement = meter.measure(&problem, batch, Duration::from_millis(milliseconds));
            latest = Some((name.to_owned(), problem));
            measurement
        }));
        match answer {
            Ok(measurement) => println!("{measurement}"),
            Err(_) => println!("failed"),
        }
    }
    Ok(())
}

/// a build of this benchmark that measures on request
struct Worker {
    process: Child,
    requests: ChildStdin,
    answers: BufReader<ChildStdout>,
    /// whether it measures with counters, rather than the clock
    has_counters: bool,
}

impl Worker {
    /// start the executable at `path`
    fn start(path: &Path) -> Result<Self, String> {
        let describe = |error: std::io::Error| format!("can't run {}: {error}", path.display());
        let mut process = Command::new(path)
            .arg("--work")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(describe)?;
        let requests = process.stdin.take().expect("it is piped");
        let answers = BufReader::new(process.stdout.take().expect("it is piped"));
        let mut worker = Self {
            process,
            requests,
            answers,
            has_counters: false,
        };
        let greeting = worker.answer().unwrap_or_default();
        if let Some(meter) = greeting.strip_prefix(GREETING) {
            worker.has_counters = meter.trim() == "counters";
            Ok(worker)
        } else {
            Err(format!(
                "{} isn't a compatible build of this benchmark",
                path.display()
            ))
        }
    }

    /// read the next line that the process prints
    fn answer(&mut self) -> Result<String, String> {
        let mut line = String::new();
        match self.answers.read_line(&mut line) {
            Ok(1..) => Ok(line.trim_end().to_owned()),
            Ok(0) => Err("the process ended".to_owned()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// measure a case, picking a batch size if it is zero
    fn measure(
        &mut self,
        name: &str,
        batch: usize,
        duration: Duration,
    ) -> Result<Measurement, String> {
        writeln!(self.requests, "{name} {batch} {}", duration.as_millis())
            .map_err(|error| error.to_string())?;
        match self.answer()?.as_str() {
            "missing" => Err("has no such case".to_owned()),
            "failed" => Err("gets the wrong answer".to_owned()),
            line => line.parse(),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // it may have ended already
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

/// how often to start each build per case, since now and then a whole process is a tenth slower
const RESTARTS: u32 = 5;

/// start both builds, or fail if they can't be compared
fn start_both(paths: &[PathBuf; 2]) -> Result<[Worker; 2], String> {
    let [this, other] = paths;
    let workers = [Worker::start(this)?, Worker::start(other)?];
    if workers[0].has_counters == workers[1].has_counters {
        Ok(workers)
    } else {
        Err("only one of the builds managed to read the counters; try again".to_owned())
    }
}

/// compare each case between this build and the one at `other`
fn compare(cases: &[Case], other: &Path, duration: Duration) -> Result<(), String> {
    let this = std::env::current_exe().map_err(|error| error.to_string())?;
    // a bare name would otherwise be looked up in PATH
    let other = std::path::absolute(other).map_err(|error| error.to_string())?;
    let paths = [this, other];
    let has_counters = start_both(&paths)?[0].has_counters;
    print_preamble(has_counters);
    println!(
        "ratios are this build over {}: below 1 is better",
        paths[1].display()
    );
    let metrics = if has_counters {
        format!("{:>13} {:>8}", "instructions", "cycles")
    } else {
        format!("{:>13}", "wall time")
    };
    println!(
        "{:<22} {metrics} {:>13} {:>13}",
        "case", "usable", "other usable"
    );
    for case in cases {
        match compare_case(&case.name, &paths, duration) {
            Ok([this, other]) => {
                let ratio = match this
                    .cost
                    .zip(other.cost)
                    .map(|(this, other)| this.ratio(other))
                {
                    Some(Cost::Counted {
                        instructions,
                        cycles,
                    }) => format!("{instructions:>13.4} {cycles:>8.4}"),
                    Some(Cost::Timed { nanoseconds }) => format!("{nanoseconds:>13.4}"),
                    None => format!("{:>22}", "no usable sample"),
                };
                let path = if this.added == other.added {
                    String::new()
                } else {
                    format!("  adds {} constraints, not {}", this.added, other.added)
                };
                println!(
                    "{:<22} {ratio} {:>13} {:>13}{path}",
                    case.name,
                    format!("{}/{}", this.usable, this.samples),
                    format!("{}/{}", other.usable, other.samples),
                );
            }
            Err(message) => println!("{:<22} skipped: {message}", case.name),
        }
    }
    Ok(())
}

/// measure a case with each build in turn
fn compare_case(
    name: &str,
    paths: &[PathBuf; 2],
    duration: Duration,
) -> Result<[Measurement; 2], String> {
    let slice = duration / (2 * RESTARTS);
    let mut best: Option<[Measurement; 2]> = None;
    for _ in 0..RESTARTS {
        let [mut this, mut other] = start_both(paths)?;
        let mut measure_this = |batch| {
            this.measure(name, batch, slice)
                .map_err(|message| format!("this build {message}"))
        };
        let mut measure_other = |batch| {
            other
                .measure(name, batch, slice)
                .map_err(|message| format!("the other build {message}"))
        };
        let first = measure_this(best.map_or(0, |[this, _]| this.batch))?;
        let batch = first.batch;
        let others = measure_other(batch)?.merge(measure_other(batch)?);
        let both = [first.merge(measure_this(batch)?), others];
        if both[0].fingerprint != both[1].fingerprint {
            return Err("the other build solves a different problem".to_owned());
        }
        best = Some(match best {
            Some([this, other]) => [this.merge(both[0]), other.merge(both[1])],
            None => both,
        });
    }
    best.ok_or_else(|| "nothing was measured".to_owned())
}
