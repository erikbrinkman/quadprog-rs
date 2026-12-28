benchmarks
==========

Each case reports the fewest instructions and cycles seen for a solve, which hold steady even when
the machine is busy. They can only be counted on macOS; elsewhere the benchmarks fall back to elapsed
time and say so.

```sh
cargo bench              # every case, in under a minute
cargo bench -- --help    # every option
```

Comparing two versions
----------------------

Build the older version first and keep a copy of the executable that cargo names. The ratios are the
new cost over the old:

```sh
cargo bench --no-run
cp <executable> /tmp/before
# change the solver, then
cargo bench -- --against /tmp/before
```

Differences under 0.1% in instructions or 1% in cycles are noise. Below twenty variables, code that
merely moved can change instructions by 0.6% and cycles by 3%.

Profiling on macOS
------------------

Collect the debug info of the executable that cargo names, repeat one case, and attach to the process
that it prints:

```sh
cargo bench --no-run
xcrun dsymutil <executable>
cargo bench -- --profile many-active/100 --seconds 60
xcrun xctrace record --template 'Time Profiler' --time-limit 10s --attach <pid>
```

The solver's helpers are all inlined into `solve_qp`, but Instruments tells them apart.
