# TIGRESS++ timing analysis

`tigris-timing` analyzes the paired `*.loop_time.txt` and `*.task_time.txt` files written
when `job/output_timing = true`. It creates a Markdown bottleneck report, CSV summary tables, and
two figures without importing pyathena or the simulation source tree.

Install plotting support, then analyze a run directory:

```sh
python -m pip install -e '.[figure]'
tigris-timing /path/to/run
```

The default output directory is `/path/to/run/timing_analysis/` and contains:

- `timing_report.md`: ranked bottlenecks, trends, and interpretation;
- `loop_summary.csv`: top-level phase cost, share, and MPI imbalance;
- `task_summary.csv`: detailed task-list costs and shares;
- `timing_overview.png`: phase ranking, evolution, and load imbalance;
- `task_breakdown.png`: the most expensive tasks in each task list.

By default the first sample is excluded because startup work often biases it. Use
`--skip-samples 0` to retain it or `--start-cycle N` to select a steady-state window. The task
timing interval (`time/ncycle_out_timing`) is inferred from consecutive task headers; it can be
overridden with `--cycles-per-sample N`. Use `--prefix NAME` if a directory contains more than one
matched timing pair, `--top N` to change the number of detailed tasks shown, or `--no-plots` when
Matplotlib is unavailable.

## Timing semantics

Current TIGRESS++ loop timers are reset at each output and normalized by the number of cycles before
being summed across MPI ranks. Detailed task timers sum MeshBlock, OpenMP-thread, and MPI-rank work;
the analyzer divides them by the inferred output interval. Consequently the report uses aggregate
CPU-seconds per simulation cycle. It does not call these values wall seconds: wall time requires the
rank/thread execution layout and depends on parallel efficiency.

The `_imb` loop fields are `slowest rank / mean rank`; 1.0 is perfectly balanced. `Feedback` and
`MassReturn` are nested inside other phases in current TIGRESS++, so the analyzer reports their
statistics but excludes them from the top-level ranking to avoid double counting.
