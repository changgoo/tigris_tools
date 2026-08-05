"""Standalone analysis for TIGRESS++ loop and task timing outputs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

LOOP_SUFFIX = ".loop_time.txt"
TASK_SUFFIX = ".task_time.txt"
LOOP_METADATA = {"ncycle", "time", "Nblocks"}
# These timers are measured inside another loop phase and are not independent contributions.
OVERLAPPING_LOOP_TIMERS = {"Feedback", "MassReturn"}


class TimingFormatError(ValueError):
    """Raised when a timing file contains an invalid record."""


@dataclass(frozen=True)
class TimingPaths:
    """A matched pair of timing files."""

    prefix: str
    loop: Path
    task: Path


@dataclass(frozen=True)
class TaskListTiming:
    """Samples for one Athena++ task list."""

    name: str
    ncycle: np.ndarray
    total: np.ndarray
    tasks: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class PhaseStats:
    """Summary statistics for one top-level loop timer."""

    name: str
    median: float
    mean: float
    p05: float
    p95: float
    median_share: float
    median_imbalance: float
    p95_imbalance: float
    overlaps_parent: bool = False


@dataclass(frozen=True)
class TaskStats:
    """Summary statistics for one task timer."""

    task_list: str
    name: str
    median: float
    mean: float
    p05: float
    p95: float
    median_share: float


def _prefix(path: Path, suffix: str) -> str:
    return path.name[: -len(suffix)]


def discover_timing_files(run_dir: Path, prefix: Optional[str] = None) -> TimingPaths:
    """Find a uniquely matched loop/task timing pair in *run_dir*."""
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    if prefix:
        paths = TimingPaths(
            prefix=prefix,
            loop=run_dir / f"{prefix}{LOOP_SUFFIX}",
            task=run_dir / f"{prefix}{TASK_SUFFIX}",
        )
        missing = [str(path) for path in (paths.loop, paths.task) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing timing file(s): " + ", ".join(missing))
        return paths

    loops = {_prefix(path, LOOP_SUFFIX): path for path in run_dir.glob(f"*{LOOP_SUFFIX}")}
    tasks = {_prefix(path, TASK_SUFFIX): path for path in run_dir.glob(f"*{TASK_SUFFIX}")}
    matches = sorted(loops.keys() & tasks.keys())
    if not matches:
        raise FileNotFoundError(f"No matched *{LOOP_SUFFIX} and *{TASK_SUFFIX} files in {run_dir}")
    if len(matches) > 1:
        choices = ", ".join(matches)
        raise ValueError(f"Multiple timing prefixes found ({choices}); select one with --prefix")
    selected = matches[0]
    return TimingPaths(selected, loops[selected], tasks[selected])


def _key_values(text: str, path: Path, line_number: int) -> dict[str, float]:
    values: dict[str, float] = {}
    for field in text.split(","):
        if "=" not in field:
            continue
        key, raw_value = field.split("=", 1)
        try:
            values[key.strip().lstrip("# ")] = float(raw_value)
        except ValueError as exc:
            raise TimingFormatError(
                f"{path}:{line_number}: invalid numeric value in {field!r}"
            ) from exc
    return values


def load_loop_time(path: Path) -> dict[str, np.ndarray]:
    """Load a loop timing file into one NumPy array per field."""
    path = path.expanduser().resolve()
    records: list[dict[str, float]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = _key_values(line, path, line_number)
            if "ncycle" not in record or "All" not in record:
                raise TimingFormatError(
                    f"{path}:{line_number}: loop record requires ncycle and All fields"
                )
            records.append(record)
    if not records:
        raise TimingFormatError(f"No timing records in {path}")

    fields = sorted({key for record in records for key in record})
    return {
        field: np.asarray([record.get(field, np.nan) for record in records], dtype=float)
        for field in fields
    }


def load_task_time(path: Path) -> dict[str, TaskListTiming]:
    """Load all task-list blocks, including the final block in the file."""
    path = path.expanduser().resolve()
    records: dict[str, list[dict[str, float]]] = {}
    current: Optional[dict[str, float]] = None
    current_name: Optional[str] = None

    def finish_block() -> None:
        nonlocal current, current_name
        if current is not None and current_name is not None:
            records.setdefault(current_name, []).append(current)
        current = None
        current_name = None

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                finish_block()
                fields: dict[str, str] = {}
                for field in stripped[1:].split(","):
                    if "=" in field:
                        key, value = field.split("=", 1)
                        fields[key.strip()] = value.strip()
                try:
                    current_name = fields["TaskList"]
                    current = {
                        "ncycle": float(fields["ncycle"]),
                        "total": float(fields["time"]),
                    }
                except (KeyError, ValueError) as exc:
                    raise TimingFormatError(
                        f"{path}:{line_number}: invalid task-list header"
                    ) from exc
                continue

            if current is None:
                raise TimingFormatError(f"{path}:{line_number}: task appears before a header")
            fields = stripped.split(",")
            task_name = fields[0].strip()
            values = _key_values(",".join(fields[1:]), path, line_number)
            if not task_name or "time" not in values:
                raise TimingFormatError(f"{path}:{line_number}: invalid task record")
            if task_name in current:
                raise TimingFormatError(
                    f"{path}:{line_number}: duplicate task {task_name!r} in one block"
                )
            current[task_name] = values["time"]
    finish_block()

    if not records:
        raise TimingFormatError(f"No task-list blocks in {path}")

    result: dict[str, TaskListTiming] = {}
    for name, samples in records.items():
        task_names = sorted({key for sample in samples for key in sample} - {"ncycle", "total"})
        result[name] = TaskListTiming(
            name=name,
            ncycle=np.asarray([sample["ncycle"] for sample in samples], dtype=float),
            total=np.asarray([sample["total"] for sample in samples], dtype=float),
            tasks={
                task: np.asarray([sample.get(task, np.nan) for sample in samples], dtype=float)
                for task in task_names
            },
        )
    return result


def infer_cycles_per_sample(task_lists: Mapping[str, TaskListTiming]) -> int:
    """Infer ncycle_out_timing from the spacing between task blocks."""
    spacings: list[float] = []
    for timing in task_lists.values():
        unique_cycles = np.unique(timing.ncycle[np.isfinite(timing.ncycle)])
        spacings.extend(np.diff(unique_cycles).tolist())
    positive = np.asarray([spacing for spacing in spacings if spacing > 0], dtype=float)
    if not positive.size:
        return 1
    inferred = int(round(float(np.median(positive))))
    if inferred <= 0:
        raise TimingFormatError("Could not infer a positive timing-output interval")
    return inferred


def _sample_mask(ncycle: np.ndarray, skip_samples: int, start_cycle: Optional[int]) -> np.ndarray:
    mask = np.isfinite(ncycle)
    indices = np.flatnonzero(mask)
    if skip_samples:
        mask[indices[:skip_samples]] = False
    if start_cycle is not None:
        mask &= ncycle >= start_cycle
    if not np.any(mask):
        raise ValueError("No timing samples remain after filtering")
    return mask


def summarize_loop(
    loop: Mapping[str, np.ndarray], skip_samples: int = 1, start_cycle: Optional[int] = None
) -> list[PhaseStats]:
    """Summarize loop phases in CPU-seconds per cycle."""
    mask = _sample_mask(loop["ncycle"], skip_samples, start_cycle)
    total = loop["All"][mask]
    summaries: list[PhaseStats] = []
    names = sorted(
        key
        for key in loop
        if key not in LOOP_METADATA and key != "All" and not key.endswith("_imb")
    )
    for name in names:
        values = loop[name][mask]
        finite = np.isfinite(values) & np.isfinite(total) & (total > 0)
        if not np.any(finite):
            continue
        imbalance = loop.get(f"{name}_imb")
        imb_values = imbalance[mask] if imbalance is not None else np.asarray([np.nan])
        summaries.append(
            PhaseStats(
                name=name,
                median=float(np.nanmedian(values)),
                mean=float(np.nanmean(values)),
                p05=float(np.nanpercentile(values, 5)),
                p95=float(np.nanpercentile(values, 95)),
                median_share=float(np.nanmedian(values[finite] / total[finite])),
                median_imbalance=float(np.nanmedian(imb_values)),
                p95_imbalance=float(np.nanpercentile(imb_values, 95)),
                overlaps_parent=name in OVERLAPPING_LOOP_TIMERS,
            )
        )
    return sorted(summaries, key=lambda item: item.median, reverse=True)


def summarize_tasks(
    task_lists: Mapping[str, TaskListTiming],
    cycles_per_sample: int,
    skip_samples: int = 1,
    start_cycle: Optional[int] = None,
) -> list[TaskStats]:
    """Summarize detailed task timers in CPU-seconds per cycle."""
    summaries: list[TaskStats] = []
    for task_list, timing in task_lists.items():
        mask = _sample_mask(timing.ncycle, skip_samples, start_cycle)
        total = timing.total[mask] / cycles_per_sample
        for name, raw_values in timing.tasks.items():
            values = raw_values[mask] / cycles_per_sample
            finite = np.isfinite(values) & np.isfinite(total) & (total > 0)
            if not np.any(finite):
                continue
            summaries.append(
                TaskStats(
                    task_list=task_list,
                    name=name,
                    median=float(np.nanmedian(values)),
                    mean=float(np.nanmean(values)),
                    p05=float(np.nanpercentile(values, 5)),
                    p95=float(np.nanpercentile(values, 95)),
                    median_share=float(np.nanmedian(values[finite] / total[finite])),
                )
            )
    return sorted(summaries, key=lambda item: (item.task_list, -item.median, item.name))


def _quarter_trend(values: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    selected = values[mask]
    count = max(1, selected.size // 4)
    first = float(np.nanmedian(selected[:count]))
    last = float(np.nanmedian(selected[-count:]))
    change = (last / first - 1.0) if first else np.nan
    return first, last, change


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_tables(
    output_dir: Path, phases: Sequence[PhaseStats], tasks: Sequence[TaskStats]
) -> None:
    """Write machine-readable loop and task summary tables."""
    _write_csv(
        output_dir / "loop_summary.csv",
        (
            "phase",
            "median_cpu_s_per_cycle",
            "mean_cpu_s_per_cycle",
            "p05_cpu_s_per_cycle",
            "p95_cpu_s_per_cycle",
            "median_share_pct",
            "median_imbalance",
            "p95_imbalance",
            "overlaps_parent",
        ),
        (
            {
                "phase": item.name,
                "median_cpu_s_per_cycle": f"{item.median:.8g}",
                "mean_cpu_s_per_cycle": f"{item.mean:.8g}",
                "p05_cpu_s_per_cycle": f"{item.p05:.8g}",
                "p95_cpu_s_per_cycle": f"{item.p95:.8g}",
                "median_share_pct": f"{100 * item.median_share:.8g}",
                "median_imbalance": f"{item.median_imbalance:.8g}",
                "p95_imbalance": f"{item.p95_imbalance:.8g}",
                "overlaps_parent": item.overlaps_parent,
            }
            for item in phases
        ),
    )
    _write_csv(
        output_dir / "task_summary.csv",
        (
            "task_list",
            "task",
            "median_cpu_s_per_cycle",
            "mean_cpu_s_per_cycle",
            "p05_cpu_s_per_cycle",
            "p95_cpu_s_per_cycle",
            "median_tasklist_share_pct",
        ),
        (
            {
                "task_list": item.task_list,
                "task": item.name,
                "median_cpu_s_per_cycle": f"{item.median:.8g}",
                "mean_cpu_s_per_cycle": f"{item.mean:.8g}",
                "p05_cpu_s_per_cycle": f"{item.p05:.8g}",
                "p95_cpu_s_per_cycle": f"{item.p95:.8g}",
                "median_tasklist_share_pct": f"{100 * item.median_share:.8g}",
            }
            for item in tasks
        ),
    )


def write_report(
    path: Path,
    paths: TimingPaths,
    loop: Mapping[str, np.ndarray],
    phases: Sequence[PhaseStats],
    tasks: Sequence[TaskStats],
    cycles_per_sample: int,
    skip_samples: int,
    start_cycle: Optional[int],
    top: int,
) -> str:
    """Write and return a concise Markdown bottleneck report."""
    mask = _sample_mask(loop["ncycle"], skip_samples, start_cycle)
    exclusive = [item for item in phases if not item.overlaps_parent]
    bottleneck = exclusive[0]
    all_first, all_last, all_change = _quarter_trend(loop["All"], mask)
    phase_first, phase_last, phase_change = _quarter_trend(loop[bottleneck.name], mask)
    cycle = loop["ncycle"][mask]
    nblocks = loop.get("Nblocks")
    block_text = (
        "unknown" if nblocks is None else f"{int(round(float(np.nanmedian(nblocks[mask]))))}"
    )

    lines = [
        f"# Timing analysis: {paths.prefix}",
        "",
        "## Main finding",
        "",
        (
            f"**{bottleneck.name} is the overall bottleneck:** median "
            f"{bottleneck.median:.3g} CPU-s/cycle, or "
            f"{100 * bottleneck.median_share:.1f}% of total measured CPU time."
        ),
        "",
        (
            f"Total cost changed from {all_first:.3g} to {all_last:.3g} CPU-s/cycle "
            f"between the first and last quarters ({100 * all_change:+.1f}%). "
            f"{bottleneck.name} changed from {phase_first:.3g} to {phase_last:.3g} "
            f"CPU-s/cycle ({100 * phase_change:+.1f}%)."
        ),
        "",
        "## Run and filtering",
        "",
        f"- Loop samples analyzed: {int(np.count_nonzero(mask))} of {loop['ncycle'].size}",
        f"- Cycle range analyzed: {int(cycle[0])}--{int(cycle[-1])}",
        f"- Timing interval inferred/selected: {cycles_per_sample} cycles",
        f"- Mesh blocks: {block_text}",
        f"- Loop timing: `{paths.loop}`",
        f"- Task timing: `{paths.task}`",
        "",
        "Loop values are already normalized per simulation cycle and summed across MPI ranks. "
        "Task values are divided by the timing-output interval; they sum MeshBlock/thread/rank "
        "work. Thus both tables report aggregate CPU-seconds per cycle, not wall time.",
        "",
        "## Top-level phases",
        "",
        "| Phase | Median CPU-s/cycle | Share of `All` | Median imbalance | p95 imbalance |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in exclusive[:top]:
        lines.append(
            f"| {item.name} | {item.median:.3g} | {100 * item.median_share:.2f}% | "
            f"{item.median_imbalance:.3f} | {item.p95_imbalance:.3f} |"
        )
    overlap = [item for item in phases if item.overlaps_parent]
    if overlap:
        names = ", ".join(f"`{item.name}`" for item in overlap)
        explanation = (
            "is a nested timer and is excluded"
            if len(overlap) == 1
            else "are nested timers and are excluded"
        )
        lines.extend(
            [
                "",
                f"{names} {explanation} from the phase ranking to avoid double counting.",
            ]
        )

    lines.extend(["", "## Detailed task bottlenecks", ""])
    for task_list in sorted({item.task_list for item in tasks}):
        selected = [item for item in tasks if item.task_list == task_list][:top]
        lines.extend(
            [
                f"### {task_list}",
                "",
                "| Task | Median CPU-s/cycle | Share of task-list total |",
                "|---|---:|---:|",
            ]
        )
        for item in selected:
            lines.append(f"| {item.name} | {item.median:.3g} | {100 * item.median_share:.2f}% |")
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            f"Optimization should start with `{bottleneck.name}`; its median imbalance ratio "
            f"is {bottleneck.median_imbalance:.3f}, so "
            + (
                "the cost is primarily computation/communication shared across ranks rather than "
                "rank load imbalance."
                if bottleneck.median_imbalance < 1.1
                else "rank imbalance is also a material part of the bottleneck."
            ),
            "The task-list tables diagnose only the integrator and operator-split portions; they "
            "do not decompose a separate top-level phase such as ray tracing.",
            "",
        ]
    )
    report = "\n".join(lines)
    path.write_text(report, encoding="utf-8")
    return report


def _plot_imports():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires Matplotlib; install with python -m pip install -e '.[figure]'"
        ) from exc
    return plt


def plot_overview(
    path: Path,
    loop: Mapping[str, np.ndarray],
    phases: Sequence[PhaseStats],
    skip_samples: int,
    start_cycle: Optional[int],
) -> None:
    """Plot phase shares, time evolution, and MPI imbalance diagnostics."""
    plt = _plot_imports()
    mask = _sample_mask(loop["ncycle"], skip_samples, start_cycle)
    cycle = loop["ncycle"][mask]
    exclusive = [item for item in phases if not item.overlaps_parent and item.median > 0]
    shown = exclusive[:8]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    ordered = list(reversed(shown))
    colors = ["#d9e3f0"] * len(ordered)
    colors[-1] = "#c43c39"
    shares = [100 * item.median_share for item in ordered]
    axes[0, 0].barh([item.name for item in ordered], shares, color=colors)
    axes[0, 0].set_xlabel("median share of total CPU time [%]")
    axes[0, 0].set_title("Top-level phase cost")
    for index, value in enumerate(shares):
        axes[0, 0].text(value, index, f" {value:.2f}%", va="center", fontsize=9)

    axes[0, 1].plot(cycle, loop["All"][mask], color="black", linewidth=1.5)
    axes[0, 1].set_xlabel("cycle")
    axes[0, 1].set_ylabel("aggregate CPU-s/cycle")
    axes[0, 1].set_title("Total cost evolution")
    axes[0, 1].grid(alpha=0.25)

    for item in shown[:4]:
        axes[1, 0].plot(
            cycle,
            100 * loop[item.name][mask] / loop["All"][mask],
            label=item.name,
            linewidth=1.4,
        )
    axes[1, 0].set_xlabel("cycle")
    axes[1, 0].set_ylabel("share of total [%]")
    axes[1, 0].set_title("Dominant phase shares")
    axes[1, 0].legend(frameon=False, fontsize=9)
    axes[1, 0].grid(alpha=0.25)

    imbalance = list(reversed(sorted(shown, key=lambda item: item.p95_imbalance)))
    positions = np.arange(len(imbalance))
    axes[1, 1].barh(
        positions - 0.18,
        [item.median_imbalance for item in imbalance],
        height=0.36,
        label="median",
        color="#4c78a8",
    )
    axes[1, 1].barh(
        positions + 0.18,
        [item.p95_imbalance for item in imbalance],
        height=0.36,
        label="p95",
        color="#f2a541",
    )
    axes[1, 1].set_yticks(positions, [item.name for item in imbalance])
    axes[1, 1].axvline(1.0, color="black", linewidth=0.8)
    axes[1, 1].set_xlabel("slowest-rank / mean-rank time")
    axes[1, 1].set_title("MPI load imbalance")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(axis="x", alpha=0.25)

    fig.suptitle("TIGRESS++ timing overview", fontsize=15)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tasks(path: Path, tasks: Sequence[TaskStats], top: int) -> None:
    """Plot the largest detailed tasks within every task list."""
    plt = _plot_imports()
    names = sorted({item.task_list for item in tasks})
    fig, axes = plt.subplots(
        1, len(names), figsize=(7 * len(names), max(5, 0.42 * top + 2)), squeeze=False
    )
    for axis, task_list in zip(axes[0], names):
        selected = [item for item in tasks if item.task_list == task_list][:top]
        selected.reverse()
        values = [item.median for item in selected]
        colors = ["#d9e3f0"] * len(selected)
        if colors:
            colors[-1] = "#c43c39"
        axis.barh([item.name for item in selected], values, color=colors)
        axis.set_xlabel("median aggregate CPU-s/cycle")
        axis.set_title(task_list)
        axis.grid(axis="x", alpha=0.25)
        for index, item in enumerate(selected):
            axis.text(
                item.median,
                index,
                f" {item.median:.2f} ({100 * item.median_share:.1f}%)",
                va="center",
                fontsize=8,
            )
    fig.suptitle("Detailed task-list bottlenecks", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze TIGRESS++ loop_time.txt and task_time.txt performance outputs."
    )
    parser.add_argument("run_dir", type=Path, help="simulation run directory")
    parser.add_argument("--prefix", help="problem_id prefix when the directory has multiple runs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: RUN_DIR/timing_analysis)",
    )
    parser.add_argument(
        "--cycles-per-sample",
        type=int,
        help="override inferred ncycle_out_timing used to normalize task timers",
    )
    parser.add_argument(
        "--skip-samples",
        type=int,
        default=1,
        help="skip startup timing samples (default: 1)",
    )
    parser.add_argument("--start-cycle", type=int, help="ignore samples before this cycle")
    parser.add_argument("--top", type=int, default=12, help="tasks shown per list (default: 12)")
    parser.add_argument("--no-plots", action="store_true", help="write CSV/report only")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.skip_samples < 0:
        raise SystemExit("--skip-samples must be non-negative")
    if args.top <= 0:
        raise SystemExit("--top must be positive")
    if args.cycles_per_sample is not None and args.cycles_per_sample <= 0:
        raise SystemExit("--cycles-per-sample must be positive")

    paths = discover_timing_files(args.run_dir, args.prefix)
    loop = load_loop_time(paths.loop)
    task_lists = load_task_time(paths.task)
    cycles_per_sample = args.cycles_per_sample or infer_cycles_per_sample(task_lists)
    phases = summarize_loop(loop, args.skip_samples, args.start_cycle)
    tasks = summarize_tasks(task_lists, cycles_per_sample, args.skip_samples, args.start_cycle)

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else args.run_dir.expanduser().resolve() / "timing_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_tables(output_dir, phases, tasks)
    report = write_report(
        output_dir / "timing_report.md",
        paths,
        loop,
        phases,
        tasks,
        cycles_per_sample,
        args.skip_samples,
        args.start_cycle,
        args.top,
    )
    if not args.no_plots:
        plot_overview(
            output_dir / "timing_overview.png",
            loop,
            phases,
            args.skip_samples,
            args.start_cycle,
        )
        plot_tasks(output_dir / "task_breakdown.png", tasks, args.top)

    main_finding = report.split("## Main finding\n\n", 1)[1].split("\n", 1)[0]
    print(main_finding.replace("**", ""))
    print(f"Wrote timing analysis to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
