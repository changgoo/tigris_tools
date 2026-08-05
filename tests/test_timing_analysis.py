from pathlib import Path

import numpy as np
import pytest

from tigris_tools.timing_analysis import (
    TimingFormatError,
    discover_timing_files,
    discover_zone_metadata,
    infer_cycles_per_sample,
    load_loop_time,
    load_task_time,
    main,
    summarize_loop,
    summarize_tasks,
    zone_throughput,
)

LOOP_TEXT = """\
ncycle=100,time=1,Nblocks=8,All=20,All_imb=1.1,Hydro=6,Hydro_imb=1.2,RayT=12,RayT_imb=1.01,Feedback=1,Feedback_imb=2
ncycle=200,time=2,Nblocks=8,All=10,All_imb=1.0,Hydro=3,Hydro_imb=1.1,RayT=6,RayT_imb=1.02,Feedback=0.5,Feedback_imb=1.5
ncycle=300,time=3,Nblocks=8,All=12,All_imb=1.0,Hydro=3,Hydro_imb=1.0,RayT=8,RayT_imb=1.03,Feedback=0.6,Feedback_imb=1.4
"""

TASK_TEXT = """\
# ncycle=100, TaskList=TimeIntegrator, time=1000
  HydroFlux, time=700, fraction=0.7
  Primitives, time=300, fraction=0.3
# ncycle=100, TaskList=OperatorSplitTaskList, time=500
  Chemistry, time=500, fraction=1
# ncycle=200, TaskList=TimeIntegrator, time=800
  HydroFlux, time=600, fraction=0.75
  Primitives, time=200, fraction=0.25
# ncycle=200, TaskList=OperatorSplitTaskList, time=400
  Chemistry, time=400, fraction=1
# ncycle=300, TaskList=TimeIntegrator, time=900
  HydroFlux, time=600, fraction=0.6667
  Primitives, time=300, fraction=0.3333
# ncycle=300, TaskList=OperatorSplitTaskList, time=300
  Chemistry, time=300, fraction=1
"""


def write_pair(tmp_path: Path, prefix: str = "run") -> tuple[Path, Path]:
    loop = tmp_path / f"{prefix}.loop_time.txt"
    task = tmp_path / f"{prefix}.task_time.txt"
    loop.write_text(LOOP_TEXT)
    task.write_text(TASK_TEXT)
    (tmp_path / "athinput.runtime").write_text(
        "<mesh>\nnx1=4\nnx2=5\nnx3=6\n<meshblock>\nnx1=2\nnx2=2\nnx3=2\n"
    )
    return loop, task


def test_discovery_and_parsers_keep_final_task_block(tmp_path):
    loop_path, task_path = write_pair(tmp_path, "TIGRESS")
    paths = discover_timing_files(tmp_path)

    assert paths.prefix == "TIGRESS"
    assert paths.loop == loop_path
    assert paths.task == task_path
    loop = load_loop_time(loop_path)
    tasks = load_task_time(task_path)
    assert loop["RayT"].tolist() == [12, 6, 8]
    assert tasks["OperatorSplitTaskList"].ncycle.tolist() == [100, 200, 300]
    assert tasks["OperatorSplitTaskList"].tasks["Chemistry"].tolist() == [500, 400, 300]
    assert infer_cycles_per_sample(tasks) == 100


def test_summaries_skip_startup_and_mark_nested_timers(tmp_path):
    loop_path, task_path = write_pair(tmp_path)
    loop = load_loop_time(loop_path)
    task_lists = load_task_time(task_path)

    phases = summarize_loop(loop, skip_samples=1)
    rayt = next(item for item in phases if item.name == "RayT")
    feedback = next(item for item in phases if item.name == "Feedback")
    assert rayt.median == 7
    assert rayt.median_share == pytest.approx((0.6 + 8 / 12) / 2)
    assert feedback.overlaps_parent

    tasks = summarize_tasks(task_lists, cycles_per_sample=100, skip_samples=1)
    hydro = next(item for item in tasks if item.name == "HydroFlux")
    assert hydro.median == 6
    assert hydro.median_share == pytest.approx((0.75 + 2 / 3) / 2)


def test_missing_or_malformed_files_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="No matched"):
        discover_timing_files(tmp_path)

    bad = tmp_path / "bad.loop_time.txt"
    bad.write_text("ncycle=100,RayT=4\n")
    with pytest.raises(TimingFormatError, match="requires ncycle and All"):
        load_loop_time(bad)


def test_cli_writes_report_and_csv_without_matplotlib(tmp_path, capsys):
    write_pair(tmp_path)
    output = tmp_path / "analysis"
    assert main([str(tmp_path), "--output-dir", str(output), "--no-plots"]) == 0

    report = (output / "timing_report.md").read_text()
    assert "RayT is the overall bottleneck" in report
    assert "Feedback` is a nested timer" in report
    assert "Whole-loop throughput:" in report
    assert "120 zones" in report
    assert (output / "loop_summary.csv").is_file()
    assert (output / "task_summary.csv").is_file()
    assert (output / "throughput.csv").is_file()
    assert "zone-cycles/CPU-s/rank" in capsys.readouterr().out


def test_task_parser_fills_missing_task_with_nan(tmp_path):
    task = tmp_path / "varying.task_time.txt"
    task.write_text(
        "# ncycle=1, TaskList=A, time=1\n  One, time=1, fraction=1\n"
        "# ncycle=2, TaskList=A, time=2\n  Two, time=2, fraction=1\n"
    )
    timing = load_task_time(task)["A"]
    assert np.isnan(timing.tasks["One"][1])
    assert np.isnan(timing.tasks["Two"][0])


def test_zone_metadata_prefers_runtime_mesh_and_throughput_handles_zero(tmp_path):
    write_pair(tmp_path)
    (tmp_path / "athinput.base").write_text(
        "<mesh>\nnx1=100\nnx2=100\nnx3=100\n<meshblock>\nnx1=10\n"
    )

    metadata = discover_zone_metadata(tmp_path)
    assert metadata is not None
    assert metadata.shape == (4, 5, 6)
    assert metadata.zones == 120
    assert metadata.source.endswith("athinput.runtime")

    values = zone_throughput(np.asarray([10.0, 0.0, np.nan]), metadata.zones)
    assert values[0] == 12
    assert np.isnan(values[1:]).all()


def test_zone_metadata_accepts_explicit_zone_override(tmp_path):
    metadata = discover_zone_metadata(tmp_path, zones=99)
    assert metadata is not None
    assert metadata.zones == 99
    assert metadata.shape is None
    assert metadata.source == "--zones"
