from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .convert import ConversionPlan, plan_conversion, refine_restart
from .figure import write_restart_comparison_figure
from .merge import DEFAULT_FACE_RTOL


def _parse_block_size(value: str) -> tuple[int, int, int]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected NX,NY,NZ")
    try:
        parsed = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("block size entries must be integers") from exc
    if any(n <= 0 for n in parsed):
        raise argparse.ArgumentTypeError("block size entries must be positive")
    return parsed  # type: ignore[return-value]


def _parse_tolerance(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("tolerance must be a number") from exc
    if not parsed >= 0.0:
        raise argparse.ArgumentTypeError("tolerance must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="refine_restart",
        description="Refine or coarsen a TIGRESS++ / Athena++ restart checkpoint.",
    )
    parser.add_argument("input", type=Path, help="input .rst file")
    parser.add_argument("output", type=Path, help="output .rst file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--refine",
        type=int,
        metavar="N",
        help="uniform refinement factor: 2 refines, 1 only changes the meshblock size",
    )
    mode.add_argument("--coarsen", type=int, metavar="N", help="uniform coarsening factor")
    mode.add_argument(
        "--figure-only",
        action="store_true",
        help="read input and output restart files and write --figure without converting",
    )
    parser.add_argument(
        "--block-size",
        type=_parse_block_size,
        metavar="NX,NY,NZ",
        help=(
            "target meshblock active-cell size; on each axis it must divide, or be an integer "
            "multiple of, the refined input block size (default keeps the input size)"
        ),
    )
    parser.add_argument("--seed", type=int, metavar="U64", help="PRNG top seed override")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-read output and verify structure and mesh-wide totals",
    )
    parser.add_argument(
        "--face-rtol",
        type=_parse_tolerance,
        default=DEFAULT_FACE_RTOL,
        metavar="RTOL",
        help=(
            "when merging blocks, largest allowed difference between the two stored copies of a "
            "shared face, relative to max |B| on that face (default %(default)g)"
        ),
    )
    parser.add_argument("--figure", type=Path, metavar="PNG", help="write a quick comparison figure")
    parser.add_argument(
        "--figure-slice",
        default="x3:mid",
        metavar="AXIS:INDEX",
        help="slice for --figure, for example x3:mid or x1:16",
    )
    parser.add_argument("--dry-run", action="store_true", help="plan conversion without writing")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.figure_only:
        if args.figure is None:
            parser.error("--figure-only requires --figure")
        write_restart_comparison_figure(
            args.input,
            args.output,
            args.figure,
            slice_spec=args.figure_slice,
            verbose=args.verbose,
        )
        return 0

    if args.coarsen is not None:
        parser.exit(2, "refine_restart: --coarsen is not implemented yet\n")
    factor = args.refine
    if factor is None or factor <= 0:
        parser.error("refine factor must be positive")
    if factor not in (1, 2):
        parser.exit(2, "refine_restart: only --refine 1 and --refine 2 are implemented\n")

    if args.dry_run:
        try:
            plan = plan_conversion(
                args.input,
                factor,
                block_size=args.block_size,
                verbose=args.verbose,
            )
        except ValueError as exc:
            parser.exit(2, f"refine_restart: {exc}\n")
        print(_format_plan(plan))
        return 0

    refine_restart(
        args.input,
        args.output,
        factor=factor,
        block_size=args.block_size,
        figure_path=args.figure,
        figure_slice=args.figure_slice,
        verify=args.verify,
        verbose=args.verbose,
        face_rtol=args.face_rtol,
    )
    return 0


def _format_plan(plan: ConversionPlan) -> str:
    def triple(values) -> str:
        return "(" + ",".join(str(v) for v in values) + ")"

    ms = plan.in_header.mesh_size
    out = plan.out_header.mesh_size
    counts_key = "inputs_per_output" if plan.block_plan.mode == "merge" else "outputs_per_input"
    lines = [
        "dry-run: "
        f"blocks={plan.in_header.nbtotal} "
        f"output_blocks={plan.out_header.nbtotal} "
        f"mesh={triple((ms.nx1, ms.nx2, ms.nx3))} "
        f"output_mesh={triple((out.nx1, out.nx2, out.nx3))} "
        f"output_block_size={triple(plan.out_block_size)} "
        f"payload_bytes={plan.input_payload_bytes}",
        "dry-run: "
        f"mode={plan.block_plan.mode} "
        f"{counts_key}={triple(plan.block_plan.counts)} "
        f"block_size={triple(plan.in_block_size)} "
        f"root_level={plan.in_header.root_level} "
        f"output_root_level={plan.out_header.root_level}",
    ]
    if plan.output_payload_bytes is not None:
        lines.append(
            "dry-run: "
            f"particles={plan.particles} "
            f"output_payload_bytes={plan.output_payload_bytes} "
            f"output_file_bytes={plan.output_file_bytes}"
        )
    return "\n".join(lines)
