from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import layout
from .figure import ComparisonFigure, require_matplotlib
from .merge import (
    DEFAULT_FACE_RTOL,
    SharedFaceCheck,
    UserDataLayout,
    child_offsets,
    merge_cell_centered,
    merge_face_centered,
    merge_particles,
    merge_user_meshblock_data,
)
from .param_block import ParameterBlock
from .reader import RestartReader
from .refine import refine_cell_centered, refine_face_x1, refine_face_x2, refine_face_x3
from .totals import RestartTotals, compare_totals

NCR = 4
SUPPORTED_FACTORS = (1, 2)


@dataclass(frozen=True)
class RestartSchema:
    block_size: tuple[int, int, int]
    nscalars: int
    ncrg: int
    magnetic_fields: bool
    cr_enabled: bool
    particle_nint: int
    particle_nreal: int
    user_meshblock_tail_bytes: int
    prng_record_bytes: int
    user_meshblock_layout: UserDataLayout | None = None


@dataclass(frozen=True)
class BlockPlan:
    """How refined input blocks map onto output blocks.

    ``mode`` is ``"split"`` when each refined input block is cut into ``counts`` output
    blocks (``(1, 1, 1)`` keeps the block size) and ``"merge"`` when each output block is
    assembled from a box of ``counts`` refined input blocks.
    """

    mode: str
    counts: tuple[int, int, int]


@dataclass(frozen=True)
class ConversionPlan:
    block_plan: BlockPlan
    in_header: layout.MeshHeader
    out_header: layout.MeshHeader
    in_block_size: tuple[int, int, int]
    out_block_size: tuple[int, int, int]
    input_payload_bytes: int
    output_payload_bytes: int | None = None
    output_file_bytes: int | None = None
    particles: int | None = None


def refine_restart(
    input_path: str | Path,
    output_path: str | Path,
    factor: int = 2,
    *,
    block_size: tuple[int, int, int] | None = None,
    figure_path: str | Path | None = None,
    figure_slice: str = "x3:mid",
    verify: bool = False,
    verbose: int = 0,
    face_rtol: float = DEFAULT_FACE_RTOL,
) -> None:
    _check_factor(factor)
    with RestartReader(input_path, verbose=verbose > 0) as reader:
        assert reader.index is not None
        index = reader.index
        schema = infer_schema(reader)
        out_block_size = block_size or schema.block_size
        block_plan = plan_blocks(schema.block_size, out_block_size, factor)
        out_header = _refined_header(index.header, out_block_size, factor)
        out_params = _patched_params(
            index.params,
            out_header,
            out_block_size,
            schema.prng_record_bytes,
        )
        if block_plan.mode == "merge":
            records = _plan_merged_payloads(reader, schema, out_block_size, block_plan, out_header)
        else:
            records = _plan_refined_payloads(
                reader,
                schema,
                out_block_size,
                block_plan.counts,
                out_header,
                verbose,
            )
        out_nbtotal = len(records)
        if verbose:
            _log(
                f"plan mode={block_plan.mode} counts={block_plan.counts} "
                f"input_blocks={len(index.blocks)} output_blocks={out_nbtotal} "
                f"output_payload_bytes={sum(size for _, size in records)}"
            )
        figure = (
            ComparisonFigure(
                index.header,
                out_header,
                schema.block_size,
                out_block_size,
                factor,
                figure_slice,
            )
            if figure_path is not None
            else None
        )
        if figure is not None:
            require_matplotlib()
        totals = RestartTotals()
        face_check = SharedFaceCheck(face_rtol)
        output_path = Path(output_path)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            with tmp_path.open("wb") as out:
                out.write(out_params.encode("ascii"))
                out.write(layout.pack_mesh_header(out_header))
                out.write(index.user_mesh_data)
                for loc, size in records:
                    out.write(layout.pack_id_record(loc, 1.0, size))
                payload_offsets = _payload_offsets(out.tell(), records)
                if block_plan.mode == "merge":
                    payload_end = _write_merged_payloads(
                        reader,
                        out,
                        schema,
                        block_plan.counts,
                        factor,
                        figure,
                        verbose,
                        records,
                        payload_offsets,
                        totals,
                        face_check,
                    )
                    _report_shared_faces(face_check, verbose)
                else:
                    payload_end = _write_refined_payloads(
                        reader,
                        out,
                        schema,
                        out_block_size,
                        block_plan.counts,
                        out_header.root_level,
                        factor,
                        figure,
                        verbose,
                        records,
                        payload_offsets,
                        totals,
                    )
                out.seek(payload_end)
                _write_prng(out, schema, out_nbtotal)
            if verify:
                _verify_refined_output(
                    tmp_path,
                    out_header,
                    out_block_size,
                    records,
                    schema.prng_record_bytes,
                )
                _verify_totals(tmp_path, totals, _cell_ratio(index.header, out_header), verbose)
            tmp_path.replace(output_path)
            if figure is not None:
                figure.save(figure_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def plan_blocks(
    in_block_size: tuple[int, int, int],
    out_block_size: tuple[int, int, int],
    factor: int,
) -> BlockPlan:
    """Decide whether output blocks split or merge the refined input blocks."""
    if factor <= 0:
        raise ValueError("refinement factor must be positive")
    split = []
    merge = []
    for axis, (in_n, out_n) in enumerate(zip(in_block_size, out_block_size), start=1):
        refined = in_n * factor
        if refined % out_n == 0:
            split.append(refined // out_n)
            merge.append(1)
        elif out_n % refined == 0:
            split.append(1)
            merge.append(out_n // refined)
        else:
            raise ValueError(
                f"output block size {out_n} on axis {axis} neither divides nor is a multiple "
                f"of the refined input block size {refined}"
            )
    if any(n > 1 for n in split) and any(n > 1 for n in merge):
        raise ValueError(
            f"output block size {tuple(out_block_size)} would split refined input blocks "
            f"{tuple(n * factor for n in in_block_size)} on one axis and merge them on another; "
            "convert in two steps instead"
        )
    if any(n > 1 for n in merge):
        for axis, (in_n, count) in enumerate(zip(in_block_size, merge), start=1):
            if in_n == 1 and (count > 1 or factor > 1):
                raise ValueError(
                    f"cannot merge or refine along collapsed axis {axis} (input block size 1)"
                )
        return BlockPlan("merge", tuple(merge))  # type: ignore[arg-type]
    return BlockPlan("split", tuple(split))  # type: ignore[arg-type]


def plan_conversion(
    input_path: str | Path,
    factor: int,
    *,
    block_size: tuple[int, int, int] | None = None,
    verbose: int = 0,
) -> ConversionPlan:
    """Plan a conversion without writing it (used by ``--dry-run``).

    Merges also read every block's particle count, so the returned plan carries the exact
    output payload and file sizes.  Splits redistribute particles by position, which needs
    every payload, so their output sizes are left unknown.
    """
    _check_factor(factor)
    with RestartReader(input_path, verbose=verbose > 0) as reader:
        assert reader.index is not None
        index = reader.index
        in_block_size = _input_block_size(index)
        out_block_size = block_size or in_block_size
        block_plan = plan_blocks(in_block_size, out_block_size, factor)
        out_header = _refined_header(index.header, out_block_size, factor)
        plan = ConversionPlan(
            block_plan,
            index.header,
            out_header,
            in_block_size,
            out_block_size,
            index.payload_end - index.payload_start,
        )
        if block_plan.mode != "merge":
            return plan
        schema = infer_schema(reader)
        npars = _input_particle_counts(reader, schema)
        records = _plan_merged_payloads(
            reader, schema, out_block_size, block_plan, out_header, npars=npars
        )
        payload_bytes = sum(size for _, size in records)
        params = _patched_params(index.params, out_header, out_block_size, schema.prng_record_bytes)
        file_bytes = (
            len(params.encode("ascii"))
            + layout.MESH_HEADER_STRUCT.size
            + len(index.user_mesh_data)
            + len(records) * layout.ID_LIST_RECORD_STRUCT.size
            + payload_bytes
            + len(records) * schema.prng_record_bytes
        )
        return ConversionPlan(
            block_plan,
            index.header,
            out_header,
            in_block_size,
            out_block_size,
            plan.input_payload_bytes,
            payload_bytes,
            file_bytes,
            sum(npars.values()),
        )


def infer_schema(reader: RestartReader) -> RestartSchema:
    assert reader.index is not None
    index = reader.index
    params = index.params
    block_size = (
        params.get_int("meshblock", "nx1", index.header.mesh_size.nx1)
        or index.header.mesh_size.nx1,
        params.get_int("meshblock", "nx2", index.header.mesh_size.nx2)
        or index.header.mesh_size.nx2,
        params.get_int("meshblock", "nx3", index.header.mesh_size.nx3)
        or index.header.mesh_size.nx3,
    )
    configure = params.values.get("configure", {})
    restart = params.values.get("restart", {})
    nscalars = int(restart.get("nscalars", configure.get("Number_of_scalars", 0)))
    ncrg = int(restart.get("ncrg", configure.get("Cosmic_Ray_energy_groups", 1)))
    magnetic_fields = restart.get(
        "magnetic_fields_enabled", configure.get("Magnetic_fields", "OFF")
    ).lower() in {
        "true",
        "on",
        "1",
    }
    cr_enabled = restart.get(
        "cr_enabled", configure.get("Cosmic_Ray_Transport", "OFF")
    ).lower() not in {
        "false",
        "off",
        "none",
        "0",
    }
    particle_nint, particle_nreal = _particle_shape(params)
    fixed_before_particles, fixed_after_particles = _fixed_payload_sizes(
        block_size, nscalars, ncrg, magnetic_fields, cr_enabled
    )
    sample = reader.read_block_bytes(index.blocks[0])
    particle_offset = fixed_before_particles
    npar = struct.unpack_from("<i", sample, particle_offset)[0] if particle_nreal else 0
    particle_bytes = (
        0 if not particle_nreal else 8 + npar * (particle_nint * 4 + particle_nreal * 8)
    )
    tail = len(sample) - fixed_before_particles - particle_bytes - fixed_after_particles
    if tail < 0:
        raise ValueError("payload schema inference failed: negative user MeshBlock tail")
    prng_record_bytes = _infer_prng_record_bytes(index)
    return RestartSchema(
        block_size,
        nscalars,
        ncrg,
        magnetic_fields,
        cr_enabled,
        particle_nint,
        particle_nreal,
        tail,
        prng_record_bytes,
        user_meshblock_layout(params, tail),
    )


def user_meshblock_layout(params: ParameterBlock, tail_bytes: int) -> UserDataLayout | None:
    """Return the ``(kind, bytes)`` user MeshBlock arrays, ints first, or ``None`` if unknown."""
    if tail_bytes == 0:
        return ()
    if "restart" not in params.values:
        return None
    entries = []
    for kind, itemsize in (("int", layout.INT_SIZE), ("real", layout.REAL_SIZE)):
        count = params.get_int("restart", f"n{kind}_user_meshblock_data", 0) or 0
        for idx in range(count):
            size = params.get_int("restart", f"{kind}_user_meshblock_data_size_{idx}")
            if size is None or size < 0 or size % itemsize:
                return None
            entries.append((kind, size))
    if sum(size for _, size in entries) != tail_bytes:
        return None
    return tuple(entries)


def _plan_refined_payloads(
    reader: RestartReader,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    chunks_per_parent: tuple[int, int, int],
    out_header: layout.MeshHeader,
    verbose: int,
) -> list[tuple[layout.LogicalLocation, int]]:
    assert reader.index is not None
    sizes: dict[layout.LogicalLocation, int] = {}

    for parent_index, block in enumerate(reader.index.blocks):
        payload = (
            _parse_payload(reader.read_block_bytes(block), schema)
            if schema.particle_nreal
            else None
        )
        parent_bounds = _parent_bounds(block.loc, reader.index.header, schema.block_size)
        for loc, _, bounds in _child_descriptors(
            block.loc,
            parent_bounds,
            chunks_per_parent,
            out_header.root_level,
        ):
            npar = 0
            if payload is not None:
                child_particles = _child_particles(payload["particles"], bounds)
                npar = child_particles[0]
            if loc in sizes:
                raise ValueError(f"duplicate refined MeshBlock location {loc}")
            sizes[loc] = _payload_size(schema, out_block_size, npar)
        if verbose and (parent_index + 1) % 16 == 0:
            print(
                "refine_restart.convert: "
                f"planned parents={parent_index + 1}/{len(reader.index.blocks)}"
            )

    locations = _uniform_root_locations(out_header, out_block_size)
    if len(locations) != out_header.nbtotal or set(locations) != set(sizes):
        missing = set(locations) - set(sizes)
        extra = set(sizes) - set(locations)
        raise ValueError(
            "refined MeshBlock locations do not match the native root tree: "
            f"expected={len(locations)} planned={len(sizes)} "
            f"missing={len(missing)} extra={len(extra)}"
        )
    return [(loc, sizes[loc]) for loc in locations]


def _payload_offsets(
    payload_start: int,
    records: list[tuple[layout.LogicalLocation, int]],
) -> dict[layout.LogicalLocation, int]:
    offsets = {}
    offset = payload_start
    for loc, size in records:
        offsets[loc] = offset
        offset += size
    return offsets


def _write_refined_payloads(
    reader: RestartReader,
    out: BinaryIO,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    chunks_per_parent: tuple[int, int, int],
    out_root_level: int,
    factor: int,
    figure: ComparisonFigure | None,
    verbose: int,
    records: list[tuple[layout.LogicalLocation, int]],
    payload_offsets: dict[layout.LogicalLocation, int],
    totals: RestartTotals | None = None,
) -> int:
    assert reader.index is not None
    planned_sizes = dict(records)
    written: set[layout.LogicalLocation] = set()
    for parent_index, block in enumerate(reader.index.blocks):
        payload = _parse_payload(reader.read_block_bytes(block), schema)
        if totals is not None:
            totals.add_payload(payload, schema.block_size, schema.user_meshblock_layout)
        refined = _refined_payload(payload, factor)
        if figure is not None:
            figure.add_block(block.loc, payload, refined)
        children = _split_refined_payload(
            payload,
            refined,
            block.loc,
            reader.index.header,
            schema,
            out_block_size,
            chunks_per_parent,
            out_root_level,
            factor,
        )
        for loc, child_bytes in children:
            if loc in written:
                raise ValueError(f"duplicate refined MeshBlock payload {loc}")
            if len(child_bytes) != planned_sizes[loc]:
                raise ValueError(
                    f"planned payload size for {loc} was {planned_sizes[loc]}, "
                    f"generated {len(child_bytes)}"
                )
            out.seek(payload_offsets[loc])
            out.write(child_bytes)
            written.add(loc)
        if verbose and (parent_index + 1) % 16 == 0:
            print(
                f"refine_restart.convert: refined parents={parent_index + 1}/{len(reader.index.blocks)}"
            )
    if written != set(planned_sizes):
        raise ValueError(f"wrote {len(written)} of {len(planned_sizes)} refined payloads")
    return max(payload_offsets[loc] + size for loc, size in records)


def _plan_merged_payloads(
    reader: RestartReader,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    block_plan: BlockPlan,
    out_header: layout.MeshHeader,
    *,
    npars: dict[layout.LogicalLocation, int] | None = None,
) -> list[tuple[layout.LogicalLocation, int]]:
    """Plan output blocks that are each assembled from a box of input blocks."""
    assert reader.index is not None
    index = reader.index
    _require_uniform_root_grid(index, schema.block_size)
    if schema.user_meshblock_tail_bytes and schema.user_meshblock_layout is None:
        raise ValueError(
            f"cannot merge {schema.user_meshblock_tail_bytes} bytes of user MeshBlock data per "
            "block: the <restart> block does not describe the int/real user MeshBlock arrays"
        )
    if npars is None:
        npars = _input_particle_counts(reader, schema)
    used: set[layout.LogicalLocation] = set()
    records = []
    for loc in _uniform_root_locations(out_header, out_block_size):
        npar = 0
        for _child, in_loc in _merge_children(loc, block_plan.counts, index.header.root_level):
            if in_loc not in npars:
                raise ValueError(f"output MeshBlock {loc} needs missing input MeshBlock {in_loc}")
            if in_loc in used:
                raise ValueError(f"input MeshBlock {in_loc} maps onto two output MeshBlocks")
            used.add(in_loc)
            npar += npars[in_loc]
        records.append((loc, _payload_size(schema, out_block_size, npar)))
    if len(records) != out_header.nbtotal or len(used) != len(index.blocks):
        raise ValueError(
            f"merged {len(used)} of {len(index.blocks)} input MeshBlocks into {len(records)} "
            f"output MeshBlocks; expected {out_header.nbtotal}"
        )
    return records


def _merge_children(
    out_loc: layout.LogicalLocation,
    counts: tuple[int, int, int],
    in_root_level: int,
):
    for child in child_offsets(counts):
        yield child, layout.LogicalLocation(
            out_loc.lx1 * counts[0] + child[0],
            out_loc.lx2 * counts[1] + child[1],
            out_loc.lx3 * counts[2] + child[2],
            in_root_level,
        )


def _require_uniform_root_grid(index, block_size: tuple[int, int, int]) -> None:
    ms = index.header.mesh_size
    nblocks = (ms.nx1 // block_size[0]) * (ms.nx2 // block_size[1]) * (ms.nx3 // block_size[2])
    off_root = [block.loc for block in index.blocks if block.loc.level != index.header.root_level]
    if off_root or len(index.blocks) != nblocks:
        raise ValueError(
            "merging MeshBlocks needs a uniform input mesh with every block on the root level; "
            f"found {len(index.blocks)} blocks for a {nblocks}-block root grid and "
            f"{len(off_root)} blocks off the root level"
        )


def _input_particle_counts(
    reader: RestartReader,
    schema: RestartSchema,
) -> dict[layout.LogicalLocation, int]:
    """Read each input block's particle count and check its payload size against the schema."""
    assert reader.index is not None
    fixed_before, _ = _fixed_payload_sizes(
        schema.block_size,
        schema.nscalars,
        schema.ncrg,
        schema.magnetic_fields,
        schema.cr_enabled,
    )
    counts = {}
    for block in reader.index.blocks:
        npar = 0
        if schema.particle_nreal:
            npar = struct.unpack("<i", reader.read_block_range(block, fixed_before, 4))[0]
            if npar < 0:
                raise ValueError(f"input MeshBlock {block.loc} has negative particle count {npar}")
        expected = _payload_size(schema, schema.block_size, npar)
        if block.byte_size != expected:
            raise ValueError(
                f"input MeshBlock {block.loc} has {block.byte_size} payload bytes; the restart "
                f"schema expects {expected} for {npar} particles"
            )
        counts[block.loc] = npar
    return counts


def _write_merged_payloads(
    reader: RestartReader,
    out: BinaryIO,
    schema: RestartSchema,
    counts: tuple[int, int, int],
    factor: int,
    figure: ComparisonFigure | None,
    verbose: int,
    records: list[tuple[layout.LogicalLocation, int]],
    payload_offsets: dict[layout.LogicalLocation, int],
    totals: RestartTotals,
    face_check: SharedFaceCheck,
) -> int:
    assert reader.index is not None
    index = reader.index
    by_loc = {block.loc: block for block in index.blocks}
    child_block_size = tuple(n * factor for n in schema.block_size)
    for out_index, (loc, size) in enumerate(records):
        children: dict[tuple[int, int, int], dict[str, object]] = {}
        labels = {}
        for child, in_loc in _merge_children(loc, counts, index.header.root_level):
            block = by_loc[in_loc]
            payload = _parse_payload(reader.read_block_bytes(block), schema)
            totals.add_payload(payload, schema.block_size, schema.user_meshblock_layout)
            if factor != 1 or figure is not None:
                refined = _refined_payload(payload, factor)
                if figure is not None:
                    figure.add_block(block.loc, payload, refined)
                if factor != 1:
                    payload = _child_payload(
                        refined,
                        payload["particles"],
                        payload["tail"],
                        child_block_size,
                        (0, 0, 0),
                        factor,
                    )
            children[child] = payload
            labels[child] = f"input block ({in_loc.lx1},{in_loc.lx2},{in_loc.lx3})"
        merged = _merge_payload(children, counts, child_block_size, schema, face_check, labels)
        data = _pack_payload(merged, schema)
        if len(data) != size:
            raise ValueError(f"planned payload size for {loc} was {size}, generated {len(data)}")
        if out.tell() != payload_offsets[loc]:
            out.seek(payload_offsets[loc])
        out.write(data)
        if verbose and (out_index + 1) % 16 == 0:
            _log(f"merged outputs={out_index + 1}/{len(records)}")
    return max(payload_offsets[loc] + size for loc, size in records)


def _merge_payload(
    children: dict[tuple[int, int, int], dict[str, object]],
    counts: tuple[int, int, int],
    block_size: tuple[int, int, int],
    schema: RestartSchema,
    face_check: SharedFaceCheck | None,
    labels: dict[tuple[int, int, int], str],
) -> dict[str, object]:
    """Assemble one output block from ghost-inclusive child blocks of ``block_size``."""

    def cells(name):
        return merge_cell_centered(
            {child: payload[name] for child, payload in children.items()}, counts, block_size
        )

    merged: dict[str, object] = {"hydro": cells("hydro"), "bx1": None, "bx2": None, "bx3": None}
    if schema.magnetic_fields:
        for axis, name in enumerate(("bx1", "bx2", "bx3")):
            merged[name] = merge_face_centered(
                {child: payload[name] for child, payload in children.items()},
                counts,
                block_size,
                axis,
                check=face_check,
                labels=labels,
            )
    ordered = [children[child] for child in child_offsets(counts)]
    merged["particles"] = (
        merge_particles([payload["particles"] for payload in ordered])
        if schema.particle_nreal
        else None
    )
    merged["cr"] = cells("cr") if schema.cr_enabled else None
    merged["scalars"] = cells("scalars") if schema.nscalars else None
    merged["tail"] = merge_user_meshblock_data(
        [payload["tail"] for payload in ordered], schema.user_meshblock_layout
    )
    return merged


def _report_shared_faces(face_check: SharedFaceCheck, verbose: int) -> None:
    if face_check.differing:
        print(f"refine_restart.convert: WARNING: {face_check.summary()}", file=sys.stderr)
    elif verbose:
        _log(face_check.summary())


def _parse_payload(data: bytes, schema: RestartSchema) -> dict[str, object]:
    bs = schema.block_size
    offset = 0
    hydro_shape = layout.cell_centered_shape(layout.NHYDRO, bs)
    hydro = _take_real(data, offset, hydro_shape)
    offset += hydro.nbytes
    bx1 = bx2 = bx3 = None
    if schema.magnetic_fields:
        s1, s2, s3 = layout.face_shapes(bs)
        bx1 = _take_real(data, offset, s1)
        offset += bx1.nbytes
        bx2 = _take_real(data, offset, s2)
        offset += bx2.nbytes
        bx3 = _take_real(data, offset, s3)
        offset += bx3.nbytes
    particles = None
    if schema.particle_nreal:
        npar, idmax = struct.unpack_from("<ii", data, offset)
        offset += 8
        ints = np.frombuffer(
            data, dtype=layout.INT_DTYPE, count=schema.particle_nint * npar, offset=offset
        ).copy()
        ints = ints.reshape(schema.particle_nint, npar)
        offset += ints.nbytes
        reals = np.frombuffer(
            data, dtype=layout.REAL_DTYPE, count=schema.particle_nreal * npar, offset=offset
        ).copy()
        reals = reals.reshape(schema.particle_nreal, npar)
        offset += reals.nbytes
        particles = (npar, idmax, ints, reals)
    cr = None
    if schema.cr_enabled:
        cr = _take_real(data, offset, (schema.ncrg, NCR, *layout.ghost_cell_shape(bs)))
        offset += cr.nbytes
    scalars = None
    if schema.nscalars:
        scalars = _take_real(data, offset, (schema.nscalars, *layout.ghost_cell_shape(bs)))
        offset += scalars.nbytes
    if offset + schema.user_meshblock_tail_bytes != len(data):
        raise ValueError(
            f"MeshBlock payload has {len(data)} bytes; the restart schema accounts for "
            f"{offset + schema.user_meshblock_tail_bytes}"
        )
    tail = data[offset : offset + schema.user_meshblock_tail_bytes]
    return {
        "hydro": hydro,
        "bx1": bx1,
        "bx2": bx2,
        "bx3": bx3,
        "particles": particles,
        "cr": cr,
        "scalars": scalars,
        "tail": tail,
    }


def _split_refined_payload(
    payload: dict[str, object],
    refined: dict[str, object],
    parent_loc: layout.LogicalLocation,
    header: layout.MeshHeader,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    chunks_per_parent: tuple[int, int, int],
    out_root_level: int,
    factor: int,
):
    children = []
    parent_bounds = _parent_bounds(parent_loc, header, schema.block_size)
    for loc, child, bounds in _child_descriptors(
        parent_loc,
        parent_bounds,
        chunks_per_parent,
        out_root_level,
    ):
        child_particles = (
            _child_particles(payload["particles"], bounds)
            if payload["particles"] is not None
            else None
        )
        # User MeshBlock data are mostly per-block running sums that the history output
        # adds over all blocks; keep them on one child so mesh-wide totals are preserved.
        tail = payload["tail"] if child == (0, 0, 0) else bytes(len(payload["tail"]))
        children.append(
            (
                loc,
                _pack_child(
                    refined,
                    child_particles,
                    tail,
                    schema,
                    out_block_size,
                    child,
                    factor,
                ),
            )
        )
    return children


def _refined_payload(payload: dict[str, object], factor: int) -> dict[str, object]:
    return {
        "hydro": refine_cell_centered(payload["hydro"], factor),
        "cr": refine_cell_centered(payload["cr"], factor) if payload["cr"] is not None else None,
        "scalars": refine_cell_centered(payload["scalars"], factor)
        if payload["scalars"] is not None
        else None,
        "bx1": refine_face_x1(payload["bx1"], factor) if payload["bx1"] is not None else None,
        "bx2": refine_face_x2(payload["bx2"], factor) if payload["bx2"] is not None else None,
        "bx3": refine_face_x3(payload["bx3"], factor) if payload["bx3"] is not None else None,
    }


def _pack_child(
    refined: dict[str, object],
    particles,
    tail: bytes,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    child: tuple[int, int, int],
    factor: int = 2,
) -> bytes:
    return _pack_payload(
        _child_payload(refined, particles, tail, out_block_size, child, factor),
        schema,
    )


def _child_payload(
    refined: dict[str, object],
    particles,
    tail: bytes,
    block_size: tuple[int, int, int],
    child: tuple[int, int, int],
    factor: int,
) -> dict[str, object]:
    """Cut one ghost-inclusive child block out of a refined parent."""

    def cell(name):
        array = refined.get(name)
        return None if array is None else _child_cell(array, block_size, child, factor)

    def face(name, axis):
        array = refined.get(name)
        return None if array is None else _child_face(array, block_size, child, axis, factor)

    return {
        "hydro": cell("hydro"),
        "bx1": face("bx1", 2),
        "bx2": face("bx2", 1),
        "bx3": face("bx3", 0),
        "particles": particles,
        "cr": cell("cr"),
        "scalars": cell("scalars"),
        "tail": tail,
    }


def _pack_payload(payload: dict[str, object], schema: RestartSchema) -> bytes:
    """Serialise a block in the MeshBlock restart order."""
    chunks = [np.ascontiguousarray(payload["hydro"]).tobytes()]
    if schema.magnetic_fields:
        chunks.extend(np.ascontiguousarray(payload[name]).tobytes() for name in ("bx1", "bx2", "bx3"))
    if schema.particle_nreal:
        chunks.append(_pack_particles(payload["particles"], schema))
    if schema.cr_enabled:
        chunks.append(np.ascontiguousarray(payload["cr"]).tobytes())
    if schema.nscalars:
        chunks.append(np.ascontiguousarray(payload["scalars"]).tobytes())
    chunks.append(bytes(payload["tail"]))
    return b"".join(chunks)


def _child_start(factor: int, child_index: int, block_n: int) -> int:
    # The refined parent carries factor * NGHOST ghost cells; children keep NGHOST.
    return layout.NGHOST * factor - layout.NGHOST + child_index * block_n


def _child_cell(
    array,
    block_size: tuple[int, int, int],
    child: tuple[int, int, int],
    factor: int = 2,
) -> np.ndarray:
    cx, cy, cz = child
    sx = _child_start(factor, cx, block_size[0])
    sy = _child_start(factor, cy, block_size[1])
    sz = _child_start(factor, cz, block_size[2])
    return array[
        ...,
        sz : sz + block_size[2] + 2 * layout.NGHOST,
        sy : sy + block_size[1] + 2 * layout.NGHOST,
        sx : sx + block_size[0] + 2 * layout.NGHOST,
    ]


def _child_face(
    array,
    block_size: tuple[int, int, int],
    child: tuple[int, int, int],
    distinguished_axis: int,
    factor: int = 2,
) -> np.ndarray:
    cx, cy, cz = child
    sx = _child_start(factor, cx, block_size[0])
    sy = _child_start(factor, cy, block_size[1])
    sz = _child_start(factor, cz, block_size[2])
    lengths = [
        block_size[2] + 2 * layout.NGHOST,
        block_size[1] + 2 * layout.NGHOST,
        block_size[0] + 2 * layout.NGHOST,
    ]
    lengths[distinguished_axis] += 1
    return array[sz : sz + lengths[0], sy : sy + lengths[1], sx : sx + lengths[2]]


def _child_particles(
    particles,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
):
    npar, idmax, ints, reals = particles
    if npar == 0:
        return npar, idmax, ints[:, :0], reals[:, :0]
    mask = np.ones(npar, dtype=bool)
    for axis, real_idx in enumerate((1, 2, 3)):
        vals = reals[real_idx]
        lo, hi = bounds[axis]
        mask &= (vals >= lo) & (vals < hi)
    return int(mask.sum()), idmax, ints[:, mask], reals[:, mask]


def _parent_bounds(
    parent_loc: layout.LogicalLocation, header: layout.MeshHeader, block_size: tuple[int, int, int]
):
    ms = header.mesh_size
    nrb = (ms.nx1 // block_size[0], ms.nx2 // block_size[1], ms.nx3 // block_size[2])
    lengths = (ms.x1len / nrb[0], ms.x2len / nrb[1], ms.x3len / nrb[2])
    mins = (ms.x1min, ms.x2min, ms.x3min)
    locs = (parent_loc.lx1, parent_loc.lx2, parent_loc.lx3)
    return tuple(
        (mins[i] + locs[i] * lengths[i], mins[i] + (locs[i] + 1) * lengths[i]) for i in range(3)
    )


def _child_descriptors(
    parent_loc: layout.LogicalLocation,
    parent_bounds,
    chunks_per_parent: tuple[int, int, int],
    out_root_level: int,
):
    for cz in range(chunks_per_parent[2]):
        for cy in range(chunks_per_parent[1]):
            for cx in range(chunks_per_parent[0]):
                child = (cx, cy, cz)
                yield (
                    layout.LogicalLocation(
                        parent_loc.lx1 * chunks_per_parent[0] + cx,
                        parent_loc.lx2 * chunks_per_parent[1] + cy,
                        parent_loc.lx3 * chunks_per_parent[2] + cz,
                        out_root_level,
                    ),
                    child,
                    _chunk_bounds(parent_bounds, chunks_per_parent, child),
                )


def _chunk_bounds(parent_bounds, chunks_per_parent, child):
    bounds = []
    for axis in range(3):
        lo, hi = parent_bounds[axis]
        width = (hi - lo) / chunks_per_parent[axis]
        c = child[axis]
        bounds.append((lo + c * width, lo + (c + 1) * width))
    return tuple(bounds)


def _pack_particles(particles, schema: RestartSchema) -> bytes:
    npar, idmax, ints, reals = particles
    return b"".join(
        [
            struct.pack("<ii", npar, idmax),
            ints.astype(layout.INT_DTYPE, copy=False).tobytes(order="C"),
            reals.astype(layout.REAL_DTYPE, copy=False).tobytes(order="C"),
        ]
    )


def _take_real(data: bytes, offset: int, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape, dtype=np.int64))
    return (
        np.frombuffer(data, dtype=layout.REAL_DTYPE, count=count, offset=offset)
        .copy()
        .reshape(shape)
    )


def _fixed_payload_sizes(block_size, nscalars, ncrg, magnetic_fields, cr_enabled):
    before = layout.bytes_for_real_array(layout.cell_centered_shape(layout.NHYDRO, block_size))
    if magnetic_fields:
        before += sum(layout.bytes_for_real_array(s) for s in layout.face_shapes(block_size))
    after = 0
    if cr_enabled:
        after += layout.bytes_for_real_array((ncrg, NCR, *layout.ghost_cell_shape(block_size)))
    if nscalars:
        after += layout.bytes_for_real_array((nscalars, *layout.ghost_cell_shape(block_size)))
    return before, after


def _particle_shape(params: ParameterBlock) -> tuple[int, int]:
    particle_blocks = [
        v
        for k, v in sorted(params.values.items())
        if k.startswith("particle") and v.get("type", "none") != "none"
    ]
    if not particle_blocks:
        return 0, 0
    p = particle_blocks[0]
    nint = 2
    mesh = params.values.get("mesh", {})
    if mesh.get("ix1_bc") == "shear_periodic" or mesh.get("ox1_bc") == "shear_periodic":
        nint += 1
    nreal = 7
    if p.get("type") == "complex":
        nreal += 4
        if p.get("mass_return", "false").lower() == "true" and float(p.get("fgas", "0")) != 0.0:
            nreal += 1
        if p.get("feedback", "false").lower() == "true":
            nreal += 3
    return nint, nreal


def _patched_params(
    params: ParameterBlock,
    header: layout.MeshHeader,
    block_size: tuple[int, int, int],
    prng_record_bytes: int = 0,
) -> str:
    updates = {
        ("mesh", "nx1"): header.mesh_size.nx1,
        ("mesh", "nx2"): header.mesh_size.nx2,
        ("mesh", "nx3"): header.mesh_size.nx3,
        ("meshblock", "nx1"): block_size[0],
        ("meshblock", "nx2"): block_size[1],
        ("meshblock", "nx3"): block_size[2],
    }
    updates.update(_prng_parameter_updates(prng_record_bytes))
    return params.patched(updates)


def _refined_header(
    header: layout.MeshHeader,
    out_block_size: tuple[int, int, int],
    factor: int,
) -> layout.MeshHeader:
    ms = header.mesh_size
    mesh_size = layout.RegionSize(
        ms.x1min,
        ms.x2min,
        ms.x3min,
        ms.x1max,
        ms.x2max,
        ms.x3max,
        ms.x1len,
        ms.x2len,
        ms.x3len,
        ms.x1rat,
        ms.x2rat,
        ms.x3rat,
        ms.nx1 * factor,
        ms.nx2 * factor,
        ms.nx3 * factor,
    )
    for mesh_n, block_n in zip((mesh_size.nx1, mesh_size.nx2, mesh_size.nx3), out_block_size):
        if mesh_n % block_n != 0:
            raise ValueError(
                f"output mesh size {mesh_n} is not divisible by output block size {block_n}"
            )
    nrb = (
        mesh_size.nx1 // out_block_size[0],
        mesh_size.nx2 // out_block_size[1],
        mesh_size.nx3 // out_block_size[2],
    )
    nbtotal = nrb[0] * nrb[1] * nrb[2]
    root_level = _root_level_for_grid(nrb)
    return layout.MeshHeader(nbtotal, root_level, mesh_size, header.time, header.dt, header.ncycle)


def _uniform_root_locations(
    header: layout.MeshHeader,
    block_size: tuple[int, int, int],
) -> tuple[layout.LogicalLocation, ...]:
    mesh_size = (header.mesh_size.nx1, header.mesh_size.nx2, header.mesh_size.nx3)
    grid = tuple(mesh // block for mesh, block in zip(mesh_size, block_size))
    active_dims = 3 if grid[2] > 1 else 2 if grid[1] > 1 else 1
    nleaf = 1 << active_dims
    locations: list[layout.LogicalLocation] = []

    def visit(level: int, lx1: int, lx2: int, lx3: int) -> None:
        if level == header.root_level:
            locations.append(layout.LogicalLocation(lx1, lx2, lx3, level))
            return
        level_factor = 1 << (header.root_level - level - 1)
        for child in range(nleaf):
            child_coords = (
                lx1 * 2 + (child & 1),
                lx2 * 2 + ((child >> 1) & 1),
                lx3 * 2 + ((child >> 2) & 1),
            )
            if all(
                coord * level_factor < limit for coord, limit in zip(child_coords, grid)
            ):
                visit(level + 1, *child_coords)

    visit(0, 0, 0, 0)
    return tuple(locations)


def _verify_refined_output(
    path: Path,
    expected_header: layout.MeshHeader,
    expected_block_size: tuple[int, int, int],
    expected_records: list[tuple[layout.LogicalLocation, int]],
    prng_record_bytes: int,
) -> None:
    with RestartReader(path) as reader:
        assert reader.index is not None
        index = reader.index
    if index.header != expected_header:
        raise ValueError("verified restart header differs from the planned header")
    actual_block_size = (
        index.params.get_int("meshblock", "nx1"),
        index.params.get_int("meshblock", "nx2"),
        index.params.get_int("meshblock", "nx3"),
    )
    if actual_block_size != expected_block_size:
        raise ValueError(
            f"verified MeshBlock size {actual_block_size} differs from {expected_block_size}"
        )
    actual_records = [(block.loc, block.byte_size) for block in index.blocks]
    if actual_records != expected_records:
        raise ValueError("verified restart ID table is not in native root-tree order")
    expected_file_size = index.payload_end + len(index.blocks) * prng_record_bytes
    if index.file_size != expected_file_size:
        raise ValueError(
            f"verified restart size {index.file_size} differs from {expected_file_size}"
        )


def _root_level_for_grid(nrb: tuple[int, int, int]) -> int:
    nbmax = max(nrb)
    level = 0
    while (1 << level) < nbmax:
        level += 1
    return level


def _infer_prng_record_bytes(index) -> int:
    trailing = index.file_size - index.payload_end
    return (
        trailing // len(index.blocks) if trailing > 0 and trailing % len(index.blocks) == 0 else 0
    )


def _write_prng(out: BinaryIO, schema: RestartSchema, out_nbtotal: int) -> None:
    if schema.prng_record_bytes <= 0:
        return
    nprng = schema.prng_record_bytes // layout.PRNG_RECORD_STRUCT.size
    for rank in range(out_nbtotal):
        for p in range(nprng):
            seed = _prng_seed(rank, p)
            out.write(layout.PRNG_RECORD_STRUCT.pack(seed, 0))


def _prng_parameter_updates(prng_record_bytes: int) -> dict[tuple[str, str], object]:
    if prng_record_bytes <= 0:
        return {}
    if prng_record_bytes % layout.PRNG_RECORD_STRUCT.size != 0:
        raise ValueError(
            f"PRNG record size {prng_record_bytes} is not divisible by "
            f"{layout.PRNG_RECORD_STRUCT.size}"
        )
    nprng = prng_record_bytes // layout.PRNG_RECORD_STRUCT.size
    updates: dict[tuple[str, str], object] = {("random", "nrandom"): nprng}
    for index in range(nprng):
        # Keep the textual rank-0 state consistent with the first binary PRNG
        # record.  The 20-digit seed also fixes ParameterDump's column width on
        # every MPI rank, even after the binary state is loaded per rank.
        updates[(f"random{index}", "seed")] = _prng_seed(0, index)
        updates[(f"random{index}", "count")] = 0
    return updates


def _prng_seed(rank: int, index: int) -> int:
    return (0x9E3779B97F4A7C15 * (rank + 1) + index) & 0xFFFFFFFFFFFFFFFF


def _check_factor(factor: int) -> None:
    if factor not in SUPPORTED_FACTORS:
        raise NotImplementedError("only --refine 1 and --refine 2 are implemented")


def _log(message: str) -> None:
    print(f"refine_restart.convert: {message}", flush=True)


def _input_block_size(index) -> tuple[int, int, int]:
    ms = index.header.mesh_size
    return (
        index.params.get_int("meshblock", "nx1", ms.nx1) or ms.nx1,
        index.params.get_int("meshblock", "nx2", ms.nx2) or ms.nx2,
        index.params.get_int("meshblock", "nx3", ms.nx3) or ms.nx3,
    )


def _payload_size(schema: RestartSchema, block_size: tuple[int, int, int], npar: int) -> int:
    fixed_before, fixed_after = _fixed_payload_sizes(
        block_size,
        schema.nscalars,
        schema.ncrg,
        schema.magnetic_fields,
        schema.cr_enabled,
    )
    size = fixed_before + fixed_after + schema.user_meshblock_tail_bytes
    if schema.particle_nreal:
        size += 2 * layout.INT_SIZE + npar * (
            schema.particle_nint * layout.INT_SIZE + schema.particle_nreal * layout.REAL_SIZE
        )
    return size


def _cell_ratio(in_header: layout.MeshHeader, out_header: layout.MeshHeader) -> float:
    a = in_header.mesh_size
    b = out_header.mesh_size
    return (b.nx1 * b.nx2 * b.nx3) / (a.nx1 * a.nx2 * a.nx3)


def _verify_totals(
    path: Path,
    expected: RestartTotals,
    cell_scale: float,
    verbose: int,
) -> None:
    """Re-read every output block and compare mesh-wide totals with the input."""
    actual = RestartTotals()
    with RestartReader(path) as reader:
        assert reader.index is not None
        schema = infer_schema(reader)
        for block in reader.index.blocks:
            payload = _parse_payload(reader.read_block_bytes(block), schema)
            actual.add_payload(payload, schema.block_size, schema.user_meshblock_layout)
    problems, worst = compare_totals(expected, actual, cell_scale=cell_scale)
    if problems:
        raise ValueError("verified restart totals differ from the input: " + "; ".join(problems))
    if verbose:
        _log(
            f"verify: totals match (particles={actual.npar}, "
            f"max relative difference {worst:.2e})"
        )
