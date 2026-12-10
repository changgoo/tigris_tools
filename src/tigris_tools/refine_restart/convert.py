from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import layout
from .figure import ComparisonFigure, require_matplotlib
from .param_block import ParameterBlock
from .reader import RestartReader
from .refine import refine_cell_centered, refine_face_x1, refine_face_x2, refine_face_x3

NCR = 4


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
) -> None:
    if factor not in (1, 2):
        raise NotImplementedError("only --refine 2 (and 1, a change of block size) is implemented")
    with RestartReader(input_path, verbose=verbose > 0) as reader:
        assert reader.index is not None
        index = reader.index
        schema = infer_schema(reader)
        out_block_size = block_size or schema.block_size
        chunks_per_parent = _chunks_per_parent(schema.block_size, out_block_size, factor)
        out_header = _refined_header(index.header, out_block_size, factor)
        source_prng = _read_prng_records(reader, schema.prng_record_bytes)
        out_params = _patched_params(
            index.params,
            out_header,
            out_block_size,
            _output_prng_state(source_prng, schema.prng_record_bytes, 0),
        )
        records = _plan_refined_payloads(
            reader,
            schema,
            out_block_size,
            chunks_per_parent,
            out_header,
            verbose,
        )
        out_nbtotal = len(records)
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
                payload_end = _write_refined_payloads(
                    reader,
                    out,
                    schema,
                    out_block_size,
                    chunks_per_parent,
                    out_header.root_level,
                    factor,
                    figure,
                    verbose,
                    records,
                    payload_offsets,
                )
                out.seek(payload_end)
                _write_prng(out, source_prng, schema.prng_record_bytes, out_nbtotal)
            if verify:
                _verify_refined_output(
                    tmp_path,
                    out_header,
                    out_block_size,
                    records,
                    schema.prng_record_bytes,
                )
            tmp_path.replace(output_path)
            if figure is not None:
                figure.save(figure_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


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
    )


def _plan_refined_payloads(
    reader: RestartReader,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    chunks_per_parent: tuple[int, int, int],
    out_header: layout.MeshHeader,
    verbose: int,
) -> list[tuple[layout.LogicalLocation, int]]:
    assert reader.index is not None
    fixed_before, fixed_after = _fixed_payload_sizes(
        out_block_size,
        schema.nscalars,
        schema.ncrg,
        schema.magnetic_fields,
        schema.cr_enabled,
    )
    fixed_size = fixed_before + fixed_after + schema.user_meshblock_tail_bytes
    if schema.particle_nreal:
        fixed_size += 2 * layout.INT_SIZE
    particle_stride = (
        schema.particle_nint * layout.INT_SIZE + schema.particle_nreal * layout.REAL_SIZE
    )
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
            sizes[loc] = fixed_size + npar * particle_stride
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
) -> int:
    assert reader.index is not None
    planned_sizes = dict(records)
    written: set[layout.LogicalLocation] = set()
    for parent_index, block in enumerate(reader.index.blocks):
        payload = _parse_payload(reader.read_block_bytes(block), schema)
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
        children.append(
            (
                loc,
                _pack_child(
                    refined,
                    child_particles,
                    payload["tail"],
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
    chunks = [
        _child_cell(refined["hydro"], out_block_size, child, factor).tobytes(order="C"),
    ]
    if schema.magnetic_fields:
        chunks.extend(
            [
                _child_face(refined["bx1"], out_block_size, child, 2, factor).tobytes(order="C"),
                _child_face(refined["bx2"], out_block_size, child, 1, factor).tobytes(order="C"),
                _child_face(refined["bx3"], out_block_size, child, 0, factor).tobytes(order="C"),
            ]
        )
    if schema.particle_nreal:
        chunks.append(_pack_particles(particles, schema))
    if schema.cr_enabled:
        chunks.append(_child_cell(refined["cr"], out_block_size, child, factor).tobytes(order="C"))
    if schema.nscalars:
        chunks.append(
            _child_cell(refined["scalars"], out_block_size, child, factor).tobytes(order="C")
        )
    chunks.append(b"\0" * len(tail))
    return b"".join(chunks)


def _child_cell(
    array,
    block_size: tuple[int, int, int],
    child: tuple[int, int, int],
    factor: int = 2,
) -> np.ndarray:
    # the refined parent has factor * NGHOST ghost cells; the child keeps NGHOST of them
    cx, cy, cz = child
    sx = layout.NGHOST * factor - layout.NGHOST + cx * block_size[0]
    sy = layout.NGHOST * factor - layout.NGHOST + cy * block_size[1]
    sz = layout.NGHOST * factor - layout.NGHOST + cz * block_size[2]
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
    sx = layout.NGHOST * factor - layout.NGHOST + cx * block_size[0]
    sy = layout.NGHOST * factor - layout.NGHOST + cy * block_size[1]
    sz = layout.NGHOST * factor - layout.NGHOST + cz * block_size[2]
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
    prng_rank0_state: list[tuple[int, int]] | None = None,
) -> str:
    updates = {
        ("mesh", "nx1"): header.mesh_size.nx1,
        ("mesh", "nx2"): header.mesh_size.nx2,
        ("mesh", "nx3"): header.mesh_size.nx3,
        ("meshblock", "nx1"): block_size[0],
        ("meshblock", "nx2"): block_size[1],
        ("meshblock", "nx3"): block_size[2],
    }
    updates.update(_prng_parameter_updates(prng_rank0_state or []))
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


def _chunks_per_parent(
    in_block_size: tuple[int, int, int],
    out_block_size: tuple[int, int, int],
    factor: int,
) -> tuple[int, int, int]:
    chunks = []
    for in_axis, out_axis in zip(in_block_size, out_block_size):
        refined = in_axis * factor
        if refined % out_axis != 0:
            raise ValueError(
                f"target block size {out_block_size} does not divide refined parent block "
                f"{tuple(n * factor for n in in_block_size)}"
            )
        chunks.append(refined // out_axis)
    return tuple(chunks)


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


def _prng_count(prng_record_bytes: int) -> int:
    if prng_record_bytes % layout.PRNG_RECORD_STRUCT.size != 0:
        raise ValueError(
            f"PRNG record size {prng_record_bytes} is not divisible by "
            f"{layout.PRNG_RECORD_STRUCT.size}"
        )
    return prng_record_bytes // layout.PRNG_RECORD_STRUCT.size


def _read_prng_records(
    reader: RestartReader, prng_record_bytes: int
) -> list[list[tuple[int, int]]]:
    """Source PRNG state as [rank][generator] -> (seed, count)."""
    if prng_record_bytes <= 0:
        return []
    return _parse_prng_records(reader.read_trailing_bytes(), prng_record_bytes)


def _parse_prng_records(data: bytes, prng_record_bytes: int) -> list[list[tuple[int, int]]]:
    """Split a PRNG section into [rank][generator] -> (seed, count)."""
    nprng = _prng_count(prng_record_bytes)
    if len(data) % prng_record_bytes != 0:
        raise ValueError(
            f"PRNG section of {len(data)} bytes is not a whole number of "
            f"{prng_record_bytes}-byte rank records"
        )
    nrank = len(data) // prng_record_bytes
    return [
        [
            layout.PRNG_RECORD_STRUCT.unpack_from(
                data, rank * prng_record_bytes + p * layout.PRNG_RECORD_STRUCT.size
            )
            for p in range(nprng)
        ]
        for rank in range(nrank)
    ]


def _output_prng_state(
    source: list[list[tuple[int, int]]], prng_record_bytes: int, rank: int
) -> list[tuple[int, int]]:
    """PRNG state of one output rank.

    A generator whose (seed, count) is the same on every source rank is a stream that all
    ranks must share (e.g. rayt_healpix, the HEALPix ray rotation: ranks with different
    rotations send split photons to ranks without an exit buffer). It keeps that state on
    every output rank. Generators that differ between source ranks are per-rank streams and
    are reseeded per output rank. A single-rank source cannot tell the two apart, so all of
    its generators are kept (identical per-rank streams are harmless; a desynchronized ray
    rotation is not). Without source records every generator is reseeded per rank.
    """
    if prng_record_bytes <= 0:
        return []
    state = []
    for p in range(_prng_count(prng_record_bytes)):
        shared = {records[p] for records in source}
        if len(shared) == 1:
            state.append(next(iter(shared)))
        else:
            state.append((_prng_seed(rank, p), 0))
    return state


def _write_prng(
    out: BinaryIO,
    source: list[list[tuple[int, int]]],
    prng_record_bytes: int,
    out_nbtotal: int,
) -> None:
    if prng_record_bytes <= 0:
        return
    for rank in range(out_nbtotal):
        for seed, count in _output_prng_state(source, prng_record_bytes, rank):
            out.write(layout.PRNG_RECORD_STRUCT.pack(seed, count))


def _prng_parameter_updates(rank0_state: list[tuple[int, int]]) -> dict[tuple[str, str], object]:
    if not rank0_state:
        return {}
    updates: dict[tuple[str, str], object] = {("random", "nrandom"): len(rank0_state)}
    for index, (seed, count) in enumerate(rank0_state):
        # Keep the textual rank-0 state consistent with the first binary PRNG
        # record.  For reseeded per-rank streams the 20-digit seed also fixes
        # ParameterDump's column width on every MPI rank, even after the binary
        # state is loaded per rank; a shared stream has the same value on all ranks.
        updates[(f"random{index}", "seed")] = seed
        updates[(f"random{index}", "count")] = count
    return updates


def _prng_seed(rank: int, index: int) -> int:
    return (0x9E3779B97F4A7C15 * (rank + 1) + index) & 0xFFFFFFFFFFFFFFFF
