"""Uniform coarsening of a restart checkpoint (``refine-restart --coarsen N``).

Each output MeshBlock covers ``N * out_block_size`` fine cells per axis, a whole number of
input MeshBlocks. Its active cells are the conservative restriction of the fine data:

- cell-centred conserved variables (hydro, CR, passive scalars) are volume averages, so the
  totals of mass, momentum, energy, CR energy and scalars are unchanged;
- face-centred magnetic fields are area averages over the ``N x N`` fine faces that make up
  each coarse face, so div B = 0 is kept to round-off.

The total energy is averaged as is, so the kinetic and magnetic energy lost to averaging goes
into internal energy (pressure can only rise; as in Athena++ AMR restriction).

Ghost cells are filled by edge extension of the coarse data: Athena++ refills every ghost
zone with boundary communication and the physical boundary functions before the first step
of a restart. Particles keep their positions and go to the output block that contains them.
User MeshBlock data are written as zeros, as by ``--refine``; the user Mesh data and the
shared PRNG streams are kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import layout
from .convert import (
    NCR,
    RestartSchema,
    _output_prng_state,
    _pack_particles,
    _parse_payload,
    _patched_params,
    _read_prng_records,
    _root_level_for_grid,
    _uniform_root_locations,
    _verify_refined_output,
    _write_prng,
    infer_schema,
)
from .reader import RestartReader
from .refine import coarsen_cell_centered, coarsen_face_centered


def coarsen_restart(
    input_path: str | Path,
    output_path: str | Path,
    factor: int = 2,
    *,
    block_size: tuple[int, int, int] | None = None,
    verify: bool = False,
    verbose: int = 0,
) -> None:
    if factor < 2:
        raise ValueError("coarsening factor must be at least 2")
    with RestartReader(input_path, verbose=verbose > 0) as reader:
        assert reader.index is not None
        index = reader.index
        schema = infer_schema(reader)
        out_block_size = block_size or schema.block_size
        span = input_blocks_per_output(schema.block_size, out_block_size, factor)
        out_header = coarsened_header(index.header, out_block_size, factor)
        by_loc = _uniform_input_blocks(index, schema.block_size)
        source_prng = _read_prng_records(reader, schema.prng_record_bytes)
        out_params = _patched_params(
            index.params,
            out_header,
            out_block_size,
            _output_prng_state(source_prng, schema.prng_record_bytes, 0),
        )
        locations = _uniform_root_locations(out_header, out_block_size)
        if len(locations) != out_header.nbtotal:
            raise ValueError(
                f"coarse root tree has {len(locations)} blocks, expected {out_header.nbtotal}"
            )
        output_path = Path(output_path)
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            with tmp_path.open("wb") as out:
                out.write(out_params.encode("ascii"))
                out.write(layout.pack_mesh_header(out_header))
                out.write(index.user_mesh_data)
                id_start = out.tell()
                # sizes depend on the particle counts: write the ID table after the payloads
                out.write(b"\0" * (layout.ID_LIST_RECORD_STRUCT.size * len(locations)))
                records = _write_coarse_payloads(
                    reader, out, by_loc, schema, out_block_size, span, factor, locations, verbose
                )
                _write_prng(out, source_prng, schema.prng_record_bytes, len(locations))
                out.seek(id_start)
                for loc, size in records:
                    out.write(layout.pack_id_record(loc, 1.0, size))
            if verify:
                _verify_refined_output(
                    tmp_path, out_header, out_block_size, records, schema.prng_record_bytes
                )
            tmp_path.replace(output_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def input_blocks_per_output(
    in_block_size: tuple[int, int, int],
    out_block_size: tuple[int, int, int],
    factor: int,
) -> tuple[int, int, int]:
    span = []
    for axis, (in_n, out_n) in enumerate(zip(in_block_size, out_block_size), start=1):
        if (out_n * factor) % in_n != 0:
            raise ValueError(
                f"output block nx{axis}={out_n} times factor {factor} is not a multiple of the "
                f"input block nx{axis}={in_n}"
            )
        span.append(out_n * factor // in_n)
    return tuple(span)


def coarsened_header(
    header: layout.MeshHeader,
    out_block_size: tuple[int, int, int],
    factor: int,
) -> layout.MeshHeader:
    ms = header.mesh_size
    nx = (ms.nx1, ms.nx2, ms.nx3)
    for axis, n in enumerate(nx, start=1):
        if n % factor != 0:
            raise ValueError(f"mesh nx{axis}={n} is not divisible by factor {factor}")
    coarse = tuple(n // factor for n in nx)
    for axis, (n, b) in enumerate(zip(coarse, out_block_size), start=1):
        if n % b != 0:
            raise ValueError(f"coarse mesh nx{axis}={n} is not divisible by block size {b}")
    mesh_size = layout.RegionSize(
        ms.x1min, ms.x2min, ms.x3min, ms.x1max, ms.x2max, ms.x3max,
        ms.x1len, ms.x2len, ms.x3len, ms.x1rat, ms.x2rat, ms.x3rat,
        *coarse,
    )
    nrb = tuple(n // b for n, b in zip(coarse, out_block_size))
    nbtotal = nrb[0] * nrb[1] * nrb[2]
    return layout.MeshHeader(
        nbtotal, _root_level_for_grid(nrb), mesh_size, header.time, header.dt, header.ncycle
    )


def _uniform_input_blocks(index, block_size) -> dict[tuple[int, int, int], object]:
    ms = index.header.mesh_size
    nrb = (ms.nx1 // block_size[0], ms.nx2 // block_size[1], ms.nx3 // block_size[2])
    if len(index.blocks) != nrb[0] * nrb[1] * nrb[2]:
        raise ValueError(
            f"--coarsen needs a uniform mesh: {len(index.blocks)} blocks, root grid {nrb}"
        )
    by_loc = {}
    for block in index.blocks:
        if block.loc.level != index.header.root_level:
            raise ValueError(f"--coarsen needs a uniform mesh: block {block.loc} is refined")
        by_loc[(block.loc.lx1, block.loc.lx2, block.loc.lx3)] = block
    return by_loc


def _write_coarse_payloads(
    reader: RestartReader,
    out: BinaryIO,
    by_loc,
    schema: RestartSchema,
    out_block_size: tuple[int, int, int],
    span: tuple[int, int, int],
    factor: int,
    locations,
    verbose: int,
) -> list[tuple[layout.LogicalLocation, int]]:
    records = []
    for n, loc in enumerate(locations):
        data = coarse_block_bytes(reader, by_loc, schema, loc, out_block_size, span, factor)
        out.write(data)
        records.append((loc, len(data)))
        if verbose and ((n + 1) % 64 == 0 or n + 1 == len(locations)):
            print(f"refine_restart.coarsen: blocks={n + 1}/{len(locations)}", flush=True)
    return records


def coarse_block_bytes(
    reader: RestartReader,
    by_loc,
    schema: RestartSchema,
    loc: layout.LogicalLocation,
    out_block_size: tuple[int, int, int],
    span: tuple[int, int, int],
    factor: int,
) -> bytes:
    """Restrict the input blocks under one output block and pack its payload."""
    g = layout.NGHOST
    ibx, iby, ibz = schema.block_size
    fx, fy, fz = (n * factor for n in out_block_size)
    hydro = np.empty((layout.NHYDRO, fz, fy, fx))
    bx1 = bx2 = bx3 = cr = scalars = None
    if schema.magnetic_fields:
        bx1 = np.empty((fz, fy, fx + 1))
        bx2 = np.empty((fz, fy + 1, fx))
        bx3 = np.empty((fz + 1, fy, fx))
    if schema.cr_enabled:
        cr = np.empty((schema.ncrg, NCR, fz, fy, fx))
    if schema.nscalars:
        scalars = np.empty((schema.nscalars, fz, fy, fx))
    ints, reals, idmax = [], [], None

    for cz in range(span[2]):
        for cy in range(span[1]):
            for cx in range(span[0]):
                key = (loc.lx1 * span[0] + cx, loc.lx2 * span[1] + cy, loc.lx3 * span[2] + cz)
                p = _parse_payload(reader.read_block_bytes(by_loc[key]), schema)
                i0, j0, k0 = cx * ibx, cy * iby, cz * ibz
                act = (slice(g, g + ibz), slice(g, g + iby), slice(g, g + ibx))
                dst = (slice(k0, k0 + ibz), slice(j0, j0 + iby), slice(i0, i0 + ibx))
                hydro[(slice(None), *dst)] = p["hydro"][(slice(None), *act)]
                if bx1 is not None:
                    # shared faces are written by both neighbours (the same value)
                    bx1[dst[0], dst[1], i0 : i0 + ibx + 1] = p["bx1"][act[0], act[1], g : g + ibx + 1]
                    bx2[dst[0], j0 : j0 + iby + 1, dst[2]] = p["bx2"][act[0], g : g + iby + 1, act[2]]
                    bx3[k0 : k0 + ibz + 1, dst[1], dst[2]] = p["bx3"][g : g + ibz + 1, act[1], act[2]]
                if cr is not None:
                    cr[(Ellipsis, *dst)] = p["cr"][(Ellipsis, *act)]
                if scalars is not None:
                    scalars[(slice(None), *dst)] = p["scalars"][(slice(None), *act)]
                if p["particles"] is not None:
                    npar, pidmax, pints, preals = p["particles"]
                    idmax = pidmax if idmax is None else max(idmax, pidmax)
                    ints.append(pints)
                    reals.append(preals)

    chunks = [_restrict_cells(hydro, factor).tobytes(order="C")]
    if bx1 is not None:
        chunks.extend(
            _restrict_faces(b, factor, axis).tobytes(order="C")
            for b, axis in ((bx1, -1), (bx2, -2), (bx3, -3))
        )
    if schema.particle_nreal:
        pints = np.concatenate(ints, axis=1)
        preals = np.concatenate(reals, axis=1)
        chunks.append(_pack_particles((pints.shape[1], idmax, pints, preals), schema))
    if cr is not None:
        chunks.append(_restrict_cells(cr, factor).tobytes(order="C"))
    if scalars is not None:
        chunks.append(_restrict_cells(scalars, factor).tobytes(order="C"))
    chunks.append(b"\0" * schema.user_meshblock_tail_bytes)
    return b"".join(chunks)


def _pad_spatial(array: np.ndarray, width: int) -> np.ndarray:
    pad = [(0, 0)] * (array.ndim - 3) + [(width, width)] * 3
    return np.pad(array, pad, mode="edge")


def _restrict_cells(array: np.ndarray, factor: int) -> np.ndarray:
    """Volume averages of the active cells, edge-extended to NGHOST coarse ghosts."""
    coarse = coarsen_cell_centered(array, factor)
    return _pad_spatial(coarse, layout.NGHOST)


def _restrict_faces(array: np.ndarray, factor: int, axis: int) -> np.ndarray:
    """Area averages of the active faces, edge-extended to NGHOST coarse ghosts."""
    coarse = coarsen_face_centered(array, factor, distinguished_axis=axis)
    return _pad_spatial(coarse, layout.NGHOST)
