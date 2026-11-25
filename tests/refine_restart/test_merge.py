import struct

import numpy as np
import pytest

from tigris_tools.refine_restart import layout
from tigris_tools.refine_restart.cli import main
from tigris_tools.refine_restart.convert import (
    _parse_payload,
    _root_level_for_grid,
    _uniform_root_locations,
    infer_schema,
    plan_blocks,
    refine_restart,
)
from tigris_tools.refine_restart.merge import (
    SharedFaceCheck,
    SharedFaceMismatch,
    merge_cell_centered,
    merge_face_centered,
    merge_user_meshblock_data,
)
from tigris_tools.refine_restart.reader import RestartReader
from tigris_tools.refine_restart.totals import RestartTotals, compare_totals

NG = layout.NGHOST
NSCALARS = 2
PRNG_PER_BLOCK = 2
DBL_MAX = np.finfo(np.float64).max
BOX = ((-1.0, 1.0), (-2.0, 2.0), (-0.5, 0.5))


# --- synthetic restart with globally consistent ghost zones and shared faces -------------


def _cell_field(var, k, j, i):
    """Smooth global cell-centred field defined on every integer index, ghosts included."""
    return 2.0 + np.sin(0.37 * i + 0.11 * var) + 0.5 * np.cos(0.73 * j - var) + 0.25 * np.sin(
        1.3 * k + 0.2 * var
    )


def _face_field(axis, k, j, i):
    return 0.1 * (axis + 1) + np.cos(0.29 * i + axis) * np.sin(0.41 * j) + 0.3 * np.cos(0.9 * k)


def _cell_block(nvar, start, block_size):
    shape = layout.ghost_cell_shape(block_size)
    k, j, i = np.ogrid[: shape[0], : shape[1], : shape[2]]
    out = np.empty((nvar, *shape))
    for var in range(nvar):
        out[var] = _cell_field(
            var, k + start[2] - NG, j + start[1] - NG, i + start[0] - NG
        )
    return out


def _face_block(axis, start, block_size):
    shape = layout.face_shapes(block_size)[axis]
    k, j, i = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return _face_field(axis, k + start[2] - NG, j + start[1] - NG, i + start[0] - NG)


def _block_bounds(loc, mesh, block):
    nrb = tuple(m // b for m, b in zip(mesh, block))
    coords = (loc.lx1, loc.lx2, loc.lx3)
    bounds = []
    for axis in range(3):
        lo, hi = BOX[axis]
        width = (hi - lo) / nrb[axis]
        bounds.append((lo + coords[axis] * width, lo + (coords[axis] + 1) * width))
    return bounds


def _write_synthetic_restart(
    path,
    *,
    mesh=(8, 8, 4),
    block=(2, 2, 2),
    restart_block=True,
    mutate=None,
):
    """Write an MHD + CR + scalars + particles + user-data restart of uniform root blocks."""
    restart_text = ""
    if restart_block:
        restart_text = f"""<restart>
magnetic_fields_enabled = 1
cr_enabled = 1
ncrg = 1
nscalars = {NSCALARS}
nint_user_meshblock_data = 1
int_user_meshblock_data_size_0 = 8
nreal_user_meshblock_data = 2
real_user_meshblock_data_size_0 = 16
real_user_meshblock_data_size_1 = 8
"""
    params = f"""<mesh>
nx1 = {mesh[0]}
nx2 = {mesh[1]}
nx3 = {mesh[2]}
ix1_bc = shear_periodic
ox1_bc = shear_periodic
<meshblock>
nx1 = {block[0]}
nx2 = {block[1]}
nx3 = {block[2]}
<configure>
Magnetic_fields = ON
Cosmic_Ray_Transport = Multigroups
Number_of_scalars = {NSCALARS}
<particle1>
type = star
<random>
nrandom = {PRNG_PER_BLOCK}
<random0>
seed = 1
count = 3
<random1>
seed = 2
count = 4
{restart_text}<par_end>
""".encode("ascii")
    region = layout.RegionSize.from_bounds(
        x1min=BOX[0][0],
        x2min=BOX[1][0],
        x3min=BOX[2][0],
        x1max=BOX[0][1],
        x2max=BOX[1][1],
        x3max=BOX[2][1],
        nx1=mesh[0],
        nx2=mesh[1],
        nx3=mesh[2],
    )
    nrb = tuple(m // b for m, b in zip(mesh, block))
    nbtotal = nrb[0] * nrb[1] * nrb[2]
    header = layout.MeshHeader(nbtotal, _root_level_for_grid(nrb), region, 3.5, 0.01, 42)
    locations = _uniform_root_locations(header, block)
    rng = np.random.default_rng(7)
    payloads = []
    pid = 0
    for index, loc in enumerate(locations):
        start = (loc.lx1 * block[0], loc.lx2 * block[1], loc.lx3 * block[2])
        hydro = _cell_block(layout.NHYDRO, start, block)
        faces = [_face_block(axis, start, block) for axis in range(3)]
        cr = _cell_block(4, start, block)[np.newaxis] * 3.0
        scalars = _cell_block(NSCALARS, start, block) * 0.5
        npar = index % 3
        ints = np.zeros((3, npar), dtype=np.int32)
        ints[0] = np.arange(pid, pid + npar)
        ints[1] = rng.integers(0, 8, npar)
        reals = rng.uniform(0.0, 1.0, (7, npar))
        for axis, (lo, hi) in enumerate(_block_bounds(loc, mesh, block)):
            reals[1 + axis] = lo + (hi - lo) * rng.uniform(0.05, 0.95, npar)
        pid += npar
        idmax = 500 + index
        tail = (
            np.array([index, 1], dtype="<i4").tobytes()
            + np.array([0.25 * index, 1.5], dtype="<f8").tobytes()
            + np.array([DBL_MAX], dtype="<f8").tobytes()
        )
        if mutate is not None:
            mutate(loc, hydro, faces)
        payloads.append(
            hydro.tobytes()
            + b"".join(face.tobytes() for face in faces)
            + struct.pack("<ii", npar, idmax)
            + ints.tobytes()
            + reals.tobytes()
            + cr.tobytes()
            + scalars.tobytes()
            + tail
        )
    prng = b"".join(
        layout.PRNG_RECORD_STRUCT.pack(rank * 10 + p + 1, rank)
        for rank in range(nbtotal)
        for p in range(PRNG_PER_BLOCK)
    )
    path.write_bytes(
        params
        + layout.pack_mesh_header(header)
        + b"".join(
            layout.pack_id_record(loc, 1.0 + index, len(payload))
            for index, (loc, payload) in enumerate(zip(locations, payloads))
        )
        + b"".join(payloads)
        + prng
    )
    return header


def _read_blocks(path):
    with RestartReader(path) as reader:
        schema = infer_schema(reader)
        blocks = {
            block.loc: _parse_payload(reader.read_block_bytes(block), schema)
            for block in reader.index.blocks
        }
        return reader.index, schema, blocks


def _particles_by_pid(particles):
    _npar, _idmax, ints, reals = particles
    order = np.argsort(ints[0], kind="stable")
    return ints[:, order], reals[:, order]


def _all_particles(blocks):
    ints = np.concatenate([p["particles"][2] for p in blocks.values()], axis=1)
    reals = np.concatenate([p["particles"][3] for p in blocks.values()], axis=1)
    order = np.argsort(ints[0])
    return ints[:, order], reals[:, order]


def _tail_values(tail):
    return (
        np.frombuffer(tail, dtype="<i4", count=2, offset=0),
        np.frombuffer(tail, dtype="<f8", count=3, offset=8),
    )


# --- block planning -----------------------------------------------------------------------


def test_plan_blocks_distinguishes_split_and_merge():
    assert plan_blocks((32, 32, 32), (64, 64, 32), 1).mode == "merge"
    assert plan_blocks((32, 32, 32), (64, 64, 32), 1).counts == (2, 2, 1)
    assert plan_blocks((32, 32, 32), (128, 128, 128), 2).counts == (2, 2, 2)
    assert plan_blocks((32, 32, 32), (64, 64, 32), 2) == plan_blocks((32,) * 3, (64, 64, 32), 2)
    split = plan_blocks((32, 32, 32), (64, 64, 32), 2)
    assert (split.mode, split.counts) == ("split", (1, 1, 2))
    assert plan_blocks((32, 32, 32), (32, 32, 32), 1).counts == (1, 1, 1)


def test_plan_blocks_rejects_mixed_split_and_merge():
    with pytest.raises(ValueError, match="on one axis and merge them on another"):
        plan_blocks((32, 32, 32), (64, 64, 16), 1)


def test_plan_blocks_rejects_non_multiple_block_size():
    with pytest.raises(ValueError, match="neither divides nor is a multiple"):
        plan_blocks((32, 32, 32), (48, 32, 32), 1)


# --- merging ------------------------------------------------------------------------------


@pytest.mark.parametrize("out_block", [(4, 4, 2), (4, 4, 4)], ids=["2x2x1", "2x2x2"])
def test_merge_matches_native_layout_of_larger_blocks(tmp_path, out_block):
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    in_header = _write_synthetic_restart(src)
    in_index, _in_schema, in_blocks = _read_blocks(src)

    refine_restart(src, dst, factor=1, block_size=out_block, verify=True)

    index, schema, blocks = _read_blocks(dst)
    counts = tuple(o // i for o, i in zip(out_block, (2, 2, 2)))
    nrb = tuple(m // b for m, b in zip((8, 8, 4), out_block))
    assert schema.block_size == out_block
    assert index.params.get_int("meshblock", "nx1") == out_block[0]
    assert index.params.get_int("meshblock", "nx3") == out_block[2]
    assert index.params.get_int("mesh", "nx3") == 4
    assert index.header.nbtotal == nrb[0] * nrb[1] * nrb[2]
    assert index.header.root_level == _root_level_for_grid(nrb)
    assert index.header.mesh_size == in_header.mesh_size
    assert (index.header.time, index.header.dt, index.header.ncycle) == (3.5, 0.01, 42)
    assert [block.loc for block in index.blocks] == list(
        _uniform_root_locations(index.header, out_block)
    )
    assert all(cost == 1.0 for cost in _id_costs(dst, index))
    assert index.file_size - index.payload_end == index.header.nbtotal * PRNG_PER_BLOCK * 16

    for loc, payload in blocks.items():
        start = (loc.lx1 * out_block[0], loc.lx2 * out_block[1], loc.lx3 * out_block[2])
        # Active cells and outer ghost zones (edges and corners included) are exactly what a
        # native run with the larger block would have stored.
        assert np.array_equal(payload["hydro"], _cell_block(layout.NHYDRO, start, out_block))
        assert np.array_equal(payload["cr"], _cell_block(4, start, out_block)[np.newaxis] * 3.0)
        assert np.array_equal(payload["scalars"], _cell_block(NSCALARS, start, out_block) * 0.5)
        for axis, name in enumerate(("bx1", "bx2", "bx3")):
            assert np.array_equal(payload[name], _face_block(axis, start, out_block))
        children = [
            layout.LogicalLocation(
                loc.lx1 * counts[0] + cx,
                loc.lx2 * counts[1] + cy,
                loc.lx3 * counts[2] + cz,
                in_index.header.root_level,
            )
            for cz in range(counts[2])
            for cy in range(counts[1])
            for cx in range(counts[0])
        ]
        npar, idmax, ints, reals = payload["particles"]
        assert npar == sum(in_blocks[c]["particles"][0] for c in children)
        assert idmax == max(in_blocks[c]["particles"][1] for c in children)
        expected_ints = np.concatenate([in_blocks[c]["particles"][2] for c in children], axis=1)
        expected_reals = np.concatenate([in_blocks[c]["particles"][3] for c in children], axis=1)
        assert np.array_equal(ints, expected_ints)
        assert np.array_equal(reals, expected_reals)
        child_ints = [_tail_values(in_blocks[c]["tail"])[0] for c in children]
        child_reals = [_tail_values(in_blocks[c]["tail"])[1][:2] for c in children]
        out_ints, out_reals = _tail_values(payload["tail"])
        assert np.array_equal(out_ints, np.sum(child_ints, axis=0))
        assert np.array_equal(out_reals[:2], np.sum(child_reals, axis=0))
        assert out_reals[2] == np.inf  # summed DBL_MAX minimum sentinels


def test_merge_preserves_mesh_totals(tmp_path):
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    _write_synthetic_restart(src)

    refine_restart(src, dst, factor=1, block_size=(4, 4, 2))

    totals = []
    for path in (src, dst):
        _index, schema, blocks = _read_blocks(path)
        total = RestartTotals()
        for payload in blocks.values():
            total.add_payload(payload, schema.block_size, schema.user_meshblock_layout)
        totals.append(total)
    problems, worst = compare_totals(*totals)
    assert problems == []
    assert worst < 1e-14
    assert totals[0].npar == totals[1].npar > 0
    _in_index, _schema, in_blocks = _read_blocks(src)
    _out_index, _schema, out_blocks = _read_blocks(dst)
    in_ints, in_reals = _all_particles(in_blocks)
    out_ints, out_reals = _all_particles(out_blocks)
    assert np.array_equal(in_ints, out_ints)
    assert np.array_equal(in_reals, out_reals)


def test_compare_totals_reports_changed_cell_sum():
    hydro = np.ones(layout.cell_centered_shape(layout.NHYDRO, (2, 2, 2)))
    expected = RestartTotals()
    expected.add_payload({"hydro": hydro}, (2, 2, 2))
    changed = hydro.copy()
    changed[0, NG, NG, NG] += 1e-6
    actual = RestartTotals()
    actual.add_payload({"hydro": changed}, (2, 2, 2))

    problems, _worst = compare_totals(expected, actual)

    assert len(problems) == 1
    assert problems[0].startswith("hydro[0] total")


def test_merge_then_split_round_trip_reproduces_original(tmp_path):
    src = tmp_path / "in.rst"
    merged = tmp_path / "merged.rst"
    back = tmp_path / "back.rst"
    _write_synthetic_restart(src)

    refine_restart(src, merged, factor=1, block_size=(4, 4, 4), verify=True)
    refine_restart(merged, back, factor=1, block_size=(2, 2, 2), verify=True)

    in_index, _schema, original = _read_blocks(src)
    out_index, _schema, restored = _read_blocks(back)
    assert out_index.header == in_index.header
    assert [b.loc for b in out_index.blocks] == [b.loc for b in in_index.blocks]
    assert [b.byte_size for b in out_index.blocks] == [b.byte_size for b in in_index.blocks]
    for loc, payload in original.items():
        for name in ("hydro", "bx1", "bx2", "bx3", "cr", "scalars"):
            assert np.array_equal(restored[loc][name], payload[name]), (loc, name)
        assert restored[loc]["particles"][0] == payload["particles"][0]
        for got, want in zip(
            _particles_by_pid(restored[loc]["particles"]), _particles_by_pid(payload["particles"])
        ):
            assert np.array_equal(got, want)
    # User MeshBlock data are not per-block reversible (merge sums, split keeps them on the
    # first child), but their mesh-wide totals are.
    in_int = sum(_tail_values(p["tail"])[0] for p in original.values())
    out_int = sum(_tail_values(p["tail"])[0] for p in restored.values())
    assert np.array_equal(in_int, out_int)


def test_split_then_merge_reproduces_direct_refinement(tmp_path):
    src = tmp_path / "in.rst"
    split = tmp_path / "split.rst"
    merged = tmp_path / "merged.rst"
    direct = tmp_path / "direct.rst"
    _write_synthetic_restart(src)

    refine_restart(src, split, factor=2, block_size=(2, 2, 2), verify=True)
    refine_restart(split, merged, factor=1, block_size=(4, 4, 4), verify=True)
    refine_restart(src, direct, factor=2, block_size=(4, 4, 4), verify=True)

    _assert_same_restart(merged, direct)


def test_refine_two_and_merge_in_one_step(tmp_path):
    src = tmp_path / "in.rst"
    refined = tmp_path / "refined.rst"
    two_step = tmp_path / "two_step.rst"
    one_step = tmp_path / "one_step.rst"
    _write_synthetic_restart(src)

    refine_restart(src, refined, factor=2, block_size=(4, 4, 4))
    refine_restart(refined, two_step, factor=1, block_size=(8, 8, 4), verify=True)
    refine_restart(src, one_step, factor=2, block_size=(8, 8, 4), verify=True)

    _assert_same_restart(one_step, two_step)


def _assert_same_restart(path_a, path_b):
    index_a, _schema, blocks_a = _read_blocks(path_a)
    index_b, _schema, blocks_b = _read_blocks(path_b)
    assert index_a.header == index_b.header
    assert index_a.params.text == index_b.params.text
    assert [(b.loc, b.byte_size) for b in index_a.blocks] == [
        (b.loc, b.byte_size) for b in index_b.blocks
    ]
    for loc, payload in blocks_a.items():
        for name in ("hydro", "bx1", "bx2", "bx3", "cr", "scalars"):
            assert np.array_equal(payload[name], blocks_b[loc][name]), (loc, name)
        assert payload["tail"] == blocks_b[loc]["tail"]
        for got, want in zip(
            _particles_by_pid(payload["particles"]), _particles_by_pid(blocks_b[loc]["particles"])
        ):
            assert np.array_equal(got, want)


def test_shared_face_mismatch_is_detected(tmp_path):
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"

    def corrupt(loc, hydro, faces):
        if (loc.lx1, loc.lx2, loc.lx3) == (1, 0, 0):
            faces[0][NG + 1, NG, NG] += 0.5  # left active x1-face shared with block (0,0,0)

    _write_synthetic_restart(src, mutate=corrupt)

    with pytest.raises(SharedFaceMismatch, match=r"x1f between input block \(0,0,0\)"):
        refine_restart(src, dst, factor=1, block_size=(4, 4, 2))
    assert not dst.exists()
    assert not dst.with_suffix(".rst.tmp").exists()


def test_round_off_face_difference_warns_and_keeps_upper_copy(tmp_path, capsys):
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    nudged = {}

    def nudge(loc, hydro, faces):
        if (loc.lx1, loc.lx2, loc.lx3) == (0, 1, 0):
            face = faces[1]
            face[NG, NG, NG] = np.nextafter(face[NG, NG, NG], np.inf)
            nudged["value"] = face[NG, NG, NG]

    _write_synthetic_restart(src, mutate=nudge)

    refine_restart(src, dst, factor=1, block_size=(4, 4, 2), verify=True)

    err = capsys.readouterr().err
    assert "WARNING: shared faces: 1 of" in err
    assert "x2f between input block (0,0,0) and input block (0,1,0)" in err
    _index, _schema, blocks = _read_blocks(dst)
    merged = blocks[layout.LogicalLocation(0, 0, 0, _index.header.root_level)]
    assert merged["bx2"][NG, NG + 2, NG] == nudged["value"]


def test_shared_face_check_counts_identical_faces():
    block = (2, 2, 2)
    children = {
        (cx, cy, cz): _face_block(0, (2 * cx, 2 * cy, 2 * cz), block)
        for cz in range(1)
        for cy in range(1)
        for cx in range(2)
    }
    check = SharedFaceCheck()
    check.compare(children, (2, 1, 1), block, 0, {})
    assert (check.faces, check.differing) == (4, 0)
    assert "all bitwise identical" in check.summary()


def test_merge_cell_centered_takes_outer_ghosts_from_boundary_children():
    block = (2, 2, 2)
    children = {
        (cx, cy, cz): _cell_block(1, (2 * cx, 2 * cy, 2 * cz), block)
        for cz in range(2)
        for cy in range(2)
        for cx in range(2)
    }
    merged = merge_cell_centered(children, (2, 2, 2), block)
    assert np.array_equal(merged, _cell_block(1, (0, 0, 0), (4, 4, 4)))


def _owner(index, m, n, g):
    return min(max((index - g) // n, 0), m - 1)


def _marked_children(counts, block, face_axis=None):
    """Children whose active data follow the global field and whose ghosts hold a marker."""
    children = {}
    for cz in range(counts[2]):
        for cy in range(counts[1]):
            for cx in range(counts[0]):
                start = (block[0] * cx, block[1] * cy, block[2] * cz)
                marker = 1000.0 + cx + 10 * cy + 100 * cz
                if face_axis is None:
                    array = _cell_block(1, start, block)[0]
                    active = np.zeros(array.shape, dtype=bool)
                    active[NG : NG + block[2], NG : NG + block[1], NG : NG + block[0]] = True
                else:
                    array = _face_block(face_axis, start, block)
                    active = np.zeros(array.shape, dtype=bool)
                    hi = [NG + block[2], NG + block[1], NG + block[0]]
                    hi[2 - face_axis] += 1
                    active[NG : hi[0], NG : hi[1], NG : hi[2]] = True
                array[~active] = marker
                children[(cx, cy, cz)] = array
    return children


@pytest.mark.parametrize("face_axis", [None, 0, 1, 2], ids=["cell", "x1f", "x2f", "x3f"])
def test_merge_fills_outer_ghosts_from_the_owning_child(face_axis):
    block = (2, 3, 2)
    counts = (3, 2, 2)
    children = _marked_children(counts, block, face_axis)
    out_block = tuple(m * n for m, n in zip(counts, block))
    if face_axis is None:
        merged = merge_cell_centered(
            {c: a[np.newaxis] for c, a in children.items()}, counts, block
        )[0]
        native = _cell_block(1, (0, 0, 0), out_block)[0]
    else:
        merged = merge_face_centered(children, counts, block, face_axis)
        native = _face_block(face_axis, (0, 0, 0), out_block)
    for k, j, i in np.ndindex(merged.shape):
        idx = (i, j, k)
        owner = tuple(_owner(idx[a], counts[a], block[a], NG) for a in range(3))
        upper = [NG + out_block[a] + (1 if a == face_axis else 0) for a in range(3)]
        in_active = all(NG <= idx[a] < upper[a] for a in range(3))
        if in_active:
            # Active cells (and every active face, shared ones included) are never ghosts.
            assert merged[k, j, i] == native[k, j, i], idx
        else:
            # Outer ghosts, edges and corners come from the child on that side of the block.
            assert merged[k, j, i] == 1000.0 + owner[0] + 10 * owner[1] + 100 * owner[2], idx


def test_merge_user_meshblock_data_needs_layout():
    with pytest.raises(ValueError, match="does not describe"):
        merge_user_meshblock_data([b"\0" * 8, b"\0" * 8], None)
    assert merge_user_meshblock_data([b"", b""], None) == b""


def test_merge_without_user_meshblock_layout_is_rejected(tmp_path):
    src = tmp_path / "in.rst"
    _write_synthetic_restart(src, restart_block=False)

    with pytest.raises(ValueError, match="user MeshBlock"):
        refine_restart(src, tmp_path / "out.rst", factor=1, block_size=(4, 4, 2))


def test_cli_dry_run_plans_merge_with_exact_output_size(tmp_path, capsys):
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    _write_synthetic_restart(src)

    status = main([str(src), str(dst), "--refine", "1", "--block-size", "4,4,2", "--dry-run"])

    out = capsys.readouterr().out
    assert status == 0
    assert "output_blocks=8 " in out
    assert "mode=merge inputs_per_output=(2,2,1)" in out
    planned = int(out.split("output_file_bytes=")[1].split()[0])
    assert not dst.exists()
    main([str(src), str(dst), "--refine", "1", "--block-size", "4,4,2", "--verify"])
    assert dst.stat().st_size == planned


def test_cli_dry_run_rejects_mixed_split_and_merge(tmp_path):
    src = tmp_path / "in.rst"
    _write_synthetic_restart(src)

    with pytest.raises(SystemExit) as excinfo:
        main([str(src), str(tmp_path / "o.rst"), "--refine", "1", "--block-size", "4,4,1",
              "--dry-run"])
    assert excinfo.value.code == 2


def test_merge_writes_comparison_figure(tmp_path):
    pytest.importorskip("matplotlib")
    src = tmp_path / "in.rst"
    png = tmp_path / "merge.png"
    _write_synthetic_restart(src)

    refine_restart(src, tmp_path / "out.rst", factor=1, block_size=(4, 4, 2), figure_path=png)

    assert png.stat().st_size > 0


def _id_costs(path, index):
    data = path.read_bytes()
    start = index.payload_start - index.header.nbtotal * layout.ID_LIST_RECORD_STRUCT.size
    return [
        layout.unpack_id_record(data, start + n * layout.ID_LIST_RECORD_STRUCT.size)[1]
        for n in range(index.header.nbtotal)
    ]

