import numpy as np
import pytest

from tigris_tools.refine_restart import layout
from tigris_tools.refine_restart.cli import main
from tigris_tools.refine_restart.coarsen import coarsen_restart
from tigris_tools.refine_restart.convert import _parse_payload, infer_schema, refine_restart
from tigris_tools.refine_restart.reader import RestartReader

G = layout.NGHOST
NCRG = 1
NSCAL = 2
PARTICLE_NINT = 2
PARTICLE_NREAL = 7


def _params(mesh, block, particles=True):
    text = f"""<mesh>
nx1 = {mesh[0]}
nx2 = {mesh[1]}
nx3 = {mesh[2]}
<meshblock>
nx1 = {block[0]}
nx2 = {block[1]}
nx3 = {block[2]}
<configure>
Magnetic_fields = ON
Cosmic_Ray_Transport = Multigroups
Cosmic_Ray_energy_groups = {NCRG}
Number_of_scalars = {NSCAL}
"""
    if particles:
        text += "<particle1>\ntype = sink\n"
    text += """<random>
nrandom = 2
<random0>
name = feedback
seed = 2
count = 0
<random1>
name = rayt_healpix
seed = 0
count = 131319
<par_end>
"""
    return text.encode("ascii")


def _divergence_free_faces(shape, rng):
    """Face fields with ghosts from the discrete curl of a random edge vector potential."""
    nz, ny, nx = shape
    ax = rng.standard_normal((nz + 1, ny + 1, nx))
    ay = rng.standard_normal((nz + 1, ny, nx + 1))
    az = rng.standard_normal((nz, ny + 1, nx + 1))
    bx1 = (az[:, 1:, :] - az[:, :-1, :]) - (ay[1:, :, :] - ay[:-1, :, :])
    bx2 = (ax[1:, :, :] - ax[:-1, :, :]) - (az[:, :, 1:] - az[:, :, :-1])
    bx3 = (ay[:, :, 1:] - ay[:, :, :-1]) - (ax[:, 1:, :] - ax[:, :-1, :])
    return bx1, bx2, bx3


def _write_source(path, mesh, block, rng, npar=40, particles=True):
    """A uniform MHD+CR+scalar+particle restart on [0,1]^3 and its global (ghosted) arrays."""
    ext = (mesh[2] + 2 * G, mesh[1] + 2 * G, mesh[0] + 2 * G)
    glob = {
        "hydro": rng.random((layout.NHYDRO, *ext)) + 1.0,
        "cr": rng.random((NCRG, 4, *ext)),
        "scalars": rng.random((NSCAL, *ext)),
    }
    glob["bx1"], glob["bx2"], glob["bx3"] = _divergence_free_faces(ext, rng)
    pos = rng.random((3, npar))
    pids = np.arange(npar, dtype=np.int32)
    nrb = tuple(m // b for m, b in zip(mesh, block))
    level = max(int(np.ceil(np.log2(n))) if n > 1 else 0 for n in nrb)
    region = layout.RegionSize.from_bounds(
        x1min=0.0, x2min=0.0, x3min=0.0, x1max=1.0, x2max=1.0, x3max=1.0,
        nx1=mesh[0], nx2=mesh[1], nx3=mesh[2],
    )
    header = layout.MeshHeader(nrb[0] * nrb[1] * nrb[2], level, region, 565.0, 6e-5, 99)
    records, payloads = [], []
    for kb in range(nrb[2]):
        for jb in range(nrb[1]):
            for ib in range(nrb[0]):
                i0, j0, k0 = ib * block[0], jb * block[1], kb * block[2]
                n = (block[2] + 2 * G, block[1] + 2 * G, block[0] + 2 * G)
                cell = (slice(k0, k0 + n[0]), slice(j0, j0 + n[1]), slice(i0, i0 + n[2]))
                chunks = [glob["hydro"][(slice(None), *cell)].tobytes()]
                chunks.append(glob["bx1"][cell[0], cell[1], i0 : i0 + n[2] + 1].tobytes())
                chunks.append(glob["bx2"][cell[0], j0 : j0 + n[1] + 1, cell[2]].tobytes())
                chunks.append(glob["bx3"][k0 : k0 + n[0] + 1, cell[1], cell[2]].tobytes())
                if particles:
                    idx = np.flatnonzero(
                        (np.floor(pos[0] * nrb[0]) == ib)
                        & (np.floor(pos[1] * nrb[1]) == jb)
                        & (np.floor(pos[2] * nrb[2]) == kb)
                    )
                    ints = np.vstack([pids[idx], np.zeros(idx.size, np.int32)])
                    reals = np.vstack([np.ones(idx.size), pos[:, idx], np.zeros((3, idx.size))])
                    chunks.append(np.array([idx.size, npar - 1], dtype=np.int32).tobytes())
                    chunks.append(ints.astype(np.int32).tobytes())
                    chunks.append(reals.tobytes())
                chunks.append(glob["cr"][(Ellipsis, *cell)].tobytes())
                chunks.append(glob["scalars"][(slice(None), *cell)].tobytes())
                chunks.append(b"\1" * 16)  # user MeshBlock data
                payloads.append(b"".join(chunks))
                records.append(layout.LogicalLocation(ib, jb, kb, level))
    order = sorted(range(len(records)), key=lambda n: _morton(records[n]))
    prng = b"".join(
        layout.PRNG_RECORD_STRUCT.pack(2 + rank, 0) + layout.PRNG_RECORD_STRUCT.pack(0, 131319)
        for rank in range(len(records))
    )
    path.write_bytes(
        _params(mesh, block, particles)
        + layout.pack_mesh_header(header)
        + b"".join(layout.pack_id_record(records[n], 1.0, len(payloads[n])) for n in order)
        + b"".join(payloads[n] for n in order)
        + prng
    )
    return glob, pos, pids


def _morton(loc):
    key = 0
    for bit in range(loc.level):
        key |= ((loc.lx1 >> bit) & 1) << (3 * bit)
        key |= ((loc.lx2 >> bit) & 1) << (3 * bit + 1)
        key |= ((loc.lx3 >> bit) & 1) << (3 * bit + 2)
    return key


def _read_output(path):
    """Coarse active arrays assembled on the global mesh, and the particles per block."""
    with RestartReader(path) as reader:
        index = reader.index
        schema = infer_schema(reader)
        ms = index.header.mesh_size
        bs = schema.block_size
        out = {
            "hydro": np.full((layout.NHYDRO, ms.nx3, ms.nx2, ms.nx1), np.nan),
            "cr": np.full((NCRG, 4, ms.nx3, ms.nx2, ms.nx1), np.nan),
            "scalars": np.full((NSCAL, ms.nx3, ms.nx2, ms.nx1), np.nan),
            "bx1": np.full((ms.nx3, ms.nx2, ms.nx1 + 1), np.nan),
            "bx2": np.full((ms.nx3, ms.nx2 + 1, ms.nx1), np.nan),
            "bx3": np.full((ms.nx3 + 1, ms.nx2, ms.nx1), np.nan),
        }
        blocks = []
        for block in index.blocks:
            p = _parse_payload(reader.read_block_bytes(block), schema)
            loc = block.loc
            i0, j0, k0 = loc.lx1 * bs[0], loc.lx2 * bs[1], loc.lx3 * bs[2]
            act = (slice(G, G + bs[2]), slice(G, G + bs[1]), slice(G, G + bs[0]))
            dst = (slice(k0, k0 + bs[2]), slice(j0, j0 + bs[1]), slice(i0, i0 + bs[0]))
            for key in ("hydro", "cr", "scalars"):
                out[key][(Ellipsis, *dst)] = p[key][(Ellipsis, *act)]
            out["bx1"][dst[0], dst[1], i0 : i0 + bs[0] + 1] = p["bx1"][act[0], act[1], G : G + bs[0] + 1]
            out["bx2"][dst[0], j0 : j0 + bs[1] + 1, dst[2]] = p["bx2"][act[0], G : G + bs[1] + 1, act[2]]
            out["bx3"][k0 : k0 + bs[2] + 1, dst[1], dst[2]] = p["bx3"][G : G + bs[2] + 1, act[1], act[2]]
            assert p["tail"] == b"\0" * 16
            blocks.append((loc, p["particles"]))
        trailing = reader.read_trailing_bytes()
    return index, schema, out, blocks, trailing


def _block_mean(array, f):
    *lead, nz, ny, nx = array.shape
    return array.reshape(*lead, nz // f, f, ny // f, f, nx // f, f).mean(axis=(-5, -3, -1))


@pytest.mark.parametrize(
    "mesh, block, factor, out_block",
    [
        ((16, 8, 8), (4, 4, 4), 2, (4, 4, 4)),
        ((16, 16, 16), (4, 4, 4), 4, (2, 2, 2)),
        ((8, 8, 32), (4, 4, 4), 2, (4, 4, 4)),
    ],
)
def test_coarsen_restricts_conservatively(tmp_path, mesh, block, factor, out_block):
    rng = np.random.default_rng(7)
    src, dst = tmp_path / "in.rst", tmp_path / "out.rst"
    glob, pos, pids = _write_source(src, mesh, block, rng)

    coarsen_restart(src, dst, factor=factor, block_size=out_block, verify=True)
    index, schema, out, blocks, trailing = _read_output(dst)

    coarse = tuple(m // factor for m in mesh)
    ms = index.header.mesh_size
    assert (ms.nx1, ms.nx2, ms.nx3) == coarse
    assert schema.block_size == out_block
    assert (index.header.time, index.header.dt, index.header.ncycle) == (565.0, 6e-5, 99)
    assert index.header.nbtotal == np.prod([c // b for c, b in zip(coarse, out_block)])
    assert [b.loc for b in index.blocks] == sorted((b.loc for b in index.blocks), key=_morton)

    act = (slice(G, -G),) * 3
    for key in ("hydro", "cr", "scalars"):
        fine = glob[key][(Ellipsis, *act)]
        np.testing.assert_allclose(out[key], _block_mean(fine, factor), rtol=1e-14)
        # volume integrals are unchanged
        np.testing.assert_allclose(
            out[key].sum(axis=(-3, -2, -1)) * factor**3, fine.sum(axis=(-3, -2, -1)), rtol=1e-12
        )

    # faces: area averages of the fine faces on each coarse face
    f = factor
    bx1 = glob["bx1"][G:-G, G:-G, G : -G : f]
    np.testing.assert_allclose(
        out["bx1"], bx1.reshape(coarse[2], f, coarse[1], f, -1).mean(axis=(1, 3)), rtol=1e-12
    )
    bx3 = glob["bx3"][G : -G : f, G:-G, G:-G]
    np.testing.assert_allclose(
        out["bx3"], bx3.reshape(-1, coarse[1], f, coarse[0], f).mean(axis=(2, 4)), rtol=1e-12
    )
    # div B = 0 on the coarse mesh (the fine field is a discrete curl)
    div = (
        np.diff(out["bx1"], axis=2) + np.diff(out["bx2"], axis=1) + np.diff(out["bx3"], axis=0)
    )
    scale = np.abs(out["bx1"]).max()
    assert np.abs(div).max() < 1e-12 * scale

    # particles: all kept, each in the block that contains it
    found = []
    nrb = tuple(c // b for c, b in zip(coarse, out_block))
    for loc, (npar, idmax, ints, reals) in blocks:
        assert idmax == len(pids) - 1
        for axis, lx in enumerate((loc.lx1, loc.lx2, loc.lx3)):
            assert np.all(np.floor(reals[axis + 1] * nrb[axis]) == lx)
        found.extend(ints[0].tolist())
    assert sorted(found) == pids.tolist()

    # shared PRNG stream kept, per-rank streams reseeded, one record per output block
    nrec = len(index.blocks)
    rec = np.frombuffer(trailing, dtype=layout.UINT64_DTYPE).reshape(nrec, 2, 2)
    assert rec[:, 1].tolist() == [[0, 131319]] * nrec
    assert index.params.get_int("meshblock", "nx1") == out_block[0]
    assert index.params.get_int("mesh", "nx3") == coarse[2]


def test_coarsen_undoes_refine(tmp_path):
    rng = np.random.default_rng(3)
    src, fine, back = tmp_path / "in.rst", tmp_path / "fine.rst", tmp_path / "back.rst"
    glob, _, _ = _write_source(src, (8, 8, 8), (4, 4, 4), rng, particles=False)

    refine_restart(src, fine, factor=2, block_size=(4, 4, 4))
    coarsen_restart(fine, back, factor=2, block_size=(4, 4, 4))
    _, _, out, _, _ = _read_output(back)

    act = (slice(G, -G),) * 3
    for key in ("hydro", "cr", "scalars"):
        np.testing.assert_allclose(out[key], glob[key][(Ellipsis, *act)], rtol=1e-14)
    np.testing.assert_allclose(out["bx1"], glob["bx1"][G:-G, G:-G, G:-G], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out["bx2"], glob["bx2"][G:-G, G:-G, G:-G], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out["bx3"], glob["bx3"][G:-G, G:-G, G:-G], rtol=1e-12, atol=1e-14)


def test_coarsen_rejects_indivisible_mesh(tmp_path):
    rng = np.random.default_rng(1)
    src = tmp_path / "in.rst"
    _write_source(src, (8, 8, 8), (4, 4, 4), rng, particles=False)
    with pytest.raises(ValueError, match="not divisible"):
        coarsen_restart(src, tmp_path / "out.rst", factor=4, block_size=(4, 4, 4))
    assert not (tmp_path / "out.rst.tmp").exists()


def test_cli_coarsen_dry_run_and_run(tmp_path, capsys):
    rng = np.random.default_rng(2)
    src, dst = tmp_path / "in.rst", tmp_path / "out.rst"
    _write_source(src, (16, 8, 8), (4, 4, 4), rng)

    assert main([str(src), str(dst), "--coarsen", "2", "--dry-run"]) == 0
    assert "output_blocks=2 inputs_per_output=(2, 2, 2) output_mesh=(8,4,4)" in capsys.readouterr().out
    assert not dst.exists()
    assert main([str(src), str(dst), "--coarsen", "2", "--verify"]) == 0
    assert dst.exists()
