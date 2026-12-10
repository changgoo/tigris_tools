from io import BytesIO

import numpy as np

from tigris_tools.refine_restart import layout
from tigris_tools.refine_restart.convert import (
    _output_prng_state,
    _parse_payload,
    _particle_shape,
    _patched_params,
    _prng_seed,
    _write_prng,
    infer_schema,
    refine_restart,
)
from tigris_tools.refine_restart.param_block import parse_parameter_text
from tigris_tools.refine_restart.reader import RestartReader, read_restart_index


def test_particle_shape_includes_shear_integer_property():
    params = parse_parameter_text(
        """<mesh>
ix1_bc = shear_periodic
ox1_bc = shear_periodic
<particle1>
type = complex
feedback = true
mass_return = true
fgas = 0.9
<par_end>
"""
    )

    assert _particle_shape(params) == (3, 15)


def test_generated_prng_header_matches_rank_zero_binary_state():
    params = parse_parameter_text(
        """<mesh>
nx1 = 2
nx2 = 1
nx3 = 1
<meshblock>
nx1 = 2
nx2 = 1
nx3 = 1
<random>
nrandom = 3
<random0>
name = feedback
seed = 2
count = 0
<random1>
name = ia_runaway
seed = 3
count = 0
<random2>
name = perturbation
seed = 1
count = 100
<par_end>
"""
    )
    region = layout.RegionSize.from_bounds(
        x1min=0,
        x2min=0,
        x3min=0,
        x1max=1,
        x2max=1,
        x3max=1,
        nx1=2,
        nx2=1,
        nx3=1,
    )
    header = layout.MeshHeader(1, 0, region, 0, 0, 0)
    prng_bytes = 3 * layout.PRNG_RECORD_STRUCT.size
    patched = parse_parameter_text(
        _patched_params(params, header, (2, 1, 1), _output_prng_state([], prng_bytes, 0))
    )

    for index in range(3):
        seed = patched.get_int(f"random{index}", "seed")
        assert seed == _prng_seed(0, index)
        assert len(str(seed)) == 20
        assert patched.get_int(f"random{index}", "count") == 0

    stream = BytesIO()
    _write_prng(stream, [], prng_bytes, 1)
    records = np.frombuffer(stream.getvalue(), dtype=layout.UINT64_DTYPE).reshape(3, 2)
    assert records[:, 0].tolist() == [_prng_seed(0, index) for index in range(3)]
    assert records[:, 1].tolist() == [0, 0, 0]


def test_prng_shared_by_every_source_rank_is_kept_on_every_output_rank():
    # generator 0 is per-rank (feedback), generator 1 is shared (rayt_healpix)
    source = [[(2 + 384 * rank, 0), (0, 131319)] for rank in range(3)]
    prng_bytes = 2 * layout.PRNG_RECORD_STRUCT.size

    stream = BytesIO()
    _write_prng(stream, source, prng_bytes, 5)
    records = np.frombuffer(stream.getvalue(), dtype=layout.UINT64_DTYPE).reshape(5, 2, 2)

    assert records[:, 1].tolist() == [[0, 131319]] * 5
    assert records[:, 0].tolist() == [[_prng_seed(rank, 0), 0] for rank in range(5)]
    assert _output_prng_state(source, prng_bytes, 0) == [(_prng_seed(0, 0), 0), (0, 131319)]


def test_single_rank_source_keeps_every_generator():
    source = [[(2, 0), (0, 131319)]]
    prng_bytes = 2 * layout.PRNG_RECORD_STRUCT.size

    for rank in range(4):
        assert _output_prng_state(source, prng_bytes, rank) == [(2, 0), (0, 131319)]


def test_refine_copies_the_source_prng_state_to_every_output_rank(tmp_path):
    params = b"""<mesh>
nx1 = 2
nx2 = 2
nx3 = 2
<meshblock>
nx1 = 2
nx2 = 2
nx3 = 2
<configure>
Magnetic_fields = OFF
Cosmic_Ray_Transport = OFF
Number_of_scalars = 0
<random>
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
    region = layout.RegionSize.from_bounds(
        x1min=0.0,
        x2min=0.0,
        x3min=0.0,
        x1max=1.0,
        x2max=1.0,
        x3max=1.0,
        nx1=2,
        nx2=2,
        nx3=2,
    )
    header = layout.MeshHeader(1, 0, region, 0.0, 0.1, 1)
    payload = np.arange(
        np.prod(layout.cell_centered_shape(layout.NHYDRO, (2, 2, 2))),
        dtype=np.float64,
    ).tobytes()
    prng = layout.PRNG_RECORD_STRUCT.pack(2, 0) + layout.PRNG_RECORD_STRUCT.pack(0, 131319)
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    src.write_bytes(
        params
        + layout.pack_mesh_header(header)
        + layout.pack_id_record(layout.LogicalLocation(0, 0, 0, 0), 1.0, len(payload))
        + payload
        + prng
    )

    refine_restart(src, dst, factor=2)

    with RestartReader(dst) as reader:
        assert reader.index is not None
        nblocks = len(reader.index.blocks)
        trailing = reader.read_trailing_bytes()
        out_params = reader.index.params
    assert nblocks == 8
    assert trailing == prng * nblocks
    assert out_params.get_int("random1", "seed") == 0
    assert out_params.get_int("random1", "count") == 131319


def test_refine_can_change_meshblock_size(tmp_path):
    params = b"""<mesh>
nx1 = 2
nx2 = 2
nx3 = 2
<meshblock>
nx1 = 2
nx2 = 2
nx3 = 2
<configure>
Magnetic_fields = OFF
Cosmic_Ray_Transport = OFF
Number_of_scalars = 0
<par_end>
"""
    region = layout.RegionSize.from_bounds(
        x1min=0.0,
        x2min=0.0,
        x3min=0.0,
        x1max=1.0,
        x2max=1.0,
        x3max=1.0,
        nx1=2,
        nx2=2,
        nx3=2,
    )
    header = layout.MeshHeader(1, 0, region, 0.0, 0.1, 1)
    payload = np.arange(
        np.prod(layout.cell_centered_shape(layout.NHYDRO, (2, 2, 2))),
        dtype=np.float64,
    ).tobytes()
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    src.write_bytes(
        params
        + layout.pack_mesh_header(header)
        + layout.pack_id_record(layout.LogicalLocation(0, 0, 0, 0), 1.0, len(payload))
        + payload
    )

    refine_restart(src, dst, factor=2, block_size=(4, 4, 4))
    index = read_restart_index(dst)

    assert index.header.nbtotal == 1
    assert index.header.root_level == 0
    assert (index.header.mesh_size.nx1, index.header.mesh_size.nx2, index.header.mesh_size.nx3) == (
        4,
        4,
        4,
    )
    assert index.params.get_int("meshblock", "nx1") == 4
    assert index.blocks[0].loc == layout.LogicalLocation(0, 0, 0, 0)


def test_non_cubic_refinement_writes_native_tree_order_and_matching_payloads(tmp_path):
    params = b"""<mesh>
nx1 = 4
nx2 = 4
nx3 = 4
<meshblock>
nx1 = 2
nx2 = 2
nx3 = 2
<configure>
Magnetic_fields = OFF
Cosmic_Ray_Transport = OFF
Number_of_scalars = 0
<par_end>
"""
    region = layout.RegionSize.from_bounds(
        x1min=0.0,
        x2min=0.0,
        x3min=0.0,
        x1max=1.0,
        x2max=1.0,
        x3max=1.0,
        nx1=4,
        nx2=4,
        nx3=4,
    )
    header = layout.MeshHeader(8, 1, region, 12.5, 0.03125, 73)
    input_locations = [
        layout.LogicalLocation(child & 1, (child >> 1) & 1, (child >> 2) & 1, 1)
        for child in range(8)
    ]
    payloads = [
        np.full(
            layout.cell_centered_shape(layout.NHYDRO, (2, 2, 2)),
            loc.lx1 + 2 * loc.lx2 + 4 * loc.lx3,
            dtype=np.float64,
        ).tobytes()
        for loc in input_locations
    ]
    src = tmp_path / "non_cubic_in.rst"
    dst = tmp_path / "non_cubic_out.rst"
    src.write_bytes(
        params
        + layout.pack_mesh_header(header)
        + b"".join(
            layout.pack_id_record(loc, 1.0, len(payload))
            for loc, payload in zip(input_locations, payloads)
        )
        + b"".join(payloads)
    )

    refine_restart(src, dst, factor=2, block_size=(2, 2, 4), verify=True)

    with RestartReader(dst) as reader:
        assert reader.index is not None
        index = reader.index
        schema = infer_schema(reader)
        actual_locations = [block.loc for block in index.blocks]
        expected_locations = sorted(
            (
                layout.LogicalLocation(x, y, z, 2)
                for z in range(2)
                for y in range(4)
                for x in range(4)
            ),
            key=_morton_key,
        )

        assert index.header.time == header.time
        assert index.header.dt == header.dt
        assert index.header.ncycle == header.ncycle
        assert actual_locations == expected_locations
        assert actual_locations[4] == layout.LogicalLocation(0, 0, 1, 2)

        for block in index.blocks:
            payload = _parse_payload(reader.read_block_bytes(block), schema)
            expected_parent = block.loc.lx1 // 2 + 2 * (block.loc.lx2 // 2) + 4 * block.loc.lx3
            assert np.all(payload["hydro"] == expected_parent)


def _morton_key(loc):
    key = 0
    for bit in range(loc.level):
        key |= ((loc.lx1 >> bit) & 1) << (3 * bit)
        key |= ((loc.lx2 >> bit) & 1) << (3 * bit + 1)
        key |= ((loc.lx3 >> bit) & 1) << (3 * bit + 2)
    return key


def test_factor_one_reblocks_without_changing_any_value(tmp_path):
    # --refine 1 only changes the MeshBlock size: every child must be a bitwise copy of the
    # parent's region, ghost cells included (MHD, one CR group, two scalars)
    params = b"""<mesh>
nx1 = 8
nx2 = 8
nx3 = 8
<meshblock>
nx1 = 8
nx2 = 8
nx3 = 8
<configure>
Magnetic_fields = ON
Cosmic_Ray_Transport = Multigroups
Cosmic_Ray_energy_groups = 1
Number_of_scalars = 2
<par_end>
"""
    region = layout.RegionSize.from_bounds(
        x1min=-1.0, x2min=-1.0, x3min=-1.0, x1max=1.0, x2max=1.0, x3max=1.0, nx1=8, nx2=8, nx3=8
    )
    header = layout.MeshHeader(1, 0, region, 550.0, 6e-5, 7)
    bs = (8, 8, 8)
    rng = np.random.default_rng(1)
    arrays = {
        "hydro": rng.random(layout.cell_centered_shape(layout.NHYDRO, bs)),
        "bx1": rng.random(layout.face_shapes(bs)[0]),
        "bx2": rng.random(layout.face_shapes(bs)[1]),
        "bx3": rng.random(layout.face_shapes(bs)[2]),
        "cr": rng.random((1, 4, *layout.ghost_cell_shape(bs))),
        "scalars": rng.random((2, *layout.ghost_cell_shape(bs))),
    }
    payload = b"".join(arrays[k].tobytes() for k in ("hydro", "bx1", "bx2", "bx3", "cr", "scalars"))
    src = tmp_path / "in.rst"
    dst = tmp_path / "out.rst"
    src.write_bytes(
        params
        + layout.pack_mesh_header(header)
        + layout.pack_id_record(layout.LogicalLocation(0, 0, 0, 0), 1.0, len(payload))
        + payload
    )

    refine_restart(src, dst, factor=1, block_size=(4, 4, 4), verify=True)

    with RestartReader(dst) as reader:
        index = reader.index
        assert index.header.nbtotal == 8
        assert index.header.time == 550.0
        ms = index.header.mesh_size
        assert (ms.nx1, ms.nx2, ms.nx3) == (8, 8, 8)
        assert index.params.get_int("meshblock", "nx1") == 4
        schema = infer_schema(reader)
        assert schema.block_size == (4, 4, 4)
        n = 4 + 2 * layout.NGHOST
        for block in index.blocks:
            loc = block.loc
            assert loc.level == 1
            out = _parse_payload(reader.read_block_bytes(block), schema)
            i, j, k = 4 * loc.lx1, 4 * loc.lx2, 4 * loc.lx3
            assert np.array_equal(out["hydro"], arrays["hydro"][:, k : k + n, j : j + n, i : i + n])
            assert np.array_equal(out["cr"], arrays["cr"][..., k : k + n, j : j + n, i : i + n])
            assert np.array_equal(
                out["scalars"], arrays["scalars"][:, k : k + n, j : j + n, i : i + n]
            )
            assert np.array_equal(out["bx1"], arrays["bx1"][k : k + n, j : j + n, i : i + n + 1])
            assert np.array_equal(out["bx2"], arrays["bx2"][k : k + n, j : j + n + 1, i : i + n])
            assert np.array_equal(out["bx3"], arrays["bx3"][k : k + n + 1, j : j + n, i : i + n])
