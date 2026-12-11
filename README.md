# tigris_tools

Standalone post-processing utilities for TIGRESS++ / Athena++ simulations.

Independent of the [tigris](https://github.com/PrincetonUniversity/tigris)
repository - these tools consume simulation outputs (restart files, HDF5
dumps, particle catalogs) but do not link against or require a source-tree
build of the simulation code.

## Install

From a checkout:

```sh
python -m pip install -e .
# NetCDF, plotting, development, and MPI support:
python -m pip install -e ".[dev,slices,mpi]"
```

For local development without installing:

```sh
PYTHONPATH=src python -m tigris_tools.refine_restart --help
```

To use comparison figures, install the optional plotting dependency:

```sh
python -m pip install -e ".[figure]"
```

## Tools

- **refine_restart** — read a TIGRESS++ restart checkpoint and produce a new
  checkpoint at a different mesh resolution or meshblock size, so that the
  simulation can restart from it without any code changes. See
  [`docs/refine_restart.md`](docs/refine_restart.md) for the full
  description.
- **restart repair** — recover malformed checkpoints written after loading
  output from an earlier `refine-restart` version, either individually or for
  a complete run directory.
- **restart_slices** — reconstruct central slices, projections, summary
  figures, and movies directly from restart output. See
  [`docs/restart_slices.md`](docs/restart_slices.md) for the compatibility
  contract and detailed workflows.
- **timing_analysis** — rank loop phases and detailed tasks from TIGRESS++ timing outputs, including
  zone-cycles/CPU-s/rank, CPU-cost trends, and MPI imbalance diagnostics. See
  [`docs/timing_analysis.md`](docs/timing_analysis.md).

Current `refine-restart` scope:

- `--refine 2` (and `--refine 1`, a change of meshblock size only)
- same meshblock size, or a target meshblock size that divides each refined
  input block
- `--coarsen N` (any integer N >= 2) of a uniform mesh: each output block covers
  a whole number of input blocks (`N * output_block_size` a multiple of the
  input block size); volume averages of the conserved variables, area averages
  of the face fields (div B stays zero), ghost cells edge-extended (Athena++
  refills them at the restart), particles moved to the block that contains them
- double-precision, Cartesian TIGRESS++ restart files
- hydro, MHD face fields, multigroup CR, passive scalars, complex particles,
  user mesh data, user meshblock data, and PRNG section resizing

Not implemented yet: coarsening of refined (AMR) meshes and arbitrary block
repartitioning across multiple input parents when refining.

## TODO and Known Issues

- Support output meshblocks larger than one refined input block per axis.
  Current `--block-size` must divide `refine_factor * input_block_size` in
  each direction.
- Generalize particle schema detection. Current support covers the TIGRESS++
  complex-particle layouts seen so far, including shear-periodic `ish`.
- Preserve or deliberately reconstruct user MeshBlock data by semantic type.
  Current refinement zeros/copies opaque tail bytes conservatively enough for
  tested restarts, but module-specific counters may need better policies.
- PRNG streams are resized and reseeded, not made statistically identical to
  what an equivalent high-resolution run would have produced. A generator whose
  state is the same on every source rank (`rayt_healpix`, the HEALPix ray
  rotation) is a stream all ranks must share; it keeps that state on every
  output rank. Refined files from earlier versions reseeded it per rank, so each
  rank rotated rays differently and ray tracing crashed once split photons
  reached ranks two or more blocks away.
- Large conversions are serial and write one temporary file next to the
  output. Expect high wall time and enough free space for the full output.
- Face-centered magnetic fields use a simple divergence-preserving refinement
  rule; it is not an interpolative high-order prolongation.
- Restart compatibility is best for double-precision Cartesian TIGRESS++
  builds matching the source checkpoint physics. Older restart metadata can
  be inferred, but unusual build options may need new schema code.
- Always run `--dry-run -v` first, then restart the simulation for a short
  smoke test before using a converted checkpoint for production.

## Usage

### Timing analysis

Analyze a run's `*.loop_time.txt` and `*.task_time.txt` files and identify its bottlenecks:

```sh
tigris-timing /path/to/run
```

This writes a Markdown report, CSV tables, and overview, task-breakdown, and zone-throughput
figures under `/path/to/run/timing_analysis/`.

### Restart refinement

Always inspect a conversion before writing it:

```sh
refine-restart INPUT.rst OUT.rst --refine 2 --dry-run -v
```

Then refine by 2 while keeping the original meshblock size. For example, a
`64 x 64 x 512` mesh with `32^3` meshblocks becomes
`128 x 128 x 1024` with `32^3` meshblocks:

```sh
refine-restart INPUT.rst OUT.rst --refine 2 -v
```

To write larger meshblocks, pass their dimensions explicitly. For example,
`32^3` input blocks refined by 2 can be emitted as `64^3` output blocks,
preserving the original number of blocks/ranks:

```sh
refine-restart INPUT.rst OUT.rst --refine 2 --block-size 64,64,64 -v
```

The equivalent module invocation is:

```sh
python -m tigris_tools.refine_restart INPUT.rst OUT.rst --refine 2
```

To write a quick slice comparison figure while converting:

```sh
refine-restart INPUT.rst OUT.rst --refine 2 \
  --figure compare.png --figure-slice x3:mid
```

The same figure can be generated from an existing coarse/refined pair without
writing a checkpoint:

```sh
refine-restart INPUT.rst REFINED.rst --figure-only \
  --figure compare.png --figure-slice x3:mid
```

See [`docs/refine_restart.md`](docs/refine_restart.md) for the supported
restart layout, refinement behavior, and validation details.

#### Repair checkpoints affected by an earlier version

An earlier `refine-restart` version could leave textual and binary PRNG
metadata out of sync. After TIGRESS++ loaded such a refined checkpoint, a
later native checkpoint write could use rank-dependent header offsets and
produce a malformed restart. Current `refine-restart` output prevents this
failure mode, but already affected files must be repaired before they are
refined or used to restart a simulation.

For one affected checkpoint, use its same-cycle particle dump as an
independent block-boundary check. Run the recovery validation first, then
write a new file:

```sh
repair-restart INPUT.rst SAME_CYCLE.parbin OUTPUT.repaired.rst --dry-run
repair-restart INPUT.rst SAME_CYCLE.parbin OUTPUT.repaired.rst -v
```

`repair-restart` never modifies the input or overwrites an existing output.

To repair every numbered restart in a run directory, first create and fully
validate all repaired candidates without changing the originals:

```sh
run=/path/to/run
repair-restarts-all "$run" --prefix TIGRESS
```

Review `$run/restart_repair_manifest.json`, then replace the canonical files
only after every candidate has validated:

```sh
repair-restarts-all "$run" --prefix TIGRESS --replace
```

During replacement, each original is retained as `*.corrupt.rst` and its
validated repaired copy takes the original `*.rst` name. Add `--include-final`
to process `TIGRESS.final.rst` as well. The batch command automatically matches
same-cycle particle sidecars when available; sidecar-free recovery is more
restrictive and uses the embedded particle records.

Before production use, validate a repaired checkpoint with the native
executable and perform a short restart smoke test. See
[`docs/restart_slices.md`](docs/restart_slices.md#repairing-affected-checkpoints)
for the recovery assumptions and native validation procedure.

### Slice, projection, and movie tools

Install the optional NetCDF and plotting dependencies before using these
commands:

```sh
python -m pip install -e ".[slices]"
```

#### Central slices

Create the central `y=0` and `z=0` NetCDF caches and a raw-array validation
plot from one normal restart:

```sh
tigris-slices TIGRESS.00040.rst --savdir /path/to/analysis
```

For a historical rank-shifted file that has not yet been repaired, provide
its same-cycle particle dump:

```sh
tigris-slices TIGRESS.00039.rst \
  --particle TIGRESS.out3.00169.par0.parbin \
  --savdir /path/to/analysis
```

Generate or resume slices for every numbered restart in one run directory:

```sh
run=/path/to/run
tigris-slices-all "$run" --prefix TIGRESS --savdir "$run" --dry-run
tigris-slices-all "$run" --prefix TIGRESS --savdir "$run"
```

The batch command matches malformed restarts to particle sidecars using cycle,
time, and mesh metadata. It ignores noncanonical names such as
`TIGRESS.00039.repaired.rst`, runs sequentially, skips both caches when they
are newer than the restart, and continues past individual failures. Use
`--start`, `--stop`, `--fail-fast`, or `--plot-validation` when needed.

Render the eight-panel `plot_slices_cr` summary directly from cached NetCDF
slices, without importing pyathena or TIGRESS-CR:

```sh
tigris-plot-slices-all "$run" --prefix TIGRESS --savdir "$run"
```

Figures are written to `$run/cr_slices/<run-name>_NNNN.png`. The command skips
fresh figures, continues past missing cache pairs, and accepts `--start`,
`--stop`, `--figdir`, and `--overwrite`.

#### Combined slices, projections, and figures

Generate both central-slice caches, both projection caches, the eight-panel
slice summary, and the default 13-panel snapshot in one restart read:

```sh
tigris-products-all "$run" --prefix TIGRESS --savdir "$run"
```

Projection caches use the same `phase=(whole,hot,wc)` schema and physical units
as `TIGRESS-CR/python/slc_prj.py`. Snapshot figures are written to
`$run/snapshot/snapshot_NNNNN.png`; their particle overlays come from the exact
particle records embedded in each restart. To redraw snapshots from existing
slice and projection caches, use `tigris-plot-snapshots-all`.

The older `tigris-projections-all` name remains an alias for compatibility.
Product extraction automatically uses MPI when launched with `mpiexec`.
Ranks read disjoint contiguous meshblock ranges, then sum their two-dimensional
projection accumulators and gather central-plane tiles onto rank zero. NetCDF
writing and plotting remain rank-zero-only:

```sh
mpiexec -n 8 tigris-products-all "$run" --prefix TIGRESS --savdir "$run"
```

The combined resumable eight-rank NAS job replaces separate slice and
projection submissions:

```sh
qsub /home1/ckim14/tigris_tools/pbs/generate_all_restart_projections.pbs
```

It writes slice figures under `$run/cr_slices/` and snapshot figures under
`$run/snapshot/`. The older `generate_all_restart_slices.pbs` remains available
when only serial slice products are wanted.

#### Movies

Create both MP4 movies with the original TIGRESS-CR names and 15 fps defaults:

```sh
tigris-make-movies "$run"
```

This uses `ffmpeg` to write `$run/movies/<run-name>_cr_slices.mp4` and
`$run/movies/<run-name>_snapshot.mp4`. Use `--kind slices` or
`--kind snapshot` to create only one movie, and `--dry-run` to inspect the
commands first.

See [`docs/restart_slices.md`](docs/restart_slices.md) for cache formats,
reconstruction assumptions, and detailed command behavior.

## Development

Run the fast test suite:

```sh
python -m pytest -q
```

The tests build small synthetic restart files; CI does not need large binary
fixtures.

## Layout

```
docs/
  refine_restart.md           # description of the refine_restart tool
  superpowers/specs/          # design specs produced during brainstorming
src/tigris_tools/
  refine_restart/             # Python package and CLI implementation
tests/refine_restart/
  test_*.py                   # synthetic restart and transform checks
```

## License

MIT. See [`LICENSE`](LICENSE).
