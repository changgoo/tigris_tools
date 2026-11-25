"""Mesh-wide totals used to verify that a conversion conserved the restart contents."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from . import layout
from .merge import UserDataLayout, axis_ghosts

CELL_FIELDS = ("hydro", "cr", "scalars")
DEFAULT_TOTALS_RTOL = 1e-12
# User MeshBlock reals at or above this magnitude are min/max sentinels, not running sums.
SENTINEL_ABS = 1e300


class RestartTotals:
    """Accumulate active-cell sums, particle count and mass, and user MeshBlock data sums.

    Per-block partial sums are kept and added with :func:`math.fsum`, so the totals do not
    depend on the block order and differ between two decompositions only by the round-off of
    the per-block sums.
    """

    def __init__(self) -> None:
        self._cells: dict[str, list[np.ndarray]] = {}
        self._cells_abs: dict[str, list[np.ndarray]] = {}
        self.npar = 0
        self._mass: list[float] = []
        self._mass_abs: list[float] = []
        self._user: list[list[np.ndarray]] = []
        self._user_kinds: list[str] = []

    def add_payload(
        self,
        payload: Mapping[str, object],
        block_size: tuple[int, int, int],
        user_layout: UserDataLayout | None = None,
    ) -> None:
        for name in CELL_FIELDS:
            array = payload.get(name)
            if array is None:
                continue
            active = active_cells(array, block_size)
            self._cells.setdefault(name, []).append(active.sum(axis=(-3, -2, -1)))
            self._cells_abs.setdefault(name, []).append(np.abs(active).sum(axis=(-3, -2, -1)))
        particles = payload.get("particles")
        if particles is not None:
            npar, _idmax, _ints, reals = particles
            self.npar += int(npar)
            if npar and reals.shape[0]:
                self._mass.append(float(reals[0].sum()))
                self._mass_abs.append(float(np.abs(reals[0]).sum()))
        tail = payload.get("tail")
        if user_layout and tail:
            offset = 0
            for index, (kind, size) in enumerate(user_layout):
                dtype = layout.INT_DTYPE if kind == "int" else layout.REAL_DTYPE
                count = size // dtype.itemsize
                values = np.frombuffer(tail, dtype=dtype, count=count, offset=offset)
                if index == len(self._user):
                    self._user.append([])
                    self._user_kinds.append(kind)
                self._user[index].append(
                    values.astype(np.int64 if kind == "int" else np.float64)
                )
                offset += size

    def cell_totals(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            name: (_fsum_stack(parts), _fsum_stack(self._cells_abs[name]))
            for name, parts in self._cells.items()
        }

    def particle_mass(self) -> tuple[float, float]:
        return math.fsum(self._mass), math.fsum(self._mass_abs)

    def user_totals(self) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
        """Return ``(kind, total, abs_total, additive)`` for each user MeshBlock array.

        Real entries whose per-block values are not finite or reach :data:`SENTINEL_ABS`
        (for example the ``DBL_MAX`` start value of a per-block minimum) are marked
        non-additive; their totals are NaN and are not compared.
        """
        totals = []
        for kind, parts in zip(self._user_kinds, self._user):
            stacked = np.stack(parts)
            if kind == "int":
                total = np.sum(stacked, axis=0, dtype=np.int64)
                totals.append((kind, total, np.abs(stacked).sum(axis=0), np.ones(total.shape, bool)))
                continue
            additive = np.all(np.isfinite(stacked) & (np.abs(stacked) < SENTINEL_ABS), axis=0)
            total = np.full(stacked.shape[1:], np.nan)
            abs_total = np.full(stacked.shape[1:], np.nan)
            for element in np.flatnonzero(additive):
                total[element] = math.fsum(stacked[:, element])
                abs_total[element] = math.fsum(np.abs(stacked[:, element]))
            totals.append((kind, total, abs_total, additive))
        return totals


def active_cells(array: np.ndarray, block_size: tuple[int, int, int]) -> np.ndarray:
    index: list[object] = [Ellipsis]
    for axis in (2, 1, 0):
        g = axis_ghosts(axis, block_size[axis])
        index.append(slice(g, g + block_size[axis]))
    return array[tuple(index)]


def compare_totals(
    expected: RestartTotals,
    actual: RestartTotals,
    *,
    cell_scale: float = 1.0,
    rtol: float = DEFAULT_TOTALS_RTOL,
) -> tuple[list[str], float]:
    """Return mismatch descriptions and the largest relative difference seen.

    Cell totals of ``actual`` are compared with ``cell_scale`` times those of ``expected``
    (``cell_scale`` is the ratio of output to input cells per unit volume).  Differences are
    measured against the sum of absolute values so that near-cancelling totals such as
    momenta are judged on the round-off they can actually carry.
    """
    problems: list[str] = []
    worst = 0.0
    expected_cells = expected.cell_totals()
    actual_cells = actual.cell_totals()
    if set(expected_cells) != set(actual_cells):
        problems.append(
            f"cell fields {sorted(actual_cells)} differ from input {sorted(expected_cells)}"
        )
    for name in sorted(set(expected_cells) & set(actual_cells)):
        exp_sum, exp_abs = expected_cells[name]
        act_sum, _act_abs = actual_cells[name]
        if exp_sum.shape != act_sum.shape:
            problems.append(f"{name} has shape {act_sum.shape}, input {exp_sum.shape}")
            continue
        for var in np.ndindex(exp_sum.shape):
            want = cell_scale * float(exp_sum[var])
            scale = cell_scale * float(exp_abs[var])
            rel, ok = _relative(float(act_sum[var]), want, scale, rtol)
            worst = max(worst, rel)
            if not ok:
                problems.append(
                    f"{name}{list(var)} total {float(act_sum[var])!r} != {want!r} (rel {rel:.2e})"
                )
    if actual.npar != expected.npar:
        problems.append(f"particle count {actual.npar} != {expected.npar}")
    exp_mass, exp_mass_abs = expected.particle_mass()
    act_mass, _ = actual.particle_mass()
    rel, ok = _relative(act_mass, exp_mass, exp_mass_abs, rtol)
    worst = max(worst, rel)
    if not ok:
        problems.append(f"particle mass {act_mass!r} != {exp_mass!r} (rel {rel:.2e})")
    exp_user = expected.user_totals()
    act_user = actual.user_totals()
    if len(exp_user) != len(act_user):
        problems.append(f"{len(act_user)} user MeshBlock arrays, input has {len(exp_user)}")
    for index, (want, got) in enumerate(zip(exp_user, act_user)):
        kind, want_total, want_abs, additive = want
        got_total = got[1]
        if want_total.shape != got_total.shape:
            problems.append(f"user MeshBlock {kind} array {index} changed shape")
        elif kind == "int":
            if not np.array_equal(want_total, got_total):
                problems.append(
                    f"user MeshBlock int array {index} totals {got_total} != {want_total}"
                )
        else:
            for element in np.flatnonzero(additive):
                g = float(got_total[element])
                w = float(want_total[element])
                rel, ok = _relative(g, w, float(want_abs[element]), rtol)
                worst = max(worst, rel)
                if not ok:
                    problems.append(
                        f"user MeshBlock real array {index}[{element}] total {g!r} != {w!r}"
                    )
    return problems, worst


def _relative(actual: float, expected: float, scale: float, rtol: float) -> tuple[float, bool]:
    diff = abs(actual - expected)
    if diff == 0.0:
        return 0.0, True
    rel = diff / scale if scale > 0.0 else math.inf
    return rel, rel <= rtol


def _fsum_stack(parts: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack([np.asarray(part, dtype=np.float64) for part in parts])
    flat = stacked.reshape(stacked.shape[0], -1)
    totals = np.array([math.fsum(flat[:, i]) for i in range(flat.shape[1])], dtype=np.float64)
    return totals.reshape(stacked.shape[1:])
