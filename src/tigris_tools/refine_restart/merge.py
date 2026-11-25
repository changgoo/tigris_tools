"""Assemble one output MeshBlock from a box of neighbouring input MeshBlocks.

Children are keyed by their offset ``(cx, cy, cz)`` inside the box; ``counts`` is the box
shape ``(m1, m2, m3)`` and ``block_size`` the active-cell size of one child.  Arrays use the
restart storage order: the last three dimensions are ``(ncells3, ncells2, ncells1)`` with
ghost zones included.
"""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import numpy as np

from . import layout

Child = Tuple[int, int, int]
UserDataLayout = Tuple[Tuple[str, int], ...]

# Relative tolerance for faces shared by two input blocks, measured against the largest
# |B| on that shared face plane.  TIGRESS++ updates each copy of a shared face separately,
# so the copies may differ by accumulated round-off (about 1e-15 in production restarts).
DEFAULT_FACE_RTOL = 1e-10


class SharedFaceMismatch(ValueError):
    """Two input blocks disagree on a face they share by more than round-off."""


def axis_ghosts(axis: int, nx: int) -> int:
    """Ghost width along mesh axis ``axis`` (0 = x1) for a block with ``nx`` active cells."""
    if axis == 0 or nx > 1:
        return layout.NGHOST
    return 0


def child_offsets(counts: tuple[int, int, int]) -> list[Child]:
    """Children of a box in restart order (x1 fastest)."""
    return [
        (cx, cy, cz)
        for cz in range(counts[2])
        for cy in range(counts[1])
        for cx in range(counts[0])
    ]


def cell_axis_ranges(c: int, m: int, n: int, g: int) -> tuple[int, int, int, int]:
    """Merged-array range ``[lo, hi)`` that child ``c`` of ``m`` fills, and its source range.

    Interior children give only their active cells; the first and last child also give the
    ghost zones on the outer side of the merged block.
    """
    lo = 0 if c == 0 else g + c * n
    hi = g + (c + 1) * n if c < m - 1 else m * n + 2 * g
    return lo, hi, lo - c * n, hi - c * n


def face_axis_ranges(c: int, m: int, n: int, g: int) -> tuple[int, int, int, int]:
    """Like :func:`cell_axis_ranges` along a face array's normal axis.

    The face between children ``c`` and ``c + 1`` is taken from child ``c + 1``.
    """
    lo = 0 if c == 0 else g + c * n
    hi = g + (c + 1) * n if c < m - 1 else m * n + 2 * g + 1
    return lo, hi, lo - c * n, hi - c * n


def merged_block_size(
    counts: tuple[int, int, int], block_size: tuple[int, int, int]
) -> tuple[int, int, int]:
    return tuple(m * n for m, n in zip(counts, block_size))  # type: ignore[return-value]


def merge_cell_centered(
    children: Mapping[Child, np.ndarray],
    counts: tuple[int, int, int],
    block_size: tuple[int, int, int],
) -> np.ndarray:
    """Merge ghost-inclusive cell-centred arrays (any leading dimensions)."""
    _check_children(children, counts)
    expected = layout.ghost_cell_shape(block_size)
    sample = children[(0, 0, 0)]
    out_shape = sample.shape[:-3] + layout.ghost_cell_shape(merged_block_size(counts, block_size))
    out = np.empty(out_shape, dtype=sample.dtype)
    for child, array in children.items():
        if array.shape != sample.shape[:-3] + expected:
            raise ValueError(f"child {child} cell array shape {array.shape} != {expected}")
        dst: list[object] = [Ellipsis]
        src: list[object] = [Ellipsis]
        for axis in (2, 1, 0):
            g = axis_ghosts(axis, block_size[axis])
            d0, d1, s0, s1 = cell_axis_ranges(child[axis], counts[axis], block_size[axis], g)
            dst.append(slice(d0, d1))
            src.append(slice(s0, s1))
        out[tuple(dst)] = array[tuple(src)]
    return out


def merge_face_centered(
    children: Mapping[Child, np.ndarray],
    counts: tuple[int, int, int],
    block_size: tuple[int, int, int],
    axis: int,
    *,
    check: SharedFaceCheck | None = None,
    labels: Mapping[Child, str] | None = None,
) -> np.ndarray:
    """Merge face-centred arrays whose normal is mesh axis ``axis`` (0 = x1f)."""
    _check_children(children, counts)
    expected = layout.face_shapes(block_size)[axis]
    out = np.empty(
        layout.face_shapes(merged_block_size(counts, block_size))[axis],
        dtype=children[(0, 0, 0)].dtype,
    )
    for child, array in children.items():
        if array.shape != expected:
            raise ValueError(f"child {child} x{axis + 1}f shape {array.shape} != {expected}")
        dst = []
        src = []
        for ax in (2, 1, 0):
            g = axis_ghosts(ax, block_size[ax])
            ranges = face_axis_ranges if ax == axis else cell_axis_ranges
            d0, d1, s0, s1 = ranges(child[ax], counts[ax], block_size[ax], g)
            dst.append(slice(d0, d1))
            src.append(slice(s0, s1))
        out[tuple(dst)] = array[tuple(src)]
    if check is not None:
        check.compare(children, counts, block_size, axis, labels or {})
    return out


class SharedFaceCheck:
    """Compare the two stored copies of every face shared by neighbouring children."""

    def __init__(self, rtol: float = DEFAULT_FACE_RTOL) -> None:
        if not rtol >= 0.0:
            raise ValueError(f"shared-face tolerance must be non-negative; got {rtol!r}")
        self.rtol = rtol
        self.faces = 0
        self.differing = 0
        self.max_rel = 0.0
        self.worst = ""

    def compare(
        self,
        children: Mapping[Child, np.ndarray],
        counts: tuple[int, int, int],
        block_size: tuple[int, int, int],
        axis: int,
        labels: Mapping[Child, str],
    ) -> None:
        if counts[axis] < 2:
            return
        lo_index: list[object] = []
        hi_index: list[object] = []
        for ax in (2, 1, 0):
            g = axis_ghosts(ax, block_size[ax])
            if ax == axis:
                lo_index.append(g + block_size[ax])
                hi_index.append(g)
            else:
                lo_index.append(slice(g, g + block_size[ax]))
                hi_index.append(slice(g, g + block_size[ax]))
        for lo_child, lo_array in children.items():
            if lo_child[axis] == counts[axis] - 1:
                continue
            hi_child = list(lo_child)
            hi_child[axis] += 1
            hi_child = tuple(hi_child)
            a = lo_array[tuple(lo_index)]
            b = children[hi_child][tuple(hi_index)]
            self.faces += a.size
            diff = np.abs(a - b)
            ndiff = int(np.count_nonzero(diff))
            if ndiff == 0 and np.all(np.isfinite(diff)):
                continue
            scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            rel = float(np.max(diff)) / scale if scale > 0.0 else float("inf")
            where = (
                f"x{axis + 1}f between {labels.get(lo_child, lo_child)} and "
                f"{labels.get(hi_child, hi_child)}"
            )
            if not rel <= self.rtol:
                raise SharedFaceMismatch(
                    f"shared {where} differ: {ndiff} of {a.size} faces, max |dB|/max|B| = "
                    f"{rel:.3e} exceeds the shared-face tolerance {self.rtol:.1e}"
                )
            self.differing += ndiff
            if rel > self.max_rel:
                self.max_rel = rel
                self.worst = where

    def summary(self) -> str:
        if self.differing == 0:
            return f"shared faces: {self.faces} compared, all bitwise identical"
        return (
            f"shared faces: {self.differing} of {self.faces} differ between the two input "
            f"blocks by round-off (max |dB|/max|B| = {self.max_rel:.3e} at {self.worst}, "
            f"tolerance {self.rtol:.1e}); kept the copy of the upper block"
        )


def merge_particles(tables: Sequence[tuple[int, int, np.ndarray, np.ndarray]]):
    """Concatenate particle tables; ``idmax`` is the per-container maximum ID."""
    npar = sum(int(table[0]) for table in tables)
    idmax = max(int(table[1]) for table in tables)
    ints = np.concatenate([table[2] for table in tables], axis=1)
    reals = np.concatenate([table[3] for table in tables], axis=1)
    if ints.shape[1] != npar or reals.shape[1] != npar:
        raise ValueError(f"merged particle arrays hold {ints.shape[1]} entries, expected {npar}")
    return npar, idmax, ints, reals


def merge_user_meshblock_data(
    tails: Sequence[bytes],
    data_layout: UserDataLayout | None,
) -> bytes:
    """Sum user MeshBlock data element-wise so mesh-wide totals are kept."""
    nbytes = len(tails[0])
    if any(len(tail) != nbytes for tail in tails):
        raise ValueError("children carry user MeshBlock data of different sizes")
    if nbytes == 0:
        return b""
    if data_layout is None:
        raise ValueError(
            "cannot merge user MeshBlock data: the <restart> block does not describe the "
            "int/real user MeshBlock arrays"
        )
    chunks = []
    offset = 0
    for kind, size in data_layout:
        dtype = layout.INT_DTYPE if kind == "int" else layout.REAL_DTYPE
        count = size // dtype.itemsize
        arrays = [np.frombuffer(tail, dtype=dtype, count=count, offset=offset) for tail in tails]
        if kind == "int":
            total = np.zeros(count, dtype=np.int64)
            for array in arrays:
                total += array
            info = np.iinfo(layout.INT_DTYPE)
            if total.size and (total.min() < info.min or total.max() > info.max):
                raise ValueError("summed integer user MeshBlock data overflow int32")
            chunks.append(total.astype(layout.INT_DTYPE).tobytes())
        else:
            # Min/max entries start from +-DBL_MAX and may sum to +-inf; TIGRESS++ recomputes
            # them every cycle before they are used.
            total = np.zeros(count, dtype=layout.REAL_DTYPE)
            with np.errstate(over="ignore", invalid="ignore"):
                for array in arrays:
                    total += array
            chunks.append(total.tobytes())
        offset += size
    if offset != nbytes:
        raise ValueError(f"user MeshBlock layout covers {offset} of {nbytes} bytes")
    return b"".join(chunks)


def _check_children(children: Mapping[Child, object], counts: tuple[int, int, int]) -> None:
    expected = set(child_offsets(counts))
    if set(children) != expected:
        raise ValueError(f"merge needs children {sorted(expected)}, got {sorted(children)}")
