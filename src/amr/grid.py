"""Grid helpers shared by the simulator, mapper and planner.

Convention: a grid is a 2-D array indexed ``[row, col] == [iy, ix]``; cell
``(iy, ix)`` covers ``[ix*res, (ix+1)*res) x [iy*res, (iy+1)*res)`` in metres,
with the world origin at the lower-left corner of cell ``(0, 0)``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

BoolGrid = NDArray[np.bool_]
FloatGrid = NDArray[np.float64]


def world_to_cell(x: float, y: float, res: float) -> tuple[int, int]:
    """Return ``(iy, ix)`` of the cell containing world point ``(x, y)``."""
    return int(np.floor(y / res)), int(np.floor(x / res))


def cell_to_world(iy: int, ix: int, res: float) -> tuple[float, float]:
    """Return the world coordinates ``(x, y)`` of a cell centre."""
    return (ix + 0.5) * res, (iy + 0.5) * res


@lru_cache(maxsize=32)
def disc_offsets(radius_cells: float) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Integer offsets ``(dy, dx)`` within a disc, plus their Euclidean length."""
    r = int(np.ceil(radius_cells))
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    d = np.hypot(dy, dx)
    keep = d <= radius_cells + 1e-9
    offs = np.stack([dy[keep], dx[keep]], axis=1).astype(np.int64)
    dist = d[keep].astype(np.float64)
    order = np.argsort(dist, kind="stable")
    return offs[order], dist[order]


def shift_or(dst: BoolGrid, src: BoolGrid, dy: int, dx: int) -> None:
    """In-place ``dst |= src`` shifted by ``(dy, dx)`` (no wrap-around)."""
    h, w = src.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    dst[yd, xd] |= src[ys, xs]


def distance_field(occ: BoolGrid, max_cells: float) -> FloatGrid:
    """Euclidean distance (in cells) from each cell to the nearest occupied cell.

    Computed by dilating ``occ`` with the offsets of a disc in order of
    increasing length, so it is exact up to ``max_cells`` and saturates at
    ``max_cells + 1`` beyond. Cost is O(#offsets) vectorised array ops, which
    is a few ms for the ~100x100 grids used here.
    """
    dist = np.full(occ.shape, max_cells + 1.0)
    dist[occ] = 0.0
    if not occ.any():
        return dist
    offs, lens = disc_offsets(max_cells)
    reached = occ.copy()
    i = 1  # offsets[0] is (0, 0)
    n = len(offs)
    while i < n:
        j = i
        while j < n and lens[j] == lens[i]:
            j += 1
        layer = np.zeros_like(occ)
        for dy, dx in offs[i:j]:
            shift_or(layer, occ, int(dy), int(dx))
        new = layer & ~reached
        dist[new] = lens[i]
        reached |= layer
        i = j
    return dist


def dilate(occ: BoolGrid, radius_cells: float) -> BoolGrid:
    """Binary dilation of ``occ`` by a disc."""
    out = occ.copy()
    offs, _ = disc_offsets(radius_cells)
    for dy, dx in offs[1:]:
        shift_or(out, occ, int(dy), int(dx))
    return out
