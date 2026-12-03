"""Log-odds occupancy-grid mapping from 2-D lidar scans."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from amr.grid import BoolGrid, FloatGrid


@dataclass
class OccupancyGridMap:
    """Occupancy grid storing log-odds ``l = log(p / (1 - p))`` per cell.

    Each beam is treated with the classic inverse sensor model: cells the beam
    passes through are evidence for *free* (``l_free < 0``); the cell containing
    the beam end-point is evidence for *occupied* (``l_occ > 0``) unless the beam
    returned max range. Because the log-odds update is additive, the posterior
    under the static-world / independent-cell assumption is just a running sum,
    clamped to keep the map able to change its mind.
    """

    shape: tuple[int, int]
    res: float
    l_occ: float = 0.9
    l_free: float = -0.4
    l_min: float = -4.0
    l_max: float = 4.0
    occ_threshold: float = 0.6  # log-odds above which a cell counts as occupied
    free_threshold: float = -0.6
    hit_offset: float = 0.3  # in cells
    logodds: FloatGrid = field(init=False)

    def __post_init__(self) -> None:
        self.logodds = np.zeros(self.shape, dtype=np.float64)

    @property
    def prob(self) -> FloatGrid:
        return 1.0 - 1.0 / (1.0 + np.exp(self.logodds))

    @property
    def occupied(self) -> BoolGrid:
        return self.logodds > self.occ_threshold

    @property
    def free(self) -> BoolGrid:
        return self.logodds < self.free_threshold

    @property
    def known(self) -> BoolGrid:
        return self.occupied | self.free

    def update(self, pose: NDArray[np.float64], angles: NDArray[np.float64],
               ranges: NDArray[np.float64], max_range: float) -> None:
        """Integrate one scan taken from ``pose`` (x, y, theta)."""
        free_idx, occ_idx = self.beam_cells(pose, angles, ranges, max_range)
        flat = self.logodds.reshape(-1)
        flat[free_idx] += self.l_free
        flat[occ_idx] += self.l_occ
        np.clip(self.logodds, self.l_min, self.l_max, out=self.logodds)

    def beam_cells(self, pose: NDArray[np.float64], angles: NDArray[np.float64],
                   ranges: NDArray[np.float64], max_range: float
                   ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Flat indices of the cells a scan observes as free and as occupied."""
        x, y, th = pose
        h, w = self.shape
        a = angles + th
        c, s = np.cos(a), np.sin(a)
        step = 0.5 * self.res
        ts = np.arange(0.0, max_range, step)
        # free space: samples strictly before the end-point cell
        mask = ts[None, :] < (ranges[:, None] - 0.5 * self.res)
        fx = (x + c[:, None] * ts[None, :])[mask]
        fy = (y + s[:, None] * ts[None, :])[mask]
        fi = np.floor(fy / self.res).astype(np.int64)
        fj = np.floor(fx / self.res).astype(np.int64)
        ok = (fi >= 0) & (fi < h) & (fj >= 0) & (fj < w)
        free_idx = np.unique(fi[ok] * w + fj[ok])
        # occupied: end-points of beams that actually hit something
        hit = ranges < max_range - 1e-6
        # push the end-point half a cell "into" the obstacle: walls are thin, and
        # range noise would otherwise put ~half of the hits in the free cell in front
        rr = ranges[hit] + self.hit_offset * self.res
        ox = x + c[hit] * rr
        oy = y + s[hit] * rr
        oi = np.floor(oy / self.res).astype(np.int64)
        oj = np.floor(ox / self.res).astype(np.int64)
        ok = (oi >= 0) & (oi < h) & (oj >= 0) & (oj < w)
        occ_idx = np.unique(oi[ok] * w + oj[ok])
        free_idx = np.setdiff1d(free_idx, occ_idx, assume_unique=True)
        return free_idx.astype(np.int64), occ_idx.astype(np.int64)
