"""Simulated 2-D lidar using vectorised exact grid traversal (ray casting)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from amr.grid import BoolGrid


@dataclass
class Lidar:
    n_beams: int = 180
    max_range: float = 4.0
    range_std: float = 0.02  # Gaussian range noise [m]
    dropout_prob: float = 0.01  # probability a beam returns no echo (max range)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(1))

    @property
    def angles(self) -> NDArray[np.float64]:
        """Beam angles in the robot frame."""
        return np.linspace(-np.pi, np.pi, self.n_beams, endpoint=False, dtype=np.float64)

    def cast(self, occ: BoolGrid, res: float, pose: NDArray[np.float64]) -> NDArray[np.float64]:
        """Exact (noise-free) ranges by grid traversal; ``max_range`` if nothing is hit.

        Amanatides & Woo voxel traversal, vectorised over beams: every beam
        steps to whichever cell boundary (vertical or horizontal) it reaches
        first, so no cell the ray touches - even a corner - can be skipped,
        and the hit distance is the exact entry distance into the first
        occupied cell.
        """
        x, y, th = pose
        a = self.angles + th
        c, s = np.cos(a), np.sin(a)
        n = len(a)
        h, w = occ.shape
        ix = np.full(n, int(np.floor(x / res)))
        iy = np.full(n, int(np.floor(y / res)))
        step_x = np.where(c >= 0, 1, -1)
        step_y = np.where(s >= 0, 1, -1)
        with np.errstate(divide="ignore"):
            inv_c = np.where(np.abs(c) > 1e-12, 1.0 / np.abs(c), np.inf)
            inv_s = np.where(np.abs(s) > 1e-12, 1.0 / np.abs(s), np.inf)
        next_bx = (ix + (step_x > 0)) * res
        next_by = (iy + (step_y > 0)) * res
        with np.errstate(invalid="ignore"):
            t_max_x = np.where(np.isinf(inv_c), np.inf, np.abs(next_bx - x) * inv_c)
            t_max_y = np.where(np.isinf(inv_s), np.inf, np.abs(next_by - y) * inv_s)
        t_dx, t_dy = res * inv_c, res * inv_s
        ranges = np.full(n, self.max_range)
        active = np.ones(n, dtype=bool)
        padded = np.pad(occ, 1, constant_values=True)  # outside the map counts as a hit
        for _ in range(2 * int(np.ceil(self.max_range / res)) + 4):
            go_x = t_max_x < t_max_y
            t = np.minimum(t_max_x, t_max_y)
            ix += np.where(go_x, step_x, 0)
            iy += np.where(go_x, 0, step_y)
            t_max_x += np.where(go_x, t_dx, 0.0)
            t_max_y += np.where(go_x, 0.0, t_dy)
            hit = active & padded[np.clip(iy + 1, 0, h + 1), np.clip(ix + 1, 0, w + 1)] \
                & (t < self.max_range)
            ranges[hit] = t[hit]
            active &= ~hit & (t < self.max_range)
            if not active.any():
                break
        return ranges

    def scan(self, occ: BoolGrid, res: float, pose: NDArray[np.float64]) -> NDArray[np.float64]:
        """Noisy scan: Gaussian range noise plus random dropouts."""
        r = self.cast(occ, res, pose)
        no_echo = r >= self.max_range
        r = r + self.range_std * self.rng.standard_normal(r.shape)
        r = np.clip(r, 0.0, self.max_range - 1e-3)  # a real echo never reads as 'max range'
        r[no_echo | (self.rng.random(r.shape) < self.dropout_prob)] = self.max_range
        return r
