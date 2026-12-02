"""Monte-Carlo (particle-filter) localisation against the map being built."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from amr.grid import distance_field
from amr.mapping import OccupancyGridMap


class ParticleFilter:
    """Particle filter with the odometry motion model and a likelihood-field sensor model.

    * **Predict** - the odometry increment between two time steps is decomposed
      into ``(rot1, trans, rot2)`` and each particle applies a noisy copy:
      ``rot1' = rot1 + N(0, a1|rot1| + a2 trans)``, etc. (Thrun et al.,
      *Probabilistic Robotics*, table 5.6).
    * **Correct** - for a subset of beams, the end-point is projected from each
      particle; with ``d`` the distance from that end-point to the nearest
      occupied map cell, ``p(z|x) = prod_k (z_hit N(d_k; 0, sigma) + z_rand)``.
    * **Resample** - low-variance resampling when ``N_eff = 1 / sum w^2`` drops
      below half the particle count.
    """

    def __init__(self, n: int, init_pose: NDArray[np.float64],
                 rng: np.random.Generator | None = None,
                 init_std: tuple[float, float, float] = (0.03, 0.03, 0.02),
                 alphas: tuple[float, float, float, float] = (0.05, 0.01, 0.05, 0.01),
                 sigma_hit: float = 0.08, z_rand: float = 0.05, n_beams: int = 45,
                 max_dist: float = 0.5) -> None:
        self.rng = rng or np.random.default_rng(0)
        self.n = n
        self.particles = init_pose[None, :] + self.rng.standard_normal((n, 3)) * np.array(init_std)
        self.weights = np.full(n, 1.0 / n)
        self.alphas = alphas
        self.sigma_hit = sigma_hit
        self.z_rand = z_rand
        self.n_beams = n_beams
        self.max_dist = max_dist
        self._moved = 0.0

    def predict(self, odom_prev: NDArray[np.float64], odom_now: NDArray[np.float64]) -> None:
        dx, dy = odom_now[0] - odom_prev[0], odom_now[1] - odom_prev[1]
        trans = float(np.hypot(dx, dy))
        dth = _wrap(odom_now[2] - odom_prev[2])
        rot1 = _wrap(np.arctan2(dy, dx) - odom_prev[2]) if trans > 1e-4 else 0.0
        if abs(rot1) > np.pi / 2:  # driving backwards
            rot1 = _wrap(rot1 - np.pi)
            trans = -trans
        rot2 = _wrap(dth - rot1)
        a1, a2, a3, a4 = self.alphas
        n = self.n
        r1 = rot1 + self.rng.standard_normal(n) * (a1 * abs(rot1) + a2 * abs(trans))
        tr = trans + self.rng.standard_normal(n) * (a3 * abs(trans) + a4 * (abs(rot1) + abs(rot2)))
        r2 = rot2 + self.rng.standard_normal(n) * (a1 * abs(rot2) + a2 * abs(trans))
        p = self.particles
        p[:, 0] += tr * np.cos(p[:, 2] + r1)
        p[:, 1] += tr * np.sin(p[:, 2] + r1)
        p[:, 2] = _wrap(p[:, 2] + r1 + r2)
        self._moved += abs(trans) + 0.2 * abs(dth)

    def correct(self, ranges: NDArray[np.float64], angles: NDArray[np.float64],
                max_range: float, gmap: OccupancyGridMap, min_motion: float = 0.02) -> None:
        if self._moved < min_motion:
            return
        self._moved = 0.0
        occ = gmap.occupied
        if occ.sum() < 20:
            return
        res = gmap.res
        dist = distance_field(occ, self.max_dist / res) * res
        dist = np.minimum(dist, self.max_dist)
        valid = np.nonzero(ranges < max_range - 1e-6)[0]
        if len(valid) < 10:
            return
        sel = valid[np.linspace(0, len(valid) - 1, min(self.n_beams, len(valid))).astype(int)]
        r, a = ranges[sel], angles[sel]
        p = self.particles
        ang = p[:, 2:3] + a[None, :]
        ex = p[:, 0:1] + r[None, :] * np.cos(ang)
        ey = p[:, 1:2] + r[None, :] * np.sin(ang)
        iy = np.floor(ey / res).astype(np.int64)
        ix = np.floor(ex / res).astype(np.int64)
        h, w = occ.shape
        inside = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        d = np.full(ex.shape, self.max_dist)
        d[inside] = dist[iy[inside], ix[inside]]
        # beams that land in never-observed space carry no information
        known = np.zeros(ex.shape, dtype=bool)
        known[inside] = gmap.known[iy[inside], ix[inside]]
        lik = np.log(np.exp(-0.5 * (d / self.sigma_hit) ** 2) + self.z_rand)
        lik = np.where(known | (d < self.max_dist), lik, np.log(self.z_rand + 1e-3))
        logw = np.log(self.weights + 1e-300) + lik.sum(axis=1)
        logw -= logw.max()
        w_ = np.exp(logw)
        self.weights = w_ / w_.sum()
        if 1.0 / np.sum(self.weights**2) < self.n / 2:
            self._resample()

    def _resample(self) -> None:
        n = self.n
        positions = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.weights), positions)
        idx = np.minimum(idx, n - 1)
        self.particles = self.particles[idx].copy()
        self.weights = np.full(n, 1.0 / n)

    def estimate(self) -> NDArray[np.float64]:
        w = self.weights
        p = self.particles
        th = np.arctan2(np.sum(w * np.sin(p[:, 2])), np.sum(w * np.cos(p[:, 2])))
        return np.array([np.sum(w * p[:, 0]), np.sum(w * p[:, 1]), th])


def _wrap(a):  # type: ignore[no-untyped-def]
    return (a + np.pi) % (2 * np.pi) - np.pi
