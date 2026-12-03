"""Edge case 3: the kidnapped robot.

The robot localises against a *known* map (the ground-truth maze) with Monte
Carlo localisation, drives between random goals, and at ``kidnap_at`` seconds is
picked up and put down somewhere else. The odometry does not notice.

* ``mcl`` - standard MCL. All particles are near the old pose, the likelihood
  of the new scans collapses, but normalisation hides that: the filter stays
  confidently wrong forever.
* ``mcl_uniform`` - MCL that always replaces a fixed 5 % of the particles with
  uniformly random ones (the simplest "random particle" heuristic).
* ``augmented`` - Augmented MCL (Thrun et al., *Probabilistic Robotics*,
  table 8.3). Two exponential averages of the mean measurement likelihood,
  ``w_slow`` and ``w_fast``, are tracked; random particles are injected with
  probability ``max(0, 1 - w_fast / w_slow)``. A sudden drop of the short-term
  likelihood below the long-term one (= the map no longer explains the scans)
  triggers global re-localisation; in normal tracking nothing is injected.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from amr.control import PurePursuit
from amr.grid import BoolGrid, distance_field
from amr.lidar import Lidar
from amr.localization import ParticleFilter
from amr.planning import Costmap, Path, plan
from amr.robot import DiffDriveRobot, integrate_unicycle, wrap_angle
from amr.world import World

KidnapMethod = Literal["mcl", "mcl_uniform", "augmented"]
F64 = NDArray[np.float64]


class KnownMapMCL(ParticleFilter):
    """MCL on a fixed map, with optional random-particle injection."""

    def __init__(self, occ: BoolGrid, res: float, n: int, init_pose: F64,
                 method: KidnapMethod = "augmented", rng: np.random.Generator | None = None,
                 alpha_slow: float = 0.01, alpha_fast: float = 0.3,
                 uniform_fraction: float = 0.05, robot_radius: float = 0.2,
                 alphas: tuple[float, float, float, float] = (0.05, 0.2, 0.1, 0.02)) -> None:
        super().__init__(n, init_pose, rng=rng, init_std=(0.05, 0.05, 0.03), n_beams=60,
                         alphas=alphas)
        self.method = method
        self.res = res
        # distance from a cell centre to the nearest obstacle *surface* (half a cell
        # closer than to the obstacle cell centre), so a correct end-point scores ~0
        d = distance_field(occ, self.max_dist / res)
        self.field = np.minimum(np.maximum(d - 0.5, 0.0) * res, self.max_dist)
        free = np.argwhere(distance_field(occ, 3.0)[...] * res > robot_radius)
        self.free_cells = free.astype(np.int64)
        self.alpha_slow, self.alpha_fast = alpha_slow, alpha_fast
        self.uniform_fraction = uniform_fraction
        self.w_slow = 0.0
        self.w_fast = 0.0
        self.injected = 0  # total random particles drawn

    def random_particles(self, k: int) -> F64:
        idx = self.rng.integers(len(self.free_cells), size=k)
        cells = self.free_cells[idx]
        xy = (cells[:, ::-1] + self.rng.random((k, 2))) * self.res
        th = self.rng.uniform(-np.pi, np.pi, k)
        return np.column_stack([xy, th]).astype(np.float64)

    def correct_known(self, ranges: F64, angles: F64, max_range: float,
                      min_motion: float = 0.02) -> None:
        if self._moved < min_motion:
            return
        self._moved = 0.0
        valid = np.nonzero(ranges < max_range - 1e-6)[0]
        if len(valid) < 10:
            return
        sel = valid[np.linspace(0, len(valid) - 1, min(self.n_beams, len(valid))).astype(int)]
        r, a = ranges[sel], angles[sel]
        p = self.particles
        ang = p[:, 2:3] + a[None, :]
        ex = p[:, 0:1] + r[None, :] * np.cos(ang)
        ey = p[:, 1:2] + r[None, :] * np.sin(ang)
        iy = np.floor(ey / self.res).astype(np.int64)
        ix = np.floor(ex / self.res).astype(np.int64)
        h, w = self.field.shape
        inside = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
        d = np.full(ex.shape, self.max_dist)
        d[inside] = self.field[iy[inside], ix[inside]]
        loglik = np.log(np.exp(-0.5 * (d / self.sigma_hit) ** 2) + self.z_rand)
        total = loglik.sum(axis=1)
        # mean per-beam likelihood of each particle -> average over particles
        w_avg = float(np.sum(self.weights * np.exp(loglik.mean(axis=1))))
        logw = np.log(self.weights + 1e-300) + total
        logw -= logw.max()
        wts = np.exp(logw)
        self.weights = wts / wts.sum()
        if self.w_slow == 0.0:
            self.w_slow = self.w_fast = w_avg
        self.w_slow += self.alpha_slow * (w_avg - self.w_slow)
        self.w_fast += self.alpha_fast * (w_avg - self.w_fast)
        if self.method == "augmented":
            p_inject = max(0.0, 1.0 - self.w_fast / self.w_slow)
        elif self.method == "mcl_uniform":
            p_inject = self.uniform_fraction
        else:
            p_inject = 0.0
        if p_inject > 0.0:
            self._resample()
            mask = self.rng.random(self.n) < p_inject
            k = int(mask.sum())
            if k:
                self.particles[mask] = self.random_particles(k)
                self.injected += k
        elif 1.0 / np.sum(self.weights**2) < self.n / 2:
            self._resample()


@dataclass
class KidnapResult:
    seed: int
    method: str
    recovered: bool
    recovery_time: float  # s after the kidnap (nan if never)
    pre_kidnap_rmse: float
    final_error: float
    injected: int
    injected_before_kidnap: int
    wall_time: float
    errors: F64 = field(repr=False, default_factory=lambda: np.zeros(0, dtype=np.float64))
    frames: list[tuple[float, F64, F64, F64]] = field(default_factory=list, repr=False)


def _random_goal(world: World, rng: np.random.Generator, n_cells: int,
                 avoid: F64 | None = None, min_dist: float = 0.0) -> tuple[float, float]:
    cell = world.occ.shape[0] // n_cells * world.res
    while True:
        i, j = rng.integers(n_cells, size=2)
        g = ((j + 0.5) * cell, (i + 0.5) * cell)
        if avoid is None or np.hypot(g[0] - avoid[0], g[1] - avoid[1]) >= min_dist:
            return float(g[0]), float(g[1])


def run_kidnap_episode(world: World, method: KidnapMethod = "augmented",
                       n_particles: int = 1000, kidnap_at: float = 20.0,
                       after: float = 60.0, dt: float = 0.1, n_cells: int = 8,
                       record_every: int = 0, recover_tol: float = 0.5,
                       hold: float = 3.0) -> KidnapResult:
    """Run one kidnapping episode; the robot is steered with its true pose."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(world.seed + 40_000)
    robot = DiffDriveRobot(rng=np.random.default_rng(rng.integers(2**32)))
    lidar = Lidar(rng=np.random.default_rng(rng.integers(2**32)))
    ctrl = PurePursuit(v_max=robot.v_max * 0.85, w_max=robot.w_max * 0.9)
    cm = Costmap.from_occupancy(world.occ, world.res, robot.radius)
    goal_rng = np.random.default_rng(rng.integers(2**32))
    pose = np.array(world.start, dtype=np.float64)
    odom = pose.copy()
    mcl = KnownMapMCL(world.occ, world.res, n_particles, pose, method,
                      rng=np.random.default_rng(rng.integers(2**32)))
    angles = lidar.angles
    path: Path | None = None
    errors: list[float] = []
    frames: list[tuple[float, F64, F64, F64]] = []
    kidnapped = False
    injected_before = 0
    n_steps = int((kidnap_at + after) / dt)
    for k in range(n_steps):
        t = k * dt
        if not kidnapped and t >= kidnap_at:
            g = _random_goal(world, goal_rng, n_cells, avoid=pose, min_dist=3.0)
            pose = np.array([g[0], g[1], goal_rng.uniform(-np.pi, np.pi)])
            path = None
            kidnapped = True
            injected_before = mcl.injected
        if path is None or np.linalg.norm(pose[:2] - path[-1]) < 0.3:
            goal = _random_goal(world, goal_rng, n_cells, avoid=pose, min_dist=2.0)
            path = plan(cm, (float(pose[0]), float(pose[1])), goal)
            ctrl.reset()
        v, w = (0.0, 0.8) if path is None else ctrl.command(pose, path)
        pose, (v_o, w_o) = robot.step(pose, v, w, dt)
        odom_prev = odom.copy()
        odom = integrate_unicycle(odom, v_o, w_o, dt)
        mcl.predict(odom_prev, odom)
        scan = lidar.scan(world.occ, world.res, pose)
        mcl.correct_known(scan, angles, lidar.max_range)
        est = mcl.estimate()
        err = float(np.hypot(*(est[:2] - pose[:2])))
        if abs(wrap_angle(float(est[2] - pose[2]))) > 0.3:
            err = max(err, recover_tol + 1.0)  # wrong heading counts as not localised
        errors.append(err)
        if record_every and k % record_every == 0:
            frames.append((t, pose.copy(), est.copy(), mcl.particles[::4].copy()))
    e = np.asarray(errors, dtype=np.float64)
    k0 = int(kidnap_at / dt)
    hold_n = int(hold / dt)
    rec = np.nan
    good = e < recover_tol
    for i in range(k0, len(e) - hold_n):
        if good[i : i + hold_n].all():
            rec = (i - k0) * dt
            break
    return KidnapResult(seed=world.seed, method=method, recovered=bool(np.isfinite(rec)),
                        recovery_time=float(rec),
                        pre_kidnap_rmse=float(np.sqrt(np.mean(np.minimum(e[:k0], 5.0) ** 2))),
                        final_error=float(e[-1]), injected=mcl.injected,
                        injected_before_kidnap=injected_before,
                        wall_time=time.perf_counter() - t0, errors=e, frames=frames)
