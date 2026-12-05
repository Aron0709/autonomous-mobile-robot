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
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from amr.control import PurePursuit
from amr.grid import BoolGrid, distance_field
from amr.lidar import Lidar
from amr.localization import ParticleFilter
from amr.planning import Costmap, Path, plan
from amr.robot import DiffDriveRobot, integrate_unicycle, wrap_angle
from amr.world import World

KidnapMethod = Literal["mcl", "mcl_uniform", "augmented", "multi_hypothesis"]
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

    def beam_loglik(self, ranges: F64, angles: F64, max_range: float) -> F64 | None:
        """Per-particle, per-beam log-likelihood ``(n, beams)`` (None if too few echoes)."""
        valid = np.nonzero(ranges < max_range - 1e-6)[0]
        if len(valid) < 10:
            return None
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
        return np.asarray(np.log(np.exp(-0.5 * (d / self.sigma_hit) ** 2) + self.z_rand),
                          dtype=np.float64)

    def _weigh(self, loglik: F64) -> float:
        """Bayes update of the weights; returns the weighted mean per-beam likelihood."""
        # mean per-beam likelihood of each particle -> average over particles
        w_avg = float(np.sum(self.weights * np.exp(loglik.mean(axis=1))))
        logw = np.log(self.weights + 1e-300) + loglik.sum(axis=1)
        logw -= logw.max()
        wts = np.exp(logw)
        self.weights = wts / wts.sum()
        return w_avg

    def _inject(self, p_inject: float) -> None:
        self._resample()
        mask = self.rng.random(self.n) < p_inject
        k = int(mask.sum())
        if k:
            self.particles[mask] = self.random_particles(k)
            self.injected += k

    def correct_known(self, ranges: F64, angles: F64, max_range: float,
                      min_motion: float = 0.02) -> None:
        if self._moved < min_motion:
            return
        self._moved = 0.0
        loglik = self.beam_loglik(ranges, angles, max_range)
        if loglik is None:
            return
        w_avg = self._weigh(loglik)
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
            self._inject(p_inject)
        elif 1.0 / np.sum(self.weights**2) < self.n / 2:
            self._resample()

    def converged_mass(self, est: F64, radius: float = 0.5) -> float:
        """Particle weight within ``radius`` of ``est`` (how sure the filter claims to be)."""
        d = np.hypot(self.particles[:, 0] - est[0], self.particles[:, 1] - est[1])
        dth = np.abs(wrap_vec(self.particles[:, 2] - est[2]))
        return float(np.sum(self.weights[(d < radius) & (dth < 0.3)]))


def wrap_vec(a: F64) -> F64:
    return np.asarray((a + np.pi) % (2 * np.pi) - np.pi, dtype=np.float64)


def cluster_particles(particles: F64, weights: F64, cell: float = 0.5, radius: float = 0.6,
                      max_clusters: int = 6) -> list[tuple[float, F64]]:
    """Greedy mode finding: ``[(mass, mean pose), ...]`` sorted by mass.

    The heaviest ``cell`` x ``cell`` x 45 deg bin seeds a cluster; every particle within
    ``radius`` and 0.5 rad of the seed's weighted mean joins it; repeat on the rest.
    """
    out: list[tuple[float, F64]] = []
    left = np.ones(len(particles), dtype=bool)
    tb = np.floor((particles[:, 2] + np.pi) / (np.pi / 4)).astype(np.int64) % 8
    key = (np.floor(particles[:, 0] / cell).astype(np.int64) * 100_000
           + np.floor(particles[:, 1] / cell).astype(np.int64) * 10 + tb)
    for _ in range(max_clusters):
        idx = np.nonzero(left)[0]
        if len(idx) == 0:
            break
        uniq, inv = np.unique(key[idx], return_inverse=True)
        mass = np.bincount(inv, weights=weights[idx], minlength=len(uniq))
        seed_idx = idx[inv == int(np.argmax(mass))]
        mean = _mean_pose(particles[seed_idx], weights[seed_idx])
        d = np.hypot(particles[:, 0] - mean[0], particles[:, 1] - mean[1])
        dth = np.abs(wrap_vec(particles[:, 2] - mean[2]))
        member = left & (d < radius) & (dth < 0.5)
        if not member.any():
            member = np.zeros_like(left)
            member[seed_idx] = True
        m = float(weights[member].sum())
        out.append((m, _mean_pose(particles[member], weights[member])))
        left &= ~member
    out.sort(key=lambda c: -c[0])
    return out


def _mean_pose(p: F64, w: F64) -> F64:
    ws = float(w.sum())
    w = w / ws if ws > 0 else np.full(len(p), 1.0 / len(p))
    th = np.arctan2(np.sum(w * np.sin(p[:, 2])), np.sum(w * np.cos(p[:, 2])))
    return np.array([float(np.sum(w * p[:, 0])), float(np.sum(w * p[:, 1])), float(th)])


class MultiHypothesisMCL(KnownMapMCL):
    """Augmented MCL that does not commit to a relocalisation until it is unambiguous.

    Tracking is identical to augmented MCL. When the short-term likelihood falls below
    ``detect_ratio`` x the long-term one, the filter enters *relocalisation* mode:

    1. **Frozen reference.** The long-term average ``w_ref`` from before the drop is
       kept. In augmented MCL ``w_slow`` keeps adapting, so a look-alike corridor that
       explains the scans only moderately well soon looks "normal" and injection stops.
       Here injection continues with ``max(floor, 1 - w_fast / w_ref)`` until the scans
       fit as well as they did before the kidnap.
    2. **More particles** (``n_reloc``) while relocalising, back to ``n`` afterwards.
    3. **Multiple hypotheses.** Particles are clustered into pose modes. The reported
       estimate is the heaviest mode, not the weighted mean of a multimodal cloud.
    4. **Commit rule.** The filter returns to tracking only after one mode has held
       ``commit_mass`` of the weight *and* the scan fit has been back at the
       pre-kidnap level for ``commit_distance`` metres of driving. Driving on is what
       separates look-alike corridors: sooner or later one of them hits a junction the
       other one does not have.
    """

    def __init__(self, occ: BoolGrid, res: float, n: int, init_pose: F64,
                 rng: np.random.Generator | None = None, n_reloc: int = 3000,
                 detect_ratio: float = 0.6, floor: float = 0.02, commit_ratio: float = 0.85,
                 commit_mass: float = 0.9, commit_distance: float = 2.0, **kw: Any) -> None:
        super().__init__(occ, res, n, init_pose, "augmented", rng=rng, **kw)
        self.n_track, self.n_reloc = n, n_reloc
        self.detect_ratio, self.floor = detect_ratio, floor
        self.commit_ratio, self.commit_mass = commit_ratio, commit_mass
        self.commit_distance = commit_distance
        self.relocalizing = False
        self.w_ref = 0.0
        self.confirmed = 0.0  # metres driven with an unambiguous, well-fitting mode
        self.best: F64 | None = None
        self.n_relocalizations = 0

    def _resample_to(self, n: int) -> None:
        positions = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(self.weights), positions), self.n - 1)
        self.particles = self.particles[idx].copy()
        self.n = n
        self.weights = np.full(n, 1.0 / n)

    def correct_known(self, ranges: F64, angles: F64, max_range: float,
                      min_motion: float = 0.02) -> None:
        if self._moved < min_motion:
            return
        moved = self._moved
        if not self.relocalizing:
            super().correct_known(ranges, angles, max_range, min_motion)
            if self.w_slow > 0.0 and self.w_fast < self.detect_ratio * self.w_slow:
                self.relocalizing = True
                self.n_relocalizations += 1
                self.w_ref = self.w_slow
                self.confirmed = 0.0
                self._resample_to(self.n_reloc)
                self._inject(1.0 - self.w_fast / self.w_ref)
            return
        self._moved = 0.0
        loglik = self.beam_loglik(ranges, angles, max_range)
        if loglik is None:
            return
        w_avg = self._weigh(loglik)
        self.w_fast += self.alpha_fast * (w_avg - self.w_fast)
        clusters = cluster_particles(self.particles, self.weights)
        mass, self.best = clusters[0]
        # how well does the best mode alone explain the scan?
        d = np.hypot(self.particles[:, 0] - self.best[0], self.particles[:, 1] - self.best[1])
        near = d < 0.6
        fit = float(np.sum(self.weights[near] * np.exp(loglik[near].mean(axis=1)))
                    / max(float(self.weights[near].sum()), 1e-12))
        good = mass >= self.commit_mass and fit >= self.commit_ratio * self.w_ref
        self.confirmed = self.confirmed + moved if good else 0.0
        if self.confirmed >= self.commit_distance:
            self.relocalizing = False
            self.w_slow = self.w_fast = self.w_ref
            self._resample_to(self.n_track)
            self.best = None
            return
        self._inject(max(self.floor, 1.0 - self.w_fast / self.w_ref))

    def estimate(self) -> F64:
        if self.relocalizing and self.best is not None:
            return self.best.copy()
        return super().estimate()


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
    # round 2: does the filter *claim* to be localised while it is wrong?
    wrong_convergence: bool = False  # claims localised at the end, but error > 1 m
    confidently_wrong_time: float = 0.0  # s after the kidnap spent claiming but wrong
    localized_at_end: bool = False  # error < recover_tol at the end of the episode
    kidnapped_into_wall: bool = False  # round-1 harness bug: put down inside a solid block
    errors: F64 = field(repr=False, default_factory=lambda: np.zeros(0, dtype=np.float64))
    frames: list[tuple[float, F64, F64, F64]] = field(default_factory=list, repr=False)


def _random_goal(world: World, rng: np.random.Generator, n_cells: int,
                 avoid: F64 | None = None, min_dist: float = 0.0,
                 free: BoolGrid | None = None) -> tuple[float, float]:
    """Random maze-cell centre. With ``free`` given, only points where the robot fits.

    Round 1 did not check this, and some mazes have solid blocks: the robot could be
    "kidnapped" into a wall, where it can never move again (see README, round 2).
    """
    cell = world.occ.shape[0] // n_cells * world.res
    while True:
        i, j = rng.integers(n_cells, size=2)
        g = ((j + 0.5) * cell, (i + 0.5) * cell)
        if free is not None and not free[int(g[1] / world.res), int(g[0] / world.res)]:
            continue
        if avoid is None or np.hypot(g[0] - avoid[0], g[1] - avoid[1]) >= min_dist:
            return float(g[0]), float(g[1])


def run_kidnap_episode(world: World, method: KidnapMethod = "augmented",
                       n_particles: int = 1000, kidnap_at: float = 20.0,
                       after: float = 60.0, dt: float = 0.1, n_cells: int = 8,
                       record_every: int = 0, recover_tol: float = 0.5,
                       hold: float = 3.0, mh_kw: dict[str, Any] | None = None,
                       free_targets: bool = True) -> KidnapResult:
    """Run one kidnapping episode; the robot is steered with its true pose."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(world.seed + 40_000)
    robot = DiffDriveRobot(rng=np.random.default_rng(rng.integers(2**32)))
    lidar = Lidar(rng=np.random.default_rng(rng.integers(2**32)))
    ctrl = PurePursuit(v_max=robot.v_max * 0.85, w_max=robot.w_max * 0.9)
    cm = Costmap.from_occupancy(world.occ, world.res, robot.radius)
    free = ~cm.lethal if free_targets else None
    goal_rng = np.random.default_rng(rng.integers(2**32))
    pose = np.array(world.start, dtype=np.float64)
    odom = pose.copy()
    mcl_rng = np.random.default_rng(rng.integers(2**32))
    mcl: KnownMapMCL
    if method == "multi_hypothesis":
        mcl = MultiHypothesisMCL(world.occ, world.res, n_particles, pose, rng=mcl_rng,
                                 **(mh_kw or {}))
    else:
        mcl = KnownMapMCL(world.occ, world.res, n_particles, pose, method, rng=mcl_rng)
    angles = lidar.angles
    path: Path | None = None
    errors: list[float] = []
    frames: list[tuple[float, F64, F64, F64]] = []
    kidnapped = False
    into_wall = False
    claims: list[bool] = []
    injected_before = 0
    n_steps = int((kidnap_at + after) / dt)
    for k in range(n_steps):
        t = k * dt
        if not kidnapped and t >= kidnap_at:
            g = _random_goal(world, goal_rng, n_cells, avoid=pose, min_dist=3.0, free=free)
            pose = np.array([g[0], g[1], goal_rng.uniform(-np.pi, np.pi)])
            into_wall = bool(cm.lethal[int(g[1] / world.res), int(g[0] / world.res)])
            path = None
            kidnapped = True
            injected_before = mcl.injected
        if path is None or np.linalg.norm(pose[:2] - path[-1]) < 0.3:
            goal = _random_goal(world, goal_rng, n_cells, avoid=pose, min_dist=2.0, free=free)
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
        claim = mcl.converged_mass(est) >= 0.8
        if isinstance(mcl, MultiHypothesisMCL):
            claim = claim and not mcl.relocalizing
        claims.append(claim)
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
    c = np.asarray(claims, dtype=bool)
    wrong = c & (e > 1.0)
    return KidnapResult(seed=world.seed, method=method, recovered=bool(np.isfinite(rec)),
                        recovery_time=float(rec),
                        pre_kidnap_rmse=float(np.sqrt(np.mean(np.minimum(e[:k0], 5.0) ** 2))),
                        final_error=float(e[-1]), injected=mcl.injected,
                        injected_before_kidnap=injected_before,
                        wall_time=time.perf_counter() - t0,
                        wrong_convergence=bool(wrong[-1]),
                        confidently_wrong_time=float(wrong[k0:].sum() * dt),
                        localized_at_end=bool(e[-1] < recover_tol),
                        kidnapped_into_wall=into_wall, errors=e, frames=frames)
