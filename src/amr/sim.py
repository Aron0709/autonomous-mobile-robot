"""Closed-loop simulation: sense -> map -> (re)plan -> control -> act."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from amr.control import PurePursuit
from amr.grid import BoolGrid, world_to_cell
from amr.lidar import Lidar
from amr.localization import ParticleFilter
from amr.mapping import OccupancyGridMap
from amr.planning import Costmap, Path, optimal_length, plan
from amr.robot import DiffDriveRobot, integrate_unicycle
from amr.world import World, reachable

Localization = Literal["truth", "odom", "pf"]


@dataclass
class SimConfig:
    dt: float = 0.1
    max_time: float = 240.0
    goal_tol: float = 0.25
    localization: Localization = "truth"
    surprise_obstacle: bool = False  # drop a box on the planned route mid-run
    surprise_after: float = 6.0  # [s]
    record_every: int = 0  # 0 = do not record frames
    n_particles: int = 300
    strong_obstacle_logodds: float = 2.0


@dataclass
class Frame:
    t: float
    true_pose: NDArray[np.float64]
    est_pose: NDArray[np.float64]
    scan_xy: NDArray[np.float64]
    logodds: NDArray[np.float64]
    path: Path | None
    gt_occ: BoolGrid
    particles: NDArray[np.float64] | None = None


@dataclass
class EpisodeResult:
    seed: int
    localization: str
    surprise: bool
    reached: bool
    sim_time: float
    driven_length: float
    optimal_length: float
    collisions: int
    replans: int
    fallbacks: int
    map_accuracy: float
    map_coverage: float
    occ_precision: float
    loc_rmse: float
    loc_final_err: float
    wall_time: float
    frames: list[Frame] = field(default_factory=list, repr=False)

    @property
    def length_ratio(self) -> float:
        return self.driven_length / self.optimal_length if self.optimal_length > 0 else float("nan")


def disc_collides(occ: BoolGrid, res: float, x: float, y: float, radius: float) -> bool:
    """Exact disc-vs-grid-cells overlap test."""
    h, w = occ.shape
    iy0, ix0 = world_to_cell(x - radius, y - radius, res)
    iy1, ix1 = world_to_cell(x + radius, y + radius, res)
    if iy0 < 0 or ix0 < 0 or iy1 >= h or ix1 >= w:
        return True
    win = occ[iy0 : iy1 + 1, ix0 : ix1 + 1]
    if not win.any():
        return False
    iy, ix = np.nonzero(win)
    cx = np.clip(x, (ix + ix0) * res, (ix + ix0 + 1) * res)
    cy = np.clip(y, (iy + iy0) * res, (iy + iy0 + 1) * res)
    return bool((np.hypot(cx - x, cy - y) < radius).any())


def map_metrics(m: OccupancyGridMap, gt: BoolGrid) -> tuple[float, float, float]:
    """(accuracy on known cells, fraction of cells known, precision of occupied cells)."""
    known = m.known
    acc = float((m.occupied[known] == gt[known]).mean()) if known.any() else float("nan")
    cov = float(known.mean())
    occ = m.occupied
    prec = float(gt[occ].mean()) if occ.any() else float("nan")
    return acc, cov, prec


def _path_blocked(path: Path, start_idx: int, lethal: BoolGrid, res: float,
                  pose: NDArray[np.float64], ignore_radius: float = 0.35) -> bool:
    rest = path[start_idx:]
    far = np.linalg.norm(rest - pose[:2], axis=1) > ignore_radius
    pts = rest[far]
    if len(pts) == 0:
        return False
    iy = np.clip(np.floor(pts[:, 1] / res).astype(int), 0, lethal.shape[0] - 1)
    ix = np.clip(np.floor(pts[:, 0] / res).astype(int), 0, lethal.shape[1] - 1)
    return bool(lethal[iy, ix].any())


def run_episode(world: World, cfg: SimConfig | None = None, seed: int | None = None
                ) -> EpisodeResult:
    """Drive from ``world.start`` to ``world.goal`` in an initially unknown map."""
    cfg = cfg or SimConfig()
    seed = world.seed if seed is None else seed
    world = copy.deepcopy(world)  # surprise obstacles mutate the ground truth
    rng = np.random.default_rng(seed + 10_000)
    robot = DiffDriveRobot(rng=np.random.default_rng(rng.integers(2**32)))
    lidar = Lidar(rng=np.random.default_rng(rng.integers(2**32)))
    ctrl = PurePursuit(v_max=robot.v_max * 0.85, w_max=robot.w_max * 0.9)
    rows, cols = world.occ.shape
    gmap = OccupancyGridMap((rows, cols), world.res)
    goal = np.array(world.goal)
    t0 = time.perf_counter()

    opt = optimal_length(world.occ, world.res, robot.radius, world.start[:2], world.goal)
    true_pose = np.array(world.start, dtype=np.float64)
    odom_pose = true_pose.copy()
    pf: ParticleFilter | None = None
    if cfg.localization == "pf":
        pf = ParticleFilter(cfg.n_particles, true_pose, rng=np.random.default_rng(seed + 7))
    est_pose = true_pose.copy()

    angles = lidar.angles
    scan = lidar.scan(world.occ, world.res, true_pose)
    gmap.update(est_pose, angles, scan, lidar.max_range)

    path: Path | None = None
    costmap: Costmap | None = None
    replans = collisions = fallbacks = 0
    in_collision = False
    backoff = 0
    driven = 0.0
    loc_err2: list[float] = []
    frames: list[Frame] = []
    progress_ref = (0.0, true_pose[:2].copy())
    surprise_done = not cfg.surprise_obstacle
    reached = False
    n_steps = int(cfg.max_time / cfg.dt)
    t = 0.0
    no_path_steps = 0

    for k in range(n_steps):
        t = k * cfg.dt
        if np.linalg.norm(true_pose[:2] - goal) < cfg.goal_tol:
            reached = True
            break

        occupied = gmap.occupied
        if costmap is None or not np.array_equal(occupied, costmap.occupied):
            costmap = Costmap.from_occupancy(occupied, gmap.res, robot.radius)
        deviated = path is not None and \
            float(np.min(np.linalg.norm(path - est_pose[:2], axis=1))) > 0.5
        stuck = False
        if t - progress_ref[0] > 6.0:
            stuck = float(np.linalg.norm(true_pose[:2] - progress_ref[1])) < 0.15
            progress_ref = (t, true_pose[:2].copy())
        if (path is None or deviated or stuck
                or _path_blocked(path, ctrl.progress_idx, costmap.lethal, gmap.res, est_pose)):
            start_xy = (float(est_pose[0]), float(est_pose[1]))
            path = plan(costmap, start_xy, world.goal)
            if path is None:
                # fallback: ignore weakly-supported obstacle cells (single spurious hits)
                strong = gmap.logodds > cfg.strong_obstacle_logodds
                path = plan(Costmap.from_occupancy(strong, gmap.res, robot.radius),
                            start_xy, world.goal)
                fallbacks += 1
            ctrl.reset()
            replans += 1

        if not surprise_done and t >= cfg.surprise_after and path is not None:
            surprise_done = _drop_surprise(world, path, ctrl.progress_idx, true_pose, robot.radius)

        if backoff > 0:
            v, w = -0.15, 0.0
            backoff -= 1
        elif path is None:
            v, w = 0.0, 0.8  # spin to gather more lidar evidence
            no_path_steps += 1
            if no_path_steps > 300:
                break
        else:
            no_path_steps = 0
            v, w = ctrl.command(est_pose, path)

        new_pose, (v_odo, w_odo) = robot.step(true_pose, v, w, cfg.dt)
        if disc_collides(world.occ, world.res, new_pose[0], new_pose[1], robot.radius):
            if not in_collision:
                collisions += 1
            in_collision = True
            backoff = 5
            v_odo = w_odo = 0.0  # bumper stops the wheels
        else:
            in_collision = False
            driven += float(np.linalg.norm(new_pose[:2] - true_pose[:2]))
            true_pose = new_pose
        odom_prev = odom_pose.copy()
        odom_pose = integrate_unicycle(odom_pose, v_odo, w_odo, cfg.dt)

        scan = lidar.scan(world.occ, world.res, true_pose)
        if cfg.localization == "truth":
            est_pose = true_pose.copy()
        elif cfg.localization == "odom":
            est_pose = odom_pose.copy()
        else:
            assert pf is not None
            pf.predict(odom_prev, odom_pose)
            pf.correct(scan, angles, lidar.max_range, gmap)
            est_pose = pf.estimate()
        gmap.update(est_pose, angles, scan, lidar.max_range)
        err = float(np.linalg.norm(est_pose[:2] - true_pose[:2]))
        loc_err2.append(err * err)

        if cfg.record_every and k % cfg.record_every == 0:
            frames.append(_frame(t, true_pose, est_pose, scan, angles, gmap, path, world, pf))

    if cfg.record_every:
        frames.append(_frame(t, true_pose, est_pose, scan, angles, gmap, path, world, pf))

    acc, cov, prec = map_metrics(gmap, world.occ)
    return EpisodeResult(
        seed=world.seed, localization=cfg.localization, surprise=cfg.surprise_obstacle,
        reached=reached, sim_time=t, driven_length=driven,
        optimal_length=float(opt) if opt is not None else float("nan"),
        collisions=collisions, replans=replans, fallbacks=fallbacks,
        map_accuracy=acc, map_coverage=cov,
        occ_precision=prec,
        loc_rmse=float(np.sqrt(np.mean(loc_err2))) if loc_err2 else 0.0,
        loc_final_err=float(np.linalg.norm(est_pose[:2] - true_pose[:2])),
        wall_time=time.perf_counter() - t0, frames=frames,
    )


def _drop_surprise(world: World, path: Path, idx: int, pose: NDArray[np.float64],
                   radius: float) -> bool:
    """Place a ~0.7 m box on the route 1.5-3 m ahead.

    The box is only placed if the goal stays reachable with 0.15 m of spare
    clearance (same rule as the maze generator), so the episode stays solvable.
    """
    for ahead in range(15, 31, 3):
        j = idx + ahead
        if j >= len(path) - 5:
            return False
        cx, cy = path[j]
        if np.hypot(cx - pose[0], cy - pose[1]) < 1.2:
            continue
        if np.hypot(cx - world.goal[0], cy - world.goal[1]) < 1.0:
            return False
        trial = copy.deepcopy(world)
        trial.add_box(float(cx), float(cy), 0.3)
        if reachable(trial.occ, world.res, (float(pose[0]), float(pose[1])), world.goal,
                     radius + 0.15):
            world.occ[:] = trial.occ
            return True
    return False


def _frame(t: float, true_pose: NDArray[np.float64], est_pose: NDArray[np.float64],
           scan: NDArray[np.float64], angles: NDArray[np.float64], gmap: OccupancyGridMap,
           path: Path | None, world: World, pf: ParticleFilter | None) -> Frame:
    a = angles + true_pose[2]
    xy = np.stack([true_pose[0] + scan * np.cos(a), true_pose[1] + scan * np.sin(a)], axis=1)
    return Frame(t=t, true_pose=true_pose.copy(), est_pose=est_pose.copy(), scan_xy=xy,
                 logodds=gmap.logodds.copy(), path=None if path is None else path.copy(),
                 gt_occ=world.occ.copy(),
                 particles=None if pf is None else pf.particles[::3].copy())
