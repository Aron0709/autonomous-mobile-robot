"""Edge case 1: glass walls that the lidar cannot see.

A lidar only gets an echo from a glass pane when the beam is close to the
pane's normal (specular reflection); at every other angle the beam passes
through. The stock log-odds mapper therefore *clears* the glass cells (every
beam that passes through is evidence for "free"), the A* planner routes
straight through the hole and the robot drives into the pane.

The fix, :class:`GlassAwareMap`, adds two cheap cues on top of the lidar map:

1. **Range inconsistency across viewpoints.** A cell that returned an echo
   in a substantial fraction of the scans that observed it, but was passed
   through by others, is not explained by a static opaque world. For an
   opaque wall the only cells with mixed evidence are range-noise cells in
   front of the wall, which are hit in < 10 % of the observations; for glass
   seen near its normal the hit fraction is far higher. Cells whose hit
   fraction exceeds ``conflict_ratio`` become *sticky* obstacles that pass-through
   beams can no longer clear.
2. **Ultrasonic cones.** Five cheap sonars (25 deg cones, 2.5 m) hear glass
   like any wall. When a sonar reports an echo clearly *shorter* than every
   lidar beam inside its cone, something invisible to the lidar is on the arc
   at that range: the arc cells gain evidence in a separate log-odds layer,
   and the cone interior loses evidence (the classic sonar inverse sensor
   model, which narrows the wide arc down as the robot moves).

The planner plans on the union of the lidar map and both glass layers.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from amr.control import PurePursuit
from amr.grid import BoolGrid, FloatGrid
from amr.mapping import OccupancyGridMap
from amr.mj_scene import MjRangeSensors, MjWorld
from amr.planning import Costmap, Path, optimal_length, plan
from amr.robot import DiffDriveRobot
from amr.sim import _path_blocked, disc_collides
from amr.world import reachable

GlassMethod = Literal["baseline", "inconsistency", "sonar", "glass_aware"]


@dataclass
class GlassWorld:
    """Ground truth: opaque cells, glass cells, start and goal."""

    opaque: BoolGrid
    glass: BoolGrid
    res: float
    start: tuple[float, float, float]
    goal: tuple[float, float]
    seed: int

    @property
    def solid(self) -> BoolGrid:
        return self.opaque | self.glass


def make_glass_world(seed: int, res: float = 0.1) -> GlassWorld:
    """A 10 m x 7 m plaza with a glass bus-shelter wall across the direct route.

    A vertical glass pane (1 cell thick) runs from one side wall to within
    1.3-1.8 m of the other, ending in a 0.2 m opaque post (the shelter frame).
    With probability 0.5 the shelter also has a horizontal glass side panel
    1.0-1.6 m long. Two opaque boxes are scattered elsewhere. The start is on
    the left, the goal on the right, so the straight line crosses the glass.
    """
    rng = np.random.default_rng(seed)
    rows, cols = 70, 100
    for _ in range(100):
        opaque = np.zeros((rows, cols), dtype=bool)
        opaque[0, :] = opaque[-1, :] = opaque[:, 0] = opaque[:, -1] = True
        glass = np.zeros_like(opaque)
        gc = int(rng.integers(42, 59))
        gap = int(rng.integers(13, 19))
        from_bottom = bool(rng.integers(2))
        if from_bottom:
            end = rows - 1 - gap
            glass[1:end, gc] = True
            opaque[end - 1 : end + 1, gc - 1 : gc + 1] = True
            glass[end - 1 : end + 1, gc - 1 : gc + 1] = False
            side_row = end - 1
        else:
            end = gap + 1
            glass[end : rows - 1, gc] = True
            opaque[end - 1 : end + 1, gc - 1 : gc + 1] = True
            glass[end - 1 : end + 1, gc - 1 : gc + 1] = False
            side_row = end
        if rng.random() < 0.5:
            length = int(rng.integers(10, 17))
            direction = -1 if rng.random() < 0.5 else 1
            c0, c1 = sorted((gc + direction * 2, gc + direction * (2 + length)))
            glass[side_row, c0:c1] = True
        for _ in range(2):
            half = int(rng.integers(1, 3))
            cy = int(rng.integers(8, rows - 8))
            cx = int(rng.choice([rng.integers(15, 32), rng.integers(70, 86)]))
            opaque[cy - half : cy + half + 1, cx - half : cx + half + 1] = True
        start = (1.0, float(rng.uniform(1.2, 5.8)), float(rng.uniform(-0.8, 0.8)))
        goal = (9.0, float(rng.uniform(1.2, 5.8)))
        if reachable(opaque | glass, res, start[:2], goal, 0.2 + 0.15):
            return GlassWorld(opaque, glass, res, start, goal, seed)
    raise RuntimeError(f"could not generate a solvable glass world for seed {seed}")


@dataclass
class GlassAwareMap(OccupancyGridMap):
    """Lidar log-odds map plus a sticky glass layer and a sonar layer (see module doc)."""

    use_inconsistency: bool = True
    use_sonar: bool = True
    conflict_ratio: float = 0.25
    min_hits: int = 2
    sonar_margin: float = 0.25  # sonar must be this much shorter than the lidar [m]
    l_sonar_occ: float = 0.9
    l_sonar_free: float = -0.3
    sonar_threshold: float = 1.5
    sonar_fuse_range: float = 2.0  # arcs further away are too wide to be useful [m]
    hits: NDArray[np.int64] = field(init=False)
    passes: NDArray[np.int64] = field(init=False)
    sonar_lo: FloatGrid = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.hits = np.zeros(self.shape, dtype=np.int64)
        self.passes = np.zeros(self.shape, dtype=np.int64)
        self.sonar_lo = np.zeros(self.shape, dtype=np.float64)

    @property
    def glass_inconsistent(self) -> BoolGrid:
        n = self.hits + self.passes
        ratio = self.hits / np.maximum(n, 1)
        return (self.hits >= self.min_hits) & (ratio >= self.conflict_ratio) & (self.passes > 0)

    @property
    def glass_sonar(self) -> BoolGrid:
        return self.sonar_lo > self.sonar_threshold

    @property
    def glass_cells(self) -> BoolGrid:
        out = np.zeros(self.shape, dtype=bool)
        if self.use_inconsistency:
            out |= self.glass_inconsistent
        if self.use_sonar:
            out |= self.glass_sonar
        return out & ~self.occupied

    @property
    def blocked(self) -> BoolGrid:
        return self.occupied | self.glass_cells

    def update(self, pose: NDArray[np.float64], angles: NDArray[np.float64],
               ranges: NDArray[np.float64], max_range: float) -> None:
        free_idx, occ_idx = self.beam_cells(pose, angles, ranges, max_range)
        flat = self.logodds.reshape(-1)
        flat[free_idx] += self.l_free
        flat[occ_idx] += self.l_occ
        np.clip(self.logodds, self.l_min, self.l_max, out=self.logodds)
        self.hits.reshape(-1)[occ_idx] += 1
        self.passes.reshape(-1)[free_idx] += 1

    def update_sonar(self, pose: NDArray[np.float64], sonar_angles: NDArray[np.float64],
                     cone: float, sonar_ranges: NDArray[np.float64], sonar_max: float,
                     lidar_angles: NDArray[np.float64], lidar_ranges: NDArray[np.float64]
                     ) -> None:
        """Fuse one set of sonar readings (see module doc, cue 2)."""
        h, w = self.shape
        half = cone / 2
        sub = np.linspace(-half, half, 15)
        flat = self.sonar_lo.reshape(-1)
        for a0, rs in zip(sonar_angles, sonar_ranges, strict=True):
            dl = np.abs((lidar_angles - a0 + np.pi) % (2 * np.pi) - np.pi)
            in_cone = dl <= half
            r_lidar = float(lidar_ranges[in_cone].min()) if in_cone.any() else np.inf
            a = pose[2] + a0 + sub
            # interior of the cone: sonar heard nothing closer than rs
            r_free = np.arange(0.25, max(rs - 0.15, 0.25), 0.05)
            if len(r_free):
                fx = pose[0] + np.outer(r_free, np.cos(a)).ravel()
                fy = pose[1] + np.outer(r_free, np.sin(a)).ravel()
                fi = np.floor(fy / self.res).astype(np.int64)
                fj = np.floor(fx / self.res).astype(np.int64)
                ok = (fi >= 0) & (fi < h) & (fj >= 0) & (fj < w)
                flat[np.unique(fi[ok] * w + fj[ok])] += self.l_sonar_free
            if rs >= min(sonar_max - 1e-3, self.sonar_fuse_range) \
                    or rs > r_lidar - self.sonar_margin:
                continue  # no echo, or the echo is explained by what the lidar sees
            # only the directions of the cone in which the lidar saw *past* the echo can
            # hold the invisible obstacle; directions where a lidar beam stopped near rs
            # are explained by an opaque object (e.g. a door post next to the pane)
            n_beams = len(lidar_angles)
            step = 2 * np.pi / n_beams
            beam = np.round((a0 + sub - lidar_angles[0]) / step).astype(np.int64) % n_beams
            unexplained = lidar_ranges[beam] > rs + self.sonar_margin
            if not unexplained.any():
                continue
            r_arc = np.array([rs + 0.02, rs + 0.08])
            au = a[unexplained]
            ox = pose[0] + np.outer(r_arc, np.cos(au)).ravel()
            oy = pose[1] + np.outer(r_arc, np.sin(au)).ravel()
            oi = np.floor(oy / self.res).astype(np.int64)
            oj = np.floor(ox / self.res).astype(np.int64)
            ok = (oi >= 0) & (oi < h) & (oj >= 0) & (oj < w)
            flat[np.unique(oi[ok] * w + oj[ok])] += self.l_sonar_occ
        np.clip(self.sonar_lo, -2.0, 4.0, out=self.sonar_lo)


@dataclass
class GlassFrame:
    t: float
    pose: NDArray[np.float64]
    path: Path | None
    scan: NDArray[np.float64]
    glass_cells: BoolGrid
    collided: bool  # any contact since the previous frame
    collisions: int  # contact events so far


@dataclass
class GlassResult:
    seed: int
    method: str
    glass: bool
    reached: bool
    collisions: int
    glass_collisions: int
    sim_time: float
    driven_length: float
    optimal_length: float
    false_glass_cells: int
    true_glass_cells_found: int
    wall_time: float
    frames: list[GlassFrame] = field(default_factory=list, repr=False)


def run_glass_episode(world: GlassWorld, method: GlassMethod = "glass_aware",
                      with_glass: bool = True, max_time: float = 120.0, dt: float = 0.1,
                      record_every: int = 0, goal_tol: float = 0.25) -> GlassResult:
    """Drive start -> goal with the stock stack (``baseline``) or a glass-aware map."""
    t0 = time.perf_counter()
    world = copy.deepcopy(world)
    if not with_glass:
        world.glass[:] = False
    solid = world.solid
    rng = np.random.default_rng(world.seed + 20_000)
    robot = DiffDriveRobot(rng=np.random.default_rng(rng.integers(2**32)))
    mj = MjWorld.from_grid(world.opaque, world.res, world.glass, robot_radius=robot.radius)
    sensors = MjRangeSensors(mj, rng=np.random.default_rng(rng.integers(2**32)))
    ctrl = PurePursuit(v_max=robot.v_max * 0.85, w_max=robot.w_max * 0.9)
    gmap = GlassAwareMap(world.opaque.shape, world.res,
                         use_inconsistency=method in ("inconsistency", "glass_aware"),
                         use_sonar=method in ("sonar", "glass_aware"))
    use_glass_layers = method != "baseline"
    angles = sensors.angles
    sonar_angles = np.asarray(sensors.sonar_angles, dtype=np.float64)
    goal = np.array(world.goal)
    opt = optimal_length(solid, world.res, robot.radius, world.start[:2], world.goal)

    pose = np.array(world.start, dtype=np.float64)

    def sense(p: NDArray[np.float64]) -> NDArray[np.float64]:
        mj.set_robot(p)
        mj.sync()
        scan, _ = sensors.lidar(p)
        gmap.update(p, angles, scan, sensors.max_range)
        if use_glass_layers and gmap.use_sonar:
            sr = sensors.sonar(p)
            gmap.update_sonar(p, sonar_angles, np.deg2rad(sensors.sonar_cone_deg), sr,
                              sensors.sonar_range, angles, scan)
        return scan

    scan = sense(pose)
    path: Path | None = None
    costmap: Costmap | None = None
    collisions = glass_collisions = 0
    in_collision = False
    backoff = 0
    driven = 0.0
    reached = False
    frames: list[GlassFrame] = []
    progress_ref = (0.0, pose[:2].copy())
    hit_since_frame = False
    t = 0.0
    for k in range(int(max_time / dt)):
        t = k * dt
        if np.linalg.norm(pose[:2] - goal) < goal_tol:
            reached = True
            break
        blocked = gmap.blocked if use_glass_layers else gmap.occupied
        if costmap is None or not np.array_equal(blocked, costmap.occupied):
            costmap = Costmap.from_occupancy(blocked, world.res, robot.radius)
        stuck = False
        if t - progress_ref[0] > 6.0:
            stuck = float(np.linalg.norm(pose[:2] - progress_ref[1])) < 0.15
            progress_ref = (t, pose[:2].copy())
        deviated = path is not None and \
            float(np.min(np.linalg.norm(path - pose[:2], axis=1))) > 0.5
        if (path is None or stuck or deviated
                or _path_blocked(path, ctrl.progress_idx, costmap.lethal, world.res, pose)):
            path = plan(costmap, (float(pose[0]), float(pose[1])), world.goal)
            ctrl.reset()
        if backoff > 0:
            v, w = -0.15, 0.0
            backoff -= 1
        elif path is None:
            v, w = 0.0, 0.8
        else:
            v, w = ctrl.command(pose, path)
        new_pose, _ = robot.step(pose, v, w, dt)
        collided = False
        if disc_collides(solid, world.res, new_pose[0], new_pose[1], robot.radius):
            collided = True
            if not in_collision:
                collisions += 1
                if disc_collides(world.glass, world.res, new_pose[0], new_pose[1],
                                 robot.radius + 0.02):
                    glass_collisions += 1
            in_collision = True
            backoff = 5
        else:
            in_collision = False
            driven += float(np.linalg.norm(new_pose[:2] - pose[:2]))
            pose = new_pose
        scan = sense(pose)
        hit_since_frame |= collided
        if record_every and k % record_every == 0:
            frames.append(GlassFrame(t, pose.copy(), None if path is None else path.copy(),
                                     scan.copy(), gmap.glass_cells.copy() if use_glass_layers
                                     else np.zeros_like(solid), hit_since_frame,
                                     collisions))
            hit_since_frame = False

    found = gmap.glass_cells if use_glass_layers else np.zeros_like(solid)
    near_glass = _near(world.glass, 1)
    return GlassResult(
        seed=world.seed, method=method, glass=with_glass, reached=reached,
        collisions=collisions, glass_collisions=glass_collisions, sim_time=t,
        driven_length=driven, optimal_length=float(opt) if opt is not None else float("nan"),
        false_glass_cells=int((found & ~near_glass & ~_near(world.opaque, 1)).sum()),
        true_glass_cells_found=int((found & near_glass).sum()),
        wall_time=time.perf_counter() - t0, frames=frames,
    )


def _near(occ: BoolGrid, cells: int) -> BoolGrid:
    out = occ.copy()
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            out |= np.roll(np.roll(occ, dy, axis=0), dx, axis=1)
    return out
