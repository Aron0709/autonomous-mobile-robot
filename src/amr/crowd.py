"""Edge case 2: crowds and the freezing robot problem.

Pedestrians walk across a 12 m x 8 m hall in two crossing flows (left-right
and up-down) with a social-force model: they steer to their goal, avoid each
other, and only react to the robot late and weakly (they are busy). The robot
must cross the hall from left to right.

Three local planners are compared on the same episodes:

* ``static``  - the stock stack, treating every pedestrian as a static
  obstacle: people are stamped into the costmap, A* re-plans every 0.5 s,
  pure pursuit tracks the path, and a safety stop halts the robot when a
  person is within 0.6 m in front. This freezes in dense traffic (the path
  keeps being blocked) and still gets hit by people walking into its plan.
* ``dwa_static`` - a dynamic window approach that samples ``(v, w)``, rolls each
  pair out for 3 s and scores clearance to the people *where they are now*.
* ``dwa_cv``  - the same DWA, but every person is propagated with a
  constant-velocity prediction from a tracked velocity estimate, so the
  robot scores clearance to where people *will be* (velocity-obstacle style
  time-to-collision). This is the fix.

Perception shortcut (stated honestly): the robot receives each pedestrian's
position within 6 m with 5 cm Gaussian noise and known identity (a perfect
tracker's data association); velocities are *estimated* from those noisy
positions with an exponential filter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from amr.control import PurePursuit
from amr.grid import BoolGrid, distance_field
from amr.orca import ORCA
from amr.planning import Costmap, Path, astar, plan, resample
from amr.robot import DiffDriveRobot
from amr.sim import disc_collides

CrowdPlanner = Literal["static", "dwa_static", "dwa_cv", "dwa_tuned", "orca"]
PED_RADIUS = 0.25
F64 = NDArray[np.float64]


@dataclass
class CrowdWorld:
    occ: BoolGrid
    res: float
    start: tuple[float, float, float]
    goal: tuple[float, float]
    ped_pos: F64
    ped_goal: F64
    ped_speed: F64
    ped_axis: NDArray[np.int64]  # 0 = walks along x, 1 = along y
    seed: int

    @property
    def size(self) -> tuple[float, float]:
        return self.occ.shape[1] * self.res, self.occ.shape[0] * self.res


def make_crowd_world(seed: int, n_peds: int = 16, res: float = 0.1) -> CrowdWorld:
    rng = np.random.default_rng(seed)
    rows, cols = 80, 120
    occ = np.zeros((rows, cols), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    W, H = cols * res, rows * res
    start = (1.0, float(rng.uniform(2.0, 6.0)), 0.0)
    goal = (11.0, float(rng.uniform(2.0, 6.0)))
    pos = np.zeros((n_peds, 2), dtype=np.float64)
    i = 0
    while i < n_peds:
        p = rng.uniform([1.5, 0.8], [W - 0.8, H - 0.8])
        if np.hypot(p[0] - start[0], p[1] - start[1]) < 2.0:
            continue
        if i and np.min(np.linalg.norm(pos[:i] - p, axis=1)) < 2 * PED_RADIUS + 0.2:
            continue
        pos[i] = p
        i += 1
    axis = (np.arange(n_peds) % 2).astype(np.int64)
    goals = np.zeros_like(pos)
    for j in range(n_peds):
        goals[j] = _new_ped_goal(pos[j], int(axis[j]), W, H, rng)
    speed = rng.uniform(0.7, 1.3, n_peds).astype(np.float64)
    return CrowdWorld(occ, res, start, goal, pos, goals, speed, axis, seed)


def _new_ped_goal(p: F64, axis: int, width: float, height: float,
                  rng: np.random.Generator) -> F64:
    if axis == 0:
        x = 0.6 if p[0] > width / 2 else width - 0.6
        return np.array([x, rng.uniform(0.8, height - 0.8)])
    y = 0.6 if p[1] > height / 2 else height - 0.6
    return np.array([rng.uniform(1.0, width - 1.0), y])


@dataclass
class SocialForceCrowd:
    """Minimal social-force pedestrians (Helbing & Molnar 1995, simplified)."""

    pos: F64
    vel: F64
    goal: F64
    speed: F64
    axis: NDArray[np.int64]
    W: float
    H: float
    rng: np.random.Generator
    tau: float = 0.5
    a_ped: float = 5.0
    b_ped: float = 0.3
    a_robot: float = 5.0  # by default people treat the robot like another person
    b_robot: float = 0.3

    def step(self, robot_xy: F64, robot_radius: float, dt: float) -> None:
        to_goal = self.goal - self.pos
        dist = np.linalg.norm(to_goal, axis=1, keepdims=True)
        desired = to_goal / np.maximum(dist, 1e-6) * self.speed[:, None]
        f = (desired - self.vel) / self.tau
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(d, np.inf)
        mag = self.a_ped * np.exp((2 * PED_RADIUS - d) / self.b_ped)
        f += np.sum(mag[:, :, None] * diff / np.maximum(d, 1e-6)[:, :, None], axis=1)
        dr = self.pos - robot_xy[None, :]
        nr = np.linalg.norm(dr, axis=1, keepdims=True)
        f += self.a_robot * np.exp((PED_RADIUS + robot_radius - nr) / self.b_robot) \
            * dr / np.maximum(nr, 1e-6)
        for k, lim in ((0, self.W), (1, self.H)):  # walls
            f[:, k] += 3.0 * np.exp((PED_RADIUS + 0.1 - self.pos[:, k]) / 0.15)
            f[:, k] -= 3.0 * np.exp((PED_RADIUS + 0.1 - (lim - self.pos[:, k])) / 0.15)
        self.vel = self.vel + f * dt
        sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel *= np.minimum(1.0, 1.5 / np.maximum(sp, 1e-6))
        self.pos = self.pos + self.vel * dt
        self.pos[:, 0] = np.clip(self.pos[:, 0], PED_RADIUS + 0.1, self.W - PED_RADIUS - 0.1)
        self.pos[:, 1] = np.clip(self.pos[:, 1], PED_RADIUS + 0.1, self.H - PED_RADIUS - 0.1)
        arrived = np.nonzero(dist[:, 0] < 0.5)[0]
        for j in arrived:
            self.goal[j] = _new_ped_goal(self.pos[j], int(self.axis[j]), self.W, self.H,
                                         self.rng)


@dataclass
class PedTracker:
    """Alpha-beta filter per pedestrian: noisy positions -> position + velocity."""

    n: int
    alpha: float = 0.5
    beta: float = 0.2
    pos: F64 | None = None
    vel: F64 | None = None

    def update(self, z: F64, dt: float) -> None:
        if self.pos is None or self.vel is None:
            self.pos, self.vel = z.copy(), np.zeros_like(z)
            return
        pred = self.pos + self.vel * dt
        r = z - pred
        self.pos = pred + self.alpha * r
        self.vel = self.vel + (self.beta / dt) * r


@dataclass
class DWA:
    """Dynamic window approach with optional constant-velocity people prediction.

    For each sampled ``(v, w)`` in the dynamic window the unicycle is rolled
    out for ``horizon`` seconds. Every person ``j`` is predicted at
    ``p_j + t v_j`` (``v_j = 0`` for ``dwa_static``). A rollout is rejected if
    it hits a static obstacle, or if the time to the first robot-person
    contact (``ttc``) is below ``min_ttc``. The others are scored by

        J = w_goal |end - target| + w_head |heading error| + w_speed (v_max - v)
            + w_ped sum_t exp(-clearance_t / 0.4) + w_ttc / ttc,

    and the cheapest is executed. If every rollout is rejected the robot picks
    the one with the largest ``ttc`` (usually backing off / turning away)
    instead of freezing.
    """

    v_max: float = 0.55
    v_min: float = -0.2
    w_max: float = 1.8
    acc_v: float = 1.5
    acc_w: float = 4.0
    horizon: float = 3.0
    dt_roll: float = 0.2
    n_v: int = 7
    n_w: int = 13
    min_ttc: float = 0.8
    margin: float = 0.08
    w_goal: float = 1.0
    w_head: float = 0.3
    w_speed: float = 0.8
    w_ped: float = 0.15
    w_ttc: float = 1.0
    # round-2 knobs (defaults reproduce the round-1 ``dwa_cv``)
    ped_horizon: float = np.inf  # people are only scored up to this look-ahead time
    ped_scale: float = 0.4  # length scale of the exp(-clearance / scale) people cost
    social_front: float = 0.0  # extra clearance demanded in front of a walking person [m]
    lookahead: float = 1.5  # distance of the target point along the global path [m]
    progress_cost: bool = False  # score the closest approach to the target, not the end point

    def command(self, state: F64, v0: float, w0: float, target: F64, ped_pos: F64,
                ped_vel: F64, static_dist: F64, res: float, robot_radius: float,
                dt: float) -> tuple[float, float]:
        vs = np.linspace(max(self.v_min, v0 - self.acc_v * dt * 3),
                         min(self.v_max, v0 + self.acc_v * dt * 3), self.n_v)
        ws = np.linspace(max(-self.w_max, w0 - self.acc_w * dt * 3),
                         min(self.w_max, w0 + self.acc_w * dt * 3), self.n_w)
        vg, wg = np.meshgrid(vs, ws, indexing="ij")
        V = np.append(vg.ravel(), 0.0).astype(np.float64)
        Wg = np.append(wg.ravel(), 0.0).astype(np.float64)
        ts = np.arange(1, int(self.horizon / self.dt_roll) + 1) * self.dt_roll
        th = state[2] + Wg[:, None] * ts[None, :]
        small = np.abs(Wg) < 1e-6
        Wsafe = np.where(small, 1.0, Wg)
        x = np.where(small[:, None], state[0] + V[:, None] * ts * np.cos(state[2]),
                     state[0] + (V / Wsafe)[:, None] * (np.sin(th) - np.sin(state[2])))
        y = np.where(small[:, None], state[1] + V[:, None] * ts * np.sin(state[2]),
                     state[1] - (V / Wsafe)[:, None] * (np.cos(th) - np.cos(state[2])))
        # static obstacles
        h, w = static_dist.shape
        iy = np.clip((y / res).astype(np.int64), 0, h - 1)
        ix = np.clip((x / res).astype(np.int64), 0, w - 1)
        hits_static = (static_dist[iy, ix] < robot_radius + 0.05).any(axis=1)
        # people (S, T, P)
        clr_cost = np.full(x.shape, 10.0)
        if len(ped_pos):
            px = ped_pos[None, None, :, 0] + ped_vel[None, None, :, 0] * ts[None, :, None]
            py = ped_pos[None, None, :, 1] + ped_vel[None, None, :, 1] * ts[None, :, None]
            dx_, dy_ = x[:, :, None] - px, y[:, :, None] - py
            dist_ = np.hypot(dx_, dy_)
            clr = dist_ - robot_radius - PED_RADIUS
            clr_min = clr.min(axis=2)  # (S, T)
            if self.social_front > 0.0:
                # anisotropic personal space: being in front of a walking person costs more
                sp = np.hypot(ped_vel[:, 0], ped_vel[:, 1])
                ux = ped_vel[:, 0] / np.maximum(sp, 1e-6)
                uy = ped_vel[:, 1] / np.maximum(sp, 1e-6)
                front = np.clip((dx_ * ux + dy_ * uy) / np.maximum(dist_, 1e-6), 0.0, 1.0)
                clr_cost = (clr - self.social_front * front * np.minimum(sp, 1.0)).min(axis=2)
            else:
                clr_cost = clr_min
        else:
            clr_min = np.full(x.shape, 10.0)
        far = ts > self.ped_horizon
        clr_min = np.where(far[None, :], 10.0, clr_min)
        clr_cost = np.where(far[None, :], 10.0, clr_cost)
        contact = clr_min < self.margin
        first = np.where(contact.any(axis=1), ts[np.argmax(contact, axis=1)], np.inf)
        ok = ~hits_static & (first > self.min_ttc)
        if self.progress_cost:
            # closest approach: overshooting the target (e.g. the goal) is not penalised
            end_d = np.hypot(x - target[0], y - target[1]).min(axis=1)
        else:
            end_d = np.hypot(x[:, -1] - target[0], y[:, -1] - target[1])
        if self.progress_cost:
            # heading error w.r.t. the bearing of the target from the current pose, which
            # stays well defined when a rollout passes through the target
            bearing = np.arctan2(target[1] - state[1], target[0] - state[0])
            head = np.abs(wrap_vec(bearing - th[:, -1]))
        else:
            head = np.abs(wrap_vec(np.arctan2(target[1] - y[:, -1], target[0] - x[:, -1])
                                   - th[:, -1]))
        J = (self.w_goal * end_d + self.w_head * head + self.w_speed * (self.v_max - V)
             + self.w_ped * np.exp(-np.maximum(clr_cost, 0.0) / self.ped_scale).sum(axis=1)
             + self.w_ttc / np.minimum(first, 1e3))
        if ok.any():
            k = int(np.argmin(np.where(ok, J, np.inf)))
        else:
            score = np.where(hits_static, -np.inf, first + 0.01 * clr_min.min(axis=1))
            k = int(np.argmax(score))
        return float(V[k]), float(Wg[k])


def tuned_dwa(v_max: float = 0.55, w_max: float = 1.8) -> DWA:
    """Round-2 predictive DWA (tuned on dev seeds 0-19, see README)."""
    return DWA(v_max=v_max, w_max=w_max, **TUNED_DWA)


def tuned_orca(v_max: float = 0.55, w_max: float = 1.8) -> ORCA:
    return ORCA(v_max=v_max, w_max=w_max, **TUNED_ORCA)


# Chosen on dev seeds 0-19 (16 and 32 people); see README "What failed" for the sweep.
TUNED_DWA: dict[str, Any] = {"progress_cost": True, "lookahead": 3.0, "w_ped": 0.1,
                             "min_ttc": 0.5}
TUNED_ORCA: dict[str, Any] = {"responsibility": 0.7, "time_horizon": 2.5}


def wrap_vec(a: F64) -> F64:
    return np.asarray((a + np.pi) % (2 * np.pi) - np.pi, dtype=np.float64)


@dataclass
class CrowdFrame:
    t: float
    pose: F64
    peds: F64
    path: Path | None


@dataclass
class CrowdResult:
    seed: int
    planner: str
    n_peds: int
    reached: bool
    collisions: int
    collisions_moving: int
    sim_time: float
    freeze_time: float
    min_clearance: float
    driven_length: float
    wall_time: float
    frames: list[CrowdFrame] = field(default_factory=list, repr=False)


def _stamp_peds(occ: BoolGrid, res: float, peds: F64, radius: float) -> BoolGrid:
    out = occ.copy()
    h, w = occ.shape
    r = int(np.ceil(radius / res))
    for px, py in peds:
        cy, cx = int(py / res), int(px / res)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < h and 0 <= xx < w and \
                        np.hypot((xx + 0.5) * res - px, (yy + 0.5) * res - py) <= radius:
                    out[yy, xx] = True
    return out


def run_crowd_episode(world: CrowdWorld, planner: CrowdPlanner = "dwa_cv",
                      max_time: float = 90.0, dt: float = 0.1, record_every: int = 0,
                      goal_tol: float = 0.3, sense_range: float = 6.0,
                      ped_robot_gain: float = 5.0, dwa: DWA | None = None,
                      orca: ORCA | None = None) -> CrowdResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(world.seed + 30_000)
    robot = DiffDriveRobot(rng=np.random.default_rng(rng.integers(2**32)))
    W, H = world.size
    crowd = SocialForceCrowd(world.ped_pos.copy(), np.zeros_like(world.ped_pos),
                             world.ped_goal.copy(), world.ped_speed.copy(),
                             world.ped_axis.copy(), W, H,
                             rng=np.random.default_rng(rng.integers(2**32)),
                             a_robot=ped_robot_gain)
    n = len(world.ped_pos)
    tracker = PedTracker(n)
    sense_rng = np.random.default_rng(rng.integers(2**32))
    res = world.res
    static_dist = distance_field(world.occ, 1.0 / res) * res
    static_cm = Costmap.from_occupancy(world.occ, res, robot.radius)
    gpath = astar(static_cm, world.start[:2], world.goal)
    assert gpath is not None
    gpath = resample(gpath, 0.1)
    if dwa is None:
        dwa = (tuned_dwa if planner == "dwa_tuned" else DWA)(v_max=robot.v_max * 0.9,
                                                             w_max=robot.w_max * 0.9)
    orca = orca or tuned_orca(v_max=robot.v_max * 0.9, w_max=robot.w_max * 0.9)
    ctrl = PurePursuit(v_max=robot.v_max * 0.85, w_max=robot.w_max * 0.9)
    pose = np.array(world.start, dtype=np.float64)
    goal = np.array(world.goal)
    v_prev = w_prev = 0.0
    path: Path | None = None
    collisions = collisions_moving = 0
    in_contact = False
    freeze = 0.0
    min_clr = np.inf
    driven = 0.0
    reached = False
    frames: list[CrowdFrame] = []
    t = 0.0
    for k in range(int(max_time / dt)):
        t = k * dt
        if np.linalg.norm(pose[:2] - goal) < goal_tol:
            reached = True
            break
        # perception
        z = crowd.pos + 0.05 * sense_rng.standard_normal(crowd.pos.shape)
        tracker.update(z, dt)
        assert tracker.pos is not None and tracker.vel is not None
        vis = np.linalg.norm(tracker.pos - pose[:2], axis=1) < sense_range
        ppos, pvel = tracker.pos[vis], tracker.vel[vis]

        if planner == "static":
            if path is None or k % 5 == 0:
                occ = _stamp_peds(world.occ, res, ppos, PED_RADIUS)
                cm = Costmap.from_occupancy(occ, res, robot.radius)
                path = plan(cm, (float(pose[0]), float(pose[1])), world.goal)
                ctrl.reset()
            if path is None:
                v, w = 0.0, 0.0
            else:
                v, w = ctrl.command(pose, path)
                if len(ppos):
                    d = ppos - pose[:2]
                    dist = np.linalg.norm(d, axis=1) - robot.radius - PED_RADIUS
                    bearing = np.abs(wrap_vec(np.arctan2(d[:, 1], d[:, 0]) - pose[2]))
                    if ((dist < 0.6) & (bearing < np.deg2rad(60))).any():
                        v = 0.0  # safety stop
        elif planner == "orca":
            i = int(np.argmin(np.linalg.norm(gpath - pose[:2], axis=1)))
            target = gpath[min(i + 15, len(gpath) - 1)]
            v, w = orca.command(pose, v_prev, target, ppos, pvel, static_dist, res,
                                robot.radius, PED_RADIUS, dt)
            path = gpath
        else:
            i = int(np.argmin(np.linalg.norm(gpath - pose[:2], axis=1)))
            target = gpath[min(i + int(round(dwa.lookahead / 0.1)), len(gpath) - 1)]
            vel = np.zeros_like(pvel) if planner == "dwa_static" else pvel
            v, w = dwa.command(pose, v_prev, w_prev, target, ppos, vel, static_dist, res,
                               robot.radius, dt)
            path = gpath
        v_prev, w_prev = v, w
        if abs(v) < 0.05:
            freeze += dt
        new_pose, _ = robot.step(pose, v, w, dt)
        if not disc_collides(world.occ, res, new_pose[0], new_pose[1], robot.radius):
            driven += float(np.linalg.norm(new_pose[:2] - pose[:2]))
            pose = new_pose
        crowd.step(pose[:2], robot.radius, dt)
        clr = float(np.min(np.linalg.norm(crowd.pos - pose[:2], axis=1))) \
            - robot.radius - PED_RADIUS
        min_clr = min(min_clr, clr)
        if clr < 0:
            if not in_contact:
                collisions += 1
                j = int(np.argmin(np.linalg.norm(crowd.pos - pose[:2], axis=1)))
                u = crowd.pos[j] - pose[:2]
                heading = np.array([np.cos(pose[2]), np.sin(pose[2])])
                if v * float(heading @ u) / max(float(np.linalg.norm(u)), 1e-6) > 0.05:
                    collisions_moving += 1  # the robot was driving into the person
            in_contact = True
        else:
            in_contact = False
        if record_every and k % record_every == 0:
            frames.append(CrowdFrame(t, pose.copy(), crowd.pos.copy(),
                                     None if path is None else path.copy()))
    return CrowdResult(seed=world.seed, planner=planner, n_peds=n, reached=reached,
                       collisions=collisions, collisions_moving=collisions_moving,
                       sim_time=t, freeze_time=freeze, min_clearance=float(min_clr),
                       driven_length=driven, wall_time=time.perf_counter() - t0,
                       frames=frames)

