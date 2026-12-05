"""ORCA (optimal reciprocal collision avoidance) for a differential-drive robot.

Van den Berg, Guy, Lin & Manocha, "Reciprocal n-body collision avoidance"
(ISRR 2009). For every neighbour the set of relative velocities that lead to a
collision within ``time_horizon`` seconds (the truncated velocity-obstacle
cone) is computed, and the smallest change ``u`` that takes the current
relative velocity out of it defines a half-plane of permitted velocities,
shifted by ``responsibility * u``. The new velocity is the one closest to the
preferred velocity inside the intersection of all half-planes and the
max-speed disc. That is a 2-D linear program, solved with the incremental
randomised algorithm of the RVO2 library (``linear_program_1/2/3``,
re-implemented here). If the program is infeasible (dense crowd), program 3
returns the velocity that violates the half-planes least.

Pedestrians here do not run ORCA. They follow the social-force model and only
partly yield, so the robot's share of the avoidance (``responsibility``) is a
tuning knob: 0.5 is the textbook reciprocal split, 1.0 is a plain velocity
obstacle (the robot does all the work).

The holonomic ORCA velocity is turned into a unicycle command by turning
towards it and driving with the speed component along the current heading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
EPS = 1e-5


@dataclass
class Line:
    """Half-plane boundary: velocities ``v`` with ``det(direction, point - v) <= 0`` are allowed
    (the permitted side is to the left of ``direction``)."""

    point: F64
    direction: F64


def _det(a: F64, b: F64) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def linear_program_1(lines: list[Line], i: int, radius: float, opt: F64, direction_opt: bool
                     ) -> F64 | None:
    """Optimise on line ``i`` subject to lines ``0..i-1`` and the speed disc."""
    li = lines[i]
    dot = float(li.point @ li.direction)
    disc = dot * dot + radius * radius - float(li.point @ li.point)
    if disc < 0.0:
        return None  # the speed disc does not reach this line
    sq = float(np.sqrt(disc))
    t_left, t_right = -dot - sq, -dot + sq
    for j in range(i):
        lj = lines[j]
        denom = _det(li.direction, lj.direction)
        numer = _det(lj.direction, li.point - lj.point)
        if abs(denom) <= EPS:
            if numer < 0.0:
                return None  # parallel and on the wrong side
            continue
        t = numer / denom
        if denom >= 0.0:
            t_right = min(t_right, t)
        else:
            t_left = max(t_left, t)
        if t_left > t_right:
            return None
    if direction_opt:
        t = t_right if float(opt @ li.direction) > 0.0 else t_left
    else:
        t = float(np.clip(li.direction @ (opt - li.point), t_left, t_right))
    return np.asarray(li.point + t * li.direction, dtype=np.float64)


def linear_program_2(lines: list[Line], radius: float, opt: F64, direction_opt: bool
                     ) -> tuple[int, F64]:
    """Closest point to ``opt`` in all half-planes. Returns ``(index of failure or len, v)``."""
    if direction_opt:
        result = opt * radius
    elif float(opt @ opt) > radius * radius:
        result = opt / float(np.linalg.norm(opt)) * radius
    else:
        result = opt.copy()
    for i, li in enumerate(lines):
        if _det(li.direction, li.point - result) > 0.0:
            r = linear_program_1(lines, i, radius, opt, direction_opt)
            if r is None:
                return i, result
            result = r
    return len(lines), result


def linear_program_3(lines: list[Line], n_obstacle: int, begin: int, radius: float,
                     result: F64) -> F64:
    """Infeasible case: minimise the largest violation of the agent half-planes."""
    distance = 0.0
    for i in range(begin, len(lines)):
        li = lines[i]
        if _det(li.direction, li.point - result) > distance:
            proj = lines[:n_obstacle]
            for j in range(n_obstacle, i):
                lj = lines[j]
                det = _det(li.direction, lj.direction)
                if abs(det) <= EPS:
                    if float(li.direction @ lj.direction) > 0.0:
                        continue
                    point = 0.5 * (li.point + lj.point)
                else:
                    point = li.point + (_det(lj.direction, li.point - lj.point) / det) \
                        * li.direction
                d = lj.direction - li.direction
                proj = proj + [Line(point, d / max(float(np.linalg.norm(d)), EPS))]
            opt = np.array([-li.direction[1], li.direction[0]])
            n, r = linear_program_2(proj, radius, opt, True)
            if n >= len(proj):
                result = r
            distance = _det(li.direction, li.point - result)
    return result


def orca_line(rel_pos: F64, rel_vel: F64, combined_radius: float, time_horizon: float,
              dt: float, responsibility: float, own_vel: F64) -> Line:
    """ORCA half-plane for one neighbour (``rel_pos = p_other - p_self``,
    ``rel_vel = v_self - v_other``)."""
    dist_sq = float(rel_pos @ rel_pos)
    r_sq = combined_radius**2
    if dist_sq > r_sq:
        w = rel_vel - rel_pos / time_horizon
        w_len_sq = float(w @ w)
        dot1 = float(w @ rel_pos)
        if dot1 < 0.0 and dot1 * dot1 > r_sq * w_len_sq:
            # closest point is on the cut-off circle
            w_len = float(np.sqrt(w_len_sq))
            unit_w = w / w_len
            direction = np.array([unit_w[1], -unit_w[0]])
            u = (combined_radius / time_horizon - w_len) * unit_w
        else:
            # closest point is on one of the two legs of the cone
            leg = float(np.sqrt(dist_sq - r_sq))
            if _det(rel_pos, w) > 0.0:
                direction = np.array([rel_pos[0] * leg - rel_pos[1] * combined_radius,
                                      rel_pos[0] * combined_radius + rel_pos[1] * leg]) / dist_sq
            else:
                direction = -np.array([rel_pos[0] * leg + rel_pos[1] * combined_radius,
                                       -rel_pos[0] * combined_radius + rel_pos[1] * leg]) / dist_sq
            u = float(rel_vel @ direction) * direction - rel_vel
    else:
        # already overlapping: get out within one time step
        w = rel_vel - rel_pos / dt
        w_len = max(float(np.linalg.norm(w)), EPS)
        unit_w = w / w_len
        direction = np.array([unit_w[1], -unit_w[0]])
        u = (combined_radius / dt - w_len) * unit_w
    return Line(np.asarray(own_vel + responsibility * u, dtype=np.float64),
                np.asarray(direction, dtype=np.float64))


def wall_line(normal_out: F64, gap: float, time_horizon: float) -> Line:
    """Half-plane ``normal_out . v <= gap / time_horizon`` for a static wall in direction
    ``normal_out`` (unit vector from the robot towards the wall) at free distance ``gap``."""
    c = max(gap, 0.0) / time_horizon
    return Line(np.asarray(c * normal_out, dtype=np.float64),
                np.array([-normal_out[1], normal_out[0]], dtype=np.float64))


@dataclass
class ORCA:
    """ORCA velocity selection for a unicycle robot among predicted pedestrians."""

    v_max: float = 0.55
    w_max: float = 1.8
    time_horizon: float = 2.5
    wall_horizon: float = 1.0
    responsibility: float = 0.7
    margin: float = 0.1  # added to the combined radius (tracking noise, unicycle lag)
    k_heading: float = 2.5
    v_reverse: float = 0.0  # allowed reverse speed

    def velocity(self, pos: F64, own_vel: F64, pref_vel: F64, ped_pos: F64, ped_vel: F64,
                 robot_radius: float, ped_radius: float, dt: float,
                 walls: list[tuple[F64, float]] | None = None) -> F64:
        """Holonomic ORCA velocity closest to ``pref_vel``."""
        lines: list[Line] = []
        for n_out, gap in walls or []:
            lines.append(wall_line(n_out, gap - robot_radius, self.wall_horizon))
        n_obst = len(lines)
        r = robot_radius + ped_radius + self.margin
        order: list[int] = (np.argsort(np.linalg.norm(ped_pos - pos, axis=1)).tolist()
                            if len(ped_pos) else [])
        for j in order:
            lines.append(orca_line(ped_pos[j] - pos, own_vel - ped_vel[j], r,
                                   self.time_horizon, dt, self.responsibility, own_vel))
        n, v = linear_program_2(lines, self.v_max, pref_vel, False)
        if n < len(lines):
            v = linear_program_3(lines, n_obst, n, self.v_max, v)
        return np.asarray(v, dtype=np.float64)

    def command(self, state: F64, v0: float, target: F64, ped_pos: F64, ped_vel: F64,
                static_dist: F64, res: float, robot_radius: float, ped_radius: float,
                dt: float) -> tuple[float, float]:
        heading = np.array([np.cos(state[2]), np.sin(state[2])])
        own_vel = v0 * heading
        to_t = target[:2] - state[:2]
        d = float(np.linalg.norm(to_t))
        pref = to_t / max(d, 1e-6) * min(self.v_max, d)
        walls = _nearby_walls(state[:2], static_dist, res, 1.0)
        v = self.velocity(state[:2], own_vel, pref, ped_pos, ped_vel, robot_radius,
                          ped_radius, dt, walls)
        speed = float(np.linalg.norm(v))
        if speed < 1e-3:
            return 0.0, 0.0
        err = float(np.arctan2(v[1], v[0]) - state[2])
        err = (err + np.pi) % (2 * np.pi) - np.pi
        w = float(np.clip(self.k_heading * err, -self.w_max, self.w_max))
        v_cmd = float(np.clip(speed * np.cos(err), -self.v_reverse, self.v_max))
        return v_cmd, w


def _nearby_walls(xy: F64, static_dist: F64, res: float, reach: float
                  ) -> list[tuple[F64, float]]:
    """Up to one wall constraint from the distance-field gradient at the robot."""
    h, w = static_dist.shape
    ix = int(np.clip(xy[0] / res, 1, w - 2))
    iy = int(np.clip(xy[1] / res, 1, h - 2))
    d = float(static_dist[iy, ix])
    if d > reach:
        return []
    gx = float(static_dist[iy, ix + 1] - static_dist[iy, ix - 1])
    gy = float(static_dist[iy + 1, ix] - static_dist[iy - 1, ix])
    g = np.array([-gx, -gy])  # towards the wall
    n = float(np.linalg.norm(g))
    if n < 1e-9:
        return []
    return [(g / n, d)]
