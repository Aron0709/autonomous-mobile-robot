"""Costmap construction, A* global planning and path smoothing."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from amr.grid import BoolGrid, FloatGrid, distance_field, world_to_cell

Path = NDArray[np.float64]  # (N, 2) array of world (x, y) way-points

_SQRT2 = math.sqrt(2.0)
_MOVES = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2))


@dataclass
class Costmap:
    """Inflated costmap.

    ``lethal`` marks cells where the robot disc would overlap an obstacle cell,
    i.e. ``d * res < robot_radius + res / 2`` where ``d`` is the Euclidean
    distance (in cells) to the nearest obstacle cell. Outside the lethal zone
    the traversal cost decays exponentially with clearance,

        c(d) = 1 + w * exp(-k * (d*res - r_lethal)),   d*res <= r_inflation,

    which pulls A* towards the middle of corridors without forbidding tight
    passages.
    """

    cost: FloatGrid
    lethal: BoolGrid
    occupied: BoolGrid
    res: float

    @classmethod
    def from_occupancy(cls, occ: BoolGrid, res: float, robot_radius: float,
                       inflation_radius: float = 0.6, weight: float = 8.0,
                       decay: float = 8.0) -> Costmap:
        r_lethal = robot_radius + 0.5 * res
        d = distance_field(occ, inflation_radius / res) * res
        lethal = d < r_lethal
        cost = 1.0 + weight * np.exp(-decay * np.maximum(d - r_lethal, 0.0))
        cost[d > inflation_radius] = 1.0
        cost[lethal] = np.inf
        return cls(cost=cost, lethal=lethal, occupied=occ.copy(), res=res)


def astar(costmap: Costmap, start: tuple[float, float], goal: tuple[float, float],
          escape_radius: float = 0.4) -> Path | None:
    """8-connected A* on ``costmap``; returns world way-points or ``None``.

    Edge cost = step length x mean cell cost of the two cells; heuristic =
    Euclidean distance (admissible because every cell cost is >= 1).
    Lethal cells within ``escape_radius`` of the start or goal are made
    traversable (at a high cost) so the robot can still plan when noise in the
    map puts its own cell, or the goal, inside the inflated zone.
    """
    res = costmap.res
    h, w = costmap.cost.shape
    sy, sx = world_to_cell(*start, res)
    gy, gx = world_to_cell(*goal, res)
    if not (0 <= sy < h and 0 <= sx < w and 0 <= gy < h and 0 <= gx < w):
        return None
    cost = costmap.cost.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    er = escape_radius / res
    for cy, cx in ((sy, sx), (gy, gx)):
        near = ((yy - cy) ** 2 + (xx - cx) ** 2 <= er * er) & costmap.lethal & ~costmap.occupied
        cost[near] = 50.0
    c = cost.reshape(-1).tolist()
    start_i, goal_i = sy * w + sx, gy * w + gx
    g = {start_i: 0.0}
    parent = {start_i: -1}
    closed = bytearray(h * w)
    open_heap: list[tuple[float, int]] = [(0.0, start_i)]
    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if closed[cur]:
            continue
        if cur == goal_i:
            break
        closed[cur] = 1
        cy, cx = divmod(cur, w)
        gc = g[cur]
        ccur = c[cur]
        for dy, dx, step in _MOVES:
            ny, nx = cy + dy, cx + dx
            if ny < 0 or ny >= h or nx < 0 or nx >= w:
                continue
            ni = ny * w + nx
            cn = c[ni]
            if closed[ni] or cn == math.inf:
                continue
            if dy and dx and (c[cy * w + nx] == math.inf or c[ny * w + cx] == math.inf):
                continue  # no corner cutting past lethal cells
            ng = gc + step * 0.5 * (ccur + cn)
            if ng < g.get(ni, math.inf):
                g[ni] = ng
                parent[ni] = cur
                hh = math.hypot(gy - ny, gx - nx)
                heapq.heappush(open_heap, (ng + hh, ni))
    if goal_i not in parent:
        return None
    cells = []
    i = goal_i
    while i != -1:
        cells.append(divmod(i, w))
        i = parent[i]
    cells.reverse()
    pts = np.array([[(cx + 0.5) * res, (cy + 0.5) * res] for cy, cx in cells])
    pts[0] = start
    pts[-1] = goal
    return pts


def path_length(path: Path) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def segment_free(lethal: BoolGrid, res: float, a: NDArray[np.float64],
                 b: NDArray[np.float64]) -> bool:
    """True if the straight segment a-b never enters a lethal cell."""
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.25 * res))) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    p = a[None, :] * (1 - t) + b[None, :] * t
    iy = np.floor(p[:, 1] / res).astype(int)
    ix = np.floor(p[:, 0] / res).astype(int)
    h, w = lethal.shape
    if (iy < 0).any() or (ix < 0).any() or (iy >= h).any() or (ix >= w).any():
        return False
    return not bool(lethal[iy, ix].any())


def shortcut(path: Path, lethal: BoolGrid, res: float) -> Path:
    """Greedy string-pulling: keep only way-points needed for line of sight."""
    if len(path) <= 2:
        return path.copy()
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not segment_free(lethal, res, path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def resample(path: Path, spacing: float) -> Path:
    """Re-sample a poly-line at (approximately) uniform arc-length spacing."""
    if len(path) < 2:
        return path.copy()
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(np.ceil(s[-1] / spacing)) + 1)
    si = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(si, s, path[:, 0]), np.interp(si, s, path[:, 1])], axis=1)


def smooth(path: Path, lethal: BoolGrid, res: float, w_data: float = 0.1,
           w_smooth: float = 0.3, iters: int = 200, tol: float = 1e-4) -> Path:
    """Gradient-descent smoothing of a way-point path.

    Minimises  sum_i w_data |y_i - x_i|^2 + w_smooth |y_{i-1} - 2 y_i + y_{i+1}|^2
    (x = original, y = smoothed, end-points fixed) with the per-point update

        y_i <- y_i + w_data (x_i - y_i) + w_smooth (y_{i-1} + y_{i+1} - 2 y_i).

    Any update that would move a point into a lethal cell is rejected, so the
    smoothed path stays collision-free with respect to the costmap.
    """
    if len(path) <= 2:
        return path.copy()
    x = path
    y = path.copy()
    h, w = lethal.shape
    for _ in range(iters):
        upd = w_data * (x[1:-1] - y[1:-1]) + w_smooth * (y[:-2] + y[2:] - 2 * y[1:-1])
        cand = y[1:-1] + upd
        iy = np.clip(np.floor(cand[:, 1] / res).astype(int), 0, h - 1)
        ix = np.clip(np.floor(cand[:, 0] / res).astype(int), 0, w - 1)
        ok = ~lethal[iy, ix]
        y[1:-1][ok] = cand[ok]
        if float(np.abs(upd[ok]).sum()) < tol:
            break
    return y


def plan(costmap: Costmap, start: tuple[float, float], goal: tuple[float, float],
         spacing: float = 0.1) -> Path | None:
    """Full global-planning pipeline: A* -> resample -> gradient smoothing."""
    raw = astar(costmap, start, goal)
    if raw is None:
        return None
    return smooth(resample(raw, spacing), costmap.lethal, costmap.res)


def optimal_length(occ: BoolGrid, res: float, robot_radius: float,
                   start: tuple[float, float], goal: tuple[float, float]) -> float | None:
    """Reference shortest collision-free path length on the *ground-truth* map.

    A* with zero clearance penalty (pure geometric shortest path in the
    configuration space) followed by string pulling, which approximates the
    any-angle shortest path and removes the 8-connected grid bias.
    """
    cm = Costmap.from_occupancy(occ, res, robot_radius, weight=0.0)
    raw = astar(cm, start, goal, escape_radius=0.0)
    if raw is None:
        return None
    return path_length(shortcut(raw, cm.lethal, res))
