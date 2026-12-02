"""Seeded random maze / obstacle world generator (ground truth)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from amr.grid import BoolGrid, dilate, world_to_cell


@dataclass
class World:
    """Ground-truth occupancy grid plus the start and goal for one episode."""

    occ: BoolGrid  # True = obstacle
    res: float  # metres per cell
    start: tuple[float, float, float]  # x, y, theta
    goal: tuple[float, float]
    seed: int

    @property
    def width(self) -> float:
        return self.occ.shape[1] * self.res

    @property
    def height(self) -> float:
        return self.occ.shape[0] * self.res

    def is_occupied(self, x: float, y: float) -> bool:
        iy, ix = world_to_cell(x, y, self.res)
        h, w = self.occ.shape
        if not (0 <= iy < h and 0 <= ix < w):
            return True
        return bool(self.occ[iy, ix])

    def add_box(self, cx: float, cy: float, half: float) -> None:
        """Add an axis-aligned square obstacle (used for 'surprise' obstacles)."""
        y0, x0 = world_to_cell(cx - half, cy - half, self.res)
        y1, x1 = world_to_cell(cx + half, cy + half, self.res)
        h, w = self.occ.shape
        self.occ[max(y0, 0) : min(y1 + 1, h), max(x0, 0) : min(x1 + 1, w)] = True


def reachable(occ: BoolGrid, res: float, a: tuple[float, float], b: tuple[float, float],
              robot_radius: float) -> bool:
    """BFS on the configuration space (obstacles dilated by the robot radius)."""
    cspace = dilate(occ, robot_radius / res + 0.5)
    sa = world_to_cell(a[0], a[1], res)
    sb = world_to_cell(b[0], b[1], res)
    if cspace[sa] or cspace[sb]:
        return False
    h, w = occ.shape
    seen = np.zeros_like(occ)
    seen[sa] = True
    q: deque[tuple[int, int]] = deque([sa])
    while q:
        iy, ix = q.popleft()
        if (iy, ix) == sb:
            return True
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = iy + dy, ix + dx
            if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and not cspace[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    return False


def make_maze(
    seed: int,
    n_cells: int = 8,
    cell_size: float = 1.2,
    res: float = 0.1,
    loop_fraction: float = 0.12,
    n_boxes: int = 6,
    robot_radius: float = 0.2,
    min_clearance: float = 0.15,
) -> World:
    """Generate a perfect maze with a recursive back-tracker, then add loops and boxes.

    * walls are one grid cell thick and sit on the maze-cell boundaries;
    * ``loop_fraction`` of the remaining interior walls are knocked down so that
      there are alternative routes (needed for re-planning to be meaningful);
    * ``n_boxes`` small square obstacles are dropped inside random maze cells;
      a box is rejected if it would disconnect start from goal for a robot
      ``min_clearance`` larger than the real one, so boxes never create a
      bottleneck that only fits the robot with millimetres to spare.
    """
    rng = np.random.default_rng(seed)
    px = int(round(cell_size / res))
    size = n_cells * px + 1
    occ = np.zeros((size, size), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True

    # walls[i, j, k]: k=0 -> wall to the east of cell (i, j), k=1 -> wall to the north
    east = np.ones((n_cells, n_cells), dtype=bool)
    north = np.ones((n_cells, n_cells), dtype=bool)
    visited = np.zeros((n_cells, n_cells), dtype=bool)
    stack = [(0, 0)]
    visited[0, 0] = True
    while stack:
        i, j = stack[-1]  # i = row (y), j = col (x)
        nbrs = [(i + di, j + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= i + di < n_cells and 0 <= j + dj < n_cells and not visited[i + di, j + dj]]
        if not nbrs:
            stack.pop()
            continue
        ni, nj = nbrs[rng.integers(len(nbrs))]
        if ni == i + 1:
            north[i, j] = False
        elif ni == i - 1:
            north[ni, nj] = False
        elif nj == j + 1:
            east[i, j] = False
        else:
            east[ni, nj] = False
        visited[ni, nj] = True
        stack.append((ni, nj))

    # knock down extra walls to create loops
    candidates = [("e", i, j) for i in range(n_cells) for j in range(n_cells - 1) if east[i, j]]
    candidates += [("n", i, j) for i in range(n_cells - 1) for j in range(n_cells) if north[i, j]]
    n_remove = int(loop_fraction * len(candidates))
    for idx in rng.choice(len(candidates), size=n_remove, replace=False):
        kind, i, j = candidates[idx]
        if kind == "e":
            east[i, j] = False
        else:
            north[i, j] = False

    for i in range(n_cells):
        for j in range(n_cells):
            y0, x0 = i * px, j * px
            if east[i, j] and j < n_cells - 1:
                occ[y0 : y0 + px + 1, x0 + px] = True
            if north[i, j] and i < n_cells - 1:
                occ[y0 + px, x0 : x0 + px + 1] = True

    corners = [(0, 0), (n_cells - 1, n_cells - 1), (0, n_cells - 1), (n_cells - 1, 0)]
    k = int(rng.integers(4))
    si, sj = corners[k]
    gi, gj = corners[[1, 0, 3, 2][k]]
    sx, sy = (sj * px + px / 2) * res, (si * px + px / 2) * res
    gx, gy = (gj * px + px / 2) * res, (gi * px + px / 2) * res
    start_theta = float(rng.uniform(-np.pi, np.pi))

    placed = 0
    attempts = 0
    while placed < n_boxes and attempts < 20 * n_boxes:
        attempts += 1
        i, j = int(rng.integers(n_cells)), int(rng.integers(n_cells))
        if (i, j) in ((si, sj), (gi, gj)):
            continue
        half_px = int(rng.integers(1, 3))  # box side 0.3 or 0.5 m
        cy = i * px + int(rng.integers(2 + half_px, px - 1 - half_px))
        cx = j * px + int(rng.integers(2 + half_px, px - 1 - half_px))
        trial = occ.copy()
        trial[cy - half_px : cy + half_px + 1, cx - half_px : cx + half_px + 1] = True
        if reachable(trial, res, (sx, sy), (gx, gy), robot_radius + min_clearance):
            occ = trial
            placed += 1

    return World(occ=occ, res=res, start=(sx, sy, start_theta), goal=(gx, gy), seed=seed)
