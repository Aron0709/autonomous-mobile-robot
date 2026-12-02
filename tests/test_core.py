"""Fast unit tests for the simulator, mapper, planner and controller."""

from __future__ import annotations

import numpy as np
import pytest

from amr.control import PurePursuit
from amr.grid import dilate, distance_field
from amr.lidar import Lidar
from amr.mapping import OccupancyGridMap
from amr.planning import Costmap, astar, path_length, plan, segment_free, shortcut
from amr.robot import DiffDriveRobot, integrate_unicycle, wrap_angle
from amr.world import make_maze, reachable


def empty_room(n: int = 60) -> np.ndarray:
    occ = np.zeros((n, n), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    return occ


def test_maze_is_deterministic_and_solvable() -> None:
    a, b = make_maze(3), make_maze(3)
    assert np.array_equal(a.occ, b.occ) and a.start == b.start
    assert not np.array_equal(a.occ, make_maze(4).occ)
    assert reachable(a.occ, a.res, a.start[:2], a.goal, 0.2)


def test_distance_field_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    occ = rng.random((30, 30)) < 0.03
    d = distance_field(occ, 6.0)
    ys, xs = np.nonzero(occ)
    gy, gx = np.mgrid[0:30, 0:30]
    brute = np.min(np.hypot(gy[..., None] - ys, gx[..., None] - xs), axis=-1)
    near = brute <= 6.0
    assert np.allclose(d[near], brute[near])
    assert (d[~near] > 6.0).all()
    assert np.array_equal(dilate(occ, 2.0), brute <= 2.0)


def test_lidar_matches_fine_ray_marching() -> None:
    world = make_maze(1)
    lidar = Lidar()
    rng = np.random.default_rng(0)
    for _ in range(10):
        while True:
            p = np.array([*rng.uniform(0.3, world.width - 0.3, 2), rng.uniform(-np.pi, np.pi)])
            if not world.is_occupied(p[0], p[1]):
                break
        exact = lidar.cast(world.occ, world.res, p)
        a = lidar.angles + p[2]
        ts = np.arange(0.002, lidar.max_range, 0.002)
        ix = np.floor((p[0] + np.cos(a)[:, None] * ts) / world.res).astype(int)
        iy = np.floor((p[1] + np.sin(a)[:, None] * ts) / world.res).astype(int)
        h, w = world.occ.shape
        hit = world.occ[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
        brute = np.where(hit.any(1), ts[np.argmax(hit, 1)], lidar.max_range)
        # fine marching can only over-estimate (by <= one step) or miss a corner sliver
        assert np.mean(np.abs(exact - brute) < 0.003) > 0.99


def test_lidar_noise_never_creates_phantom_hits() -> None:
    occ = np.zeros((100, 100), dtype=bool)  # nothing within 4 m of the centre
    lidar = Lidar(rng=np.random.default_rng(0))
    r = lidar.scan(occ, 0.1, np.array([5.0, 5.0, 0.0]))
    assert np.all(r == lidar.max_range)


def test_mapping_converges_on_simple_room() -> None:
    occ = empty_room(50)
    occ[20:30, 30] = True
    lidar = Lidar(rng=np.random.default_rng(0))
    m = OccupancyGridMap(occ.shape, 0.1)
    pose = np.array([2.0, 2.5, 0.0])
    for _ in range(10):
        m.update(pose, lidar.angles, lidar.scan(occ, 0.1, pose), lidar.max_range)
    known = m.known
    assert (m.occupied[known] == occ[known]).mean() > 0.97
    assert m.occupied[25, 30] and m.free[25, 20]


def test_astar_optimal_in_open_space_and_avoids_walls() -> None:
    occ = empty_room(60)
    cm = Costmap.from_occupancy(occ, 0.1, 0.2, weight=0.0)
    p = astar(cm, (1.05, 1.05), (4.95, 4.95))
    assert p is not None
    assert path_length(p) == pytest.approx(np.hypot(3.9, 3.9), rel=0.03)
    occ[:45, 30] = True  # wall with a gap at the top
    cm = Costmap.from_occupancy(occ, 0.1, 0.2)
    p = plan(cm, (1.0, 1.0), (5.0, 1.0))
    assert p is not None
    iy = np.floor(p[:, 1] / 0.1).astype(int)
    ix = np.floor(p[:, 0] / 0.1).astype(int)
    assert not cm.lethal[iy, ix].any()
    assert p[:, 1].max() > 4.5  # had to go round the wall


def test_astar_reports_no_path() -> None:
    occ = empty_room(40)
    occ[:, 20] = True
    cm = Costmap.from_occupancy(occ, 0.1, 0.2)
    assert astar(cm, (1.0, 2.0), (3.0, 2.0)) is None


def test_shortcut_keeps_line_of_sight() -> None:
    occ = empty_room(60)
    occ[:40, 30] = True
    cm = Costmap.from_occupancy(occ, 0.1, 0.2)
    raw = astar(cm, (1.0, 1.0), (5.0, 1.0))
    assert raw is not None
    sc = shortcut(raw, cm.lethal, 0.1)
    assert len(sc) < len(raw)
    assert path_length(sc) <= path_length(raw)
    for a, b in zip(sc[:-1], sc[1:], strict=True):
        assert segment_free(cm.lethal, 0.1, a, b)


def test_unicycle_integration_arc() -> None:
    pose = np.zeros(3)
    for _ in range(100):  # quarter circle, radius 1 m
        pose = integrate_unicycle(pose, np.pi / 2 / 10, np.pi / 2 / 10, 0.1)
    assert pose == pytest.approx([1.0, 1.0, np.pi / 2], abs=1e-6)
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)


def test_odometry_drifts_but_stays_close() -> None:
    robot = DiffDriveRobot(rng=np.random.default_rng(0))
    true = odom = np.zeros(3)
    for _ in range(200):
        true, (v, w) = robot.step(true, 0.4, 0.2, 0.1)
        odom = integrate_unicycle(odom, v, w, 0.1)
    err = np.linalg.norm(true[:2] - odom[:2])
    assert 0.0 < err < 1.0


def test_pure_pursuit_tracks_straight_line() -> None:
    path = np.stack([np.linspace(0, 5, 51), np.zeros(51)], axis=1)
    ctrl = PurePursuit()
    pose = np.array([0.0, 0.3, 0.0])
    for _ in range(150):
        v, w = ctrl.command(pose, path)
        pose = integrate_unicycle(pose, v, w, 0.1)
    assert abs(pose[1]) < 0.05
    assert pose[0] > 4.5
