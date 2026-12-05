"""Fast tests for the edge-case modules: MuJoCo scene/sensors, glass, crowds, kidnapping."""

from __future__ import annotations

import os

import numpy as np
import pytest

from amr.crowd import DWA, PED_RADIUS, PedTracker, make_crowd_world, run_crowd_episode
from amr.glass import GlassAwareMap, make_glass_world, run_glass_episode
from amr.kidnap import run_kidnap_episode
from amr.lidar import Lidar
from amr.mj_scene import MjRangeSensors, MjWorld, merge_rectangles
from amr.robot import integrate_unicycle
from amr.world import make_maze


def glass_box() -> tuple[np.ndarray, np.ndarray]:
    opaque = np.zeros((50, 60), dtype=bool)
    opaque[0, :] = opaque[-1, :] = opaque[:, 0] = opaque[:, -1] = True
    glass = np.zeros_like(opaque)
    glass[1:-1, 30] = True  # vertical pane at x = 3.0-3.1 m
    return opaque, glass


def test_merge_rectangles_covers_cells_exactly() -> None:
    rng = np.random.default_rng(0)
    occ = rng.random((30, 40)) < 0.3
    cover = np.zeros(occ.shape, dtype=int)
    for r, c, nr, nc in merge_rectangles(occ):
        cover[r : r + nr, c : c + nc] += 1
    assert np.array_equal(cover, occ.astype(int))


def test_mujoco_lidar_matches_grid_ray_caster() -> None:
    world = make_maze(2, n_cells=4)
    mj = MjWorld.from_grid(world.occ, world.res)
    sensors = MjRangeSensors(mj, range_std=0.0, dropout_prob=0.0)
    pose = np.array([world.start[0], world.start[1], 0.3])
    mj.set_robot(pose)
    mj.sync()
    r_mj, _ = sensors.lidar(pose, with_glass=False)
    r_grid = Lidar().cast(world.occ, world.res, pose)
    assert np.mean(np.abs(r_mj - r_grid) < 0.01) > 0.97


def test_lidar_sees_glass_only_near_normal_incidence_but_sonar_always() -> None:
    opaque, glass = glass_box()
    mj = MjWorld.from_grid(opaque, 0.1, glass)
    sensors = MjRangeSensors(mj, range_std=0.0, dropout_prob=0.0, specular_prob=1.0,
                             max_range=6.0)
    pose = np.array([1.5, 2.5, 0.0])
    mj.set_robot(pose)
    mj.sync()
    r, spec = sensors.lidar(pose)
    a = sensors.angles
    ahead = int(np.argmin(np.abs(a)))
    oblique = int(np.argmin(np.abs(a - np.deg2rad(30))))
    assert spec[ahead] and abs(r[ahead] - 1.5) < 0.02  # specular echo from the pane
    assert not spec[oblique] and r[oblique] > 4.0  # passes through to the far wall
    sonar = sensors.sonar(pose)
    assert sonar[len(sonar) // 2] == pytest.approx(1.5, abs=0.1)


def test_sonar_marks_only_what_the_lidar_cannot_explain() -> None:
    angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
    pose = np.array([1.05, 2.55, 0.0])
    sonar_a = np.array([0.0])
    m = GlassAwareMap((50, 60), 0.1)
    for _ in range(3):  # lidar sees nothing ahead, sonar hears an echo at 1.0 m
        m.update_sonar(pose, sonar_a, np.deg2rad(25), np.array([1.0]), 2.5, angles,
                       np.full(180, 4.0))
    assert m.glass_sonar[25, 20]  # cell at x = 2.05 m, straight ahead
    m2 = GlassAwareMap((50, 60), 0.1)
    for _ in range(3):  # the lidar also sees a wall at 1.0 m: nothing invisible there
        m2.update_sonar(pose, sonar_a, np.deg2rad(25), np.array([1.0]), 2.5, angles,
                        np.full(180, 1.0))
    assert not m2.glass_sonar.any()


def test_glass_baseline_collides_and_glass_aware_detours() -> None:
    world = make_glass_world(1)
    base = run_glass_episode(world, "baseline", max_time=40.0)
    fix = run_glass_episode(world, "glass_aware", max_time=60.0)
    assert base.glass_collisions > 0
    assert fix.reached and fix.collisions == 0
    assert fix.true_glass_cells_found > 0


def test_glass_aware_map_is_harmless_without_glass() -> None:
    world = make_glass_world(2)
    res = run_glass_episode(world, "glass_aware", with_glass=False, max_time=60.0)
    assert res.reached and res.collisions == 0 and res.false_glass_cells == 0


def test_ped_tracker_estimates_velocity() -> None:
    rng = np.random.default_rng(0)
    tr = PedTracker(1)
    for k in range(60):
        z = np.array([[0.1 * k * 1.0, 2.0]]) + 0.05 * rng.standard_normal((1, 2))
        tr.update(z, 0.1)
    assert tr.vel is not None
    assert tr.vel[0, 0] == pytest.approx(1.0, abs=0.25)
    assert abs(tr.vel[0, 1]) < 0.25


def _head_on(predict: bool, offset: float) -> float:
    """Closed loop: robot vs one oblivious person walking straight at it; min clearance."""
    dist = np.full((40, 120), 5.0)
    dwa = DWA()
    state = np.array([1.0, 2.0, 0.0])
    v = w = 0.0
    ped = np.array([[6.0, 2.0 + offset]])
    vel = np.array([[-1.0, 0.0]])
    clearance = np.inf
    for _ in range(80):
        v, w = dwa.command(state, v, w, np.array([10.0, 2.0]), ped,
                           vel if predict else np.zeros_like(vel), dist, 0.1, 0.2, 0.1)
        state = integrate_unicycle(state, v, w, 0.1)
        ped = ped + 0.1 * vel
        clearance = min(clearance, float(np.hypot(*(state[:2] - ped[0]))) - 0.2 - PED_RADIUS)
    return clearance


@pytest.mark.parametrize("offset", [0.0, 0.15, -0.3])
def test_dwa_needs_prediction_to_dodge_an_oncoming_person(offset: float) -> None:
    assert _head_on(True, offset) > 0.0
    assert _head_on(False, offset) < 0.0


def test_crowd_episode_dwa_cv_reaches_goal() -> None:
    res = run_crowd_episode(make_crowd_world(3, 8), "dwa_cv", max_time=60.0)
    assert res.reached and res.collisions == 0


def test_augmented_mcl_recovers_from_kidnapping_and_plain_mcl_does_not() -> None:
    world = make_maze(2, n_cells=4)
    # round-1 harness (kidnap targets not checked for walls), kept as a regression test
    kw = dict(n_particles=500, kidnap_at=10.0, after=30.0, n_cells=4, free_targets=False)
    plain = run_kidnap_episode(world, "mcl", **kw)  # type: ignore[arg-type]
    aug = run_kidnap_episode(world, "augmented", **kw)  # type: ignore[arg-type]
    assert plain.pre_kidnap_rmse < 0.1 and aug.pre_kidnap_rmse < 0.1
    assert not plain.recovered
    assert aug.recovered
    assert aug.injected_before_kidnap == 0  # no false trigger while tracking


@pytest.mark.skipif(bool(os.environ.get("CI")) and not os.environ.get("MUJOCO_GL"),
                    reason="no OpenGL context on headless CI runners")
def test_mujoco_render_smoke() -> None:
    from amr.mj_render import MjRenderer, Overlay

    opaque, glass = glass_box()
    mj = MjWorld.from_grid(opaque, 0.1, glass)
    try:
        ren = MjRenderer(mj, 64, 48)
    except Exception as exc:  # no OpenGL context (e.g. headless CI)
        pytest.skip(f"no rendering backend: {exc}")
    img = ren.render(Overlay(path=np.array([[1.0, 1.0], [2.0, 2.0]]), goal=(4.0, 2.0)), "x")
    ren.close()
    assert img.shape == (48, 64, 3) and img.std() > 0
