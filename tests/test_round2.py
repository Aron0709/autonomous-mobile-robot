"""Tests for the round-2 crowd planners (tuned DWA, ORCA) and multi-hypothesis relocalisation."""

from __future__ import annotations

import numpy as np
import pytest

from amr.crowd import PED_RADIUS, make_crowd_world, run_crowd_episode, tuned_dwa
from amr.kidnap import MultiHypothesisMCL, cluster_particles, run_kidnap_episode
from amr.orca import ORCA, Line, linear_program_2, orca_line
from amr.robot import integrate_unicycle
from amr.world import make_maze


def test_orca_keeps_preferred_velocity_when_nobody_is_around() -> None:
    v = ORCA().velocity(np.zeros(2), np.zeros(2), np.array([0.5, 0.0]), np.zeros((0, 2)),
                        np.zeros((0, 2)), 0.2, PED_RADIUS, 0.1)
    assert np.allclose(v, [0.5, 0.0])


def test_orca_half_plane_excludes_the_collision_velocity() -> None:
    # person 2 m ahead standing still; driving straight at 1 m/s collides within 2 s
    line = orca_line(np.array([2.0, 0.0]), np.array([1.0, 0.0]), 0.5, 2.0, 0.1, 1.0,
                     np.array([1.0, 0.0]))
    assert _det(line.direction, line.point - np.array([1.0, 0.0])) > 0  # forbidden
    assert _det(line.direction, line.point - np.array([0.0, 0.0])) <= 0  # stopping is fine


def _det(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def test_linear_program_respects_all_half_planes() -> None:
    lines = [Line(np.array([0.0, 0.2]), np.array([-1.0, 0.0])),  # v_y <= 0.2
             Line(np.array([0.3, 0.0]), np.array([0.0, 1.0]))]  # v_x <= 0.3
    n, v = linear_program_2(lines, 1.0, np.array([1.0, 1.0]), False)
    assert n == len(lines)
    assert v[0] <= 0.3 + 1e-9 and v[1] <= 0.2 + 1e-9
    assert np.allclose(v, [0.3, 0.2])


@pytest.mark.parametrize("offset", [0.0, 0.15, -0.3])
def test_orca_dodges_an_oncoming_person(offset: float) -> None:
    dist = np.full((40, 120), 5.0)
    orca = ORCA()
    state = np.array([1.0, 2.0, 0.0])
    v = 0.0
    ped = np.array([[6.0, 2.0 + offset]])
    vel = np.array([[-1.0, 0.0]])
    clearance = np.inf
    for _ in range(80):
        v, w = orca.command(state, v, np.array([10.0, 2.0]), ped, vel, dist, 0.1, 0.2,
                            PED_RADIUS, 0.1)
        state = integrate_unicycle(state, v, w, 0.1)
        ped = ped + 0.1 * vel
        clearance = min(clearance, float(np.hypot(*(state[:2] - ped[0]))) - 0.2 - PED_RADIUS)
    assert clearance > 0.0
    assert state[0] > 4.5  # and it kept going


def test_tuned_dwa_does_not_crawl_into_the_goal() -> None:
    """Round-1 DWA slowed to a crawl near the goal (end-point cost punished overshoot)."""
    world = make_crowd_world(0, 1)
    world.ped_pos[:] = [[6.0, 0.5]]  # one person parked against the bottom wall
    world.ped_goal[:] = [[6.0, 0.5]]
    world.ped_speed[:] = 0.0
    old = run_crowd_episode(world, "dwa_cv", max_time=60.0)
    new = run_crowd_episode(world, "dwa_tuned", max_time=60.0)
    assert old.reached and new.reached
    assert new.sim_time < old.sim_time - 3.0
    assert tuned_dwa().progress_cost


@pytest.mark.parametrize("planner", ["dwa_tuned", "orca"])
def test_round2_planners_cross_the_hall(planner: str) -> None:
    res = run_crowd_episode(make_crowd_world(3, 8), planner, max_time=60.0)  # type: ignore[arg-type]
    assert res.reached and res.collisions == 0


def test_cluster_particles_finds_two_modes() -> None:
    rng = np.random.default_rng(0)
    a = np.array([2.0, 2.0, 0.0]) + rng.normal(0, [0.05, 0.05, 0.02], (600, 3))
    b = np.array([6.0, 2.0, np.pi / 2]) + rng.normal(0, [0.05, 0.05, 0.02], (400, 3))
    p = np.vstack([a, b])
    cl = cluster_particles(p, np.full(1000, 1e-3))
    assert len(cl) >= 2
    assert cl[0][0] == pytest.approx(0.6, abs=0.02) and np.allclose(cl[0][1][:2], [2, 2], atol=0.05)
    assert cl[1][0] == pytest.approx(0.4, abs=0.02) and np.allclose(cl[1][1][:2], [6, 2], atol=0.05)


def test_multi_hypothesis_reports_the_heaviest_mode_not_the_mean() -> None:
    world = make_maze(2, n_cells=4)
    mh = MultiHypothesisMCL(world.occ, world.res, 1000, np.array([1.0, 1.0, 0.0]),
                            rng=np.random.default_rng(0))
    mh.relocalizing = True
    mh.best = np.array([1.0, 1.0, 0.0])
    assert np.allclose(mh.estimate(), [1.0, 1.0, 0.0])


def test_multi_hypothesis_recovers_where_augmented_mcl_converges_to_the_wrong_place() -> None:
    world = make_maze(2, n_cells=4)
    kw = dict(n_particles=500, kidnap_at=10.0, after=30.0, n_cells=4)
    aug = run_kidnap_episode(world, "augmented", **kw)  # type: ignore[arg-type]
    res = run_kidnap_episode(world, "multi_hypothesis", **kw)  # type: ignore[arg-type]
    assert aug.wrong_convergence and not aug.recovered  # confidently wrong at the end
    assert res.pre_kidnap_rmse < 0.1
    assert res.injected_before_kidnap == 0  # no false trigger while tracking
    assert res.recovered and res.localized_at_end and not res.wrong_convergence
    assert res.confidently_wrong_time < 1.0


def test_kidnap_targets_are_never_inside_walls() -> None:
    world = make_maze(34)  # dev seed 34 put the robot inside a wall in round 1
    old = run_kidnap_episode(world, "mcl", kidnap_at=5.0, after=1.0, free_targets=False)
    new = run_kidnap_episode(world, "mcl", kidnap_at=5.0, after=1.0)
    assert old.kidnapped_into_wall and not new.kidnapped_into_wall
