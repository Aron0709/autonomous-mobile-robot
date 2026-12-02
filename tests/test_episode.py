"""End-to-end smoke test: the full sense-map-plan-act loop reaches the goal."""

from __future__ import annotations

from amr.sim import SimConfig, run_episode
from amr.world import make_maze


def test_episode_reaches_goal_without_collision() -> None:
    world = make_maze(3, n_cells=4)
    res = run_episode(world, SimConfig(max_time=120.0))
    assert res.reached
    assert res.collisions == 0
    assert res.length_ratio < 2.5
    assert res.map_accuracy > 0.9


def test_particle_filter_episode_stays_localised() -> None:
    world = make_maze(5, n_cells=4)
    res = run_episode(world, SimConfig(max_time=120.0, localization="pf", n_particles=150))
    assert res.reached
    assert res.loc_rmse < 0.2
