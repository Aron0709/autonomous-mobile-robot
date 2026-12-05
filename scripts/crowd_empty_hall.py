"""Diagnostic for the round-1 DWA slowness: drive the crowd hall with (almost) nobody in it.

One pedestrian is parked against the bottom wall far from the route, so every planner
drives the same open 10 m crossing. Writes results/edge_cases/crowd_empty_hall.json.

    python scripts/crowd_empty_hall.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from amr.crowd import make_crowd_world, run_crowd_episode


def main() -> None:
    out = []
    for seed in range(5):  # development seeds
        for planner in ("static", "dwa_static", "dwa_cv", "dwa_tuned", "orca"):
            world = make_crowd_world(seed, 1)
            world.ped_pos[:] = [[6.0, 0.5]]
            world.ped_goal[:] = [[6.0, 0.5]]
            world.ped_speed[:] = 0.0
            r = run_crowd_episode(world, planner, record_every=1)  # type: ignore[arg-type]
            P = np.array([f.pose for f in r.frames])
            speed = np.hypot(*np.diff(P[:, :2], axis=0).T) / 0.1
            to_goal = np.hypot(P[1:, 0] - world.goal[0], P[1:, 1] - world.goal[1])
            out.append({
                "seed": seed, "planner": planner, "reached": r.reached,
                "time_to_goal": r.sim_time, "driven_length": r.driven_length,
                "straight_line": float(np.hypot(world.goal[0] - world.start[0],
                                                world.goal[1] - world.start[1])),
                "mean_speed": float(speed.mean()),
                "mean_speed_last_metre": float(speed[to_goal < 1.0].mean()),
            })
            print(out[-1])
    Path("results/edge_cases").mkdir(parents=True, exist_ok=True)
    Path("results/edge_cases/crowd_empty_hall.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
