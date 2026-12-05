"""Live 3-D MuJoCo viewer for the edge-case scenarios.

The episode is simulated first with the chosen method (a few seconds), then played back
in real time in MuJoCo's interactive viewer (``mujoco.viewer.launch_passive``): orbit,
pan and zoom with the mouse while it runs. Planned paths, the goal, glass detections and
particles are drawn as extra geoms in the viewer's user scene.

On macOS the passive viewer needs the ``mjpython`` launcher that ships with MuJoCo:

    mjpython scripts/view.py                         # crowd, ORCA, 24 people
    mjpython scripts/view.py crowd --planner dwa_tuned --peds 32 --seed 3
    mjpython scripts/view.py glass --method glass_aware
    mjpython scripts/view.py kidnap --method multi_hypothesis

On Linux / Windows use ``python`` instead of ``mjpython``.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
from numpy.typing import NDArray

from amr.crowd import make_crowd_world, run_crowd_episode
from amr.glass import make_glass_world, run_glass_episode
from amr.kidnap import run_kidnap_episode
from amr.mj_scene import MjWorld
from amr.world import make_maze

F64 = NDArray[np.float64]


@dataclass
class Frame:
    t: float
    pose: F64
    peds: F64 | None = None
    path: F64 | None = None
    points: F64 | None = None  # particles
    ghost: F64 | None = None  # estimated pose
    cells: NDArray[np.bool_] | None = None  # glass detections


def _add_geom(scn: Any, gtype: int, size: list[float], pos: list[float],
              rgba: tuple[float, float, float, float]) -> Any:
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64),
                        np.asarray(pos, dtype=np.float64), np.eye(3).reshape(-1),
                        np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1
    return g


def draw_overlay(scn: Any, f: Frame, goal: tuple[float, float] | None, res: float) -> None:
    scn.ngeom = 0
    if goal is not None:
        _add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.22, 0.005, 0.0],
                  [goal[0], goal[1], 0.006], (0.1, 0.8, 0.2, 0.8))
    if f.path is not None and len(f.path) > 1:
        pts = f.path[:: max(1, len(f.path) // 60)]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            g = _add_geom(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0],
                          (1.0, 0.5, 0.0, 1.0))
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.025,
                                     np.array([a[0], a[1], 0.02]), np.array([b[0], b[1], 0.02]))
    if f.cells is not None:
        ys, xs = np.nonzero(f.cells)
        for iy, ix in zip(ys, xs, strict=True):
            _add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [res / 2, res / 2, 0.01],
                      [(ix + 0.5) * res, (iy + 0.5) * res, 0.012], (0.9, 0.1, 0.1, 0.8))
    if f.points is not None:
        for p in f.points:
            _add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0], [p[0], p[1], 0.06],
                      (0.1, 0.65, 0.15, 1.0))
    if f.ghost is not None:
        _add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.22, 0.12, 0.0],
                  [f.ghost[0], f.ghost[1], 0.12], (0.85, 0.1, 0.85, 0.55))


def simulate(a: argparse.Namespace) -> tuple[MjWorld, list[Frame], tuple[float, float] | None,
                                              float, str]:
    if a.case == "crowd":
        cw = make_crowd_world(a.seed, a.peds)
        r = run_crowd_episode(cw, a.planner, record_every=1, ped_robot_gain=0.0 if a.oblivious
                              else 5.0)
        mj = MjWorld.from_grid(cw.occ, cw.res, n_peds=a.peds)
        frames = [Frame(f.t, f.pose, peds=f.peds, path=f.path) for f in r.frames]
        msg = (f"crowd seed {a.seed}, {a.peds} people, planner {a.planner}: "
               f"reached={r.reached} in {r.sim_time:.1f} s, contacts={r.collisions}, "
               f"frozen {r.freeze_time:.1f} s")
        return mj, frames, cw.goal, cw.res, msg
    if a.case == "glass":
        gw = make_glass_world(a.seed)
        g = run_glass_episode(gw, a.method, record_every=1)
        mj = MjWorld.from_grid(gw.opaque, gw.res, gw.glass)
        frames = [Frame(f.t, f.pose, path=f.path,
                        cells=f.glass_cells if a.method != "baseline" else None)
                  for f in g.frames]
        msg = (f"glass seed {a.seed}, {a.method}: reached={g.reached} in {g.sim_time:.1f} s, "
               f"collisions={g.collisions}")
        return mj, frames, gw.goal, gw.res, msg
    world = make_maze(a.seed)
    k = run_kidnap_episode(world, a.method, record_every=1)
    mj = MjWorld.from_grid(world.occ, world.res)
    frames = [Frame(t, pose, points=parts[::3], ghost=est) for t, pose, est, parts in k.frames]
    msg = (f"kidnap seed {a.seed}, {a.method}: recovered={k.recovered} "
           f"(after {k.recovery_time:.1f} s), final error {k.final_error:.2f} m")
    return mj, frames, None, world.res, msg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="?", default="crowd", choices=["crowd", "glass", "kidnap"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--planner", default="orca",
                    choices=["static", "dwa_static", "dwa_cv", "dwa_tuned", "orca"])
    ap.add_argument("--peds", type=int, default=24)
    ap.add_argument("--oblivious", action="store_true", help="people ignore the robot")
    ap.add_argument("--method", default=None,
                    help="glass: baseline|glass_aware; kidnap: mcl|augmented|multi_hypothesis")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
    ap.add_argument("--loop", action="store_true", help="replay until the window is closed")
    a = ap.parse_args()
    if a.method is None:
        a.method = "glass_aware" if a.case == "glass" else "multi_hypothesis"
    print("simulating ...", flush=True)
    mj, frames, goal, res, msg = simulate(a)
    print(msg, flush=True)
    dt = frames[1].t - frames[0].t if len(frames) > 1 else 0.1
    with mujoco.viewer.launch_passive(mj.model, mj.data) as viewer:
        viewer.opt.geomgroup[:] = 1
        stat = mj.model.stat
        viewer.cam.lookat[:] = [float(stat.center[0]), float(stat.center[1]), 0.0]
        viewer.cam.distance = 12.0
        viewer.cam.elevation = -60.0
        while viewer.is_running():
            for f in frames:
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                mj.set_robot(f.pose)
                if f.peds is not None:
                    mj.set_peds(f.peds)
                mj.sync()
                with viewer.lock():
                    draw_overlay(viewer.user_scn, f, goal, res)
                viewer.sync()
                time.sleep(max(0.0, dt / a.speed - (time.perf_counter() - t0)))
            if not a.loop:  # hold the last frame until the window is closed
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.05)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
