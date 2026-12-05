"""Render side-by-side 3-D MuJoCo GIFs (baseline vs fix) for the three edge cases.

Examples:
    python scripts/make_edge_gifs.py glass --seed 3
    python scripts/make_edge_gifs.py crowd --seed 1
    python scripts/make_edge_gifs.py kidnap --seed 1
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from numpy.typing import NDArray

from amr.crowd import make_crowd_world, run_crowd_episode
from amr.glass import make_glass_world, run_glass_episode
from amr.kidnap import run_kidnap_episode
from amr.mj_render import MjRenderer, Overlay, save_gif
from amr.mj_scene import MjWorld
from amr.world import make_maze

U8 = NDArray[np.uint8]


def _pad(seq: list, n: int) -> list:  # type: ignore[type-arg]
    return seq[:n] + [seq[-1]] * max(0, n - len(seq))


def glass_gif(seed: int, out: str, max_frames: int = 100) -> None:
    world = make_glass_world(seed)
    runs = {m: run_glass_episode(world, m, record_every=5)  # type: ignore[arg-type]
            for m in ("baseline", "glass_aware")}
    titles = {"baseline": "BASELINE: lidar-only occupancy map",
              "glass_aware": "FIX: lidar inconsistency + sonar fused into the map"}
    n = min(max_frames, max(len(r.frames) for r in runs.values()))
    panels: dict[str, list[U8]] = {}
    for m, r in runs.items():
        mj = MjWorld.from_grid(world.opaque, world.res, world.glass)
        ren = MjRenderer(mj, 400, 300, distance=8.5, elevation=-58, azimuth=75,
                         lookat=(5.0, 3.2))
        imgs = []
        angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
        for f in _pad(r.frames, n):
            mj.set_robot(f.pose)
            mj.sync()
            a = angles[::4] + f.pose[2]
            rr = f.scan[::4]
            ends = np.stack([f.pose[0] + rr * np.cos(a), f.pose[1] + rr * np.sin(a)], axis=1)
            ov = Overlay(rays=(f.pose[:2], ends), path=f.path,
                         cells=f.glass_cells if m != "baseline" else None, goal=world.goal)
            status = "GOAL REACHED" if r.reached and f is r.frames[-1] else ""
            imgs.append(ren.render(ov, titles[m], f"t = {f.t:5.1f} s   collisions: {f.collisions}",
                                   "COLLISION" if f.collided else status))
        ren.close()
        panels[m] = imgs
    frames = [np.concatenate([a, b], axis=1)
              for a, b in zip(panels["baseline"], panels["glass_aware"], strict=True)]
    save_gif(frames, out)


CROWD_TITLES = {"static": "BASELINE: people = static obstacles (A* + stop)",
                "dwa_static": "BASELINE: DWA, people static",
                "dwa_cv": "ROUND 1: DWA + constant-velocity prediction",
                "dwa_tuned": "ROUND 2: tuned predictive DWA",
                "orca": "ROUND 2: ORCA velocity obstacles"}


def crowd_gif(seed: int, out: str, n_peds: int = 24, max_frames: int = 130,
              planners: tuple[str, str] = ("static", "dwa_cv")) -> None:
    world = make_crowd_world(seed, n_peds)
    runs = {p: run_crowd_episode(world, p, record_every=5)  # type: ignore[arg-type]
            for p in planners}
    titles = CROWD_TITLES
    n = min(max_frames, max(len(r.frames) for r in runs.values()))
    panels: dict[str, list[U8]] = {}
    for p, r in runs.items():
        mj = MjWorld.from_grid(world.occ, world.res, n_peds=n_peds)
        ren = MjRenderer(mj, 360, 270, distance=10.5, elevation=-62, azimuth=90,
                         lookat=(6.0, 3.6))
        imgs = []
        frozen = 0.0
        prev = r.frames[0].pose
        for i, f in enumerate(_pad(r.frames, n)):
            mj.set_robot(f.pose)
            mj.set_peds(f.peds)
            mj.sync()
            moving = float(np.linalg.norm(f.pose[:2] - prev[:2])) > 0.025
            done = i >= len(r.frames) - 1
            if not moving and not done:
                frozen += 0.5
            prev = f.pose
            alert = "GOAL REACHED" if done and r.reached else ("" if moving else "FROZEN")
            t_show = min(f.t, r.frames[-1].t)
            imgs.append(ren.render(Overlay(path=f.path, goal=world.goal), titles[p],
                                   f"t = {t_show:5.1f} s   frozen: {frozen:4.1f} s", alert))
        ren.close()
        panels[p] = imgs
    frames = [np.concatenate([a, b], axis=1)
              for a, b in zip(panels[planners[0]], panels[planners[1]], strict=True)]
    save_gif(frames, out)


KIDNAP_TITLES = {"mcl": "BASELINE: standard MCL (magenta = estimate)",
                 "augmented": "ROUND 1: augmented MCL (w_slow / w_fast injection)",
                 "multi_hypothesis": "ROUND 2: multi-hypothesis relocalisation"}


def kidnap_gif(seed: int, out: str, t_from: float = 14.0, t_to: float = 50.0,
               methods: tuple[str, str] = ("mcl", "augmented")) -> None:
    world = make_maze(seed)
    runs = {m: run_kidnap_episode(world, m, record_every=5, after=t_to - 20.0)  # type: ignore[arg-type]
            for m in methods}
    titles = KIDNAP_TITLES
    panels: dict[str, list[U8]] = {}
    for m, r in runs.items():
        mj = MjWorld.from_grid(world.occ, world.res)
        ren = MjRenderer(mj, 400, 360, distance=13.5, elevation=-80, azimuth=90,
                         lookat=(4.85, 4.75))
        imgs = []
        for t, pose, est, parts in r.frames:
            if t < t_from or t > t_to:
                continue
            mj.set_robot(pose)
            mj.sync()
            err = float(np.hypot(*(est[:2] - pose[:2])))
            alert = "KIDNAPPED" if 20.0 <= t < 23.0 else ("LOST" if err > 0.5 else "")
            imgs.append(ren.render(Overlay(points=parts[::2], ghost=est), titles[m],
                                   f"t = {t:5.1f} s   estimate error: {err:5.2f} m", alert))
        ren.close()
        panels[m] = imgs
    n = min(len(v) for v in panels.values())
    frames = [np.concatenate([a, b], axis=1)
              for a, b in zip(panels[methods[0]][:n], panels[methods[1]][:n], strict=True)]
    save_gif(frames, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["glass", "crowd", "kidnap"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--round2", action="store_true",
                    help="crowd: round-1 dwa_cv vs ORCA; kidnap: augmented vs multi-hypothesis")
    ap.add_argument("--peds", type=int, default=24)
    ap.add_argument("--t-to", type=float, default=50.0, help="kidnap: last time shown")
    a = ap.parse_args()
    suffix = "_round2" if a.round2 else "_mujoco"
    out = a.out or os.path.join("media", f"{a.case}{suffix}.gif")
    if a.case == "glass":
        glass_gif(a.seed, out)
    elif a.case == "crowd":
        crowd_gif(a.seed, out, n_peds=a.peds,
                  planners=("dwa_cv", "orca") if a.round2 else ("static", "dwa_cv"))
    else:
        kidnap_gif(a.seed, out, t_to=a.t_to,
                   methods=("augmented", "multi_hypothesis") if a.round2 else ("mcl", "augmented"))
    print("wrote", out, os.path.getsize(out) // 1024, "KiB")


if __name__ == "__main__":
    main()
