"""Record one episode and render it to a GIF (plus a PNG of a chosen frame).

Example:
    python scripts/make_gif.py --seed 7 --surprise --out media/demo.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

from amr.render import render_gif, render_png
from amr.sim import SimConfig, run_episode
from amr.world import make_maze


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--localization", choices=["truth", "odom", "pf"], default="truth")
    ap.add_argument("--surprise", action="store_true")
    ap.add_argument("--every", type=int, default=5, help="record every k-th 0.1 s step")
    ap.add_argument("--out", type=Path, default=Path("media/demo.gif"))
    ap.add_argument("--png-frame", type=float, default=0.5, help="fraction of the run for the PNG")
    a = ap.parse_args()
    world = make_maze(a.seed)
    res = run_episode(world, SimConfig(localization=a.localization,  # type: ignore[arg-type]
                                       surprise_obstacle=a.surprise, record_every=a.every))
    print(f"reached={res.reached} t={res.sim_time:.1f}s driven={res.driven_length:.2f}m "
          f"optimal={res.optimal_length:.2f}m collisions={res.collisions} "
          f"replans={res.replans} frames={len(res.frames)} loc_rmse={res.loc_rmse:.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    render_gif(world, res.frames, a.out)
    i = min(len(res.frames) - 1, int(a.png_frame * len(res.frames)))
    render_png(world, res.frames, i, a.out.with_suffix(".png"))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB) and {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
