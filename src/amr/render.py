"""Matplotlib rendering of recorded episodes (PNG frames and GIF)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path as FsPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

from amr.sim import Frame  # noqa: E402
from amr.world import World  # noqa: E402

PATH_COLOR = "#e4572e"
TRAIL_COLOR = "#2e86ab"
RAY_COLOR = "#f2c14e"


def _robot(ax: plt.Axes, pose: np.ndarray, color: str, radius: float = 0.2) -> None:
    ax.add_patch(Circle((pose[0], pose[1]), radius, fc=color, ec="black", lw=0.8, zorder=5))
    ax.plot([pose[0], pose[0] + radius * 1.3 * np.cos(pose[2])],
            [pose[1], pose[1] + radius * 1.3 * np.sin(pose[2])], color="black", lw=1.4, zorder=6)


def draw_frame(fig: Figure, world: World, frames: Sequence[Frame], i: int,
               title: str = "") -> None:
    fig.clf()
    f = frames[i]
    ext = (0.0, world.width, 0.0, world.height)
    trail = np.array([fr.true_pose[:2] for fr in frames[: i + 1]])
    est_trail = np.array([fr.est_pose[:2] for fr in frames[: i + 1]])
    ax1, ax2 = fig.subplots(1, 2)
    # left: ground truth world + lidar
    ax1.imshow(np.where(f.gt_occ, 0.15, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower",
               extent=ext, interpolation="nearest")
    p = f.true_pose
    for x, y in f.scan_xy[::2]:
        ax1.plot([p[0], x], [p[1], y], color=RAY_COLOR, lw=0.5, alpha=0.55, zorder=2)
    ax1.scatter(f.scan_xy[:, 0], f.scan_xy[:, 1], s=2, c="#d1495b", zorder=3)
    ax1.plot(trail[:, 0], trail[:, 1], color=TRAIL_COLOR, lw=1.5, zorder=4)
    _robot(ax1, p, TRAIL_COLOR)
    ax1.set_title("ground truth + simulated lidar", fontsize=10)
    # right: robot's belief
    prob = 1.0 - 1.0 / (1.0 + np.exp(f.logodds))
    ax2.imshow(1.0 - prob, cmap="gray", vmin=0, vmax=1, origin="lower", extent=ext,
               interpolation="nearest")
    if f.path is not None:
        ax2.plot(f.path[:, 0], f.path[:, 1], color=PATH_COLOR, lw=1.8, zorder=4,
                 label="planned path")
    ax2.plot(est_trail[:, 0], est_trail[:, 1], color=TRAIL_COLOR, lw=1.2, zorder=4,
             label="driven")
    if f.particles is not None:
        ax2.scatter(f.particles[:, 0], f.particles[:, 1], s=1, c="#7b2cbf", zorder=6)
    _robot(ax2, f.est_pose, TRAIL_COLOR)
    ax2.set_title("occupancy grid (log-odds) + A* plan", fontsize=10)
    for ax in (ax1, ax2):
        ax.plot(*world.goal, marker="*", ms=16, color="#3bb273", mec="black", zorder=7)
        ax.set_xlim(0, world.width)
        ax.set_ylim(0, world.height)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    ax2.legend(loc="lower right", fontsize=7, framealpha=0.8)
    fig.suptitle(title or f"seed {world.seed}   t = {f.t:5.1f} s", fontsize=11)
    fig.tight_layout()


def render_png(world: World, frames: Sequence[Frame], i: int, out: str | FsPath,
               dpi: int = 90) -> None:
    fig = plt.figure(figsize=(9, 4.8))
    draw_frame(fig, world, frames, i)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def render_gif(world: World, frames: Sequence[Frame], out: str | FsPath, dpi: int = 70,
               fps: int = 10, hold_last: int = 15) -> None:
    """Render every frame to an (adaptive-palette) GIF."""
    fig = plt.figure(figsize=(9, 4.8))
    images: list[Image.Image] = []
    for i in range(len(frames)):
        draw_frame(fig, world, frames, i)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
        img = Image.fromarray(rgba[..., :3]).convert("P", palette=Image.Palette.ADAPTIVE,
                                                       colors=64)
        images.append(img)
    plt.close(fig)
    images += [images[-1]] * hold_last
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / fps),
                   loop=0, optimize=True)
