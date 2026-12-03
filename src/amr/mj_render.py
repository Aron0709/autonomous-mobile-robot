"""Off-screen MuJoCo rendering with debug overlays (lidar rays, paths, map cells, particles)."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from amr.grid import BoolGrid
from amr.mj_scene import LIDAR_Z, MjWorld

F64 = NDArray[np.float64]
RGBA = tuple[float, float, float, float]


@dataclass
class Overlay:
    """Things to draw on top of the MuJoCo scene for one frame."""

    rays: tuple[F64, F64] | None = None  # (origin xy, (n, 2) end-points)
    ray_rgba: RGBA = (1.0, 0.75, 0.0, 0.35)
    path: F64 | None = None
    path_rgba: RGBA = (1.0, 0.5, 0.0, 1.0)
    cells: BoolGrid | None = None  # e.g. detected glass, drawn as flat tiles
    cell_rgba: RGBA = (0.9, 0.1, 0.1, 0.8)
    res: float = 0.1
    points: F64 | None = None  # particles (n, 3) x, y, theta
    point_rgba: RGBA = (0.1, 0.65, 0.15, 1.0)
    ghost: F64 | None = None  # estimated pose (x, y, theta)
    goal: tuple[float, float] | None = None
    arrows: list[tuple[F64, F64]] = field(default_factory=list)  # (from xy, to xy)


class MjRenderer:
    def __init__(self, world: MjWorld, width: int = 480, height: int = 360,
                 distance: float = 9.0, elevation: float = -58.0, azimuth: float = 90.0,
                 lookat: tuple[float, float] | None = None) -> None:
        self.world = world
        self.renderer = mujoco.Renderer(world.model, height, width, max_geom=6000)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        stat = world.model.stat
        cx, cy = lookat if lookat is not None else (float(stat.center[0]), float(stat.center[1]))
        self.cam.lookat[:] = [cx, cy, 0.0]
        self.cam.distance = distance
        self.cam.elevation = elevation
        self.cam.azimuth = azimuth
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1  # show the floor (group 4) and glass (group 3) too

    def _add(self, gtype: int, size: list[float], pos: list[float], rgba: RGBA,
             mat: F64 | None = None) -> mujoco.MjvGeom | None:
        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64),
                            np.asarray(pos, dtype=np.float64),
                            (np.eye(3) if mat is None else mat).reshape(-1).astype(np.float64),
                            np.asarray(rgba, dtype=np.float32))
        scn.ngeom += 1
        return g

    def _line(self, a: F64, b: F64, z: float, rgba: RGBA, width: float,
              kind: int = mujoco.mjtGeom.mjGEOM_LINE) -> None:
        g = self._add(kind, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], rgba)
        if g is not None:
            mujoco.mjv_connector(g, kind, width, np.array([a[0], a[1], z]),
                                 np.array([b[0], b[1], z]))

    def render(self, ov: Overlay, label: str = "", sublabel: str = "",
               alert: str = "") -> NDArray[np.uint8]:
        self.renderer.update_scene(self.world.data, self.cam, self.opt)
        if ov.goal is not None:
            self._add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.22, 0.005, 0.0],
                      [ov.goal[0], ov.goal[1], 0.006], (0.1, 0.8, 0.2, 0.8))
        if ov.cells is not None:
            ys, xs = np.nonzero(ov.cells)
            for iy, ix in zip(ys, xs, strict=True):
                self._add(mujoco.mjtGeom.mjGEOM_BOX, [ov.res / 2, ov.res / 2, 0.01],
                          [(ix + 0.5) * ov.res, (iy + 0.5) * ov.res, 0.012], ov.cell_rgba)
        if ov.path is not None and len(ov.path) > 1:
            pts = ov.path[:: max(1, len(ov.path) // 60)]
            pts = np.vstack([pts, ov.path[-1:]])
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                self._line(a, b, 0.02, ov.path_rgba, 0.025, mujoco.mjtGeom.mjGEOM_CAPSULE)
        if ov.rays is not None:
            o, ends = ov.rays
            for e in ends:
                self._line(o, e, LIDAR_Z, ov.ray_rgba, 1.0)
        if ov.points is not None:
            for p in ov.points:
                self._add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.055, 0.0, 0.0],
                          [p[0], p[1], 0.06], ov.point_rgba)
        if ov.ghost is not None:
            gx, gy, gth = ov.ghost
            self._add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.22, 0.12, 0.0], [gx, gy, 0.12],
                      (0.85, 0.1, 0.85, 0.55))
            tip = np.array([gx + 0.4 * np.cos(gth), gy + 0.4 * np.sin(gth)])
            self._line(np.array([gx, gy]), tip, 0.22, (0.9, 0.2, 0.9, 0.9), 0.03,
                       mujoco.mjtGeom.mjGEOM_CAPSULE)
        for a, b in ov.arrows:
            self._line(a, b, 1.0, (0.9, 0.1, 0.1, 0.9), 0.02, mujoco.mjtGeom.mjGEOM_CAPSULE)
        img = self.renderer.render()
        return annotate(img, label, sublabel, alert)

    def close(self) -> None:
        self.renderer.close()


def annotate(img: NDArray[np.uint8], label: str, sublabel: str = "",
             alert: str = "") -> NDArray[np.uint8]:
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 34], fill=(20, 20, 20))
    d.text((8, 4), label, fill=(255, 255, 255), font=font)
    d.text((8, 19), sublabel, fill=(200, 200, 200), font=font)
    if alert:
        d.rectangle([im.width - 120, 40, im.width - 8, 62], fill=(200, 20, 20))
        d.text((im.width - 112, 45), alert, fill=(255, 255, 255), font=font)
    return np.asarray(im, dtype=np.uint8)


def save_gif(frames: list[NDArray[np.uint8]], path: str, fps: int = 10) -> None:
    ims = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
           for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0,
                optimize=True)
