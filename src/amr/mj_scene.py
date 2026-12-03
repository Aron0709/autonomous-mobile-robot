"""MuJoCo 3-D scene built from an occupancy grid, plus a MuJoCo-native lidar and sonar.

The 2-D grid world is extruded into a MuJoCo model:

* opaque obstacle cells are merged into as few axis-aligned boxes as possible
  (geom group 0);
* *glass* cells become translucent boxes in geom group 3, which the lidar's
  diffuse pass ignores (see :class:`MjRangeSensors`);
* the robot (geom group 2) and pedestrians (group 1) are mocap bodies: their
  poses are written by the 2-D simulation every step and MuJoCo is used for
  ray casting (``mj_multiRay``) and rendering, not for contact dynamics.

The robot is kinematic on purpose: the navigation stack under test outputs a
body twist ``(v, w)``, and the diff-drive model in :mod:`amr.robot` integrates
it with wheel slip, exactly as in the 2-D benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from amr.grid import BoolGrid

WALL_HEIGHT = 0.7
LIDAR_Z = 0.3
GROUP_OPAQUE, GROUP_PED, GROUP_ROBOT, GROUP_GLASS = 0, 1, 2, 3


def merge_rectangles(occ: BoolGrid) -> list[tuple[int, int, int, int]]:
    """Greedy cover of the True cells by disjoint rectangles ``(row0, col0, rows, cols)``."""
    todo = occ.copy()
    h, w = occ.shape
    rects = []
    for r in range(h):
        c = 0
        while c < w:
            if not todo[r, c]:
                c += 1
                continue
            c1 = c
            while c1 < w and todo[r, c1]:
                c1 += 1
            r1 = r + 1
            while r1 < h and todo[r1, c:c1].all():
                r1 += 1
            todo[r:r1, c:c1] = False
            rects.append((r, c, r1 - r, c1 - c))
            c = c1
    return rects


def _boxes(occ: BoolGrid, res: float, prefix: str, rgba: str, group: int) -> list[str]:
    out = []
    for i, (r, c, nr, nc) in enumerate(merge_rectangles(occ)):
        cx, cy = (c + nc / 2) * res, (r + nr / 2) * res
        sx, sy = nc * res / 2, nr * res / 2
        out.append(
            f'<geom name="{prefix}{i}" type="box" pos="{cx:.3f} {cy:.3f} {WALL_HEIGHT / 2}" '
            f'size="{sx:.3f} {sy:.3f} {WALL_HEIGHT / 2}" rgba="{rgba}" group="{group}" '
            f'contype="0" conaffinity="0"/>'
        )
    return out


def build_mjcf(opaque: BoolGrid, res: float, glass: BoolGrid | None = None,
               n_peds: int = 0, robot_radius: float = 0.2, ped_radius: float = 0.25) -> str:
    """Return an MJCF string for the grid world."""
    h, w = opaque.shape
    W, H = w * res, h * res
    geoms = _boxes(opaque, res, "wall", "0.55 0.55 0.6 1", GROUP_OPAQUE)
    if glass is not None and glass.any():
        geoms += _boxes(glass, res, "glass", "0.55 0.85 1.0 0.28", GROUP_GLASS)
    peds = []
    for i in range(n_peds):
        peds.append(
            f'<body name="ped{i}" mocap="true" pos="{-5 - i} -5 0">'
            f'<geom type="cylinder" size="{ped_radius} 0.55" pos="0 0 0.55" '
            f'rgba="0.95 0.6 0.25 1" group="{GROUP_PED}" contype="0" conaffinity="0"/>'
            f'<geom type="sphere" size="0.13" pos="0 0 1.25" rgba="0.95 0.8 0.65 1" '
            f'group="{GROUP_PED}" contype="0" conaffinity="0"/></body>'
        )
    r = robot_radius
    return f"""
<mujoco model="amr_scene">
  <visual>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45"/>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.92 0.9" rgb2="0.85 0.85 0.83"
             width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="{W:.1f} {H:.1f}" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="{W / 2} {H / 2} 8" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <geom name="floor" type="plane" pos="{W / 2} {H / 2} 0" size="{W / 2 + 1} {H / 2 + 1} 0.1"
          material="floor" group="4" contype="0" conaffinity="0"/>
    {"".join(geoms)}
    <body name="robot" mocap="true" pos="0 0 0">
      <geom type="cylinder" size="{r} 0.09" pos="0 0 0.12" rgba="0.15 0.35 0.85 1"
            group="{GROUP_ROBOT}" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.06 0.04" pos="0 0 {LIDAR_Z - 0.04}" rgba="0.1 0.1 0.1 1"
            group="{GROUP_ROBOT}" contype="0" conaffinity="0"/>
      <geom type="box" size="0.06 0.03 0.02" pos="{r - 0.05} 0 0.23" rgba="1 1 1 1"
            group="{GROUP_ROBOT}" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.05 0.04" pos="0 {r * 0.9} 0.05" euler="90 0 0"
            rgba="0.1 0.1 0.1 1" group="{GROUP_ROBOT}" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.05 0.04" pos="0 {-r * 0.9} 0.05" euler="90 0 0"
            rgba="0.1 0.1 0.1 1" group="{GROUP_ROBOT}" contype="0" conaffinity="0"/>
    </body>
    {"".join(peds)}
  </worldbody>
</mujoco>
"""


@dataclass
class MjWorld:
    """A compiled MuJoCo model of a grid world with mocap robot / pedestrians."""

    model: mujoco.MjModel
    data: mujoco.MjData
    n_peds: int

    @classmethod
    def from_grid(cls, opaque: BoolGrid, res: float, glass: BoolGrid | None = None,
                  n_peds: int = 0, robot_radius: float = 0.2) -> MjWorld:
        m = mujoco.MjModel.from_xml_string(build_mjcf(opaque, res, glass, n_peds, robot_radius))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return cls(model=m, data=d, n_peds=n_peds)

    @property
    def robot_body(self) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot"))

    def set_robot(self, pose: NDArray[np.float64]) -> None:
        mid = self.model.body_mocapid[self.robot_body]
        self.data.mocap_pos[mid] = [pose[0], pose[1], 0.0]
        th = float(pose[2])
        self.data.mocap_quat[mid] = [np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]

    def set_peds(self, xy: NDArray[np.float64]) -> None:
        for i in range(self.n_peds):
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ped{i}"))
            mid = self.model.body_mocapid[bid]
            self.data.mocap_pos[mid] = [xy[i, 0], xy[i, 1], 0.0]

    def sync(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)

    def ray_cast(self, origin: NDArray[np.float64], dirs: NDArray[np.float64],
                 groups: tuple[int, ...], cutoff: float,
                 want_normals: bool = False
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Cast rays (``dirs`` is (n, 3) unit vectors) against the given geom groups.

        Returns ranges (``cutoff`` where nothing is hit) and optionally hit normals.
        """
        n = len(dirs)
        gg = np.zeros(6, dtype=np.uint8)
        for g in groups:
            gg[g] = 1
        geomid = np.zeros(n, dtype=np.int32)
        dist = np.zeros(n, dtype=np.float64)
        normal = np.zeros(3 * n, dtype=np.float64) if want_normals else None
        mujoco.mj_multiRay(self.model, self.data, origin.astype(np.float64),
                           np.ascontiguousarray(dirs, dtype=np.float64).reshape(-1), gg, 1,
                           self.robot_body, geomid, dist, normal, n, cutoff)
        dist[(geomid < 0) | (dist < 0) | (dist > cutoff)] = cutoff
        return dist, None if normal is None else normal.reshape(n, 3)


@dataclass
class MjRangeSensors:
    """Lidar and ultrasonic sensors implemented with ``mj_multiRay``.

    **Lidar, glass model.** A time-of-flight lidar sees glass only through a
    *specular* reflection: when the beam hits the pane close to its normal the
    mirror reflection goes straight back to the receiver, otherwise the pulse is
    transmitted (or reflected away) and the beam reports whatever is behind the
    glass. Implemented as two ray passes: a diffuse pass that ignores the glass
    group, and a glass-only pass that returns the hit normal; a glass hit
    replaces the diffuse range when the incidence angle is below
    ``specular_deg`` (with probability ``specular_prob``).

    **Sonar.** Ultrasound reflects off glass like off any wall. Each sonar is
    a ``cone_deg`` wide cone, modelled by ``n_sub`` rays; it reports the
    nearest echo over the whole cone.
    """

    world: MjWorld
    n_beams: int = 180
    max_range: float = 4.0
    range_std: float = 0.02
    dropout_prob: float = 0.01
    specular_deg: float = 10.0
    specular_prob: float = 0.9
    sonar_angles: tuple[float, ...] = (-0.6, -0.3, 0.0, 0.3, 0.6)
    sonar_cone_deg: float = 25.0
    sonar_range: float = 2.5
    sonar_std: float = 0.03
    sonar_sub: int = 9
    rng: np.random.Generator | None = None

    def __post_init__(self) -> None:
        if self.rng is None:
            self.rng = np.random.default_rng(0)

    @property
    def angles(self) -> NDArray[np.float64]:
        return np.linspace(-np.pi, np.pi, self.n_beams, endpoint=False, dtype=np.float64)

    def _dirs(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)

    def lidar(self, pose: NDArray[np.float64], with_glass: bool = True
              ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Noisy lidar scan; also returns which beams were specular glass returns."""
        assert self.rng is not None
        origin = np.array([pose[0], pose[1], LIDAR_Z])
        dirs = self._dirs(self.angles + pose[2])
        r, _ = self.world.ray_cast(origin, dirs, (GROUP_OPAQUE, GROUP_PED), self.max_range)
        spec = np.zeros(self.n_beams, dtype=bool)
        if with_glass:
            rg, nrm = self.world.ray_cast(origin, dirs, (GROUP_GLASS,), self.max_range, True)
            assert nrm is not None
            cos_inc = np.abs(np.sum(nrm * dirs, axis=1))
            spec = (rg < r) & (cos_inc > np.cos(np.deg2rad(self.specular_deg))) \
                & (self.rng.random(self.n_beams) < self.specular_prob)
            r = np.where(spec, rg, r)
        no_echo = r >= self.max_range
        r = r + self.range_std * self.rng.standard_normal(r.shape)
        r = np.clip(r, 0.0, self.max_range - 1e-3)
        r[no_echo | (self.rng.random(r.shape) < self.dropout_prob)] = self.max_range
        return r, spec

    def sonar(self, pose: NDArray[np.float64]) -> NDArray[np.float64]:
        """Nearest echo in each sonar cone (``sonar_range`` if nothing)."""
        assert self.rng is not None
        half = np.deg2rad(self.sonar_cone_deg) / 2
        sub = np.linspace(-half, half, self.sonar_sub)
        a = (np.asarray(self.sonar_angles)[:, None] + sub[None, :]).reshape(-1) + pose[2]
        origin = np.array([pose[0], pose[1], 0.2])
        r, _ = self.world.ray_cast(origin, self._dirs(a),
                                   (GROUP_OPAQUE, GROUP_PED, GROUP_GLASS), self.sonar_range)
        r = r.reshape(len(self.sonar_angles), self.sonar_sub).min(axis=1)
        hit = r < self.sonar_range
        r[hit] += self.sonar_std * self.rng.standard_normal(int(hit.sum()))
        return np.asarray(np.clip(r, 0.0, self.sonar_range), dtype=np.float64)
