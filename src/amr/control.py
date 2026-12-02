"""Pure-pursuit path-tracking controller for a differential-drive robot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amr.planning import Path
from amr.robot import wrap_angle


@dataclass
class PurePursuit:
    """Pure pursuit with curvature-dependent speed and rotate-in-place.

    Given a look-ahead point at distance ``L`` with bearing ``alpha`` in the
    robot frame, the arc through the robot and the look-ahead point has
    curvature ``kappa = 2 sin(alpha) / L``; we command ``w = v * kappa``.
    Forward speed is reduced on tight curves (``v = v_max / (1 + k_c |kappa|)``)
    and when approaching the goal. If the look-ahead point is far behind the
    robot (``|alpha| > rotate_threshold``) the robot turns on the spot instead.
    """

    lookahead: float = 0.45
    v_max: float = 0.5
    w_max: float = 1.8
    k_curv: float = 0.6
    rotate_threshold: float = np.deg2rad(70.0)
    goal_slowdown: float = 0.6  # distance [m] within which to slow down
    progress_idx: int = 0

    def reset(self) -> None:
        self.progress_idx = 0

    def lookahead_point(self, pose: np.ndarray, path: Path) -> np.ndarray:
        # closest point, only searching forward from the last progress index
        window = path[self.progress_idx : self.progress_idx + 40]
        d = np.linalg.norm(window - pose[:2], axis=1)
        self.progress_idx += int(np.argmin(d))
        rest = path[self.progress_idx :]
        dist = np.linalg.norm(rest - pose[:2], axis=1)
        beyond = np.nonzero(dist >= self.lookahead)[0]
        return rest[beyond[0]] if len(beyond) else path[-1]

    def command(self, pose: np.ndarray, path: Path) -> tuple[float, float]:
        target = self.lookahead_point(pose, path)
        dx, dy = target - pose[:2]
        alpha = wrap_angle(float(np.arctan2(dy, dx)) - float(pose[2]))
        L = max(float(np.hypot(dx, dy)), 1e-6)
        if abs(alpha) > self.rotate_threshold:
            return 0.0, float(np.sign(alpha)) * self.w_max * 0.8
        kappa = 2.0 * np.sin(alpha) / L
        v = self.v_max / (1.0 + self.k_curv * abs(kappa))
        d_goal = float(np.linalg.norm(path[-1] - pose[:2]))
        v *= float(np.clip(d_goal / self.goal_slowdown, 0.3, 1.0))
        w = float(np.clip(v * kappa, -self.w_max, self.w_max))
        if abs(v * kappa) > self.w_max:  # keep the arc: slow down instead of under-steering
            v = self.w_max / abs(kappa)
        return float(v), w
