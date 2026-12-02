"""Differential-drive kinematics with noisy actuation and noisy wheel odometry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Pose = np.ndarray  # shape (3,): x, y, theta


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def integrate_unicycle(pose: Pose, v: float, w: float, dt: float) -> Pose:
    """Exact integration of the unicycle model over ``dt`` with constant (v, w)."""
    x, y, th = pose
    if abs(w) < 1e-9:
        nx, ny = x + v * dt * np.cos(th), y + v * dt * np.sin(th)
    else:
        r = v / w
        nx = x + r * (np.sin(th + w * dt) - np.sin(th))
        ny = y - r * (np.cos(th + w * dt) - np.cos(th))
    return np.array([nx, ny, wrap_angle(th + w * dt)])


@dataclass
class DiffDriveRobot:
    """A differential-drive robot.

    The commanded body twist (v, w) is converted to wheel speeds. The *true*
    wheel speeds get multiplicative slip noise; the *encoders* see the true
    wheel speeds with additional noise and a small systematic wheel-radius
    error, so integrating them (dead-reckoning) drifts over time.
    """

    radius: float = 0.2  # body radius [m]
    wheel_base: float = 0.3  # [m]
    v_max: float = 0.6
    w_max: float = 2.0
    slip_std: float = 0.02  # relative std of wheel slip
    encoder_std: float = 0.03  # relative std of encoder noise
    radius_bias: tuple[float, float] = (1.01, 0.99)  # (left, right) odometry scale error
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def wheel_speeds(self, v: float, w: float) -> tuple[float, float]:
        half = 0.5 * self.wheel_base
        return v - w * half, v + w * half

    def body_twist(self, vl: float, vr: float) -> tuple[float, float]:
        return 0.5 * (vl + vr), (vr - vl) / self.wheel_base

    def step(self, true_pose: Pose, v_cmd: float, w_cmd: float, dt: float
             ) -> tuple[Pose, tuple[float, float]]:
        """Advance the true pose and return ``(new_true_pose, (v_odom, w_odom))``."""
        v_cmd = float(np.clip(v_cmd, -self.v_max, self.v_max))
        w_cmd = float(np.clip(w_cmd, -self.w_max, self.w_max))
        vl, vr = self.wheel_speeds(v_cmd, w_cmd)
        vl_t = vl * (1 + self.slip_std * self.rng.standard_normal())
        vr_t = vr * (1 + self.slip_std * self.rng.standard_normal())
        v_t, w_t = self.body_twist(vl_t, vr_t)
        new_pose = integrate_unicycle(true_pose, v_t, w_t, dt)
        vl_o = vl_t * self.radius_bias[0] * (1 + self.encoder_std * self.rng.standard_normal())
        vr_o = vr_t * self.radius_bias[1] * (1 + self.encoder_std * self.rng.standard_normal())
        return new_pose, self.body_twist(vl_o, vr_o)
