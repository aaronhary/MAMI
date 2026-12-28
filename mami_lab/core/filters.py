"""One Euro filter (Casiez et al. 2012) for scalars, vectors and orientations.

Orientation is filtered on the unit quaternion with slerp toward the measurement, with the
cutoff driven by angular speed. Timestamps are seconds (any monotonic origin).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    """Vector One Euro filter."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, t: float, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x is None or self._t is None or t <= self._t:
            if self._x is None or self._t is None:
                self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return self._x.copy()
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = _alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x.copy()


class OneEuroQuat:
    """One Euro on orientation: slerp toward the measurement; cutoff from angular speed."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._q: Rotation | None = None
        self._w = 0.0
        self._t: float | None = None

    def __call__(self, t: float, q_xyzw) -> np.ndarray:
        meas = Rotation.from_quat(q_xyzw)
        if self._q is None or self._t is None:
            self._q, self._t = meas, t
            return self._q.as_quat()
        if t <= self._t:
            return self._q.as_quat()
        dt = t - self._t
        w = (self._q.inv() * meas).magnitude() / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._w = a_d * w + (1 - a_d) * self._w
        a = _alpha(self.min_cutoff + self.beta * self._w, dt)
        self._q = Slerp([0.0, 1.0], Rotation.concatenate([self._q, meas]))([a])[0]
        self._t = t
        return self._q.as_quat()


class PoseFilter:
    """One Euro on position + orientation of a 4x4 pose."""

    def __init__(
        self, min_cutoff: float = 1.0, beta: float = 0.05, rot_min_cutoff: float = 1.0, rot_beta: float = 0.05
    ):
        self.pos = OneEuro(min_cutoff, beta)
        self.rot = OneEuroQuat(rot_min_cutoff, rot_beta)

    def reset(self) -> None:
        self.pos.reset()
        self.rot.reset()

    def __call__(self, t: float, T: np.ndarray) -> np.ndarray:
        out = np.eye(4)
        out[:3, 3] = self.pos(t, T[:3, 3])
        out[:3, :3] = Rotation.from_quat(self.rot(t, Rotation.from_matrix(T[:3, :3]).as_quat())).as_matrix()
        return out
