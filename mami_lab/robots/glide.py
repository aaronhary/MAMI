"""Smooth motion toward a target that may move, jump, or arrive late.

Everything here moves like a critically damped spring with a top speed: it picks up speed and slows down gently, never
overshoots, and takes a new target at any moment without a jolt. All parts of one motion share one factor when a limit
is reached, so they set off and arrive together and the way there stays straight.

- `spring`: one step of it, for a vector.
- `Glide` (lead mode): the TCP glides toward the hand's pose; every tick the IK takes the joints one small step along
  with it (`track`), always from its own last answer. The joints' top speed slows the whole motion down, never one
  joint. The arm itself is not in the loop: what it trails is the servos' business (accuracy.ServoCorrector).

JointSmoother (safety.py) is the same for joint targets.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

POS_M_S, TURN_RAD_S = 0.6, math.radians(240.0)  # the TCP's top speed: a quick hand; the joints' limit comes first
MISS_M = 0.005  # out of reach the TCP's target stays this close to where the arm gets, or it would have to come back


def spring(e: np.ndarray, v: np.ndarray, hz: float, dt: float, top: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
    """(step, new speed) toward a target e away, moving at v; hz: the spring's corner. No part of v goes above `top`,
    and the start is as gentle as the stop."""
    w = 2 * math.pi * hz
    n = max(1, math.ceil(w * dt / 0.25))  # stable and accurate at any corner
    h = dt / n
    x, v = np.zeros_like(e), v.copy()
    for _ in range(n):
        d = e - x
        far = float(np.max(np.abs(d))) * w / (2 * top)
        if far > 1.0:
            d = d / far  # beyond that distance the spring pulls no harder: it settles at the top speed
        a = w * w * d - 2 * w * v
        most = float(np.max(np.abs(a))) / (0.6 * w * top)  # slowing down never takes more than half the speed * w
        if most > 1.0:
            a = a / most
        v = v + a * h
        x = x + v * h
    return x, v


class Glide:
    """The TCP on its smooth way to the target, and the joints that take it there."""

    def __init__(self, kin, q: dict[str, float]):
        self.kin = kin
        self.q = {j: float(q[j]) for j in kin.limits() if j in q}  # the joints asked for (degrees)
        self.X = kin.fk(self.q)  # where the TCP should be by now
        self.v = np.zeros(6)  # its speed (m/s, rad/s), over the top speeds: 1 is full speed
        self.aim = self.X  # where it was to go in the last tick, whether the arm could or not
        self.tip = self.X[:3, 3]  # where the joints put it
        self.away = 0.0  # how far the arm has moved away from the target, on balance (m): see safety.check_approach

    def _next(self, T: np.ndarray, hz: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
        top = np.array([POS_M_S] * 3 + [TURN_RAD_S] * 3)
        e = np.concatenate([T[:3, 3] - self.X[:3, 3], Rotation.from_matrix(T[:3, :3] @ self.X[:3, :3].T).as_rotvec()])
        x, v = spring(e / top, self.v, hz, dt, 1.0)
        return x * top, v

    def __call__(self, T: np.ndarray, dt: float, hz: float, vmax_deg_s: float, **track):
        """One tick toward T: the IK's answer for it (joints not faster than vmax_deg_s)."""
        x, v = self._next(T, hz, dt)
        most = vmax_deg_s * dt
        k = 1.0
        q, res, far = self._try(x, most, 1.0, track)
        if far > most > 0:  # a joint too fast: the TCP's place comes first, the gripper turns with the speed left over
            all_q, all_far = q, far
            q, res, far = self._try(x, most, 0.0, track)
            for _ in range(3):
                if far <= most:
                    break
                k *= max(0.2, 0.95 * most / far)  # not enough even for that: less of the way, for all joints
                q, res, far = self._try(k * x, most, 0.0, track)
            if k == 1.0:
                f = (most - far) / max(all_far - far, 1e-9)
                q = {j: q[j] + f * (all_q[j] - q[j]) for j in q}
                far = max(abs(q[j] - self.q[j]) for j in q)
        s = min(1.0, most / far) if far > 0 else 1.0
        self.q = {j: self.q[j] + s * (q[j] - self.q[j]) for j in self.q}
        self.v = v * (1 + k) / 2  # slower, but not from a standstill again when the way is free
        tip = self.kin.fk(self.q)[:3, 3]
        nearer = float(np.linalg.norm(self.tip - T[:3, 3]) - np.linalg.norm(tip - T[:3, 3]))
        self.tip, self.away = tip, max(0.0, self.away - nearer)
        X = self.aim = self._along(k * x)
        miss = X[:3, 3] - res.T_B_reached[:3, 3]
        m = float(np.linalg.norm(miss))
        if m > MISS_M:
            X = X.copy()
            X[:3, 3] = res.T_B_reached[:3, 3] + miss * (MISS_M / m)
        self.X = X
        return res

    def _along(self, x: np.ndarray) -> np.ndarray:
        X = self.X.copy()
        X[:3, 3] += x[:3]
        X[:3, :3] = Rotation.from_rotvec(x[3:]).as_matrix() @ X[:3, :3]
        return X

    def _try(self, x: np.ndarray, most: float, turn: float, track: dict):
        res = self.kin.track(self.q, self._along(x), most, turn, **track)
        return res.q, res, max(abs(res.q[j] - self.q[j]) for j in self.q)
