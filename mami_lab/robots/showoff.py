"""The show ("Animate" in Settings > Hardware): three quick moves that show what the arm can do, back to its start.

1. Still tip: the tool tip stays on one point while the arm swings round it in a cone, one way and then the other.
2. Straight line: the tip runs along straight lines, sideways and then up and down on a slant, and the gripper keeps
   pointing the same way. Held forward like this, only the elbow roll makes that possible: the 5-axis arm leaves it out.
3. Snake: a wave runs through all joints, each a little behind the one before it.

Every move is solved and checked whole before the arm starts (joint limits, table, base, reach). One that does not fit is
made smaller, then left out. Each then runs as fast as its busiest joint allows. The control loop plays it like the
hardware test (robots/hwtest.py), with the same stops.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from mami_lab.robots.hwtest import DT, Planner, Segment, _hold, _minjerk

SPEED_DEG_S = 70.0  # peak speed of a move's busiest joint (at most VMAX_SHARE of the safety's top speed)
VMAX_SHARE = 0.8
FIRM_P, SOFT = 16, 0.5  # servos with a lower P trail further: slower in proportion, down to this share
ACCEL_DEG_S2 = 300.0  # and its peak acceleration (servo_accel 60 allows about 530)
GO_DEG_S = 45.0  # between the moves, and from and to where the arm started
PAUSE_S = 0.25
SAMPLES = 361  # poses solved per move; the ticks in between follow a spline through them
SCALES = (1.0, 0.8, 0.6, 0.4)
EXACT_M, EXACT_DEG = 5e-4, 0.3  # a solved pose is this close to the one wanted, or the move does not fit

MIN_Z_M = 0.06  # tip and wrist above the table
MIN_RADIUS_M = 0.12  # and this far out from the base's foot, below BASE_TOP_M
BASE_TOP_M = 0.16
MAX_REACH_M = 0.36  # the tip no further out than this
WRIST_BACK_M = 0.16  # the wrist lies about this far behind the tip

# where the moves start (LeRobot degrees, the gripper level); the snake sways about its pose
TIP_POSE = {"shoulder_lift": -35.0, "elbow_flex": 25.0, "wrist_flex": 65.0}
LINE_POSE = {"shoulder_lift": -60.0, "elbow_flex": 40.0, "wrist_flex": 50.0}
SNAKE_POSE = {"shoulder_lift": -35.0, "elbow_flex": 10.0, "wrist_flex": 15.0}

CONE_DEG = 28.0
TURNS = 1.25  # round one way, then as many back
LINE_Y_M = 0.12  # to each side
LINE_SLANT_M = (0.04, 0.06, 0.07)  # half of the slanted line: x, y, z
# joint: amplitude (deg), how far behind the wave's start (turns), waves per snake wave
SNAKE = {
    "shoulder_pan": (28.0, 0.0, 0.5),
    "shoulder_lift": (14.0, 0.0, 1.0),
    "elbow_flex": (24.0, 0.18, 1.0),
    "elbow_roll": (35.0, 0.25, 0.5),
    "wrist_flex": (34.0, 0.36, 1.0),
    "wrist_roll": (60.0, 0.45, 0.5),
}
SNAKE_WAVES = 4


def _ramp(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 - 15 * x + 6 * x * x)


def _swell(u, part: float):
    """0 at both ends of the move, 1 in between, rising and falling smoothly over `part` of it."""
    return _ramp(u / part) * _ramp((1 - u) / part)


def cone(T0: np.ndarray, scale: float) -> Callable[[float], np.ndarray]:
    """The tip where T0 has it, the tool leaning over by CONE_DEG in every direction in turn: round one way, then back."""

    def at(u: float) -> np.ndarray:
        phi = 2 * math.pi * TURNS * (1 - math.cos(2 * math.pi * u)) / 2
        lean = math.radians(CONE_DEG) * scale * float(_swell(u, 0.2))
        T = T0.copy()
        T[:3, :3] = Rotation.from_rotvec([lean * math.cos(phi), lean * math.sin(phi), 0.0]).as_matrix() @ T0[:3, :3]
        return T

    return at


def lines(T0: np.ndarray, scale: float) -> Callable[[float], np.ndarray]:
    """Straight through T0: sideways there and back, then along a slant there and back; the orientation never changes."""
    side, slant = np.array([0.0, LINE_Y_M, 0.0]), np.array(LINE_SLANT_M)

    def at(u: float) -> np.ndarray:
        d, v = (side, 2 * u) if u < 0.5 else (slant, 2 * u - 1)
        T = T0.copy()
        T[:3, 3] = T0[:3, 3] + d * scale * math.sin(2 * math.pi * v)
        return T

    return at


class Show(Planner):
    def __init__(self, kin, joints: tuple[str, ...], vmax_deg_s: float = 90.0, servo_p: int = FIRM_P):
        super().__init__(kin, joints)
        firm = min(1.0, max(SOFT, servo_p / FIRM_P))
        self.speed = min(SPEED_DEG_S * firm, VMAX_SHARE * vmax_deg_s)
        self.go = min(GO_DEG_S * firm, VMAX_SHARE * vmax_deg_s)
        self.accel = ACCEL_DEG_S2 * firm
        self.approach_deg_s = self.go

    def _pose(self, q: dict[str, float]) -> dict[str, float]:
        return {j: float(q.get(j, 0.0)) for j in self.joints}

    def blocked(self, q: dict[str, float]) -> str | None:
        """Why the arm must not be there: a joint's limit, the table, its own base, or too far out."""
        for j in self.joints:
            lo, hi = self.lim.get(j, (-180.0, 180.0))
            if not lo + self.margin <= q[j] <= hi - self.margin:
                return f"{j} {q[j]:.0f}° is near its limit"
        T = self.kin.fk(q)
        tip = T[:3, 3]
        for p in (tip, tip - WRIST_BACK_M * T[:3, 2]):
            if p[2] < MIN_Z_M:
                return f"the gripper would be {p[2] * 1000:.0f} mm above the table"
            if p[2] < BASE_TOP_M and math.hypot(p[0], p[1]) < MIN_RADIUS_M:
                return "the gripper would come too close to the base"
        if math.hypot(tip[0], tip[1]) > MAX_REACH_M:
            return "the arm would reach too far out"
        return None

    def _clear(self, qs: list[dict[str, float]], every: int = 4) -> bool:
        return all(self.blocked(q) is None for q in qs[::every] + qs[-1:])

    def _timed(self, Q: np.ndarray) -> list[dict[str, float]]:
        """Joint values at even steps of a move -> one per tick: at every point as fast as the speed and acceleration
        caps allow (half the acceleration for bends in the path, half for speeding up and slowing down), from rest to
        rest."""
        n = 4 * len(Q)
        path = CubicSpline(np.linspace(0.0, 1.0, len(Q)), Q)
        u, du = np.linspace(0.0, 1.0, n), 1.0 / (n - 1)
        d1 = np.maximum(np.abs(path(u, 1)).max(1), 1e-6)
        d2 = np.maximum(np.abs(path(u, 2)).max(1), 1e-6)
        half = self.accel / 2
        v2 = np.minimum((self.speed / d1) ** 2, half / d2)  # (path speed)^2
        v2[0] = v2[-1] = 0.0
        gain = 2 * du * half / d1
        for i in range(1, n):
            v2[i] = min(v2[i], v2[i - 1] + gain[i])
        for i in range(n - 2, -1, -1):
            v2[i] = min(v2[i], v2[i + 1] + gain[i])
        v = np.sqrt(v2)
        t = np.concatenate([[0.0], np.cumsum(2 * du / (v[1:] + v[:-1]))])
        k = max(1, math.ceil(t[-1] / DT))
        at = np.interp(np.arange(1, k + 1) * t[-1] / k, t, u)
        return [dict(zip(self.joints, map(float, r), strict=True)) for r in path(at)]

    def _solve(self, q0: dict[str, float], at: Callable[[float], np.ndarray]) -> np.ndarray | None:
        """The joints along a path of tool poses from q0 on; None where the arm cannot follow it exactly."""
        q, out = q0, []
        for u in np.linspace(0.0, 1.0, SAMPLES):
            r = self.kin.ik(q, at(float(u)))
            if r.pos_err_m > EXACT_M or r.rot_err_deg > EXACT_DEG or max(abs(r.q[j] - q[j]) for j in self.joints) > 8.0:
                return None
            q = r.q
            out.append([q[j] for j in self.joints])
        return np.array(out)

    def _tool_move(self, q0: dict[str, float], path) -> list[dict[str, float]] | None:
        T0 = self.kin.fk(q0)
        for scale in SCALES:
            Q = self._solve(q0, path(T0, scale))
            if Q is not None and self._clear(qs := self._timed(Q)):
                return qs
        return None

    def _nod(self, q0: dict[str, float]) -> list[dict[str, float]] | None:
        """The 5-axis arm's still tip: it cannot lean sideways, so it leans forward and back over the tip."""
        T0 = self.kin.fk(q0)
        axis = np.cross([0.0, 0.0, 1.0], T0[:3, 2])
        axis /= np.linalg.norm(axis)
        for scale in SCALES:
            q, out = q0, []
            for u in np.linspace(0.0, 1.0, SAMPLES):
                lean = math.radians(CONE_DEG) * scale * float(_swell(u, 0.2)) * math.sin(6 * math.pi * u)
                T = T0.copy()
                T[:3, :3] = Rotation.from_rotvec(axis * lean).as_matrix() @ T0[:3, :3]
                r = self.kin.ik(q, T, w_rot=0.05, iters=6)
                if r.pos_err_m > 1e-3:
                    break
                q = r.q
                out.append([q[j] for j in self.joints])
            if len(out) == SAMPLES and self._clear(qs := self._timed(np.array(out))):
                return qs
        return None

    def _snake(self, q0: dict[str, float]) -> list[dict[str, float]] | None:
        u = np.linspace(0.0, 1.0, SAMPLES)
        for scale in SCALES:
            Q = np.empty((SAMPLES, len(self.joints)))
            for i, j in enumerate(self.joints):
                amp, behind, waves = SNAKE.get(j, (0.0, 0.0, 1.0))
                wave = np.sin(2 * np.pi * (SNAKE_WAVES * waves * u - behind))
                Q[:, i] = q0[j] + scale * amp * _swell(u, 0.2) * wave
            if self._clear(qs := self._timed(Q)):
                return qs
        return None

    def plan(self, start: dict[str, float]) -> list[Segment]:
        start = self._pose(start)
        segs = self.approach(start)[:1]  # no settling: nothing is measured
        six = getattr(self.kin, "axes", 5) == 6
        moves = [
            ("still tip", TIP_POSE, (lambda q: self._tool_move(q, cone)) if six else self._nod),
            ("straight line", LINE_POSE, (lambda q: self._tool_move(q, lines)) if six else None),
            ("snake", SNAKE_POSE, self._snake),
        ]
        cur, shown = dict(self.center), 0
        for label, pose, make in moves:
            if make is None:
                continue
            q0 = self.level_pose(pose)
            there, home = _minjerk(cur, q0, self.go), _minjerk(q0, self.center, self.go)
            if not (self._clear(there) and self._clear(home)):
                continue
            qs = make(q0)
            if qs is None:
                continue
            segs += [Segment(label, "go", there), Segment(label, "show", qs), Segment(label, "go", _hold(q0, PAUSE_S))]
            cur, shown = q0, shown + 1
        if not shown:
            raise ValueError("none of the moves fits this arm's joint limits: check its joint calibration")
        segs.append(Segment("back to the start", "go", _minjerk(cur, self.center, self.go)))
        segs.append(self.back(self.center, start))
        return segs
