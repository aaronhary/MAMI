"""The 6-axis follower's working space: where its TCP can be and the gripper can still turn every way.

The wrist centre lies 18 cm behind the TCP and every joint has its stops, so the gripper can turn all the way round
nowhere, and near the arm's full stretch hardly at all. The space is where it can turn FREE_DEG about any axis from a
usual working direction: fingers anywhere from level to straight down, up to 30 degrees to the left or right of straight
away from the arm's pan axis.

The pan joint turns all of that round the base, so the space is one upright profile swept around the pan axis: a thick
horseshoe, open behind the arm, with a hollow around the base. The profile was measured with the
closed-form IK, and a convex outline fitted to it (93 % of the measured profile, 2 % of it beyond, on its rim).

Lead mode keeps the TCP's target in it (Leash): a target beyond waits at the point of the space nearest to it. The way
from one side to the other leads round the front, never through the hollow. Base frame, metres.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

FREE_DEG = 20.0
AXIS = (0.0388, 0.0)  # the pan axis
# (distance from the pan axis, height), counter-clockwise. Measured, the first corner lies at 0.160: so close to the base
# the gripper only works straight down, and a hand that turns it leads the arm to its stops.
PROFILE = ((0.180, 0.010), (0.407, 0.010), (0.427, 0.183), (0.309, 0.285), (0.222, 0.298))
HALF_DEG = 85.0  # to either side of forward
AHEAD_DEG = 35.0  # the target is no further round the base than this from the arm: a straight way there stays in front
# The gripper's direction: up to ASIDE_DEG to either side of straight away from the base, and SPARE_DEG beyond that, past
# straight down and above level. Asked to point further aside, the arm folds up beside its own gripper, into a dead end.
ASIDE_DEG, SPARE_DEG = 45.0, 20.0
HOLLOW_M = 0.05  # this close to the pan axis a hand has no direction: the arm stays on the side it is on


def _wrap(a: float) -> float:
    return math.remainder(a, 2 * math.pi)


class Reach:
    def __init__(self, axis=AXIS, profile=PROFILE, half_deg: float = HALF_DEG):
        self.axis, self.profile, self.half = np.array(axis, float), np.array(profile, float), math.radians(half_deg)
        self._edge = np.roll(self.profile, -1, axis=0) - self.profile
        self._len2 = np.sum(self._edge**2, axis=1)

    def angle(self, p: np.ndarray) -> float:
        """How far round the base p is (rad, 0: forward)."""
        return math.atan2(p[1] - self.axis[1], p[0] - self.axis[0])

    def point(self, a: float, r: float, z: float) -> np.ndarray:
        return np.array([self.axis[0] + r * math.cos(a), self.axis[1] + r * math.sin(a), z])

    def _onto(self, s: np.ndarray) -> np.ndarray:
        """The profile's point nearest to s."""
        d = s - self.profile
        if np.all(self._edge[:, 0] * d[:, 1] - self._edge[:, 1] * d[:, 0] >= -1e-12):
            return s
        t = np.clip(np.sum(d * self._edge, axis=1) / self._len2, 0.0, 1.0)
        c = self.profile + t[:, None] * self._edge
        return c[np.argmin(np.sum((c - s) ** 2, axis=1))]

    def _at(self, p: np.ndarray, a: float) -> np.ndarray:
        """The point nearest to p at the angle a."""
        d = p[:2] - self.axis
        r, z = self._onto(np.array([d[0] * math.cos(a) + d[1] * math.sin(a), p[2]]))
        return self.point(a, r, z)

    def nearest(self, p: np.ndarray) -> np.ndarray:
        """The point of the space nearest to p: p itself where it is inside."""
        p = np.asarray(p, float)
        a = self.angle(p)
        c = self._at(p, min(max(a, -self.half), self.half))
        return p.copy() if np.linalg.norm(c - p) < 1e-9 else c

    def distance(self, p: np.ndarray) -> float:
        """How far outside (0 inside)."""
        return float(np.linalg.norm(np.asarray(p, float) - self.nearest(p)))

    def toward(self, p: np.ndarray, at: np.ndarray) -> np.ndarray:
        """Where an arm at `at` is to go for p: the nearest point, on the arm's own way round the base."""
        p = np.asarray(p, float)
        a = self.angle(p)
        now = min(max(self.angle(at), -self.half), self.half)
        if math.hypot(*(p[:2] - self.axis)) < HOLLOW_M:
            to = now
        elif abs(a) > self.half:  # behind the arm: it waits at the end on its side, however the hand crosses there
            to = min(max(now + _wrap(a - now), -self.half), self.half)
        else:
            to = a
        ahead = math.radians(AHEAD_DEG)
        if abs(to - now) > ahead:  # on the way round: already at p's distance from the axis and its height
            r, z = self._onto(np.array([math.hypot(*(p[:2] - self.axis)), p[2]]))
            return self.point(now + math.copysign(ahead, to - now), r, z)
        return self.nearest(p) if to == a else self._at(p, to)

    def face(self, R: np.ndarray, p: np.ndarray) -> np.ndarray:
        """The gripper's orientation R (its fingers: z) for a TCP at p, as far as the arm can point there: a direction
        beyond that is turned toward the middle of what it can (away from the base, half-way down) until it is in it.
        On that way it comes in once and stays in, so there is no jump at the border."""
        a, aside, least = self.angle(p), math.radians(ASIDE_DEG), -math.sin(math.radians(SPARE_DEG))
        z, h = R[:, 2], math.sqrt(0.5)
        # what the direction is measured against: two upright planes, ASIDE_DEG to either side, and the level one
        N = np.array(
            [
                (math.sin(aside + a), -math.cos(aside + a), 0.0),
                (math.sin(aside - a), math.cos(aside - a), 0.0),
                (0.0, 0.0, -1.0),
            ]
        )
        if np.min(N @ z) >= least:
            return R
        w = np.cross(z, (h * math.cos(a), h * math.sin(a), -h))
        s = math.sqrt(w @ w)
        if s < 1e-6:  # straight the other way: over the top
            w, s = np.array([-math.sin(a), math.cos(a), 0.0]), 1.0
            full = math.pi
        else:
            full = math.atan2(s, h * (z[0] * math.cos(a) + z[1] * math.sin(a) - z[2]))
        w = w / s
        side = np.cross(w, z)
        lo, hi = 0.0, full
        for _ in range(30):
            f = (lo + hi) / 2
            lo, hi = (lo, f) if np.min(N @ (z * math.cos(f) + side * math.sin(f))) >= least else (f, hi)
        return Rotation.from_rotvec(w * hi).as_matrix() @ R

    def to_dict(self) -> dict:
        return {
            "axis": self.axis.tolist(),
            "profile": self.profile.tolist(),
            "half_deg": math.degrees(self.half),
            "free_deg": FREE_DEG,
        }


class Leash:
    """The TCP target of one engage, kept in the space.

    An arm that stands outside when it is engaged is not pulled in: it may move, but never further out than it is."""

    def __init__(self, reach: Reach, p: np.ndarray):
        self.reach = reach
        self.slack = reach.distance(p)
        self.last = np.array(p, float)

    def follow(self, goal: np.ndarray, at: np.ndarray | None = None) -> np.ndarray:
        """The target for this goal, the arm's TCP at `at` (by default at the last target)."""
        goal = np.asarray(goal, float)
        if at is not None and self.slack:  # it came in: from there on the limit holds
            out = self.reach.distance(at)
            self.slack = min(self.slack, out + 0.02) if out else 0.0
        c = self.reach.toward(goal, self.last if at is None else at)
        v = goal - c
        d = float(np.linalg.norm(v))
        if d <= self.slack:
            self.slack, self.last = d, goal.copy()
        else:
            self.last = c + v * (self.slack / d) if d > 0 else c
        return self.last.copy()
