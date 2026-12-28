"""6-axis follower kinematics: the SO-101 with a rotating elbow (`so101_6axis` URDF), numpy only.

Joints in chain order: shoulder_pan, shoulder_lift, elbow_flex, elbow_roll, wrist_flex, wrist_roll. The derivation is
in docs/kinematics_6axis.md; in short, with every axis taken in the zero pose (product of exponentials):

1. Wrist centre. Wrist flex and wrist roll cross at a point fixed on the forearm, so its target follows from the TCP
   target alone. The roll axis passes 5 mm beside it, so where it is also depends on elbow_roll.
2. Pan. Lift and elbow turn about parallel axes, perpendicular to the pan axis: they never move the wrist centre along
   them. That offset fixes the pan angle: A cos(q1) + B sin(q1) = k, two solutions (reaching forward, or back).
3. Elbow, then lift (Paden-Kahan 3, then 1): the distance from the lift axis to the wrist centre fixes the elbow
   angle (elbow up or down); one rotation about the lift axis then brings the wrist centre onto its target.
4. Wrist (Paden-Kahan 2, then 1): roll and flex must turn the wrist-roll axis onto its target direction (two
   solutions, the wrist flipped); wrist roll turns the rest.
5. The 5 mm make steps 2-4 depend on the elbow roll of step 4: they are repeated with it until it settles (each pass
   shrinks the error by about the offset over the forearm, 5/134), then two Newton steps on the full URDF remove what
   the model's small deviations from parallel and perpendicular leave.

Of the up to 8 solutions, the IK takes the one within the joint limits closest to the joints now. With the wrist
almost straight (wrist flex near 0), elbow roll and wrist roll turn about the same line and the closed form leaves
their split, and the direction of the bend, to the noise: there the IK steps from the joints now with damped least
squares instead, which keeps them still and lets the bend follow smoothly. The same holds near any other singular pose
(the stretched arm, the wrist centre above the pan axis), seen as an exact solution that would move a joint more than
12 degrees for a target that moved a little: the step goes there in parts of at most 12 degrees per call.

Lead mode follows a hand with `track` instead, which never takes the arm to another pose at once (robots/glide.py).

Joint values in and out are LeRobot's (degrees; gripper 0..100), as in kinematics.py.

This is the reference. kinematics6_jit.py is the same IK compiled with numba (10 to 20 times faster): `ik` and `fk` use
it once it has loaded and given the same joints as this on a test pose.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from mami_lab.config.paths import URDF_DIR
from mami_lab.robots import kinematics6_jit as jit
from mami_lab.robots.accuracy import ArmAccuracy, GravityModel, se3
from mami_lab.robots.arm import ARM_JOINTS_6
from mami_lab.robots.kinematics import GripperMap, IKResult
from mami_lab.robots.reach import Reach
from mami_lab.robots.urdf_model import UrdfModel

DEFAULT_URDF6 = URDF_DIR / "so101_6axis" / "so101_6axis.urdf"
TIP = "gripper_frame_link"
FOLLOW_MARGIN_DEG = 2.0  # following keeps that far off the joints' ends, as the commands do (safety: joint_margin_deg)
PLACE_TURN = math.radians(4.0)  # Chain6.place: the turn asked for per step, and its damping (position, orientation)
PLACE_DAMP = (1e-5, 3e-3)
TRACK_TURN = math.radians(15.0)  # track: the most of an orientation error taken on per iteration
ROT_SCALE_M = 0.1  # orientation error weight: 1 rad counts as 10 cm (1 deg ~ 1.7 mm)
STRAIGHT_WRIST_DEG = 15.0  # below this wrist flex the damped step from the joints now is used
NEAR_TARGET = (0.05, math.radians(30.0))  # a target this close to the pose now is followed by stepping, not jumping
STEP_CAP_DEG = 12.0  # a target that close moves no joint further than this per call (the arm: 1.8 deg per tick)
EXACT = (1e-4, math.radians(0.05))  # a solution reaches its target: 0.1 mm, 0.05 deg
FULL_BEND = math.sin(math.radians(25.0))  # track: from this wrist bend on the elbow roll follows at full speed
FAR = math.radians(20.0)  # track: an exact pose this far away is another one, not the next on the way
# track: the elbow roll keeps within this of untwisted. Every exact pose has one like it there (the wrist bent the other
# way, half a turn of the roll away), so nothing is lost; with more it winds up, and has to swing all the way back.
ROLL_RANGE = math.radians(100.0)
# The shoulder no further down and the wrist no further back than this: the working space (reach.py) hardly needs more
# (4 % of it, on its rim), and beyond it the arm folds itself up to its stops, from where no small step leads out.
LIFT_MOST, WRIST_LEAST = math.radians(70.0), math.radians(-75.0)
# it swings over to such a pose, further than this away, only if the gripper would point this wrong otherwise
SWING, WRONG = math.radians(100.0), math.radians(25.0)
# the arm's working pose (URDF), and how much each joint takes part in bringing it to another place
NATURAL = np.radians([0.0, -25.0, 10.0, 0.0, 60.0, 0.0])
NATURAL_FREE = np.array([1.0, 1.0, 1.0, 0.0, 0.1, 0.0])
EASE_STEPS = 9  # a direction out of reach is eased in steps of 1/512


def _rot(w: np.ndarray, th: float) -> np.ndarray:
    """Rotation by th about the unit axis w (Rodrigues)."""
    x, y, z = w
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a x b for single 3-vectors (numpy's cross costs ~20 times more on these)."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _sp1(w: np.ndarray, u: np.ndarray, v: np.ndarray) -> float | None:
    """Paden-Kahan 1: the angle about unit axis w that turns vector u toward v (None if either lies on the axis)."""
    u1, v1 = u - w * (w @ u), v - w * (w @ v)
    if u1 @ u1 < 1e-16 or v1 @ v1 < 1e-16:
        return None
    return math.atan2(w @ _cross(u1, v1), u1 @ v1)


def _wrap_near(th: float, ref: float) -> float:
    return ref + (th - ref + math.pi) % (2 * math.pi) - math.pi


# The closed form works on single 3-vectors, where numpy's per-call cost is most of the time: plain floats here.
V3 = tuple[float, float, float]
M33 = tuple[V3, V3, V3]  # rows


def dot(a: V3, b: V3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def sub(a: V3, b: V3) -> V3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: V3, b: V3) -> V3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a: V3, k: float) -> V3:
    return (a[0] * k, a[1] * k, a[2] * k)


def cross(a: V3, b: V3) -> V3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def mv(R: M33, v: V3) -> V3:
    return (dot(R[0], v), dot(R[1], v), dot(R[2], v))


def mtv(R: M33, v: V3) -> V3:
    """R^T v"""
    return (
        R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
        R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
        R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
    )


def mm(A: M33, B: M33) -> M33:
    cols = ((B[0][0], B[1][0], B[2][0]), (B[0][1], B[1][1], B[2][1]), (B[0][2], B[1][2], B[2][2]))
    return tuple(tuple(dot(r, c) for c in cols) for r in A)  # type: ignore[return-value]


def mt(A: M33) -> M33:
    return ((A[0][0], A[1][0], A[2][0]), (A[0][1], A[1][1], A[2][1]), (A[0][2], A[1][2], A[2][2]))


def rot(w: V3, th: float) -> M33:
    """Rotation by th about the unit axis w (Rodrigues)."""
    x, y, z = w
    c, s = math.cos(th), math.sin(th)
    C = 1.0 - c
    return (
        (c + x * x * C, x * y * C - z * s, x * z * C + y * s),
        (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
        (z * x * C - y * s, z * y * C + x * s, c + z * z * C),
    )


def sp1(w: V3, u: V3, v: V3) -> float | None:
    """Paden-Kahan 1: the angle about unit axis w that turns vector u toward v (None if either lies on the axis)."""
    u1, v1 = sub(u, mul(w, dot(w, u))), sub(v, mul(w, dot(w, v)))
    if dot(u1, u1) < 1e-16 or dot(v1, v1) < 1e-16:
        return None
    return math.atan2(dot(w, cross(u1, v1)), dot(u1, v1))


class Chain6:
    """The URDF's six arm joints as fixed transforms and axes, and their screw axes in the zero pose."""

    def __init__(self, model: UrdfModel, tip: str = TIP):
        chain = model.chain(tip)
        names = [j.name for j in chain if j.type != "fixed"]
        if names != list(ARM_JOINTS_6):
            raise ValueError(f"{model.path.name}: expected the joints {ARM_JOINTS_6}, the chain has {names}")
        # fold the fixed joints into the next movable one: T_i (before joint i), then the tip after the last
        self.T: list[np.ndarray] = []
        self.axis: list[np.ndarray] = []
        acc = np.eye(4)
        for j in chain:
            acc = acc @ j.T_parent_joint
            if j.type == "fixed":
                continue
            self.T.append(acc)
            self.axis.append(j.axis)
            acc = np.eye(4)
        self.T_tip = acc
        self.lower = np.array([model.joints[n].lower for n in ARM_JOINTS_6])
        self.upper = np.array([model.joints[n].upper for n in ARM_JOINTS_6])
        # zero pose: axis directions w and points p (base frame), tip M, wrist centre c
        frames, self.M = self.frames(np.zeros(6))
        self.w = [F[:3, :3] @ a for F, a in zip(frames, self.axis, strict=True)]
        self.p = [F[:3, 3].copy() for F in frames]
        self.c = self._crossing(self.p[4], self.w[4], self.p[5], self.w[5])
        self.c_tip = np.linalg.solve(self.M, np.append(self.c, 1.0))[:3]  # the wrist centre in the tip frame
        self.offset_m = float(np.linalg.norm(_cross(self.c - self.p[3], self.w[3])))  # wrist centre to roll axis
        # the same as plain floats, for the closed form
        self._w: list[V3] = [tuple(map(float, w / np.linalg.norm(w))) for w in self.w]  # type: ignore[misc]
        self._p: list[V3] = [tuple(map(float, p)) for p in self.p]  # type: ignore[misc]
        self._c: V3 = tuple(map(float, self.c))  # type: ignore[assignment]
        self._w12: V3 = cross(self._w[0], self._w[1])
        self._w45: V3 = cross(self._w[3], self._w[4])

    @staticmethod
    def _crossing(p1, w1, p2, w2) -> np.ndarray:
        t = np.linalg.lstsq(np.stack([w1, -w2], axis=1), p2 - p1, rcond=None)[0]
        return (p1 + t[0] * w1 + p2 + t[1] * w2) / 2

    def straight_elbow(self) -> float:
        """The elbow angle that puts the wrist centre furthest from the lift axis."""
        w, u, v = self.w[2], self.c - self.p[2], self.p[1] - self.p[2]
        u, v = u - w * (w @ u), v - w * (w @ v)
        return _wrap_near(math.atan2(w @ _cross(u, v), u @ v) + math.pi, 0.0)

    def frames(self, q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Each joint's frame before its rotation (base frame), and the tip, for joint values q (rad)."""
        out, T = [], np.eye(4)
        for Ti, a, qi in zip(self.T, self.axis, q, strict=True):
            T = T @ Ti
            out.append(T)
            R = np.eye(4)
            R[:3, :3] = _rot(a, qi)
            T = T @ R
        return out, T @ self.T_tip

    def fk(self, q: np.ndarray) -> np.ndarray:
        return self.frames(q)[1]

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian at the tip (rows: velocity, angular velocity; base frame) and the tip pose."""
        frames, tip = self.frames(q)
        J = np.empty((6, 6))
        for i, (F, a) in enumerate(zip(frames, self.axis, strict=True)):
            w = F[:3, :3] @ a
            J[:3, i] = _cross(w, tip[:3, 3] - F[:3, 3])
            J[3:, i] = w
        return J, tip

    # ------------------------------------------------------------------ closed form
    def _pan(self, C: V3, c4: V3) -> list[float]:
        """Step 2: pan angles that put the wrist centre's offset along the lift axis where it has to be."""
        w2, p1 = self._w[1], self._p[0]
        k = dot(w2, sub(c4, p1))  # the zero-pose wrist centre's offset along the lift axis, from the pan axis
        u = sub(C, p1)
        A, B = dot(w2, u), dot(self._w12, u)
        rho = math.hypot(A, B)
        if rho < 1e-9:
            return []
        phi, d = math.atan2(B, A), math.acos(max(-1.0, min(1.0, k / rho)))  # beyond reach: as close as it gets
        return [_wrap_near(phi + d, 0.0), _wrap_near(phi - d, 0.0)]

    def _arm(self, C: V3, c4: V3, q1: float) -> list[tuple[float, float]]:
        """Step 3: (q2, q3) that put the zero-pose point c4 on C, the pan at q1 (elbow up and down). Beyond reach the
        arm stretches (or folds) toward it."""
        w1, w2, w3 = self._w[0], self._w[1], self._w[2]
        p1, p2, p3 = self._p[0], self._p[1], self._p[2]
        Cp = add(p1, mv(rot(w1, -q1), sub(C, p1)))  # the target, with the pan turned back to zero
        # elbow: |exp(w3 q3) c4 - p2| = |Cp - p2| (Paden-Kahan 3)
        u, v = sub(c4, p3), sub(p2, p3)
        u1, v1 = sub(u, mul(w3, dot(w3, u))), sub(v, mul(w3, dot(w3, v)))
        nu, nv = math.sqrt(dot(u1, u1)), math.sqrt(dot(v1, v1))
        if nu < 1e-9 or nv < 1e-9:
            return []
        dz = dot(w3, sub(c4, p2))
        d2 = sub(Cp, p2)
        dd = max(dot(d2, d2) - dz * dz, 0.0)
        cb = max(-1.0, min(1.0, (nu * nu + nv * nv - dd) / (2 * nu * nv)))
        th0, b = math.atan2(dot(w3, cross(u1, v1)), dot(u1, v1)), math.acos(cb)
        out = []
        for q3 in (th0 - b, th0 + b) if b > 1e-9 else (th0,):
            pe = add(p3, mv(rot(w3, q3), u))
            q2 = sp1(w2, sub(pe, p2), d2)
            if q2 is not None:
                out.append((_wrap_near(q2, 0.0), _wrap_near(q3, 0.0)))
        return out

    def _wrist(self, Rw: M33, q4_ref: float) -> list[tuple[float, float, float]]:
        """Step 4: (q4, q5, q6) with R4 R5 R6 = Rw (Paden-Kahan 2, then 1); both wrist solutions."""
        w4, w5, w6 = self._w[3], self._w[4], self._w[5]
        t = mv(Rw, w6)
        c = dot(w4, w5)
        den = 1 - c * c
        a = (dot(w4, t) - c * dot(w5, w6)) / den
        b = (dot(w5, w6) - c * dot(w4, t)) / den
        n = self._w45
        g = math.sqrt(max((1 - a * a - b * b - 2 * a * b * c) / dot(n, n), 0.0))
        out = []
        for gs in (g, -g) if g > 1e-12 else (0.0,):
            z = add(add(mul(w4, a), mul(w5, b)), mul(n, gs))
            q5 = sp1(w5, w6, z)
            q4 = sp1(w4, z, t)
            if q5 is None:
                continue
            if q4 is None:  # wrist straight along the roll axis: the bend has no direction, keep the roll
                q4 = q4_ref
            R45 = mm(rot(w4, q4), rot(w5, q5))
            q6 = sp1(w6, w5, mtv(R45, mv(Rw, w5)))
            if q6 is not None:
                out.append((q4, q5, q6))
        return out

    def _target(self, T: np.ndarray) -> tuple[V3, M33]:
        """Step 1: the wrist centre's target, and the rotation the six joints have to make."""
        C = T[:3, :3] @ self.c_tip + T[:3, 3]
        Rt = T[:3, :3] @ self.M[:3, :3].T
        return tuple(map(float, C)), tuple(tuple(map(float, r)) for r in Rt)  # type: ignore[return-value]

    def _r123(self, q1: float, q2: float, q3: float) -> M33:
        return mm(mm(rot(self._w[0], q1), rot(self._w[1], q2)), rot(self._w[2], q3))

    def _c4(self, q4: float) -> V3:
        """The wrist centre in the zero pose, turned by the elbow roll."""
        p4 = self._p[3]
        return add(p4, mv(rot(self._w[3], q4), sub(self._c, p4)))

    def branches(self, T: np.ndarray, q_ref: np.ndarray) -> list[np.ndarray]:
        """Every branch (pan forward or back, elbow up or down, wrist flipped or not) with the wrist centre where the
        elbow roll of q_ref puts it: exact but for the effect of the change of elbow roll (see refine)."""
        C, Rt = self._target(T)
        r4 = float(q_ref[3])
        c4 = self._c4(r4)
        out = []
        for q1 in self._pan(C, c4):
            for q2, q3 in self._arm(C, c4, q1):
                for q4, q5, q6 in self._wrist(mm(mt(self._r123(q1, q2, q3)), Rt), r4):
                    out.append(np.array([q1, q2, q3, q4, q5, q6]))
        return out

    def refine(self, q: np.ndarray, T: np.ndarray, passes: int = 3) -> np.ndarray:
        """Step 5 on one branch: steps 2-4 again with the wrist centre where the new elbow roll puts it, until the
        elbow roll settles (each pass shrinks its change ~25 times; Newton steps on the full model finish it)."""
        C, Rt = self._target(T)
        q = [float(x) for x in q]
        for _ in range(passes):
            c4 = self._c4(q[3])
            pans = self._pan(C, c4)
            if not pans:
                break
            q1 = min(pans, key=lambda v: abs(_wrap_near(v, q[0]) - q[0]))
            arms = self._arm(C, c4, q1)
            if not arms:
                break
            q2, q3 = min(arms, key=lambda s: abs(_wrap_near(s[0], q[1]) - q[1]) + abs(_wrap_near(s[1], q[2]) - q[2]))
            wr = self._wrist(mm(mt(self._r123(q1, q2, q3)), Rt), q[3])
            if not wr:
                break
            q4, q5, q6 = min(wr, key=lambda s: sum(abs(_wrap_near(x, r) - r) for x, r in zip(s, q[3:], strict=True)))
            moved = abs(_wrap_near(q4, q[3]) - q[3])
            q = [q1, q2, q3, q4, q5, q6]
            if moved < 1e-9:
                break
        return np.array(q)

    # ------------------------------------------------------------------ numeric
    def error(self, T: np.ndarray, tip: np.ndarray) -> np.ndarray:
        """[position; rotation vector] from tip to T (base frame)."""
        e = np.empty(6)
        e[:3] = T[:3, 3] - tip[:3, 3]
        e[3:] = _log(T[:3, :3] @ tip[:3, :3].T)
        return e

    def clamp(self, q: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return np.clip(q, self.lower + margin, self.upper - margin)

    def _toward(self, q: np.ndarray, T: np.ndarray, turn: float) -> np.ndarray:
        """One step: the position, and with what the joints can still do without giving it up, up to `turn` (rad) of
        the orientation. A joint at its stop stays there, the others do its part."""
        J, tip = self.jacobian(q)
        e = self.error(T, tip)
        a = math.sqrt(e[3:] @ e[3:])
        if a > turn:
            e[3:] *= turn / a
        free, dq = np.ones(6), np.zeros(6)
        for _ in range(6):
            Jp, Jr = J[:3] * free, J[3:] * free
            ep, er = e[:3] - J[:3] @ dq, e[3:] - J[3:] @ dq  # what the joints at their stops leave to do
            P = Jp.T @ np.linalg.inv(Jp @ Jp.T + PLACE_DAMP[0] * np.eye(3))
            d = P @ ep
            if turn > 0:
                N = np.eye(6) - P @ Jp
                A = Jr @ N
                d = d + N @ (A.T @ np.linalg.solve(A @ A.T + PLACE_DAMP[1] * np.eye(3), er - Jr @ d))
            x = q + dq + d * free
            over = (free > 0) & ((x < self.lower) | (x > self.upper))
            if not over.any():
                return self.clamp(x)
            dq = np.where(over, np.clip(x, self.lower, self.upper) - q, dq)
            free[over] = 0.0
        return self.clamp(q + dq)

    def roll_turn(self, q: np.ndarray, J: np.ndarray, e: np.ndarray, most: float) -> float:
        """How far the elbow roll turns now (rad, at most `most`) for the gripper to point as asked (e: the error).

        The roll sets the plane the wrist bends in. That plane is reached by two rolls half a turn apart, the wrist
        bent one way or the other: taking the nearer one, the roll never has to go further than a quarter turn. The
        straighter the wrist, the less the roll matters (and the more the hand's shake would turn it): there it follows
        slowly and the wrist goes through straight, instead of the forearm swinging round to keep bending one way."""
        w4, w5, w6 = J[3:, 3], J[3:, 4], J[3:, 5]
        a = _rot(w5, -q[4]) @ w6  # the gripper's direction with the wrist straight
        th = math.sqrt(e[3:] @ e[3:])
        t = _rot(e[3:] / th, th) @ w6 if th > 1e-9 else w6  # and the one asked for
        off = t - a * (a @ t)
        s = math.sqrt(off @ off)
        if s < 1e-6:
            return 0.0
        n = _cross(a, off) / s  # the wrist flex axis that bends it there
        turn, bend = math.atan2(w4 @ _cross(w5, n), w5 @ n), math.atan2(s, a @ t)
        best, least = 0.0, math.inf
        for k in range(-2, 3):
            d, b = turn + k * math.pi, bend if k % 2 == 0 else -bend
            r = q[3] + d
            if not self.lower[3] <= r <= self.upper[3]:
                continue
            beyond = max(0.0, b - self.upper[4], self.lower[4] - b)
            cost = abs(d) + 4.0 * beyond
            if cost < least:
                best, least = d, cost
        if least == math.inf:  # only beyond its stops: as far as it goes
            best = min((turn, turn - math.copysign(math.pi, turn)), key=abs)
        g = min(1.0, s / FULL_BEND)
        lim = most * g
        return max(-lim, min(lim, best * g * g))

    def track(self, q: np.ndarray, T: np.ndarray, most: float, turn: float = 1.0, iters: int = 2) -> np.ndarray:
        """The joints for T, a small step from the joints now: first the elbow roll (`roll_turn`, at most `most`), then
        the other five: the position exactly, and with what is left the gripper's direction in the wrist's plane and its
        turn about itself. A joint at its stop stays there, the others do its part, the position first."""
        J, tip = self.jacobian(q)
        return self._five(q, q[3] + turn * self.roll_turn(q, J, self.error(T, tip), most), T, turn, iters)

    def _five(self, q: np.ndarray, roll: float, T: np.ndarray, turn: float, iters: int) -> np.ndarray:
        """The other five joints for T with the elbow roll at `roll`: the position, and with what that leaves the
        gripper's direction in the wrist's plane and its turn about itself. A turn that costs the position is cut."""
        q = q.copy()
        q[3] = min(max(roll, self.lower[3]), self.upper[3])
        for _ in range(iters):
            x = self._five_step(q, T, turn)
            if np.any((x <= self.lower) | (x >= self.upper)):  # a joint at its stop: the position still comes first
                p = self._five_step(self._five_step(q, T, 0.0), T, 0.0)
                dp = max(self._off(p, T)[0], 1e-5)
                for f in (1.0, 0.5, 0.2, 0.0):
                    y = self._five_step(p + f * (x - p), T, 0.0)
                    if self._off(y, T)[0] <= dp + 2e-5:
                        break
                x = y
            q = x
        return q

    def _five_step(self, q: np.ndarray, T: np.ndarray, turn: float) -> np.ndarray:
        """One step of `_five`, `turn`: the share of the orientation (0: the position alone). A joint that would go beyond its stop stays there."""
        J, tip = self.jacobian(q)
        e = self.error(T, tip)
        a = math.sqrt(e[3:] @ e[3:])
        e[3:] *= turn * min(1.0, TRACK_TURN / max(a, 1e-9))
        S = J[3:, 4:6].T  # wrist flex and roll axes: the turns the five joints can make; the third is the elbow roll's
        Jo, eo = S @ J[3:], S @ e[3:]
        free, dq = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0]), np.zeros(6)
        for _ in range(5):
            Jp, Jr = J[:3] * free, Jo * free
            P = Jp.T @ np.linalg.inv(Jp @ Jp.T + PLACE_DAMP[0] * np.eye(3))
            d = P @ (e[:3] - J[:3] @ dq)
            if turn:
                N = np.eye(6) - P @ Jp
                A = Jr @ N
                d = d + N @ (A.T @ np.linalg.solve(A @ A.T + PLACE_DAMP[1] * np.eye(2), eo - Jo @ dq - Jr @ d))
            x = q + dq + d * free
            over = (free > 0) & ((x < self.lower) | (x > self.upper))
            if not over.any():
                return self.clamp(x)
            dq = np.where(over, np.clip(x, self.lower, self.upper) - q, dq)
            free[over] = 0.0
        return self.clamp(q + dq)

    def glide_to(self, q: np.ndarray, goal: np.ndarray, T: np.ndarray, most: float, turn: float = 1.0) -> np.ndarray:
        """A step from q to the exact pose `goal` for T, the joints together, the TCP kept on T's position."""
        d = goal - q
        g = min(1.0, max(abs(math.sin(goal[4])), abs(math.sin(q[4]))) / FULL_BEND)
        lim = most * g
        roll = turn * max(-lim, min(lim, d[3] * g * g))
        if turn == 1.0 and abs(d[3] - roll) < 1e-9 and np.max(np.abs(d)) <= most:
            return goal
        far = float(np.max(np.abs(d)))
        if turn == 0.0:  # no speed to spare for another pose: the TCP's own way goes on
            return self._five(q, q[3], T, 0.0, 2)
        if far > FAR:  # another pose: all joints on their way there, in unison, as far as the TCP keeps its place
            step = turn * 0.8 * most  # the rest is for the TCP's own way
            for rows in (slice(0, 3), slice(2, 3)):  # blocked like that (a joint at its stop): only its height is kept
                Jp = self.jacobian(q)[0][rows]
                damp = PLACE_DAMP[0] * np.eye(len(Jp))
                n = d - Jp.T @ np.linalg.solve(Jp @ Jp.T + damp, Jp @ d)
                x = self.clamp(q + n * min(1.0, step / max(float(np.max(np.abs(n))), 1e-9)))
                nearer = float(np.linalg.norm(d) - np.linalg.norm(goal - x))  # by itself, not by the TCP's own way
                for _ in range(2):
                    J, tip = self.jacobian(x)
                    Jp = J[rows]
                    x = self.clamp(x + Jp.T @ np.linalg.solve(Jp @ Jp.T + damp, (T[:3, 3] - tip[:3, 3])[rows]))
                if nearer > 0.15 * step:
                    break
            return x
        return self._five(q, q[3] + roll, T, turn, 2)

    def _off(self, q: np.ndarray, T: np.ndarray) -> tuple[float, float]:
        e = self.error(T, self.fk(q))
        return math.sqrt(e[:3] @ e[:3]), math.sqrt(e[3:] @ e[3:])

    def place(self, ref: np.ndarray, T: np.ndarray, iters: int, cap: float = math.inf) -> np.ndarray:
        """Toward a pose the arm cannot take: the position first, then the orientation as close as it gets there. A turn
        is kept only if it brings the orientation closer with the position right: at the closest one the arm is still.
        No joint goes further than `cap` (rad): the turn stops there, the position stays right."""
        q = ref
        for _ in range(3):
            q = self._toward(q, T, 0.0)
        q = _capped(ref, q, cap)
        dp, da = self._off(q, T)
        turn = PLACE_TURN
        for _ in range(iters):
            x = self._toward(q, T, turn)
            for _ in range(2):
                x = self._toward(x, T, 0.0)
            xp, xa = self._off(x, T)
            if xp <= max(dp, 1e-4) and xa < da - 1e-4 and np.max(np.abs(x - ref)) <= cap:
                q, dp, da = x, xp, xa
                turn = min(turn * 1.5, 2 * PLACE_TURN)
            else:
                turn /= 4
        return q

    def step(
        self, q: np.ndarray, T: np.ndarray, iters: int, rot_scale: float = ROT_SCALE_M, damping: bool = True
    ) -> np.ndarray:
        """Least-squares steps toward T, damped near singular poses (the smallest singular value below eps)."""
        W = np.array([1, 1, 1, rot_scale, rot_scale, rot_scale])
        eps, lam_max = 0.04, 0.02  # and always 1e-12: an undamped step at an exactly singular pose stays solvable
        for _ in range(iters):
            J, tip = self.jacobian(q)
            e = self.error(T, tip) * W
            if e @ e < 1e-14:
                break
            Jw = J * W[:, None]
            lam2 = 1e-12
            if damping:
                s_min = np.linalg.svd(Jw, compute_uv=False)[-1]
                if s_min < eps:
                    lam2 += lam_max**2 * (1 - (s_min / eps) ** 2)
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + lam2 * np.eye(6), e)
            q = self.clamp(q + dq)
        return q


def _capped(ref: np.ndarray, q: np.ndarray, cap: float) -> np.ndarray:
    """Bounded steps, so the safety's jump check does not stop the arm: the rest on the next calls."""
    m = float(np.max(np.abs(q - ref)))
    return ref + (q - ref) * (cap / m) if m > cap else q


def _log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = math.sqrt(v @ v), (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2
    th = math.atan2(s, c)
    if s > 1e-6:
        return v * (th / s)
    if c > 0:
        return v  # tiny angle: sin(th) ~ th
    # near half a turn: the axis from the symmetric part
    return Rotation.from_matrix(R).as_rotvec()


# The wrist roll's end stops: a tab on the camera holder meets one on the wrist holder (the URDF's meshes, link5_1.stl
# against wrist_roll_pitch_so101_v2.stl: they touch at 89.2 deg turning up and at 117.4 deg turning down, 331.8 deg
# apart; the arm measured 345 deg on 2026-12-21, its tabs a little narrower). LeRobot's 0 deg is the middle of the range
# the joint calibration recorded: one taken from stop to stop puts it halfway between the stops, which is this in the
# URDF. The URDF's own wrist roll limits are the stock SO-101's, which has no stops: not used then.
WRIST_ROLL_STOPS_URDF_DEG = (117.4 - 360.0, 89.2)
WRIST_ROLL_MID_URDF_DEG = sum(WRIST_ROLL_STOPS_URDF_DEG) / 2  # -76.7
STOP_TO_STOP_DEG = 300.0  # a calibrated wrist roll range at least this wide went from stop to stop

# The other joints' stops are not symmetrical about the URDF's zero either (meshes turned until they touch, and this
# arm's measured offsets of 2026-12-18, which agree within 2 deg):
#   shoulder lift  CAD -110 / +104, measured -105.7 / +100.9
#   elbow          CAD -113 / +91,  measured -109.2 / +90.7: folded, the forearm's part lies on the upper arm. The stock
#                  SO-101 goes on to 97 there. With the forearm twisted by 45 deg or more it touches at 84.5 already.
#   wrist flex     CAD -110 / +106, measured -102.2 / +102.5
# The elbow counts from its folded stop: every calibration reaches that one, while the other end varied by 10 deg.
LIFT_MID_URDF_DEG = -2.4
ELBOW_FOLDED_URDF_DEG = 90.7
ELBOW_MOST = math.radians(84.0)  # following, which also twists the forearm, folds it no further


def stops_shift(ranges: dict[str, tuple[float, float]]) -> dict[str, float]:
    """LeRobot degrees (0: the middle of the calibrated range) + this = URDF degrees, from where the stops are."""
    out = {}
    if "shoulder_lift" in ranges:
        out["shoulder_lift"] = LIFT_MID_URDF_DEG
    if "elbow_flex" in ranges:
        out["elbow_flex"] = ELBOW_FOLDED_URDF_DEG - ranges["elbow_flex"][1]
    return out


class ArmKinematics6:
    """Same interface as kinematics.ArmKinematics, for the 6-axis arm."""

    axes = 6
    joints = ARM_JOINTS_6

    def __init__(
        self,
        urdf: str | None = None,
        wrist_roll_offset_deg: float = 0.0,
        gripper: GripperMap | None = None,
        accuracy: ArmAccuracy | None = None,
        servo_ranges: dict[str, tuple[float, float]] | None = None,
    ):
        """accuracy: this arm's measured joint offsets and link geometry (robots/accuracy.py). servo_ranges: the
        range each servo enforces (LeRobot degrees): the IK keeps within it, or the servo would stop short."""
        self.urdf = str(urdf or DEFAULT_URDF6)
        self.model = UrdfModel.load(self.urdf)
        self.accuracy = accuracy
        self.wrist_roll_offset_deg = wrist_roll_offset_deg
        # LeRobot degrees + this = URDF degrees
        # as measured on this arm, or else from where its joints' stops are
        known = accuracy.offsets_deg if accuracy else stops_shift(servo_ranges or {})
        self._shift = np.array([known.get(j, 0.0) for j in ARM_JOINTS_6])
        self._shift[5] += wrist_roll_offset_deg
        roll = (servo_ranges or {}).get("wrist_roll")
        self.roll_stops = roll is not None and roll[1] - roll[0] >= STOP_TO_STOP_DEG
        if self.roll_stops:
            self._shift[5] += WRIST_ROLL_MID_URDF_DEG
        if accuracy is not None and accuracy.geometry is not None:
            for name, xi in zip(ARM_JOINTS_6, accuracy.geometry, strict=False):
                jt = self.model.joints[name]
                jt.T_parent_joint = jt.T_parent_joint @ se3(xi)
        self.chain = Chain6(self.model)
        for i, j in enumerate(ARM_JOINTS_6):
            if servo_ranges and j in servo_ranges:
                lo, hi = (math.radians(v + self._shift[i]) for v in servo_ranges[j])
                if (
                    j == "wrist_roll" and self.roll_stops
                ):  # its real stops (across +-180 deg: the IK turns by whole turns)
                    self.chain.lower[i], self.chain.upper[i] = lo, hi
                else:
                    self.chain.lower[i] = max(self.chain.lower[i], lo)
                    self.chain.upper[i] = min(self.chain.upper[i], hi)
        self.gravity = GravityModel(self.model, ARM_JOINTS_6, self.model.inertials)
        self.gripper = gripper or GripperMap()
        self.limits_urdf_deg = {
            j: (float(np.degrees(lo)), float(np.degrees(hi)))
            for j, lo, hi in zip(ARM_JOINTS_6, self.chain.lower, self.chain.upper, strict=True)
        }
        self.reach = Reach()  # its working space
        self._data = jit.chain_data(self.chain) if jit.AVAILABLE else None
        # the same arm for following (`track`): inside the commands' limits, the elbow on the side of straight on which
        # it has room to bend (it is straight at -74 degrees; the other way it meets its stop after 23)
        self._following = copy.copy(self)
        ch = self._following.chain = copy.copy(self.chain)
        ch.lower, ch.upper = (
            self.chain.lower + math.radians(FOLLOW_MARGIN_DEG),
            self.chain.upper - math.radians(FOLLOW_MARGIN_DEG),
        )
        ch.lower[2] = max(ch.lower[2], ch.straight_elbow() + math.radians(0.5))
        self._following._data = jit.chain_data(ch) if jit.AVAILABLE else None
        jit.warm_up(self)  # compiles (or loads) the fast IK in the background, once per process

    # LeRobot degrees <-> URDF radians
    def _to_urdf(self, q: dict[str, float]) -> np.ndarray:
        v = np.array([float(q.get(j, 0.0)) for j in ARM_JOINTS_6])
        return np.radians(v + self._shift)

    def _from_urdf(self, v: np.ndarray) -> dict[str, float]:
        d = np.degrees(np.asarray(v, float)) - self._shift
        return {j: float(x) for j, x in zip(ARM_JOINTS_6, d, strict=True)}

    @property
    def level_roll_deg(self) -> float:
        """The wrist roll (LeRobot degrees) with the gripper's rods level and its camera on top: the URDF's 0."""
        return -float(self._shift[5])

    def gravity_torque(self, q: dict[str, float]) -> dict[str, float]:
        """Gravity torque about each joint (N m), for the servo correction."""
        return self.gravity(dict(zip(ARM_JOINTS_6, self._to_urdf(q), strict=True)))

    def urdf_joints(self, q: dict[str, float]) -> dict[str, float]:
        """URDF joint values for a 3D mirror: arm joints in rad, `gripper` = aperture in m (jaws mimic it)."""
        out = {j: round(float(x), 5) for j, x in zip(ARM_JOINTS_6, self._to_urdf(q), strict=True)}
        out["gripper"] = round(self.gripper.to_aperture(float(q.get("gripper", 0.0))), 5)
        return out

    def limits(self) -> dict[str, tuple[float, float]]:
        """Joint limits in LeRobot degrees."""
        return {
            j: (lo - self._shift[i], hi - self._shift[i])
            for i, (j, (lo, hi)) in enumerate(self.limits_urdf_deg.items())
        }

    def fk(self, q: dict[str, float]) -> np.ndarray:
        if jit.READY.is_set():
            return jit.fk(self._data, self._to_urdf(q))
        return self.chain.fk(self._to_urdf(q))

    def _exact(self, T: np.ndarray, q: np.ndarray, ref: np.ndarray) -> np.ndarray | None:
        """One branch made exact: the elbow-roll passes, within the limits, Newton steps on the full model; None if it
        does not reach T (beyond reach, or the limits)."""
        q = self._fit_limits(self.chain.refine(q, T), ref)
        if q is None:
            return None
        q = self.chain.step(q, T, 6, damping=False)  # stops as soon as it is exact: one or two steps, as a rule
        e = self.chain.error(T, self.chain.fk(q))
        return q if e[:3] @ e[:3] < EXACT[0] ** 2 and e[3:] @ e[3:] < EXACT[1] ** 2 else None

    def solutions(self, T_B_target: np.ndarray, q_ref: dict[str, float] | None = None) -> list[np.ndarray]:
        """Every exact solution within the joint limits (URDF rad); for tests and tools."""
        ref = self._to_urdf(q_ref or {})
        out = [
            q for q in (self._exact(T_B_target, b, ref) for b in self.chain.branches(T_B_target, ref)) if q is not None
        ]
        return out

    def exact(self, T: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Every exact solution within the limits, one per row (URDF rad), each angle turned nearest to ref."""
        return self._exact_jit(T, ref) if jit.READY.is_set() else self._exact_python(T, ref)

    def _exact_jit(self, T: np.ndarray, ref: np.ndarray) -> np.ndarray:
        T = np.ascontiguousarray(T, dtype=np.float64)
        out, n = jit.solutions(self._data, T, ref, math.radians(5.0), EXACT[0], EXACT[1], ROT_SCALE_M)
        return out[:n]

    def _exact_python(self, T: np.ndarray, ref: np.ndarray) -> np.ndarray:
        out = []
        for b in self.chain.branches(T, ref):
            f = self._fit_limits(b, ref, -math.radians(5.0))
            q = None if f is None else self._exact(T, f, ref)
            if q is not None:
                out.append(q)
        return np.array(out).reshape(-1, 6)

    def _fit_limits(self, q: np.ndarray, ref: np.ndarray, margin: float = 0.0) -> np.ndarray | None:
        """Each angle turned by whole turns to lie within its limits, nearest ref; None if one cannot."""
        out = np.empty(6)
        for i, (v, r, lo, hi) in enumerate(
            zip(q, ref, self.chain.lower + margin, self.chain.upper - margin, strict=True)
        ):
            cands = [v + k * 2 * math.pi for k in (-1, 0, 1) if lo - 1e-6 <= v + k * 2 * math.pi <= hi + 1e-6]
            if not cands:
                return None
            out[i] = min(cands, key=lambda x: abs(x - r))
        return out

    def ik(
        self, q_now: dict[str, float], T_B_target: np.ndarray, w_pos: float = 1.0, w_rot: float = 0.01, iters: int = 2
    ) -> IKResult:
        """The full pose. w_pos, w_rot and iters are the 5-axis IK's knobs and do not apply: six joints reach the
        position and the orientation."""
        if jit.READY.is_set():
            return self._ik_jit(q_now, T_B_target)
        return self._ik_python(q_now, T_B_target)

    def _ik_jit(self, q_now: dict[str, float], T_B_target: np.ndarray) -> IKResult:
        """`_ik_python`, compiled (kinematics6_jit.py)."""
        q, T, e = jit.ik(
            self._data,
            self._to_urdf(q_now),
            np.ascontiguousarray(T_B_target, dtype=np.float64),
            NEAR_TARGET[0],
            NEAR_TARGET[1],
            math.radians(STRAIGHT_WRIST_DEG),
            math.radians(STEP_CAP_DEG),
            math.radians(5.0),
            EXACT[0],
            EXACT[1],
            ROT_SCALE_M,
            PLACE_TURN,
            *PLACE_DAMP,
        )
        return IKResult(
            self._from_urdf(q),
            float(np.linalg.norm(e[:3])),
            float(np.degrees(np.linalg.norm(e[3:]))),
            [float(x) for x in e[3:]],
            T,
        )

    def track(
        self, q_now: dict[str, float], T_B_target: np.ndarray, most_deg: float, turn: float = 1.0, **_
    ) -> IKResult:
        """The joints for a hand to follow, a small step from the joints now. `turn`: the share of what the gripper has
        yet to turn that this step may do, as the position comes first when the joints are at their top speed.

        It goes to the exact pose nearest to the joints now that keeps the elbow roll untwisted (`_reachable`); near a
        straight wrist, where the roll hardly matters, that follows slowly instead of swinging round. The elbow keeps to
        the side of straight on which it has room to bend; an arm that stands the other way is taken as it is."""
        v = self._to_urdf(q_now)
        kin = self if v[2] < self._following.chain.lower[2] - 1e-6 else self._following
        ch, most = copy.copy(kin.chain), math.radians(most_deg)
        v = ch.clamp(v)
        ch.lower, ch.upper = kin._range(v)
        T, g = kin._reachable(v, T_B_target)
        q = ch.track(v, T, most, turn) if g is None else ch.glide_to(v, g, T, most, turn)
        T = ch.fk(q)
        e = ch.error(T_B_target, T)
        p, a = math.sqrt(e[:3] @ e[:3]), math.sqrt(e[3:] @ e[3:])
        return IKResult(self._from_urdf(q), p, math.degrees(a), [float(x) for x in e[3:]], T)

    def _reachable(self, q: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The target with a direction the arm can take there, and the exact pose for it to go to from q (None: stay with
        the pose as it is and get as close as it goes).

        A direction it cannot take is eased toward the one of the arm's natural pose there, just as far as needed. That
        depends on the target alone: chased step by step instead, the arm would contort itself into dead ends."""
        S = self._untwisted(q, T)
        if not len(S):
            R0 = self.chain.fk(self._natural(T))[:3, :3]
            away = _log(T[:3, :3] @ R0.T)
            lo, hi, best = 0.0, 1.0, None
            for _ in range(EASE_STEPS):
                f = (lo + hi) / 2
                Tf = T.copy()
                th = f * math.sqrt(away @ away)
                Tf[:3, :3] = _rot(away * (f / max(th, 1e-12)), th) @ R0
                Sf = self._untwisted(q, Tf)
                if len(Sf):
                    lo, best = f, (Tf, Sf)
                else:
                    hi = f
            if best is None:
                return T, None
            T, S = best
        d = np.abs(S - q)
        i = int(np.argmin(d.max(1) + 0.3 * d.sum(1)))
        return T, S[i] if d[i, 3] < SWING or self.chain._off(q, T)[1] > WRONG else None

    def _untwisted(self, q: np.ndarray, T: np.ndarray) -> np.ndarray:
        """The exact poses for T within the joints' range for following."""
        S = self.exact(T, q)
        lo, hi = self._range(q)
        return S[np.all((S >= lo - 1e-9) & (S <= hi + 1e-9), axis=1)]

    def _range(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The joints' range for following, from q on: an arm that is beyond it only comes back."""
        lo, hi = self.chain.lower.copy(), self.chain.upper.copy()
        lo[3], hi[3] = max(lo[3], min(-ROLL_RANGE, q[3])), min(hi[3], max(ROLL_RANGE, q[3]))
        hi[1] = min(hi[1], max(LIFT_MOST, q[1]))
        hi[2] = min(hi[2], max(ELBOW_MOST, q[2]))
        lo[4] = max(lo[4], min(WRIST_LEAST, q[4]))
        return lo, hi

    def _natural(self, T: np.ndarray) -> np.ndarray:
        """The arm's working pose at T's position: forearm and gripper untwisted, the wrist bent."""
        q = self.chain.clamp(NATURAL)
        for _ in range(6):
            J, tip = self.chain.jacobian(q)
            Jp = J[:3] * NATURAL_FREE
            q = self.chain.clamp(q + Jp.T @ np.linalg.solve(Jp @ J[:3].T + 1e-5 * np.eye(3), T[:3, 3] - tip[:3, 3]))
        return q

    def _closer(self, T: np.ndarray, q: np.ndarray, ref: np.ndarray) -> bool:
        """q is closer to T than ref, and its position no further away."""
        (p, a), (p0, a0) = self.chain._off(q, T), self.chain._off(ref, T)
        return p <= max(p0 + 1e-5, 1e-4) and p * p + (ROT_SCALE_M * a) ** 2 < p0 * p0 + (ROT_SCALE_M * a0) ** 2

    def _ik_python(self, q_now: dict[str, float], T_B_target: np.ndarray) -> IKResult:
        """The reference IK, numpy and plain floats."""
        ch = self.chain
        ref = ch.clamp(self._to_urdf(q_now))
        e_now = ch.error(T_B_target, ch.fk(ref))
        near = e_now[:3] @ e_now[:3] < NEAR_TARGET[0] ** 2 and e_now[3:] @ e_now[3:] < NEAR_TARGET[1] ** 2
        straight = math.radians(STRAIGHT_WRIST_DEG)

        # the branches in the order of their distance from the joints now; the first that is exact wins
        ranked = []
        for b in ch.branches(T_B_target, ref):
            f = self._fit_limits(b, ref, -math.radians(5.0))  # a little beyond: the passes may still bring it in
            if f is not None:
                ranked.append((float(np.sum((f - ref) ** 2)), f))
        ranked.sort(key=lambda x: x[0])
        best = None
        # a near target: the two nearest branches (the others would be a jump anyway); the arm calls again each tick
        for _, b in ranked[:2] if near else ranked:
            best = self._exact(T_B_target, b, ref)
            if best is not None:
                break
        cap = math.radians(STEP_CAP_DEG)
        singular = best is not None and float(np.max(np.abs(best - ref))) > cap  # a small turn asks a lot of a joint
        if best is not None and not (near and (singular or min(abs(best[4]), abs(ref[4])) < straight)):
            q = best
        else:
            # wrist almost straight, near another singular pose, or no exact solution within the limits: step from the
            # joints now, damped; a near target in bounded steps, so the safety's jump check does not stop the arm there
            iters = 6 if near else 12
            q = None
            if best is not None:
                # the damped step, or straight over to the exact solution (from the wrong side of a singular pose, the
                # elbow bent the other way, every damped step leads away): the first that gets closer
                for x in (ch.step(ref, T_B_target, iters), best):
                    x = _capped(ref, x, cap) if near else x
                    if not near or self._closer(T_B_target, x, ref):
                        q = x
                        break
            if q is None:
                # no exact solution, or only one on the far side of a flip of the wrist, which would swing the gripper
                # away: the position, and the orientation as close as it gets from here
                q = ch.place(ref, T_B_target, iters, cap if near else math.inf)
        T = ch.fk(q)
        e = ch.error(T_B_target, T)
        return IKResult(
            self._from_urdf(q),
            float(np.linalg.norm(e[:3])),
            float(np.degrees(np.linalg.norm(e[3:]))),
            [float(x) for x in e[3:]],
            T,
        )
