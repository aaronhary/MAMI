"""The hardware test ("Test current settings"): a short, fixed sequence of joint moves around a compact working pose (a
few fast moves with holds, one slow move), back to where the arm started, and what the joint encoders say about it at the tool tip: how close the arm stops to its command, how
far it trails while moving, how much it shakes while moving slowly and while holding, how long it takes to settle.

Every pose is checked against the joint limits and kept compact (above the table, no further out than the working
pose) so the test needs no knowledge of the rig around the arm. The estimate for settings not tested yet comes from
the bench A/B runs of 2026-12-19: effects measured relative to the defaults, scaled
to the last test the user ran (`estimate`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DT = 0.02
FAST_DEG_S = 40.0  # peak joint speed of the fast moves
SLOW_DEG_S = 4.0  # and of the slow sweeps
APPROACH_DEG_S = 20.0
HOLD_S = 1.5
SLOW_HOLD_S = 1.0
MIN_Z_M = 0.05  # the tool tip stays this far above the base's foot (the table)
REACH_MARGIN_M = 0.03  # and no further out than the working pose plus this
LIMIT_MARGIN_DEG = 5.0
TRACK_ABORT_DEG = 15.0  # a joint this far from its command: blocked, the test stops

# the working pose the test moves around: close in front of the base, tip well above the table, pointing down
# (wrist_roll from level: rods horizontal, camera on top)
CENTER = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -50.0,
    "elbow_flex": 30.0,
    "elbow_roll": 0.0,
    "wrist_flex": 60.0,
    "wrist_roll": 0.0,
}
FAST_POSES = [
    ("turn, reach", {"shoulder_pan": 20.0, "shoulder_lift": 8.0, "elbow_flex": -8.0}),
    ("turn the other way, wrist", {"shoulder_pan": -20.0, "wrist_flex": -20.0, "wrist_roll": 40.0}),
    ("fold, wrist up", {"shoulder_lift": -10.0, "elbow_flex": 15.0, "wrist_flex": 25.0, "elbow_roll": 15.0}),
    ("back to centre", {}),
]
# one slow move that turns every loaded joint a little (jitter and trailing at slow speed)
SLOW_MOVE = ("slow move", {"shoulder_pan": 10.0, "shoulder_lift": 6.0, "elbow_flex": -8.0, "wrist_flex": 10.0})


@dataclass
class Segment:
    label: str
    kind: str  # approach | fast | slow | hold | return
    qs: list[dict[str, float]] = field(default_factory=list)


def _minjerk(q0: dict[str, float], q1: dict[str, float], vpeak: float, dt: float = DT) -> list[dict[str, float]]:
    d = max((abs(q1[j] - q0[j]) for j in q0), default=0.0)
    T = max(0.6, 1.875 * d / vpeak)
    n = max(2, int(round(T / dt)))
    out = []
    for k in range(1, n + 1):
        s = k / n
        b = 10 * s**3 - 15 * s**4 + 6 * s**5
        out.append({j: q0[j] + (q1[j] - q0[j]) * b for j in q0})
    return out


def _hold(q: dict[str, float], s: float, dt: float = DT) -> list[dict[str, float]]:
    return [dict(q)] * max(1, int(round(s / dt)))


class Planner:
    def __init__(self, kin, joints: tuple[str, ...], margin_deg: float = LIMIT_MARGIN_DEG):
        self.kin = kin
        self.joints = tuple(j for j in joints if j != "gripper")
        self.lim = kin.limits()
        self.margin = margin_deg
        self.approach_deg_s = APPROACH_DEG_S
        self.center = self.level_pose(CENTER)
        p = self.kin.fk(self.center)[:3, 3]
        self.reach = float(np.hypot(p[0], p[1]))

    def level_pose(self, q: dict[str, float]) -> dict[str, float]:
        """A pose whose wrist_roll counts from level, in the arm's own degrees."""
        out = {j: float(q.get(j, 0.0)) for j in self.joints}
        out["wrist_roll"] += self.kin.level_roll_deg
        return out

    def why_not(self, q: dict[str, float], reach: float | None = None, min_z: float | None = None) -> str | None:
        for j in self.joints:
            lo, hi = self.lim.get(j, (-180.0, 180.0))
            if not lo + self.margin <= q[j] <= hi - self.margin:
                return f"{j} {q[j]:.0f}° is near its limit"
        p = self.kin.fk(q)[:3, 3]
        if p[2] < (MIN_Z_M if min_z is None else min_z):
            return f"the tip would be {p[2] * 1000:.0f} mm above the table"
        if float(np.hypot(p[0], p[1])) > (self.reach if reach is None else reach) + REACH_MARGIN_M:
            return "the arm would reach further out than the test allows"
        return None

    def path_ok(
        self, qs: list[dict[str, float]], every: int = 5, reach: float | None = None, min_z: float | None = None
    ) -> str | None:
        for q in qs[::every] + qs[-1:]:
            w = self.why_not(q, reach, min_z)
            if w:
                return w
        return None

    def pose(self, offs: dict[str, float]) -> dict[str, float] | None:
        """center + offsets, halved up to twice until it passes; None if it never does."""
        for scale in (1.0, 0.5, 0.25):
            q = {j: self.center[j] + scale * offs.get(j, 0.0) for j in self.joints}
            if self.why_not(q) is None:
                return q
        return None

    def approach(self, start: dict[str, float]) -> list[Segment]:
        """From start to the working pose and a short settle there; ValueError if the way in or back out does not fit."""
        start = {j: float(start[j]) for j in self.joints}
        w = self.why_not(self.center)
        if w:
            raise ValueError(f"the test's working pose does not fit this arm: {w}")
        approach = _minjerk(start, self.center, self.approach_deg_s)
        # on the way in and back out: never further out than the start or the working pose, never lower than the start
        p0 = self.kin.fk(start)[:3, 3]
        reach = max(self.reach, float(np.hypot(p0[0], p0[1])))
        min_z = min(MIN_Z_M, float(p0[2]) - 0.01)
        bad = self.path_ok(approach, reach=reach, min_z=min_z) or self.path_ok(
            _minjerk(self.center, start, self.approach_deg_s), reach=reach, min_z=min_z
        )
        if bad:
            raise ValueError(f"cannot go to the test's working pose from here ({bad}): move the arm closer to it first")
        return [
            Segment("to the working pose", "approach", approach),
            Segment("settle", "hold", _hold(self.center, 1.0)),
        ]

    def back(self, cur: dict[str, float], start: dict[str, float]) -> Segment:
        """From the working pose (or near it) back to where the arm started (the way approach() checked)."""
        cur = {j: float(cur[j]) for j in self.joints}
        return Segment(
            "back to the start", "return", _minjerk(cur, {j: float(start[j]) for j in self.joints}, self.approach_deg_s)
        )

    def plan(self, start: dict[str, float]) -> list[Segment]:
        start = {j: float(start[j]) for j in self.joints}
        segs = self.approach(start)
        cur = self.center
        for label, offs in FAST_POSES:
            q = self.pose(offs) if offs else dict(self.center)
            if q is None:
                continue
            path = _minjerk(cur, q, FAST_DEG_S)
            if self.path_ok(path):
                continue
            segs.append(Segment(label, "fast", path))
            segs.append(Segment(label, "hold", _hold(q, HOLD_S)))
            cur = q
        if cur != self.center:
            segs.append(Segment("back to centre", "fast", _minjerk(cur, self.center, FAST_DEG_S)))
            segs.append(Segment("back to centre", "hold", _hold(self.center, HOLD_S)))
            cur = self.center
        label, offs = SLOW_MOVE
        q = self.pose(offs)
        if q is not None and not self.path_ok(slow := _minjerk(cur, q, SLOW_DEG_S)):
            segs += [Segment(label, "slow", slow), Segment(label, "hold", _hold(q, SLOW_HOLD_S))]
            # straight back to the start from there if that way stays as compact as the way in, else via the centre
            p0 = self.kin.fk(start)[:3, 3]
            reach = max(self.reach, float(np.hypot(p0[0], p0[1])))
            min_z = min(MIN_Z_M, float(p0[2]) - 0.01)
            if self.path_ok(_minjerk(q, start, APPROACH_DEG_S), reach=reach, min_z=min_z):
                segs.append(Segment("back to centre", "fast", _minjerk(q, self.center, FAST_DEG_S)))
                q = self.center
            cur = q
        segs.append(self.back(cur, start))
        return segs


def duration_s(segs: list[Segment]) -> float:
    return sum(len(s.qs) for s in segs) * DT


# ---------------------------------------------------------------------------------------------------------- analysis
METRICS = ("hold_mm", "track_fast_mm", "track_slow_mm", "jitter_move_mm", "jitter_hold_mm", "settle_s")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            k = i
            while k < n and mask[k]:
                k += 1
            out.append((i, k))
            i = k
        else:
            i += 1
    return out


def classify(t: np.ndarray, qc: np.ndarray) -> np.ndarray:
    """Per sample: hold, slow or fast, from the command's joint speed (for recordings without segment kinds)."""
    v = np.abs(np.gradient(qc, t, axis=0)).max(1) if len(t) > 2 else np.zeros(len(t))
    kinds = np.where(v > 0.3, "slow", "hold").astype(object)
    for a, b in _runs(v > 0.3):
        if v[a:b].max() > 15.0:
            kinds[a:b] = "fast"
    return kinds


def analyse(t, q_cmd: list[dict], q: list[dict], kin, kinds=None, joints: tuple[str, ...] | None = None) -> dict:
    """The test's numbers at the tool tip (mm, s) from per-tick commands and encoder readings."""
    joints = joints or tuple(j for j in q[0] if j != "gripper")
    t = np.asarray(t, float)
    qc = np.array([[c[j] for j in joints] for c in q_cmd])
    qm = np.array([[m[j] for j in joints] for m in q])
    kinds = np.asarray(kinds if kinds is not None else classify(t, qc), object)
    kinds = np.where(np.isin(kinds, ("approach", "return")), "skip", kinds)
    P = np.array([kin.fk(dict(zip(joints, r, strict=True)))[:3, 3] for r in qm]) * 1000
    Pc = np.array([kin.fk(dict(zip(joints, r, strict=True)))[:3, 3] for r in qc]) * 1000
    err = np.linalg.norm(Pc - P, axis=1)
    # shake: the tip minus its own 0.4 s centred average, where the whole window is one kind of motion
    k = int(round(0.4 / DT)) | 1
    h = k // 2
    shake = np.full(len(t), np.nan)
    for kind in ("hold", "slow"):
        for a, b in _runs(kinds == kind):
            if b - a <= k:
                continue
            ker = np.ones(k) / k
            sm = np.column_stack([np.convolve(P[a:b, i], ker, "valid") for i in range(3)])
            shake[a + h : b - h] = np.linalg.norm(P[a + h : b - h] - sm, axis=1)
    hold_err, settle = [], []
    for a, b in _runs(kinds == "hold"):
        n_end = int(round(0.5 / DT))
        if (b - a) * DT < 0.9:
            continue
        hold_err += list(err[b - n_end : b])
        if a > 0 and kinds[a - 1] == "fast":
            final = P[b - int(round(0.3 / DT)) : b].mean(0)
            d = np.linalg.norm(P[a:b] - final, axis=1)
            out = np.nonzero(d > 0.3)[0]
            settle.append(0.0 if len(out) == 0 else (out[-1] + 1) * DT)

    def rms(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return None if len(x) == 0 else round(float(np.sqrt(np.mean(x**2))), 3)

    return {
        "hold_mm": rms(hold_err),
        "track_fast_mm": rms(err[kinds == "fast"]),
        "track_slow_mm": rms(err[kinds == "slow"]),
        "jitter_move_mm": rms(shake[kinds == "slow"]),
        "jitter_hold_mm": rms(shake[kinds == "hold"]),
        "settle_s": None if not settle else round(float(np.mean(settle)), 2),
        "samples": int(len(t)),
    }


# ---------------------------------------------------------------------------------------------------------- estimate
# Bench A/B runs on the left 6-axis arm, 2026-12-19 (slow straight lines with 2 s holds;
# lines.py: 40 mm/s lines), each trace through `analyse`. BASE: the defaults' numbers (mm at the tip). The tables:
# each metric relative to the defaults when one thing changes; effects multiply, values in between interpolate.
BASE = {
    "hold_mm": 1.22,
    "track_fast_mm": 2.62,
    "track_slow_mm": 1.48,
    "jitter_move_mm": 0.69,
    "jitter_hold_mm": 0.16,
    "settle_s": None,
}
_ONE = dict.fromkeys(METRICS, 1.0)
KI_POINTS = {  # servo_ki: the integral that pulls each joint onto its goal at rest
    0.0: {**_ONE, "hold_mm": 4.53, "track_slow_mm": 3.59, "jitter_move_mm": 0.85, "jitter_hold_mm": 0.15},
    1.0: {**_ONE, "hold_mm": 1.12, "track_slow_mm": 1.71, "jitter_move_mm": 0.97, "jitter_hold_mm": 1.29},
    4.0: _ONE,
}
DYN_OFF = {
    **_ONE,
    "hold_mm": 0.53,
    "track_fast_mm": 2.33,
    "track_slow_mm": 1.14,
    "jitter_move_mm": 1.04,
    "jitter_hold_mm": 0.55,
}
ACCEL_POINTS = {
    60: _ONE,
    254: {**_ONE, "hold_mm": 0.83, "track_slow_mm": 1.15, "jitter_move_mm": 1.04, "jitter_hold_mm": 1.03},
}
# correction off (plain servos, no gravity feed-forward either): moving from the plain line runs; holding assumed as the
# integral off plus half again for the sag the gravity term no longer takes out (not measured: marked unsure)
CORRECT_OFF = {
    **_ONE,
    "hold_mm": 6.8,
    "track_fast_mm": 4.9,
    "track_slow_mm": 3.2,
    "jitter_move_mm": 1.07,
    "jitter_hold_mm": 0.15,
}
MEASURED_KEYS = ("servo_accel", "servo_correct", "servo_ki", "servo_dynamic")  # what the bench changed
UNMEASURED_KEYS = ("servo_p", "servo_d", "servo_i")  # no bench data: only a test tells
KEYS = MEASURED_KEYS + UNMEASURED_KEYS


def _interp(points: dict, x: float, key: str) -> tuple[float, bool]:
    """(value, outside the measured range)."""
    xs = sorted(points)
    if x <= xs[0]:
        return points[xs[0]][key], x < xs[0]
    if x >= xs[-1]:
        return points[xs[-1]][key], x > xs[-1]
    for a, b in zip(xs, xs[1:], strict=False):
        if a <= x <= b:
            f = (x - a) / (b - a)
            return points[a][key] * (1 - f) + points[b][key] * f, False
    return 1.0, True


def factors(s: dict) -> tuple[dict[str, float], list[str]]:
    """Each metric's factor for settings `s` relative to the defaults, and the settings it can only guess at."""
    out = dict(_ONE)
    unsure: list[str] = []
    if not s.get("servo_correct", True):
        return dict(CORRECT_OFF), ["servo_correct"]
    for m in METRICS:
        f, beyond = _interp(KI_POINTS, float(s.get("servo_ki", 4.0)), m)
        g, beyond_a = _interp(ACCEL_POINTS, float(s.get("servo_accel", 60)), m)
        out[m] *= f * g * (1.0 if s.get("servo_dynamic", True) else DYN_OFF[m])
        if beyond and "servo_ki" not in unsure:
            unsure.append("servo_ki")
        if beyond_a and "servo_accel" not in unsure:
            unsure.append("servo_accel")
    return out, unsure


def estimate(s: dict, defaults: dict, anchor: dict | None = None) -> dict:
    """Expected numbers for settings `s`: the last test (`anchor`: {"settings", "result"}) scaled by the bench's effects
    of what differs from it, or the bench's own numbers before any test. Settle time only comes from a test of the same
    settings. `unsure`: settings the estimate cannot account for (servo gains differ from the test, values outside what
    was measured)."""
    fs, unsure = factors(s)
    if anchor and anchor.get("result"):
        fa, _ = factors(anchor["settings"])
        base, ref, source = anchor["result"], anchor["settings"], "test"
    else:
        fa, base, ref, source = dict(_ONE), BASE, defaults, "bench"
    same = all(float(s.get(k, defaults[k])) == float(ref.get(k, defaults[k])) for k in KEYS)
    unsure += [k for k in UNMEASURED_KEYS if float(s.get(k, defaults[k])) != float(ref.get(k, defaults[k]))]
    out = {}
    for m in METRICS:
        b = base.get(m)
        if b is None or (m == "settle_s" and not same):
            out[m] = None
        else:
            out[m] = round(b * fs[m] / fa[m], 3)
    return {"values": out, "source": source, "unsure": unsure, "same_as_test": same and source == "test"}
