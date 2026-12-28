"""Joint play (Settings > Hardware > Joint play): how far each joint moves freely before its gears catch.

Nothing moves on its own: the torque goes off and the user moves one joint at a time gently back and forth. With the
torque off, a joint moves freely inside its play and stops where the gear teeth meet; turning it further means turning
the whole gear train (with a 1:345 servo that takes clearly more force). The servo's encoder sits on its output shaft,
so it reads both the same way; what tells them apart is where the joint turns back. Strokes from one stop to the other
all have the play's length, however hard the hand pushes against the stops, while a push that turns the gears comes
out longer by however far it went. So the play is the length most strokes share (`free_play`), and longer strokes are
counted as "the gears turned" so the user can push more gently. Pushing harder or softer no longer changes the number.

With a tag cube on the arm as its end effector and a stationary camera that sees it (found by itself, nothing to
choose), the camera's pose of the cube is compared with the pose the encoders predict (forward kinematics and the
arm's base): whatever moves without the encoders seeing it is play or flex after them (servo horns, screws, printed
parts, bearings). At rest the same comparison says how far the cube is from where the model puts it, when the base and
the cube's mount on the arm are measured.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from mami_lab.core.se3 import inv, pose7_to_T

REST_S = 2.0  # hands off at the start: the still arm, the encoders' and the camera's noise
STEP_DEG = 360.0 / 4096  # one encoder step
MIN_SAMPLES = 25  # arm samples (50 Hz) before a joint is looked at
MIN_STROKES = 3  # strokes of the same length before a play is given
MIN_CAM = 8  # camera samples for the camera's part
SMOOTH = 5  # camera samples in the running median (tag noise)
LIVE_EVERY_S = 0.3
OFF_ARM_MM = 40.0  # at rest further than this from where the model puts it: the cube is not on the arm
MOVES_WITH = 0.5  # the camera's and the encoders' motion must correlate this well, or the cube is not on the arm

POSE_KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw")


def extent(P) -> float | None:
    """How far a cloud of points (or values) spreads along its main direction, robustly: 2nd to 98th percentile."""
    P = np.asarray(P, float)
    if P.ndim == 1:
        P = P[:, None]
    if len(P) < 3:
        return None
    c = P - np.median(P, axis=0)
    if P.shape[1] > 1:
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        s = c @ vt[0]
    else:
        s = c[:, 0]
    return float(np.percentile(s, 98) - np.percentile(s, 2))


def running_median(P: np.ndarray, k: int = SMOOTH) -> np.ndarray:
    if len(P) < k or k < 2:
        return P
    h = k // 2
    pad = np.concatenate([P[:1].repeat(h, 0), P, P[-1:].repeat(h, 0)])
    return np.stack([np.median(pad[i : i + k], axis=0) for i in range(len(P))])


def turning_points(q: np.ndarray, tol: float) -> list[float]:
    """Where a back-and-forth reading turned back (by more than tol): its highs and lows in order. The last extreme is
    left out until the reading has turned back from it."""
    q = np.asarray(q, float)
    if len(q) < 2:
        return []
    out: list[float] = []
    d, ext = 0, float(q[0])
    lo = hi = float(q[0])
    for v in map(float, q[1:]):
        if d == 0:
            lo, hi = min(lo, v), max(hi, v)
            if hi - lo >= tol:
                d, ext = (1, v) if v == hi else (-1, v)
                out.append(lo if d == 1 else hi)
        elif d == 1:
            if v > ext:
                ext = v
            elif ext - v >= tol:
                out.append(ext)
                d, ext = -1, v
        else:
            if v < ext:
                ext = v
            elif v - ext >= tol:
                out.append(ext)
                d, ext = 1, v
    return out


def free_play(q_deg: np.ndarray, tol_deg: float = 1.5 * STEP_DEG) -> dict:
    """One joint's encoder (degrees) while it is moved back and forth with the torque off: the stroke length most strokes
    share (stop to stop: the play), and how many strokes were longer (the gears turned) or shorter (not to the stop)."""
    tps = turning_points(q_deg, tol_deg)
    a = np.abs(np.diff(tps)) / STEP_DEG  # stroke lengths, encoder steps
    out: dict = {"strokes": int(len(a)), "counted": 0, "too_far": 0, "short": 0, "last": None, "play_deg": None}
    if len(a) == 0:
        return out
    w = max(1.0, tol_deg / STEP_DEG)  # strokes this close count as the same length (the encoder's own step)
    near = [int(np.sum(np.abs(a - x) <= w)) for x in a]
    top = max(near)
    cands = sorted({float(x) for x, c in zip(a, near, strict=True) if c == top})
    x = cands[len(cands) // 2]  # ties: the middle one
    members = a[np.abs(a - x) <= w]
    steps = float(np.median(members))
    out["counted"] = len(members)
    out["too_far"] = int(np.sum(a > steps + w))
    out["short"] = int(np.sum(a < steps - w))
    out["last"] = "far" if a[-1] > steps + w else "short" if a[-1] < steps - w else "ok"
    if len(members) >= MIN_STROKES:
        out["play_steps"] = round(steps, 1)
        out["play_deg"] = round(steps * STEP_DEG, 3)
    return out


def camera_play(P_cam_mm: np.ndarray, P_enc_mm: np.ndarray) -> dict:
    """The cube's centre as the camera sees it and as the encoders predict it (same samples, mm): how far it moved for
    each, and how far the difference moved (what the encoders did not see). If the encoders say the tip moved but the
    camera's cube did not move with it, the cube is not on this arm: no numbers then."""
    Pc, Pe = running_median(np.asarray(P_cam_mm, float)), running_median(np.asarray(P_enc_mm, float))
    enc = extent(Pe)
    if enc is not None and enc >= 1.5 and len(Pe) >= MIN_CAM:
        c = Pe - np.median(Pe, axis=0)
        u = np.linalg.svd(c, full_matrices=False)[2][0]
        se, sc = c @ u, (Pc - np.median(Pc, axis=0)) @ u
        r = float(np.corrcoef(se, sc)[0, 1]) if np.std(sc) > 0 else 0.0
        if not r >= MOVES_WITH:
            return {"not_on_arm": True, "n_cam": len(Pc)}
    return {
        "cam_mm": _r(extent(Pc)),
        "enc_mm": _r(enc),
        "hidden_mm": _r(extent(Pc - Pe)),
        "n_cam": len(Pc),
    }


def _r(v: float | None, n: int = 2) -> float | None:
    return None if v is None else round(float(v), n)


def nearest_rigid(Xs: list[np.ndarray]) -> np.ndarray:
    """A representative of several rigid transforms: the one whose translation is nearest their median."""
    t = np.array([X[:3, 3] for X in Xs])
    m = np.median(t, axis=0)
    return Xs[int(np.argmin(np.linalg.norm(t - m, axis=1)))]


@dataclass
class Bucket:
    t: list[float] = field(default_factory=list)
    q: list[np.ndarray] = field(default_factory=list)
    tc: list[float] = field(default_factory=list)  # camera samples: capture time, cube pose in W, TCP pose in W
    Tc: list[np.ndarray] = field(default_factory=list)
    Tf: list[np.ndarray] = field(default_factory=list)  # (in the arm's base frame)


class PlaySession:
    """One measurement. Fed from the control loop (arm samples) and the tracker (camera samples), driven by the
    runtime (phases) and the commands (which joint)."""

    def __init__(
        self,
        arm: str,
        joints: tuple[str, ...],
        fk,  # q dict -> T_B_tcp (the arm's forward kinematics)
        T_W_B: np.ndarray | None,  # the arm's base in the world; None: not measured, taken from the cube at rest
        cube: str | None = None,
        track: tuple[str, str] | None = None,  # (row kind, row name) of the cube in the tracker's rows
        T_E_cube: np.ndarray | None = None,  # tracked frame -> cube frame (a MAMI's TCP -> its cube)
        mount: np.ndarray | None = None,  # T_tcp_cube: where the cube sits on the arm (None: not measured)
    ):
        self.arm, self.joints, self.fk, self.T_W_B = arm, tuple(j for j in joints if j != "gripper"), fk, T_W_B
        self.cube, self.track, self.T_E_cube, self.mount = cube, track, T_E_cube, mount
        self.phase = "rest"  # rest | joint | done | aborted
        self.joint: str | None = None
        self.why: str | None = None
        self.t_phase = time.monotonic()
        self.buckets: dict[str, Bucket] = {"rest": Bucket()}
        self.results: dict[str, dict] = {}
        self.rest: dict = {}
        self.cam_role: str | None = None
        self.t_cam_last: float | None = None
        self.n_cam = 0
        self.saved = False
        self._last_arm: tuple[float, np.ndarray] | None = None
        self._prev_arm: tuple[float, np.ndarray] | None = None
        self._live: tuple[float, dict] | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ phases
    def _key(self) -> str | None:
        return "rest" if self.phase == "rest" else self.joint if self.phase == "joint" else None

    def set_phase(self, phase: str, joint: str | None = None, why: str | None = None) -> None:
        with self._lock:
            if self.phase == "joint" and self.joint:
                self.results[self.joint] = self._result(self.joint)
            if phase == "joint" and self.phase == "rest":
                self.rest = self._rest()
            self.phase, self.joint, self.why = phase, joint if phase == "joint" else None, why
            self.t_phase = time.monotonic()
            if phase == "joint" and joint:
                self.buckets[joint] = Bucket()  # (again: redo)
                self.results.pop(joint, None)
                self._live = None

    @property
    def active(self) -> bool:
        return self.phase in ("rest", "joint")

    # ------------------------------------------------------------------ samples
    def on_arm(self, kind: str, rows: list[dict]) -> None:
        for r in rows:
            if r.get("name") != self.arm:
                continue
            try:
                q = np.array([float(r[f"q_{j}"]) for j in self.joints])
            except (KeyError, TypeError):
                continue
            t = r["t_ns"] / 1e9
            with self._lock:
                self._prev_arm, self._last_arm = self._last_arm, (t, q)
                k = self._key()
                if k is not None:
                    b = self.buckets.setdefault(k, Bucket())
                    b.t.append(t)
                    b.q.append(q)

    def _q_at(self, t: float) -> np.ndarray | None:
        a, b = self._prev_arm, self._last_arm
        if b is None:
            return None
        if a is None or b[0] <= a[0] or t >= b[0]:
            return b[1]
        w = float(np.clip((t - a[0]) / (b[0] - a[0]), 0.0, 1.0))
        return a[1] + w * (b[1] - a[1])

    def on_cam(self, kind: str, rows: list[dict]) -> None:
        if self.track is None or kind != "pov":
            return
        role = next((r.get("name") for r in rows if r.get("kind") == "pov"), None)
        for r in rows:
            if (r.get("kind"), r.get("name")) != self.track:
                continue
            if self.cam_role is None:
                self.cam_role = role
            if role != self.cam_role:  # one camera only: two would add their difference
                continue
            T = pose7_to_T(np.array([r[k] for k in POSE_KEYS], float))
            if self.T_E_cube is not None:
                T = T @ self.T_E_cube
            t = r["t_ns"] / 1e9
            with self._lock:
                self.t_cam_last = time.monotonic()
                self.n_cam += 1
                k = self._key()
                q = self._q_at(t)
                if k is None or q is None:
                    continue
                Tf = self.fk(dict(zip(self.joints, q.tolist(), strict=True)))
                b = self.buckets.setdefault(k, Bucket())
                b.tc.append(t)
                b.Tc.append(T)
                b.Tf.append(Tf)

    # ------------------------------------------------------------------ results
    def _X(self) -> np.ndarray | None:
        """TCP -> cube: the measured mount, else where the cube sat on the TCP at rest."""
        if self.mount is not None:
            return self.mount
        return self.rest.get("X")

    def _base(self) -> np.ndarray | None:
        return self.T_W_B if self.T_W_B is not None else self.rest.get("T_W_B")

    @staticmethod
    def _cam_points(b: Bucket, X: np.ndarray, T_W_B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pc = np.array([T[:3, 3] for T in b.Tc]) * 1000
        Pe = np.array([(T_W_B @ Tf @ X)[:3, 3] for Tf in b.Tf]) * 1000
        return Pc, Pe

    def _rest(self) -> dict:
        b = self.buckets.get("rest")
        out: dict = {}
        if b is None or len(b.q) < 5:
            return out
        Q = np.array(b.q)
        noise = {j: float((extent(Q[:, i]) or 0.0) / STEP_DEG) for i, j in enumerate(self.joints)}
        out["noise"] = noise
        out["enc_noise_steps"] = round(max(noise.values()), 1)
        pairs = list(zip(b.Tf, b.Tc, strict=True))
        T_W_B = self.T_W_B
        if T_W_B is None and self.mount is not None and len(pairs) >= MIN_CAM:
            # the base is not measured: where the cube at rest says it is (no offset from the model then)
            T_W_B = out["T_W_B"] = nearest_rigid([Tc @ inv(self.mount) @ inv(Tf) for Tf, Tc in pairs])
        if T_W_B is not None and len(pairs) >= MIN_CAM:
            out["X"] = nearest_rigid([inv(T_W_B @ Tf) @ Tc for Tf, Tc in pairs])
            X = self.mount if self.mount is not None else out["X"]
            Pc, Pe = self._cam_points(b, X, T_W_B)
            out["cam_noise_mm"] = _r(extent(running_median(Pc - Pe)))
            if self.mount is not None and self.T_W_B is not None:
                off_W = np.median(Pc - Pe, axis=0)  # mm, in W
                off_B = T_W_B[:3, :3].T @ off_W
                out["offset_mm"] = _r(float(np.linalg.norm(off_W)), 1)
                out["offset_B_mm"] = [round(float(v), 1) for v in off_B]
                if out["offset_mm"] > OFF_ARM_MM:
                    out["not_on_arm"] = True
        out["n_cam"] = len(b.Tc)
        return out

    def _tol(self, j: str) -> float:
        """Turning back by less than this is noise (degrees): 1.5 encoder steps, more for a noisy encoder, at most 3."""
        n = self.rest.get("noise", {}).get(j, 0.0)
        return min(3.0, max(1.5, n + 0.5)) * STEP_DEG

    def _mm_per_deg(self, q: dict[str, float], j: str) -> float:
        """mm at the tool tip per degree of joint j, at pose q."""
        p0 = self.fk(q)[:3, 3]
        q2 = dict(q)
        q2[j] += 0.5
        return float(np.linalg.norm(self.fk(q2)[:3, 3] - p0) * 1000 / 0.5)

    def _result(self, j: str) -> dict:
        b = self.buckets.get(j)
        if b is None or len(b.q) < MIN_SAMPLES:
            return {"n": 0 if b is None else len(b.q)}
        i = self.joints.index(j)
        Q = np.array(b.q)
        out = {"n": len(b.q), **free_play(Q[:, i], self._tol(j))}
        if out["play_deg"] is not None:
            qm = dict(zip(self.joints, np.median(Q, axis=0).tolist(), strict=True))
            out["tip_mm"] = round(out["play_deg"] * self._mm_per_deg(qm, j), 2)
        X, T_W_B = self._X(), self._base()
        if X is not None and T_W_B is not None and len(b.Tc) >= MIN_CAM and not self.rest.get("not_on_arm"):
            out |= camera_play(*self._cam_points(b, X, T_W_B))
        return out

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            live = None
            if self.phase == "joint" and self.joint:
                if self._live is None or now - self._live[0] > LIVE_EVERY_S:
                    self._live = (now, self._result(self.joint))
                live = self._live[1]
            rest = {k: v for k, v in self.rest.items() if k not in ("q0", "X", "T_W_B", "noise")}
            seen = self.t_cam_last is not None and now - self.t_cam_last < 0.6
            return {
                "state": self.phase,
                "arm": self.arm,
                "cube": self.cube,
                "mount": self.mount is not None,
                "base": "measured" if self.T_W_B is not None else "from the cube",
                "joints": list(self.joints),
                "joint": self.joint,
                "why": self.why,
                "rest_left_s": round(max(0.0, REST_S - (now - self.t_phase)), 1) if self.phase == "rest" else None,
                "cam": None if self.track is None else {"seen": seen, "role": self.cam_role, "n": self.n_cam},
                "rest": rest,
                "results": {**self.results, **({self.joint: live} if live is not None and self.joint else {})},
                "saved": self.saved,
            }

    def summary(self) -> dict:
        """What is kept (config/hardware.yaml)."""
        rest = {k: v for k, v in self.rest.items() if k not in ("q0", "X", "T_W_B", "noise")}
        return {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "arm": self.arm,
            "cube": self.cube,
            "rest": rest,
            "results": {j: r for j, r in self.results.items() if r.get("play_deg") is not None},
        }
