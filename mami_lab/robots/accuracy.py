"""Measured accuracy corrections of one follower: its kinematic calibration, and the servo correction.

Kinematics. The model is the CAD (URDF); the arm deviates from it. LeRobot's joint calibration puts each joint's zero
in the middle of the range it was moved through, which is not where the URDF has it (on the 6-axis arm the elbow was
9 degrees off), and the printed links are a millimetre or so off. Measured with a camera that sees a tag cube on the
wrist and a fixed one beside the base: `offsets_deg` are added to LeRobot's joint values
before the model, and `geometry` moves each joint's origin by a small rotation and translation. An arm without the
file is the plain URDF.

Servo. An STS3215 at LeRobot's gains (P 16, I 0) stops short of its goal by friction and gravity, by up to 2.5 deg
and by a different amount depending on the direction it came from: the same command left the 6-axis arm's cube up to
10 mm apart. The encoder itself is right (its reading explains where the cube is to 0.5 mm), so `ServoCorrector`
closes the loop on it: the gravity torque about each joint, times what the servo yields per N m, is added to the
goal, and once the command and the joint have stood still for 0.2 s (the servo stopped where it stops) an integral
moves the goal until the encoder reads the command to one step (0.09 deg), then stops (no hunting around the goal; it
starts again at three steps). Measured: mean error 0.49 ->
0.10 deg, worst 2.4 -> 0.26 deg, the arm still once there. While the command moves, each joint trails it by
70-150 ms of its speed plus friction (up to 3.5 deg on the shoulder at 16 deg/s, so a straight line bowed by
millimetres): `velocity_ff_s` times the command's speed and `friction_ff_deg` in the direction it moves are added.
What they leave, the integral learns on the way, against where the joint should be by then: with nothing left to make
up for at the end, the arm glides into its stop instead of standing short of it and hopping there. All of it grows as
the servos' P gets smaller (`servo_p`): a softer servo yields and trails more. An arm that was not measured gets TYPICAL.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from mami_lab.config import paths

STEP_DEG = 360.0 / 4095  # one encoder step as LeRobot converts it
G = np.array([0.0, 0.0, -9.81])  # the base stands on a level table: its z is up


@dataclass
class ArmAccuracy:
    offsets_deg: dict[str, float] = field(default_factory=dict)  # model joint = LeRobot joint + offset
    geometry: np.ndarray | None = None  # (n joints, 6): rotvec (rad), translation (m), right-multiplied on each origin
    gravity_ff: dict[str, float] = field(default_factory=dict)  # servo goal += coef (deg / N m) * gravity torque
    meta: dict = field(default_factory=dict)
    velocity_ff: dict[str, float] = field(default_factory=dict)  # servo goal += coef (s) * command speed (deg/s)
    friction_ff: dict[str, float] = field(default_factory=dict)  # servo goal += coef (deg) in the direction it moves

    def to_dict(self) -> dict:
        return {
            "offsets_deg": {k: round(float(v), 4) for k, v in self.offsets_deg.items()},
            "geometry": None if self.geometry is None else np.round(self.geometry, 7).tolist(),
            "gravity_ff_deg_per_nm": {k: round(float(v), 3) for k, v in self.gravity_ff.items()},
            "velocity_ff_s": {k: round(float(v), 4) for k, v in self.velocity_ff.items()},
            "friction_ff_deg": {k: round(float(v), 3) for k, v in self.friction_ff.items()},
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ArmAccuracy:
        g = d.get("geometry")
        return cls(
            {str(k): float(v) for k, v in (d.get("offsets_deg") or {}).items()},
            None if g is None else np.asarray(g, float),
            {str(k): float(v) for k, v in (d.get("gravity_ff_deg_per_nm") or {}).items()},
            dict(d.get("meta") or {}),
            {str(k): float(v) for k, v in (d.get("velocity_ff_s") or {}).items()},
            {str(k): float(v) for k, v in (d.get("friction_ff_deg") or {}).items()},
        )


# What an STS3215 needs in this arm, for one whose own was not measured (a rebuilt arm, a new joint calibration): how
# far it yields and trails belongs to the servo and the load, hardly to the single arm. Measured on the 6-axis arm on
# 2026-12-18; with these numbers a model of the servo gives the hardware tests of the arm rebuilt on 2026-12-21 (P 4 to
# 32) to about a tenth. The joints' zeros and the links' geometry are not in it: they are each arm's own.
TYPICAL = ArmAccuracy(
    gravity_ff={"shoulder_lift": -2.75, "elbow_flex": -2.93, "elbow_roll": -2.05, "wrist_flex": -1.92},
    velocity_ff={
        "shoulder_pan": 0.057,
        "shoulder_lift": 0.079,
        "elbow_flex": 0.079,
        "elbow_roll": 0.05,
        "wrist_flex": 0.08,
        "wrist_roll": 0.064,
    },
    friction_ff={
        "shoulder_pan": 0.47,
        "shoulder_lift": 1.24,
        "elbow_flex": 1.0,
        "elbow_roll": 0.54,
        "wrist_flex": 0.44,
        "wrist_roll": 0.3,
    },
)
FF_P = 16  # the servos' P the feed-forward was measured at: a softer servo yields and trails more, in proportion


def accuracy_path(axes: int, calibration_id: str) -> Path:
    """config/accuracy/<5|6>axis/<calibration id>.yaml: belongs to the joint calibration it was measured with."""
    return paths.config_dir() / "accuracy" / f"{axes}axis" / f"{calibration_id}.yaml"


def load_accuracy(axes: int, calibration_id: str) -> ArmAccuracy | None:
    p = accuracy_path(axes, calibration_id)
    if not calibration_id or not p.exists():
        return None
    return ArmAccuracy.from_dict(yaml.safe_load(p.read_text()) or {})


def save_accuracy(axes: int, calibration_id: str, acc: ArmAccuracy) -> Path:
    p = accuracy_path(axes, calibration_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "# Measured accuracy corrections of this arm. Valid with the joint calibration it was\n"
        "# measured with: calibrating the joints again needs a new measurement.\n"
        + yaml.safe_dump(acc.to_dict(), sort_keys=False, default_flow_style=None, width=140)
    )
    return p


def _lerobot_calibration(axes: int, calibration_id: str) -> dict | None:
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    except ImportError:
        return None
    folder = "so_follower_6axis" if axes == 6 else "so_follower"
    p = HF_LEROBOT_CALIBRATION / "robots" / folder / f"{calibration_id}.json"
    if not calibration_id or not p.exists():
        return None
    return json.loads(p.read_text())


def joint_calibration_key(axes: int, calibration_id: str) -> dict[str, list[int]] | None:
    """What the measurement depends on: each joint's homing offset and range in the LeRobot calibration."""
    cal = _lerobot_calibration(axes, calibration_id)
    if cal is None:
        return None
    return {j: [int(c["homing_offset"]), int(c["range_min"]), int(c["range_max"])] for j, c in cal.items()}


def accuracy_for(axes: int, calibration_id: str) -> tuple[ArmAccuracy | None, str | None]:
    """The arm's measured corrections if they belong to its joint calibration now, else (None, why)."""
    acc = load_accuracy(axes, calibration_id)
    if acc is None:
        return None, None
    want = acc.meta.get("joint_calibration")
    have = joint_calibration_key(axes, calibration_id)
    if want is not None and have is not None and {k: list(v) for k, v in want.items()} != have:
        return None, (
            f"{calibration_id}: the joints were calibrated again after the accuracy measurement "
            f"({accuracy_path(axes, calibration_id).name}): measure again; the plain model is used until then"
        )
    return acc, None


def servo_ranges_deg(axes: int, calibration_id: str) -> dict[str, tuple[float, float]] | None:
    """Each joint's range in LeRobot degrees as its servo enforces it (Min/Max_Position_Limit, from the joint
    calibration). A joint calibrated as turning all the way round has none."""
    cal = _lerobot_calibration(axes, calibration_id)
    if cal is None:
        return None
    out = {}
    for j, c in cal.items():
        lo, hi = int(c["range_min"]), int(c["range_max"])
        if j == "gripper" or (lo == 0 and hi >= 4095):
            continue
        mid = (lo + hi) / 2
        out[j] = ((lo - mid) * 360 / 4095, (hi - mid) * 360 / 4095)
    return out


def se3(v) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(v[:3]).as_matrix()
    T[:3, 3] = v[3:6]
    return T


class GravityModel:
    """Gravity torque about each arm joint (N m), from the URDF's link masses."""

    def __init__(self, model, joints: tuple[str, ...], inertials: dict[str, tuple[float, np.ndarray]]):
        self.model, self.joints = model, joints
        by_parent: dict[str, list] = {}
        for j in model.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        self.masses: dict[str, list[tuple[str, float, np.ndarray]]] = {}
        for name in joints:
            stack, links = [model.joints[name].child], []
            while stack:
                lk = stack.pop()
                if lk in inertials and inertials[lk][0] > 1e-6:
                    links.append((lk, *inertials[lk]))
                stack += [j.child for j in by_parent.get(lk, [])]
            self.masses[name] = links

    def __call__(self, q_rad: dict[str, float]) -> dict[str, float]:
        poses = self.model.fk(q_rad)
        out = {}
        for name in self.joints:
            j = self.model.joints[name]
            F = poses[j.parent] @ j.T_parent_joint
            p, w = F[:3, 3], F[:3, :3] @ j.axis
            tau = 0.0
            for lk, m, com in self.masses[name]:
                c = poses[lk][:3, :3] @ com + poses[lk][:3, 3]
                tau += float(np.cross(c - p, m * G) @ w)
            out[name] = tau
        return out


@dataclass
class ServoParams:
    ki: float = 4.0  # goal moves by ki * error per second while the command stands still
    lock_steps: float = 1.0  # within this many encoder steps the integral stops
    unlock_steps: float = 3.0  # and starts again only beyond this many
    still_deg_s: float = 3.0  # the command, and the joint, count as standing still below this speed
    settle_s: float = 0.2  # both still this long: the servo has stopped where it stops, the integral may act
    max_deg: float = 3.0  # the integral's bound
    ramp_s: float = 0.5  # after a reset the gravity term fades in over this time (no jump at torque on)
    vel_filter_s: float = 0.04  # the command's speed for the velocity and friction terms, filtered this much
    friction_v0: float = 1.5  # deg/s: the friction term grows to full over about this speed (no jump at rest)
    dyn_gain: float = 1.0  # scales the velocity and friction terms
    dyn_max_deg: float = 10.0  # their bound (a command that jumps)
    servo_p: float = FF_P  # the servos' P now
    ki_move: float = 1.5  # while the command moves: what the feed-forward leaves is learnt on the way (per second)
    learn_deg_s: float = 15.0  # ... below about this speed
    decay_s: float = 1.0  # and faster than that, or without a feed-forward, it fades with this time constant
    lag_s: float = 0.03  # a joint that comes along is this far behind its command


class ServoCorrector:
    """Goal sent to the servos = command + gravity, velocity and friction feed-forward + a locking integral on the
    encoder error."""

    def __init__(
        self,
        joints: tuple[str, ...],
        gravity_ff: dict[str, float] | None = None,
        p: ServoParams | None = None,
        velocity_ff: dict[str, float] | None = None,
        friction_ff: dict[str, float] | None = None,
    ):
        self.joints = tuple(j for j in joints if j != "gripper")
        self.ff = dict(gravity_ff or {})
        self.kv = dict(velocity_ff or {})
        self.kf = dict(friction_ff or {})
        self.p = p or ServoParams()
        self.reset()

    @classmethod
    def for_arm(cls, joints: tuple[str, ...], acc: ArmAccuracy | None, p: ServoParams | None = None):
        if acc is None:
            return cls(joints, p=p)
        return cls(joints, acc.gravity_ff, p, acc.velocity_ff, acc.friction_ff)

    def reset(self) -> None:
        self.integ = dict.fromkeys(self.joints, 0.0)
        self.locked = dict.fromkeys(self.joints, False)
        self.prev: dict[str, float] | None = None
        self.q_prev: dict[str, float] | None = None
        self.v = dict.fromkeys(self.joints, 0.0)  # the joint's speed, filtered over ~0.1 s (one step is 4 deg/s)
        self.still = dict.fromkeys(self.joints, 0.0)  # since when command and joint stand still (s)
        self.vc = dict.fromkeys(self.joints, 0.0)  # the command's speed, filtered (deg/s)
        self.t = 0.0
        self.ref: dict[str, float] = {}  # where each joint should be by now: the command, `lag_s` late

    def __call__(
        self, q_cmd: dict[str, float], q: dict[str, float], dt: float, tau: dict[str, float] | None = None
    ) -> dict[str, float]:
        p = self.p
        self.t += dt
        ramp = min(1.0, self.t / p.ramp_s) if p.ramp_s > 0 else 1.0
        out = dict(q_cmd)
        a = 1.0 - math.exp(-dt / 0.1)
        b = 1.0 - math.exp(-dt / p.vel_filter_s) if p.vel_filter_s > 0 else 1.0
        c = 1.0 - math.exp(-dt / p.lag_s) if p.lag_s > 0 else 1.0
        soft = min(2.5, FF_P / max(1.0, p.servo_p))
        for j in self.joints:
            if j not in q_cmd or j not in q:
                continue
            v = 0.0 if self.prev is None else (q_cmd[j] - self.prev.get(j, q_cmd[j])) / dt
            if self.q_prev is not None and j in self.q_prev:
                self.v[j] += a * ((q[j] - self.q_prev[j]) / dt - self.v[j])
            self.vc[j] += b * (v - self.vc[j])
            e = q_cmd[j] - q[j]
            self.ref[j] = self.ref.get(j, q_cmd[j]) + c * (q_cmd[j] - self.ref.get(j, q_cmd[j]))
            still = abs(v) < p.still_deg_s and abs(self.v[j]) < p.still_deg_s
            self.still[j] = self.still[j] + dt if still else 0.0
            if abs(v) < p.still_deg_s and self.still[j] < p.settle_s:
                pass  # the servo is still on its way: it is not stuck yet
            elif abs(v) < p.still_deg_s:
                if self.locked[j] and abs(e) >= p.unlock_steps * STEP_DEG:
                    self.locked[j] = False
                if not self.locked[j]:
                    if abs(e) <= p.lock_steps * STEP_DEG:
                        self.locked[j] = True
                    else:
                        self.integ[j] = max(-p.max_deg, min(p.max_deg, self.integ[j] + p.ki * e * dt))
            else:
                self.locked[j] = False
                # only slow motion tells what is missing at rest: at speed the error is mostly lag, which ends with the
                # motion (learnt, it would carry the joint past its goal), as it all is without a feed-forward
                slow = 1.0 / (1.0 + (self.vc[j] / p.learn_deg_s) ** 2) if j in self.kv else 0.0
                x = max(-2.0, min(2.0, self.ref[j] - q[j]))
                self.integ[j] += slow * p.ki_move * x * dt - (1.0 - slow) * self.integ[j] * dt / p.decay_s
                self.integ[j] = max(-p.max_deg, min(p.max_deg, self.integ[j]))
            ff = self.ff.get(j, 0.0) * (tau or {}).get(j, 0.0) * ramp * soft
            vc = self.vc[j]
            dyn = soft * (self.kv.get(j, 0.0) * vc + self.kf.get(j, 0.0) * math.tanh(vc / p.friction_v0))
            dyn = max(-p.dyn_max_deg, min(p.dyn_max_deg, dyn * p.dyn_gain)) * ramp
            out[j] = q_cmd[j] + self.integ[j] + ff + dyn
        self.prev = dict(q_cmd)
        self.q_prev = dict(q)
        return out
