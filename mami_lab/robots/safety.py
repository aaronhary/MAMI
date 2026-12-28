"""Limits applied to every commanded joint target, in this order: joint limits -> smooth motion with a top speed ->
velocity clamp. An arm that does not come along (blocked) slows its command down, then stops it (`check_behind`).
An IK solution that leads the gripper away from its target, or out of the workspace, is refused as well.
Workspace box: TCP targets outside it are refused before IK (in the world frame W when the base is registered,
else in the base frame).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mami_lab.robots.glide import spring


@dataclass
class SafetyParams:
    vmax_deg_s: float = 90.0  # per body joint
    gripper_vmax_pct_s: float = 150.0
    max_jump_deg: float = 30.0  # a joint this far behind its command: blocked, following stops (slower from half on)
    workspace_min: list[float] = field(default_factory=lambda: [-0.45, -0.25, 0.005])
    workspace_max: list[float] = field(default_factory=lambda: [0.45, 0.65, 0.55])
    joint_margin_deg: float = 2.0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SafetyVerdict:
    ok: bool
    reason: str | None = None
    speed: float = 1.0  # the share of the top speed allowed now


AWAY_M = 0.10  # to get to another pose the gripper may give way this far, not more


def in_workspace(p: np.ndarray, sp: SafetyParams) -> bool:
    return bool(np.all(p >= np.asarray(sp.workspace_min)) and np.all(p <= np.asarray(sp.workspace_max)))


def check_approach(
    p_now: np.ndarray, p_new: np.ndarray, p_target: np.ndarray, sp: SafetyParams, away: float = 0.0
) -> SafetyVerdict:
    """TCP positions now, after the IK solution, and wanted; `away`: how far the arm has come away from the hand's
    target by now. Out of reach the arm may stop short of its target, but a solver that fails there must never lead the
    gripper away from it, or through the table."""
    if away > AWAY_M or p_new[2] < min(p_now[2], sp.workspace_min[2]) - 0.003:
        return SafetyVerdict(False, "out of reach: move the MAMI back")
    miss, miss_now = float(np.linalg.norm(p_new - p_target)), float(np.linalg.norm(p_now - p_target))
    if miss > 0.02 and miss > miss_now + 0.001:
        return SafetyVerdict(False, "out of reach: move the MAMI back")
    if miss > 0.01 and in_workspace(p_now, sp) and not in_workspace(p_new, sp):
        return SafetyVerdict(False, "out of reach: move the MAMI back")
    return SafetyVerdict(True)


def clamp_limits(q: dict[str, float], limits: dict[str, tuple[float, float]], margin: float) -> dict[str, float]:
    out = dict(q)
    for j, (lo, hi) in limits.items():
        if j in out:
            out[j] = float(np.clip(out[j], lo + margin, hi - margin))
    if "gripper" in out:
        out["gripper"] = float(np.clip(out["gripper"], 0.0, 100.0))
    return out


def check_behind(q_now: dict[str, float], q_cmd: dict[str, float], sp: SafetyParams) -> SafetyVerdict:
    """How far the arm trails its command. A servo at speed trails it by some 10 degrees; from half of max_jump_deg on
    the command goes slower and lets the arm catch up, close to max_jump_deg it is blocked."""
    worst, j = max(((abs(v - q_now.get(j, v)), j) for j, v in q_cmd.items() if j != "gripper"), default=(0.0, ""))
    left = 2.0 * (1.0 - worst / sp.max_jump_deg) if sp.max_jump_deg > 0 else 0.0
    if left < 0.2:
        return SafetyVerdict(False, f"{j} is {worst:.0f}° behind (blocked?)", 0.0)
    return SafetyVerdict(True, speed=min(1.0, left))


def rate_limit(
    q_prev_cmd: dict[str, float], q_target: dict[str, float], dt: float, sp: SafetyParams
) -> dict[str, float]:
    """The body joints slow down as one, so the gripper stays on its way while the furthest one catches up."""
    out = dict(q_prev_cmd)
    far = max((abs(v - q_prev_cmd.get(j, v)) for j, v in q_target.items() if j != "gripper"), default=0.0)
    k = min(1.0, sp.vmax_deg_s * dt / far) if far > 0 else 1.0
    q_target = {
        j: v if j == "gripper" else q_prev_cmd.get(j, v) + k * (v - q_prev_cmd.get(j, v)) for j, v in q_target.items()
    }
    for j in q_target:
        if j not in q_prev_cmd:
            out[j] = q_target[j]
            continue
        vmax = sp.gripper_vmax_pct_s if j == "gripper" else sp.vmax_deg_s
        step = vmax * dt
        out[j] = q_prev_cmd[j] + float(np.clip(q_target[j] - q_prev_cmd[j], -step, step))
    return out


@dataclass
class MotionParams:
    """How joint targets become servo goals. Camera-rate targets with a little tracking noise, sent as they come,
    make the servos jerk and hunt (backlash): a critically damped spring turns them into one smooth motion of all
    joints together, and changes smaller than the deadband are not followed at all, so a still hand gives a still arm."""

    smooth_hz: float = 2.5  # the spring's corner: higher follows faster (about 2 / (2 pi f) s behind), lower is calmer
    deadband_deg: float = 0.2  # joint target changes smaller than this are ignored (the servo's step is 0.09 deg)
    deadband_mm: float = 0.5  # lead mode: the target pose ignores moves smaller than this and turns below deadband_deg
    servo_accel: int = 60  # STS3215 Acceleration register, 1..254 (x 8.8 deg/s^2); LeRobot sets 254, the servo's max
    servo_correct: bool = True  # close the loop on the encoders: the joints reach their goal (robots/accuracy.py)
    servo_ki: float = 4.0  # how fast that correction moves the goal (per second, times the error)
    servo_dynamic: bool = True  # with it: speed and friction feed-forward, the servos trail less while moving
    servo_p: int = 16  # STS3215 position loop P (LeRobot's 16; the servo's own default 32 judders at slow speed)
    servo_d: int = 32  # its D
    servo_i: int = 0  # its I (the servo's own integral creeps: the correction above does that job)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


FOLLOW_HZ = 8.0  # lead mode: the targets are a smooth motion already (robots/glide.py), this rounds off what is left


BRAKE_HZ = 5.0  # a motion cut off (released, tracking lost) stops within 3 degrees from 90 degrees/s


class JointSmoother:
    """The commanded joints on their way to their targets, at the control rate: a critically damped spring with a top
    speed that all body joints share (robots/glide.spring), so they move in unison and arrive together. The gripper has
    its own, twice as fast (its targets come from the jaw tags and need no deadband to keep still)."""

    def __init__(self) -> None:
        self.q: dict[str, float] | None = None
        self.v: dict[str, float] = {}
        self.goal: dict[str, float] = {}  # the targets followed: they move only by more than the deadband
        self.braking = False

    def reset(self, q: dict[str, float]) -> None:
        """Start from where the commands are, at rest."""
        self.q, self.v, self.goal, self.braking = dict(q), dict.fromkeys(q, 0.0), dict(q), False

    def __call__(
        self, target: dict[str, float], dt: float, p: MotionParams, top_deg_s: float = np.inf, follow: bool = False
    ) -> dict[str, float]:
        """`follow`: lead mode, the targets come from a glide: only rounded off, without a deadband (the glide has its
        own, on the target pose; an IK that closes in on a target in small steps would stop short of it here)."""
        if self.q is None:
            self.reset(target)
        self.braking = False
        for j, x in target.items():
            if j not in self.q:
                self.q[j], self.v[j], self.goal[j] = x, 0.0, x
            if follow or j == "gripper" or abs(x - self.goal[j]) > p.deadband_deg:
                self.goal[j] = x
        body = [j for j in target if j != "gripper"]
        self._move(body, FOLLOW_HZ if follow else p.smooth_hz, dt, np.inf if follow else top_deg_s)
        if "gripper" in target:
            self._move(["gripper"], 2 * p.smooth_hz, dt, np.inf)
        return dict(self.q)

    def _move(self, joints: list[str], hz: float, dt: float, top: float) -> None:
        if not joints:
            return
        e = np.array([self.goal[j] - self.q[j] for j in joints])
        x, v = spring(e, np.array([self.v[j] for j in joints]), hz, dt, top)
        for j, dx, vj in zip(joints, x, v, strict=True):
            self.q[j] += float(dx)
            self.v[j] = float(vj)

    def brake(self, on: bool = True) -> None:
        """The targets end here: slow down to a stop (`coast`), or stand at once."""
        self.braking = on and self.q is not None
        if not on:
            self.v = dict.fromkeys(self.v, 0.0)

    @property
    def moving(self) -> bool:
        return self.braking and self.q is not None and max((abs(v) for v in self.v.values()), default=0.0) > 0.5

    def coast(self, dt: float) -> dict[str, float]:
        """One tick of slowing down."""
        w = 2 * np.pi * BRAKE_HZ
        k = float(np.exp(-w * dt))
        for j, v in self.v.items():
            self.q[j] += v / w * (1 - k)
            self.goal[j], self.v[j] = self.q[j], v * k
        return dict(self.q)
