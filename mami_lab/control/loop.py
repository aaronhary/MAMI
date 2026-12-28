"""The control thread: the only code that talks to arms (one owner per serial port).

Every tick (50 Hz): run queued operations (connect, torque, ...), read every connected arm, decide a target per
arm from the mode, apply the safety filter, write. Anything doubtful holds: hold = keep sending the joint
positions measured when the hold began.

Hold triggers: e-stop, mode collect, engage released or deadman timeout, MAMI tracking stale or lost, base
unknown (lead), IK refused (jump / workspace), read errors, arm not selected (single-arm layout). In lead mode, the
holds that only interrupt following (tracking, a refused move, the deadman) keep the clutch's offset (modes/lead.py).
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from mami_lab.config.arms import facing_of
from mami_lab.core.se3 import T_to_pose7, inv, rot_angle
from mami_lab.core.sync import LatencyMeter, RateMeter, now_ns
from mami_lab.modes import start_pose
from mami_lab.modes.lead import KEEP_OFFSET_S, Clutch, LeadParams
from mami_lab.perception.tracker import Tracker
from mami_lab.robots.accuracy import TYPICAL, ServoCorrector
from mami_lab.robots.arm import ARM_JOINTS, Arm
from mami_lab.robots.glide import Glide
from mami_lab.robots.kinematics import ArmKinematics, IKResult
from mami_lab.robots.reach import Leash
from mami_lab.robots.safety import (
    JointSmoother,
    MotionParams,
    SafetyParams,
    SafetyVerdict,
    check_approach,
    check_behind,
    clamp_limits,
    in_workspace,
    rate_limit,
)

DEADMAN_MS = 250.0
# lead mode: a gap of 0.13 s between two MAMI poses is bridged by a glide at 2.5 Hz, one of 0.32 s at 1 Hz; how long the
# arm keeps expecting such gaps
GAP_HZ_S, GAP_FADE_S = 0.32, 3.0
NOT_SELECTED = "not selected"


HOLD_AT_MEASURED_DEG = 10.0  # an arm this far from its command when it stops is held back: it stops where it is
TEST_TRACK_ABORT_DEG = 15.0  # the hardware test stops when a joint trails its command this far (blocked)
SHOW_LAG_S = 0.2  # the show is faster: there a joint may be anywhere it was sent within this time, plus the above


@dataclass
class ArmChannel:
    name: str
    arm: Arm
    kin: ArmKinematics | None
    T_W_B: np.ndarray | None = None
    leader: str | None = None
    home: dict[str, float] = field(default_factory=dict)
    q: dict[str, float] | None = None
    q_cmd: dict[str, float] | None = None
    target: dict[str, float] | None = None  # basic-mode joint target
    holding: bool = True
    hold_reason: str | None = "idle"
    error: str | None = None
    clutch: Clutch = field(default_factory=Clutch)
    lead_T_W: np.ndarray | None = None  # lead mode: where the MAMI asks the TCP to be
    leash: Leash | None = None  # keeps the TCP in the arm's working space (robots/reach.py)
    limited: bool = False  # ... and it does: the TCP waits at the limit
    ik: dict | None = None
    astray: np.ndarray | None = None  # lead mode: the target the arm was led away from: it waits until that moves
    last_pose_t: int | None = None
    pose_seen: tuple[int, int] | None = None  # lead mode: the newest pose (capture time) and when it came
    pose_gap_s: float = 0.0  # ... and how long the arm had to wait for one lately (the longest, fading)
    read_errors: int = 0
    gripper_note: str | None = None  # why the gripper is not following the MAMI aperture (lead mode)
    glide: Glide | None = None  # lead mode: the smooth way to the MAMI's target, while it follows (robots/glide.py)
    smooth: JointSmoother = field(default_factory=JointSmoother)  # targets -> smooth servo goals
    servo: ServoCorrector | None = None  # command -> servo goal that the encoders confirm (robots/accuracy.py)
    dead_T: np.ndarray | None = None  # lead mode: the target pose last passed through the dead band
    # lead mode: since when following is interrupted with the clutch kept, the last target followed, and whether the
    # clutch was last engaged from that target (and nothing was followed since)
    paused_ns: int | None = None
    followed_T_W: np.ndarray | None = None
    from_followed: bool = False
    # the hardware test (robots/hwtest.py): joint commands one per tick, their kinds and labels, the next index, and per
    # tick (t, command, encoders, kind) while it runs
    test_qs: list[dict[str, float]] | None = None
    test_kinds: list[str] = field(default_factory=list)
    test_labels: list[str] = field(default_factory=list)
    test_i: int = 0
    test_rec: list[tuple] = field(default_factory=list)

    def new_clutch(self) -> None:
        """After a deliberate release: the next engage records the offset from where the arm stands."""
        self.clutch.release()
        self.paused_ns, self.followed_T_W, self.from_followed, self.astray = None, None, False, None

    base_measured: bool = True  # False: T_W_B is assumed (config.arms.assumed_base), only its direction counts


class ControlLoop:
    def __init__(
        self,
        tracker: Tracker | None,
        rate_hz: float = 50.0,
        safety: SafetyParams | None = None,
        lead: LeadParams | None = None,
        motion: MotionParams | None = None,
    ):
        self.tracker = tracker
        self.dt = 1.0 / rate_hz
        self.safety = safety or SafetyParams()
        self.motion = motion or MotionParams()
        self.lead = lead or LeadParams()
        self.arms: dict[str, ArmChannel] = {}
        self.selected: str | None = None  # single-arm layout: the only arm that takes motion commands (None: all)
        self.leaders: dict[str, Arm] = {}
        self.leader_q: dict[str, dict[str, float]] = {}
        self.mode = "basic"
        self.estop = "off"  # off | hold | torque_off
        self.teleop = False
        self._engaged = False
        self._engage_deadline = 0
        self._ops: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rate = RateMeter(2.0)
        self.tick_ms = LatencyMeter(300)
        self.latency_ms = LatencyMeter(600)  # camera capture -> servo command (lead mode)
        self.events: list[Callable[[str, dict], None]] = []
        # an arm with an assumed base: W turned and shifted so that the MAMI's start pose at ENGAGE lies beside it, per
        # MAMI (modes/start_pose.py); lead mode and the 3D scene use the MAMI's pose in that frame
        self.mami_align: dict[str, np.ndarray] = {}
        self.T_M_tcp = np.eye(4)
        self.T_M_tcp[2, 3] = 0.066271  # the runtime sets the rig's
        self.hwtest: dict = {"state": "idle"}  # idle | running | done | aborted, with arm, label, progress, why
        self.sample_listeners: list[Callable[[str, list[dict]], None]] = []  # fn("arm", rows), every tick
        self._status: dict = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ thread
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="control", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def submit(self, fn: Callable[[ControlLoop], object]) -> cf.Future:
        """Run fn(self) on the control thread between ticks. Returns a Future."""
        fut: cf.Future = cf.Future()
        if self._thread is None or not self._thread.is_alive():
            try:
                fut.set_result(fn(self))
            except Exception as e:  # noqa: BLE001
                fut.set_exception(e)
            return fut
        self._ops.put((fn, fut))
        return fut

    def _emit(self, name: str, data: dict) -> None:
        for fn in list(self.events):
            try:
                fn(name, data)
            except Exception:  # noqa: BLE001
                pass

    def _run(self) -> None:
        nxt = time.perf_counter()
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self._drain_ops()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001 - never let the control thread die
                self._emit("control.error", {"msg": f"{type(e).__name__}: {e}"})
            self.rate.tick()
            self.tick_ms.add((time.perf_counter() - t0) * 1000)
            nxt += self.dt
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.perf_counter()
        # shutting down: hold everything where it is, torque stays as the user left it
        self._drain_ops()

    def _drain_ops(self) -> None:
        while True:
            try:
                fn, fut = self._ops.get_nowait()
            except queue.Empty:
                return
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(self))
                except Exception as e:  # noqa: BLE001
                    fut.set_exception(e)

    # ------------------------------------------------------------------ public ops (call via submit)
    def add_arm(self, ch: ArmChannel) -> None:
        self.arms = {**self.arms, ch.name: ch}  # replaced, not changed: other threads iterate over it

    def add_leader(self, name: str, arm: Arm) -> None:
        self.leaders = {**self.leaders, name: arm}

    def connect(self, arm: str) -> None:
        """Connect an arm or leader; torque stays off."""
        if arm in self.leaders:
            self.leaders[arm].connect()
            return
        ch = self._ch(arm)
        ch.arm.servo_accel = self.motion.servo_accel
        ch.arm.servo_gains = (self.motion.servo_p, self.motion.servo_d, self.motion.servo_i)
        ch.arm.connect()
        ch.q = ch.q_cmd = ch.target = None
        self._hold(ch, "connected")

    def set_servo_accel(self, value: int) -> None:
        """The servos' acceleration, on every connected arm at once (a RAM register: torque may stay on)."""
        self.motion.servo_accel = int(value)
        for ch in self.arms.values():
            ch.arm.servo_accel = self.motion.servo_accel
            if ch.arm.connected:
                ch.arm.apply_servo_accel()

    def set_servo_gains(self, p: int, d: int, i: int) -> None:
        """The servos' own position loop, on every connected follower at once."""
        self.motion.servo_p, self.motion.servo_d, self.motion.servo_i = int(p), int(d), int(i)
        for ch in self.arms.values():
            ch.arm.servo_gains = (self.motion.servo_p, self.motion.servo_d, self.motion.servo_i)
            if ch.arm.connected:
                ch.arm.apply_servo_gains()

    # ------------------------------------------------------------------ hardware test
    def start_test(self, arm: str, segments: list, what: str = "test") -> float:
        """Play a planned test (robots/hwtest.py) or show (robots/showoff.py, what="show") from where the arm is told to
        be; seconds it takes."""
        ch = self._ch(arm)
        self._need_selected(arm)
        if self.mode != "basic" or self.teleop:
            raise RuntimeError("the test runs in basic mode without teleop")
        if self.estop != "off":
            raise RuntimeError("e-stop active")
        if not ch.arm.torque_on:
            raise RuntimeError(f"{arm}: torque is off")
        if ch.q is None or ch.q_cmd is None:
            raise RuntimeError(f"{arm}: no joint reading yet")
        if self.hwtest.get("state") == "running":
            raise RuntimeError("a test is running")
        qs, kinds, labels = [], [], []
        for sg in segments:
            qs += sg.qs
            kinds += [sg.kind] * len(sg.qs)
            labels += [sg.label] * len(sg.qs)
        if not qs:
            raise RuntimeError("nothing to test")
        far = max(abs(qs[0][j] - ch.q_cmd[j]) for j in qs[0])
        if far > 2.0:
            raise RuntimeError(f"the test would start {far:.1f}° away from the arm")
        ch.target = None
        ch.test_qs, ch.test_kinds, ch.test_labels, ch.test_i, ch.test_rec = qs, kinds, labels, 0, []
        ch.holding, ch.hold_reason = False, None
        self.hwtest = {
            "state": "running",
            "what": what,
            "arm": arm,
            "label": labels[0],
            "progress": 0.0,
            "t_s": len(qs) * self.dt,
        }
        self._emit("hwtest", dict(self.hwtest))
        return len(qs) * self.dt

    def stop_test(self, why: str = "stopped") -> None:
        for ch in self.arms.values():
            if ch.test_qs is not None:
                self._end_test(ch, why)

    def _end_test(self, ch: ArmChannel, why: str | None) -> None:
        """why None: it ran to its end; else it was cut short (the arm holds where it is told to be)."""
        last = ch.test_qs[-1] if ch.test_qs else None
        ch.test_qs = None
        if why is None and last is not None:
            ch.target = {**(ch.target or {}), **last}
        self.hwtest = {
            **self.hwtest,
            "state": "done" if why is None else "aborted",
            "why": why,
            "progress": 1.0 if why is None else self.hwtest.get("progress", 0.0),
        }
        self._emit("hwtest", {k: v for k, v in self.hwtest.items()})

    def _test_behind(self, ch: ArmChannel) -> float:
        """How far (deg) the worst joint is from its command; in the show, from the commands of the last SHOW_LAG_S."""
        sent = [ch.q_cmd]
        if self.hwtest.get("what") == "show":
            sent += ch.test_qs[max(0, ch.test_i - round(SHOW_LAG_S / self.dt)) : ch.test_i]
        out = 0.0
        for j in ch.test_qs[0]:
            if j in ch.q:
                v = [s[j] for s in sent]
                out = max(out, min(v) - ch.q[j], ch.q[j] - max(v))
        return out

    def take_test_recording(self, arm: str) -> list[tuple]:
        ch = self._ch(arm)
        rec, ch.test_rec = ch.test_rec, []
        return rec

    def replace_arm(self, arm: str, dev: Arm, leader: str | None) -> None:
        """Another port or calibration for this arm."""
        ch = self._ch(arm)
        if ch.arm.connected or ch.arm.calibrating:
            raise RuntimeError(f"{arm}: disconnect it first")
        ch.arm, ch.leader, ch.error = dev, leader, None
        ch.q = ch.q_cmd = ch.target = None

    def set_model(self, arm: str, kin, home: dict[str, float]) -> None:
        """Its kinematics and HOME for another joint calibration. Not while it moves."""
        ch = self._ch(arm)
        if self._engaged or ch.arm.torque_on:
            raise RuntimeError(f"{arm}: turn its motors off first")
        ch.kin, ch.home = kin, dict(home)
        ch.glide = ch.leash = ch.target = ch.astray = ch.followed_T_W = None
        ch.new_clutch()

    def set_mode(self, mode: str) -> None:
        if mode not in ("basic", "lead", "collect"):
            raise ValueError(mode)
        self.mode = mode
        self._release()
        self.teleop = False
        for ch in self.arms.values():
            ch.target = None
            self._hold(ch, "mode " + mode)

    def is_selected(self, name: str) -> bool:
        return self.selected is None or self.selected == name

    def select(self, arm: str | None) -> None:
        """Single-arm layout: only `arm` takes motion commands, the others hold where they are (their torque is
        left as it is: cutting it would drop them). None selects every arm."""
        if arm is not None:
            self._ch(arm)
        self._release()
        self.selected = arm
        for ch in self.arms.values():
            ch.target = None
            self._hold(ch, "arm selected" if self.is_selected(ch.name) else NOT_SELECTED)

    def set_base(self, arm: str, T_W_B: np.ndarray | None, measured: bool = True) -> None:
        ch = self._ch(arm)
        self._release()
        ch.target = None
        ch.T_W_B, ch.base_measured = T_W_B, measured
        self.mami_align.clear()  # the MAMI's start pose is beside the old base
        self._hold(ch, "base moved")

    def _need_selected(self, arm: str) -> None:
        if not self.is_selected(arm):
            raise RuntimeError(f"{arm}: {NOT_SELECTED} (arm layout dual|{arm})")

    def engage(self) -> None:
        """Deadman heartbeat: engaged until DEADMAN_MS after the last call."""
        if self.estop != "off":
            raise RuntimeError("e-stop active")
        if self.mode != "lead":
            raise RuntimeError("engage works in lead mode")
        if not self._engaged:
            for ch in self.arms.values():
                if ch.paused_ns is None:  # not after a late heartbeat, which keeps the offset
                    ch.clutch.release()  # snapshot on the first tick with a valid pose
            self._emit("engage", {"on": True})
        self._engaged = True
        self._engage_deadline = now_ns() + int(DEADMAN_MS * 1e6)

    def release(self) -> None:
        self._release()

    def _release(self, why: str = "released") -> None:
        if self._engaged:
            self._emit("engage", {"on": False, "why": why})
        self._engaged = False
        for ch in self.arms.values():
            if why == "deadman":  # a late heartbeat (a busy browser): an interruption, the offset is kept
                self._pause(ch)
            else:
                ch.new_clutch()
            ch.gripper_note = None

    def press_estop(self) -> str:
        """Thread-safe: the first press takes effect on the next tick (no queueing behind other operations);
        the second press turns torque off on the control thread (the single serial owner)."""
        with self._lock:
            if self.estop == "off":
                self.estop = "hold"
                self._engaged = False
                self.teleop = False
                state = "hold"
            else:
                self.estop = "torque_off"
                state = "torque_off"
        if state == "hold":
            for ch in self.arms.values():
                ch.target = None
                ch.new_clutch()
        else:
            self.submit(lambda loop: loop._torque_off_all())
        self._emit("estop", {"state": state})
        return state

    def _torque_off_all(self) -> None:
        for ch in self.arms.values():
            if ch.arm.connected:
                try:
                    ch.arm.torque(False)
                except Exception as e:  # noqa: BLE001
                    ch.error = str(e)

    def reset_estop(self) -> None:
        self.estop = "off"
        for ch in self.arms.values():
            self._hold(ch, "after e-stop")
        self._emit("estop", {"state": self.estop})

    def set_joint_target(self, arm: str, values: dict[str, float]) -> dict[str, float]:
        ch = self._ch(arm)
        self._need_selected(arm)
        if self.mode != "basic":
            raise RuntimeError("joint targets work in basic mode")
        if self.estop != "off":
            raise RuntimeError("e-stop active")
        if not ch.arm.torque_on:
            raise RuntimeError(f"{arm}: torque is off")
        if ch.q is None:
            raise RuntimeError(f"{arm}: no joint reading yet")
        if ch.test_qs is not None:
            self._end_test(ch, "a new joint target")
        base = dict(ch.target or ch.q)
        bad = [k for k in values if k not in ch.arm.joints]
        if bad:
            raise ValueError(f"unknown joints {bad}")
        base.update({k: float(v) for k, v in values.items()})
        if ch.kin is not None:
            base = clamp_limits(base, ch.kin.limits(), self.safety.joint_margin_deg)
        ch.target = base
        ch.holding = False
        ch.hold_reason = None
        return base

    def home(self, arm: str) -> dict[str, float]:
        return self.set_joint_target(arm, self._ch(arm).home)

    def torque(self, arm: str, on: bool) -> None:
        ch = self._ch(arm)
        if on:
            self._need_selected(arm)
            if not ch.arm.connected:
                raise RuntimeError(f"{arm}: not connected")
        if on and self.estop == "torque_off":
            raise RuntimeError("e-stop: reset it first (estop reset)")
        ch.arm.torque(on)
        ch.target = None
        if ch.q is not None:
            ch.q_cmd = dict(ch.q)
        ch.smooth.q = None
        if ch.servo is not None:
            ch.servo.reset()
        self._hold(ch, "torque on" if on else "torque off")

    def set_teleop(self, on: bool) -> None:
        if on:
            if self.mode != "basic":
                raise RuntimeError("teleop works in basic mode")
            if self.estop != "off":
                raise RuntimeError("e-stop active")
            if not any(ch.leader in self.leaders for ch in self.arms.values()):
                raise RuntimeError("no follower has a connected leader")
        self.teleop = on
        for ch in self.arms.values():
            ch.target = None
            self._hold(ch, "teleop " + ("on" if on else "off"))

    def _ch(self, arm: str) -> ArmChannel:
        if arm not in self.arms:
            raise KeyError(f"no arm '{arm}'")
        return self.arms[arm]

    # ------------------------------------------------------------------ tick
    @staticmethod
    def _pause(ch: ArmChannel) -> None:
        """Following is interrupted; the clutch keeps its offset (see _lead)."""
        if ch.paused_ns is None and ch.clutch.engaged:
            ch.paused_ns = now_ns()

    def _dead(self, ch: ArmChannel, T: np.ndarray) -> np.ndarray:
        """The target pose, kept where it was while it moves less than the dead band: what is left of the tracking
        noise does not reach the servos, and a still hand gives a still arm."""
        last, m = ch.dead_T, self.motion
        if (
            last is not None
            and np.linalg.norm(T[:3, 3] - last[:3, 3]) * 1000 <= m.deadband_mm
            and rot_angle(T[:3, :3] @ last[:3, :3].T) <= np.radians(m.deadband_deg)
        ):
            return last
        ch.dead_T = T
        return T

    def _hold(self, ch: ArmChannel, reason: str) -> None:
        if ch.test_qs is not None:
            self._end_test(ch, reason)
        ch.glide = None
        if self.estop != "off":
            ch.smooth.brake(False)  # at once
        elif not ch.holding:
            ch.smooth.brake()  # to a stop within a few degrees
        if not ch.holding:
            # stop where the arm was told to be. Not where it is measured: under gravity and with the gears' play a real
            # arm sags a few degrees below its command, and every hold would let it drop by that and pull it up again.
            # Only an arm held back far from its command (blocked by something) stops where it is.
            if ch.q is not None and (
                ch.q_cmd is None
                or max((abs(v - ch.q_cmd.get(j, v)) for j, v in ch.q.items() if j != "gripper"), default=0.0)
                > HOLD_AT_MEASURED_DEG
            ):
                ch.q_cmd = dict(ch.q)
                ch.smooth.q = None  # starts again from there (no way left to brake)
        ch.holding = True
        ch.hold_reason = reason

    def _tick(self) -> None:
        now = now_ns()
        if self._engaged and now > self._engage_deadline:
            self._release("deadman")
            self._emit("deadman", {"msg": "engage heartbeat lost: holding"})
        for name, ld in self.leaders.items():
            if ld.connected:
                try:
                    self.leader_q[name] = ld.read()
                except Exception as e:  # noqa: BLE001
                    self.leader_q.pop(name, None)
                    self._emit("leader.error", {"leader": name, "msg": str(e)})
        status = {}
        rows = []
        for ch in self.arms.values():
            if not ch.arm.connected:
                ch.q = None
                status[ch.name] = self._arm_status(ch)
                continue
            try:
                ch.q = ch.arm.read()
                t_read = now_ns()
                ch.read_errors = 0
                ch.error = None
            except Exception as e:  # noqa: BLE001
                ch.read_errors += 1
                ch.error = f"read failed: {e}"
                status[ch.name] = self._arm_status(ch)
                continue
            if ch.q_cmd is None:
                ch.q_cmd = dict(ch.q)
            stood = ch.holding and not ch.smooth.moving
            desired, pose_t = self._desired(ch, now)
            if desired is not None:
                if ch.kin is not None:
                    desired = clamp_limits(desired, ch.kin.limits(), self.safety.joint_margin_deg)
                if ch.test_qs is not None:
                    ch.smooth.reset(desired)  # the test's path is smooth already: passed on as it is
                elif ch.smooth.q is None or stood:
                    ch.smooth.reset(ch.q_cmd)  # from where the servos are told to be, at rest
                desired = ch.smooth(desired, self.dt, self.motion, self.safety.vmax_deg_s, follow=self.mode == "lead")
                ch.holding = False
                ch.hold_reason = None
                ch.q_cmd = rate_limit(ch.q_cmd, desired, self.dt, self.safety)
            elif ch.smooth.moving and ch.arm.torque_on:
                rest = ch.smooth.coast(self.dt)
                if ch.kin is not None:
                    rest = clamp_limits(rest, ch.kin.limits(), self.safety.joint_margin_deg)
                ch.q_cmd = rate_limit(ch.q_cmd, rest, self.dt, self.safety)
            if ch.arm.torque_on and self.estop != "torque_off":
                try:
                    goal = self._servo_goal(ch)
                    ch.arm.write(goal)
                    if pose_t is not None and pose_t != ch.last_pose_t:
                        self.latency_ms.add((now_ns() - pose_t) / 1e6)
                        ch.last_pose_t = pose_t
                except Exception as e:  # noqa: BLE001
                    ch.error = f"write failed: {e}"
            if ch.test_qs is not None:
                k = min(ch.test_i, len(ch.test_qs)) - 1
                ch.test_rec.append((t_read / 1e9, dict(ch.q_cmd), dict(ch.q), ch.test_kinds[max(0, k)]))
                if ch.test_i >= len(ch.test_qs):
                    self._end_test(ch, None)
            if self.sample_listeners:
                cmd = ch.q_cmd if ch.arm.torque_on else ch.q  # limp, moved by hand: the arm is where it is asked to be
                rows.append(
                    {
                        "t_ns": t_read,
                        "kind": "arm",
                        "name": ch.name,
                        **{f"q_{j}": ch.q.get(j) for j in ch.arm.joints},
                        **{f"cmd_{j}": cmd.get(j) for j in ch.arm.joints},
                    }
                )
            status[ch.name] = self._arm_status(ch)
        if rows:
            for fn in list(self.sample_listeners):
                fn("arm", rows)
        with self._lock:
            self._status = status

    def _servo_goal(self, ch: ArmChannel) -> dict[str, float]:
        """The command, corrected so that the encoders read it (gravity, velocity and friction feed-forward and a locking
        integral)."""
        if not self.motion.servo_correct or ch.q is None:
            return ch.q_cmd
        if ch.servo is None:
            acc = getattr(ch.kin, "accuracy", None)
            ch.servo = ServoCorrector.for_arm(ch.arm.joints, acc or (TYPICAL if ch.arm.real_servos else None))
        ch.servo.p.ki = self.motion.servo_ki
        ch.servo.p.dyn_gain = 1.0 if self.motion.servo_dynamic else 0.0
        ch.servo.p.servo_p = self.motion.servo_p
        grav = getattr(ch.kin, "gravity_torque", None)
        tau = grav(ch.q_cmd) if grav is not None and ch.servo.ff else None
        return ch.servo(ch.q_cmd, ch.q, self.dt, tau)

    def _desired(self, ch: ArmChannel, now: int) -> tuple[dict[str, float] | None, int | None]:
        if self.estop != "off":
            self._hold(ch, "e-stop")
            return None, None
        if self.mode == "collect":
            self._hold(ch, "collect mode")
            return None, None
        if not self.is_selected(ch.name):
            ch.lead_T_W = ch.ik = None
            self._hold(ch, NOT_SELECTED)
            return None, None
        if self.mode == "basic" and ch.test_qs is not None:
            if ch.q is not None and ch.q_cmd is not None:
                err = self._test_behind(ch)
                if err > TEST_TRACK_ABORT_DEG:
                    self._hold(
                        ch, f"{self.hwtest.get('what', 'test')} stopped: a joint is {err:.0f}° behind (blocked?)"
                    )
                    return None, None
            i = min(ch.test_i, len(ch.test_qs) - 1)
            ch.test_i += 1
            self.hwtest["label"] = ch.test_labels[i]
            self.hwtest["progress"] = round(ch.test_i / len(ch.test_qs), 3)
            return {**(ch.q_cmd or {}), **ch.test_qs[i]}, None
        if self.mode == "basic":
            if self.teleop:
                lq = self.leader_q.get(ch.leader or "")
                if lq is None:
                    self._hold(ch, "leader not read")
                    return None, None
                return {j: lq[j] for j in ch.arm.joints if j in lq}, None  # a 6-axis follower: elbow roll holds
            if ch.target is not None:
                return dict(ch.target), None
            if not ch.holding:
                self._hold(ch, "no target")
            return None, None
        return self._lead(ch, now)

    def _approaches(self, ch: ArmChannel, res: IKResult) -> SafetyVerdict:
        """The glide's last step is where it was to go, and not away from the hand."""
        R, t = ch.T_W_B[:3, :3], ch.T_W_B[:3, 3]
        now, new, aim = ch.kin.fk(ch.q_cmd or ch.q)[:3, 3], res.T_B_reached[:3, 3], ch.glide.aim[:3, 3]
        return check_approach(R @ now + t, R @ new + t, R @ aim + t, self.safety, ch.glide.away)

    def _within_reach(self, ch: ArmChannel, T_W_t: np.ndarray, T_B_now: np.ndarray) -> np.ndarray:
        """The target, its position kept in the arm's working space (6 axes) and in the workspace box; the orientation
        goes on following, as far as the arm can point there. A target beyond waits at the point of the space nearest to
        it until it is back inside, and one on the other side of the base leads the arm round the front
        (robots/reach.py)."""
        reach = getattr(ch.kin, "reach", None)
        if reach is None:
            return T_W_t
        R, t = ch.T_W_B[:3, :3], ch.T_W_B[:3, 3]
        if ch.leash is None or ch.leash.reach is not reach:
            # from where the arm stands (absolute), or where the clutch took hold of it: engaging moves nothing
            p0 = R.T @ (ch.clutch.T_W_r0[:3, 3] - t) if not self.lead.absolute else T_B_now[:3, 3]
            ch.leash = Leash(reach, p0)
        p = R @ ch.leash.follow(R.T @ (T_W_t[:3, 3] - t), T_B_now[:3, 3]) + t
        if in_workspace(R @ T_B_now[:3, 3] + t, self.safety):
            p = np.clip(p, self.safety.workspace_min, self.safety.workspace_max)
        ch.limited = bool(np.linalg.norm(p - T_W_t[:3, 3]) > 0.002)
        out = T_W_t.copy()
        out[:3, 3] = p
        out[:3, :3] = R @ reach.face(R.T @ T_W_t[:3, :3], R.T @ (p - t))
        return out

    def _lead(self, ch: ArmChannel, now: int) -> tuple[dict[str, float] | None, int | None]:
        ch.lead_T_W, ch.limited = None, False
        if not self._engaged:
            self._hold(ch, "released")
            return None, None
        if ch.kin is None:
            self._hold(ch, "no kinematics")
            return None, None
        if ch.T_W_B is None:
            self._hold(ch, "position not calibrated (SETUP)")
            return None, None
        if not ch.base_measured and self.lead.absolute:
            self._hold(ch, "absolute mode needs the arm's measured position (cal base)")
            return None, None
        mami = next((m for m in ("left", "right") if self.lead.arm_for(m) == ch.name), None)
        if mami is None or self.tracker is None:
            self._hold(ch, "no MAMI mapped")
            return None, None
        if not ch.base_measured and not self.tracker.world.confirmed:
            # W may point anywhere until then, so "away" would not mean anything
            self._hold(ch, "set the world origin first (SETUP, Cubes)")
            return None, None
        st, T_W_m, age, t_pose = self.tracker.mami_pose(mami, now)
        # stale: the last pose is older than a frame or two (a phone at 15 fps and 60 ms behind gets there before every
        # frame), not lost yet: the target stays where it was until the next one, the arm does not stop for it
        if st not in ("tracked", "stale") or T_W_m is None:
            self._pause(ch)
            self._hold(ch, f"MAMI {mami} {st}")
            return None, None
        fresh = not ch.clutch.engaged
        if fresh and not ch.base_measured:  # lying in the start pose, the MAMI says which way the arm faces
            A = start_pose.alignment(T_W_m, self.T_M_tcp, ch.T_W_B, facing_of(ch.T_W_B))
            if A is not None:
                self.mami_align[mami] = A
                self._emit(
                    "start_pose",
                    {
                        "mami": mami,
                        "arm": ch.name,
                        "msg": f"MAMI {mami} in its start pose: {ch.name} moves the way it is moved",
                    },
                )
            elif mami not in self.mami_align:
                self._emit(
                    "start_pose",
                    {
                        "mami": mami,
                        "arm": ch.name,
                        "msg": f"MAMI {mami} is not lying in its start pose: directions may not match",
                    },
                )
        A = None if ch.base_measured else self.mami_align.get(mami)
        if A is not None:
            T_W_m = A @ T_W_m
        if fresh:  # ENGAGE: the offset from where the arm stands
            ch.clutch.engage(T_W_m, ch.T_W_B @ ch.kin.fk(ch.q))
            ch.paused_ns, ch.from_followed, ch.leash = None, False, None
        elif ch.paused_ns is not None and now - ch.paused_ns > KEEP_OFFSET_S * 1e9:
            # interrupted for longer: a new offset, from the last target followed, not from the arm, which trails its
            # target (that gap would move the target away from the MAMI with every interruption). If the arm cannot
            # follow from there either, the next time from where it stands, so it never stays stuck.
            followed = ch.followed_T_W is not None and not ch.from_followed
            ch.clutch.engage(T_W_m, ch.followed_T_W if followed else ch.T_W_B @ ch.kin.fk(ch.q))
            ch.paused_ns, ch.from_followed, ch.leash = None, followed, None
        T_W_t = self._dead(ch, ch.clutch.target(T_W_m, self.lead))
        ch.lead_T_W = T_W_t
        T_B_now = ch.kin.fk(ch.q_cmd or ch.q)
        T_W_t = self._within_reach(ch, T_W_t, T_B_now)
        if not in_workspace(T_W_t[:3, 3], self.safety):
            self._hold(ch, "out of the workspace: move the MAMI back")
            ch.ik = {"reachable": False, "reason": "workspace"}
            return None, None
        T_B_t = inv(ch.T_W_B) @ T_W_t
        # The TCP glides there from where the arm is told to be, the joints along with it (robots/glide.py). An arm that
        # falls far behind slows the glide down; one that is stuck stops it.
        behind = check_behind(ch.q, ch.q_cmd or ch.q, self.safety)
        if not behind.ok:
            self._pause(ch)
            self._hold(ch, behind.reason or "")
            return None, None
        if ch.pose_seen is None or t_pose != ch.pose_seen[0]:
            if ch.pose_seen is not None:
                gap = min((now - ch.pose_seen[1]) / 1e9, 0.6)
                ch.pose_gap_s = max(gap, ch.pose_gap_s * math.exp(-gap / GAP_FADE_S))
            ch.pose_seen = (t_pose, now)
        if ch.astray is not None:
            if np.linalg.norm(T_W_t[:3, 3] - ch.astray) < 0.02:
                self._hold(ch, "out of reach: move the MAMI back")
                return None, None
            ch.astray = None
        if ch.glide is None:
            ch.glide = Glide(ch.kin, ch.q_cmd or ch.q)
        res = ch.glide(
            T_B_t,
            self.dt,
            # poses that come late or unevenly: a slower glide, still under way when the next one arrives
            min(self.motion.smooth_hz, max(1.0, GAP_HZ_S / max(ch.pose_gap_s, 1e-3))),
            self.safety.vmax_deg_s * behind.speed,
            w_pos=self.lead.w_pos,
            w_rot=self.lead.w_rot,
        )
        ch.ik = {
            "pos_err_mm": round(res.pos_err_m * 1000, 1),
            "residual_rot_deg": round(res.rot_err_deg, 1),
            "residual_axis_W": [round(float(v), 4) for v in (ch.T_W_B[:3, :3] @ np.asarray(res.residual_rotvec_B))],
            "reachable": res.pos_err_m < 0.01,
        }
        verdict = self._approaches(ch, res)
        if not verdict.ok:
            ch.astray = T_W_t[:3, 3].copy()
            self._hold(ch, verdict.reason or "")
            return None, None
        ch.followed_T_W, ch.paused_ns, ch.from_followed = T_W_t, None, False  # following
        out = dict(ch.glide.q)
        if self.lead.gripper_follow:
            gst, a = self.tracker.aperture(mami, now)
            # stale = a measurement within lost_ms: still the right aperture (the wrist camera may run at 15 fps)
            if gst in ("tracked", "stale") and a is not None:
                out["gripper"], ch.gripper_note = ch.kin.gripper.to_pct(a), None
            else:
                # keep the last goal, not the measured opening: that would let go of what the gripper holds
                out["gripper"] = (ch.q_cmd or ch.q).get("gripper", 0.0)
                ch.gripper_note = (
                    "gripper not learnt yet: open and close the MAMI's gripper fully once"
                    if gst == "uncalibrated"
                    else f"jaw {gst}"
                )
        else:
            out["gripper"], ch.gripper_note = ch.q.get("gripper", 0.0), None
        return out, t_pose

    # ------------------------------------------------------------------ status
    def _arm_status(self, ch: ArmChannel) -> dict:
        tcp = None
        if ch.kin is not None and ch.q is not None and ch.T_W_B is not None:
            tcp = [round(float(v), 4) for v in T_to_pose7(ch.T_W_B @ ch.kin.fk(ch.q))]
        return {
            "connected": ch.arm.connected,
            "selected": self.is_selected(ch.name),
            "torque": ch.arm.torque_on,
            "q_deg": None if ch.q is None else {k: round(v, 2) for k, v in ch.q.items()},
            "cmd_deg": None if ch.q_cmd is None else {k: round(v, 2) for k, v in ch.q_cmd.items()},
            "holding": ch.holding,
            "urdf_q": None if ch.kin is None or ch.q is None else ch.kin.urdf_joints(ch.q),
            "hold_reason": ch.hold_reason,
            "gripper_note": ch.gripper_note,
            "error": ch.error,
            "registered": ch.T_W_B is not None and ch.base_measured,
            "T_W_B": None if ch.T_W_B is None else [round(float(v), 5) for v in T_to_pose7(ch.T_W_B)],
            "T_W_tcp": tcp,
            "lead_target_W": None if ch.lead_T_W is None else [round(float(v), 4) for v in T_to_pose7(ch.lead_T_W)],
            "limited": ch.limited,
            "ik": ch.ik,
            "leader": ch.leader,
            "kind": type(ch.arm).__name__,
        }

    def last_status(self, arm: str) -> dict | None:
        """The arm's status of the last tick; never computes kinematics (safe from any thread)."""
        with self._lock:
            return self._status.get(arm)

    def status(self) -> dict:
        with self._lock:
            arms = dict(self._status)
        for n, ch in self.arms.items():
            arms.setdefault(n, self._arm_status(ch))
        p50, p95 = self.latency_ms.percentiles(50, 95)
        return {
            "arms": arms,
            "leaders": {n: {"connected": a.connected, "q_deg": self.leader_q.get(n)} for n, a in self.leaders.items()},
            "mode": self.mode,
            "estop": self.estop,
            "engaged": self._engaged,
            "teleop": self.teleop,
            "control_hz": round(self.rate.rate(), 1),
            "tick_ms_p95": self.tick_ms.percentiles(95)[0],
            "lat_ms": {"p50": p50, "p95": p95},
            "lead": self.lead.to_dict(),
            "hwtest": dict(self.hwtest),
            "mami_align": {m: [round(float(v), 5) for v in T_to_pose7(A)] for m, A in list(self.mami_align.items())},
        }


ARM_JOINT_NAMES = ARM_JOINTS
