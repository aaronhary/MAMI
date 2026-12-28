"""Arms: one interface for LeRobot SO-101 followers/leaders and the mock arm.

Joint values are LeRobot's: degrees for the body joints (use_degrees=True, zero = calibrated middle,
which is the so101_new_calib URDF zero), 0..100 for the gripper.

Two followers: the SO-101 with five axes, and with six (a rotating elbow, `elbow_roll`, between elbow flex and
wrist flex). Bus IDs follow the chain from the base, so on the 6-axis arm elbow_roll is 4 and the gripper 7.
Leaders are always the 5-axis SO-101 leader. A follower may run without its gripper servo (`gripper_motor`
off, until it is fitted): its bus has the body joints only, and its gripper is simulated, at the last goal.
Which servo ID drives which joint is the arm's `motor_ids` when the servos are not in chain order (found by moving
each joint by hand: `cal servos`); the servos keep their IDs.

Safety contract (brief section 0.4): connecting never moves an arm and leaves torque OFF. LeRobot's
`SOFollower.connect()` re-enables torque at the end of `configure()`, and an STS3215 drives to its stored
Goal_Position when torque comes on. So this wrapper configures the motors itself (same registers and
values as `SOFollower.configure`), writes Goal_Position = Present_Position, and leaves torque off.
`torque(True)` repeats goal = present right before enabling torque. Only the control thread calls these.
"""

from __future__ import annotations

import math
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")  # the 5-axis arm
ARM_JOINTS_6 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "elbow_roll", "wrist_flex", "wrist_roll")
JOINTS = (*ARM_JOINTS, "gripper")
RANGED_JOINTS = tuple(j for j in JOINTS if j != "wrist_roll")  # the wrist roll turns all the way round: no range
ALL_JOINTS = (*ARM_JOINTS_6, "gripper")  # every joint name either arm has, in chain order
AXES = (5, 6)
# HOME of the 6-axis arm, and where its demo arms start: the wrist bent, gripper 45 deg down, 31 cm out, 14 cm up.
# In the zero pose the wrist is straight, which is singular for this arm: a hand tilted sideways from there turns the
# forearm by up to 90 deg (docs/kinematics_6axis.md). Lead mode started from here stays clear of it.
READY_6 = {"shoulder_lift": -20.0, "elbow_flex": 5.0, "wrist_flex": 60.0}
ENCODER_STEPS = 4096  # STS3215, one turn


def arm_joints(axes: int) -> tuple[str, ...]:
    """The body joints (no gripper) of the 5- or 6-axis arm, in chain order."""
    return ARM_JOINTS_6 if axes == 6 else ARM_JOINTS


def joints_of(axes: int) -> tuple[str, ...]:
    """Every joint of the arm, gripper last: the bus' motors in ID order."""
    return (*arm_joints(axes), "gripper")


def free_joint(axes: int) -> str:
    """The joint without end stops: the 5-axis arm's wrist roll; on the 6-axis arm the wrist roll has hard stops
    (CAD: -157..+163 deg) and the elbow roll has none. Its zero is the middle captured in the joint calibration, and
    it counts half a turn either way from there."""
    return "elbow_roll" if axes == 6 else "wrist_roll"


def ranged_joints(axes: int, gripper: bool = True) -> tuple[str, ...]:
    """The joints a motor calibration moves from end stop to end stop."""
    return tuple(j for j in joints_of(axes) if j != free_joint(axes) and (gripper or j != "gripper"))


def centred(homing: int, lo: int, hi: int, edge: int = 30) -> tuple[int, int, int]:
    """(homing offset, range) for a joint whose readings were counted on past the encoder's end: homed anew, its range
    in the middle of the encoder. As it was where the range keeps off the ends already."""
    if lo >= edge and hi <= ENCODER_STEPS - 1 - edge:
        return homing, lo, hi
    shift = ENCODER_STEPS // 2 - 1 - (lo + hi) // 2
    new = (homing - shift + ENCODER_STEPS // 2) % ENCODER_STEPS - ENCODER_STEPS // 2  # it reads: turned - homing
    if new == -ENCODER_STEPS // 2:  # the servo stores up to 2047
        new, shift = new + 1, shift - 1
    return new, lo + shift, hi + shift


class ArmError(RuntimeError):
    pass


class NotCalibrated(ArmError):
    pass


@dataclass
class ArmSpec:
    name: str  # "left" / "right" / "leader_left" ...
    role: str = "follower"  # follower | leader
    port: str = ""
    id: str = ""  # LeRobot calibration id (file <calibration_dir>/<id>.json)
    kind: str = "so101"  # so101 | mock
    calibration_dir: str | None = None
    axes: int = 5  # followers: 5 or 6 (a rotating elbow); leaders: always 5
    gripper_motor: bool = True  # False: no gripper servo fitted yet; the gripper is only simulated
    motor_ids: dict[str, int] | None = None  # joint -> servo ID, when the servos are not in chain order
    extra: dict = field(default_factory=dict)


class Arm:
    """Interface. Methods are called from the control thread only."""

    spec: ArmSpec
    connected: bool = False
    torque_on: bool = False
    servo_accel: int = 60  # STS3215 Acceleration (1..254); the control loop sets it
    real_servos: bool = False  # STS3215 with their friction and give (accuracy.TYPICAL), not a simulation
    servo_gains: tuple[int, int, int] = (
        16,
        32,
        0,
    )  # STS3215 P, D, I coefficients (LeRobot's); the control loop sets them
    calibrating: bool = False  # motor calibration running: not connected, torque off, moved by hand

    @property
    def joints(self) -> tuple[str, ...]:
        """Every joint of this arm, gripper last."""
        return joints_of(self.spec.axes)

    @property
    def motors(self) -> tuple[str, ...]:
        """The joints with a servo on the bus: every joint, or the body only when the gripper servo is missing."""
        return self.joints if self.spec.gripper_motor else arm_joints(self.spec.axes)

    @property
    def ids(self) -> dict[str, int]:
        """Joint -> servo ID: the chain order (1 at the base), unless the servos were assigned otherwise."""
        given = self.spec.motor_ids or {}
        return {j: int(given.get(j, i + 1)) for i, j in enumerate(self.joints)}

    @property
    def ranged(self) -> tuple[str, ...]:
        """The servos a motor calibration moves from end to end."""
        return ranged_joints(self.spec.axes, self.spec.gripper_motor)

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def apply_servo_accel(self) -> None: ...
    def apply_servo_gains(self) -> None: ...
    def read(self) -> dict[str, float]: ...
    def write(self, goal: dict[str, float]) -> None: ...
    def torque(self, on: bool) -> None: ...

    # Motor calibration, the steps of `lerobot-calibrate`: begin, hold every joint in the middle of its range, move
    # every joint through its whole range while cal_read is polled, finish. No step moves the arm.
    def cal_begin(self) -> None: ...
    def cal_middle(self) -> None: ...
    def cal_read(self) -> dict[str, int]: ...  # raw encoder positions
    def cal_finish(self, lo: dict[str, int], hi: dict[str, int], grip: dict | None = None) -> None: ...
    def cal_abort(self) -> None: ...

    # The gripper moved by its own motor while a calibration runs (calibration/gripper.py): the only part of one that
    # moves anything. Between cal_begin and cal_finish / grip_finish / cal_abort.
    grip_homing: int = 0  # the homing offset its encoder's readings are made with

    def grip_home(self) -> tuple[int, int]: ...  # motor off, the encoder's middle here; what it read before and after
    def grip_on(self) -> None: ...  # holds where it is, at a limited force
    def grip_goal(self, raw: int) -> None: ...
    def grip_off(self) -> None: ...
    def grip_finish(self, grip: dict) -> None: ...  # only the gripper's part of an existing calibration is replaced

    # Which servo is which joint: every servo's raw position, by ID, while the joints are moved by hand in turn.
    # ident_begin returns the IDs that answer; cal_abort ends it.
    def ident_begin(self) -> list[int]: ...
    def ident_read(self) -> dict[int, int]: ...

    @property
    def calibration_path(self) -> Path | None:
        return None


class MockArm(Arm):
    """First-order lag toward the goal with a velocity cap, like a position-controlled servo."""

    def __init__(
        self, spec: ArmSpec, tau_s: float = 0.12, vmax_deg_s: float = 240.0, q0: dict[str, float] | None = None
    ):
        self.spec = spec
        self.tau = tau_s
        self.vmax = vmax_deg_s
        self.q = {j: 0.0 for j in self.joints}
        # start in LeRobot's calibration pose (the URDF zero: upper arm up, forearm forward), gripper slightly open
        self.q.update(q0 or {"gripper": 10.0})
        self.goal = dict(self.q)
        self.calibrated = True
        self.hand: Callable[[], dict[str, float] | None] | None = None  # where a simulated hand holds the limp arm
        self._cal_t0: float | None = None
        self._t = time.monotonic()
        self._lock = threading.Lock()

    def connect(self) -> None:
        if self.calibrating:
            raise ArmError(f"{self.spec.name}: calibration running")
        if not self.calibrated:
            raise NotCalibrated(f"no calibration '{self.spec.id}': calibrate the joints first")
        self.connected = True
        self.torque_on = False
        self._t = time.monotonic()

    def disconnect(self) -> None:
        self.torque_on = False
        self.connected = False

    def _step(self) -> None:
        t = time.monotonic()
        dt = min(t - self._t, 0.2)
        self._t = t
        if not self.torque_on:
            pose = self.hand() if self.hand is not None else None
            for j, v in (pose or {}).items():
                self.q[j] += max(-90.0 * dt, min(90.0 * dt, v - self.q[j]))
            self.goal = dict(self.q)  # limp: holds where it is (no gravity model)
            return
        a = 1 - math.exp(-dt / self.tau)
        for j in self.joints:
            dq = (self.goal[j] - self.q[j]) * a
            lim = self.vmax * dt * (0.4 if j == "gripper" else 1.0)
            self.q[j] += max(-lim, min(lim, dq))

    def read(self) -> dict[str, float]:
        if not self.connected:
            raise ArmError(f"{self.spec.name} not connected")
        with self._lock:
            self._step()
            return dict(self.q)

    def write(self, goal: dict[str, float]) -> None:
        if not self.connected:
            raise ArmError(f"{self.spec.name} not connected")
        with self._lock:
            self._step()
            if self.torque_on:
                self.goal.update({k: float(v) for k, v in goal.items() if k in self.goal})

    def torque(self, on: bool) -> None:
        with self._lock:
            self._step()
            self.goal = dict(self.q)
            self.torque_on = on

    # A simulated hand moves one joint after the other through its range.
    def cal_begin(self) -> None:
        if self.torque_on:
            raise ArmError("turn torque off first")
        self.disconnect()
        self.calibrating, self._cal_t0 = True, None
        self._grip_at, self._grip_goal, self._grip_moved, self.grip_homing = 1500.0, None, False, 0

    def cal_middle(self) -> None:
        self._cal_t0 = time.monotonic()

    # The simulated gripper's motor, between its end stops
    GRIP_STOPS = (700.0, 2500.0)
    _grip_at, _grip_goal, _grip_moved, _hand_raw = 1500.0, None, False, 0

    def _grip_raw(self) -> int:
        return round(self._grip_at - self.grip_homing) % ENCODER_STEPS

    def grip_home(self) -> tuple[int, int]:
        before = self._grip_raw()
        self._grip_goal = None
        self.grip_homing = round(self._grip_at) - (ENCODER_STEPS // 2 - 1)
        return before, self._grip_raw()

    def grip_on(self) -> None:
        if not self._grip_moved and self._cal_t0 is not None:  # goes on from where the simulated hand left it
            self.grip_homing = round(self._grip_at) - self._hand_raw
        self._grip_goal, self._grip_moved = self._grip_at, True

    def grip_goal(self, raw: int) -> None:
        self._grip_goal = self._grip_at + (raw - self._grip_raw())

    def grip_off(self) -> None:
        self._grip_goal = None

    def grip_finish(self, grip: dict) -> None:
        self.cal_abort()

    def cal_read(self) -> dict[str, int]:
        raw = dict.fromkeys(self.motors, ENCODER_STEPS // 2 - 1)
        if self._cal_t0 is not None:
            t = time.monotonic() - self._cal_t0
            for i, j in enumerate(self.ranged):
                u = min(max((t - 0.4 - 1.2 * i) / 1.2, 0.0), 1.0)
                raw[j] += int((1890 if j == "wrist_roll" else 1300) * math.sin(2 * math.pi * u))
        if "gripper" in raw and (self._grip_moved or self._cal_t0 is None):
            if self._grip_goal is not None:
                self._grip_at += max(-60.0, min(60.0, 0.6 * (self._grip_goal - self._grip_at)))
                self._grip_at = max(self.GRIP_STOPS[0], min(self.GRIP_STOPS[1], self._grip_at))
            raw["gripper"] = self._grip_raw()
        self._hand_raw = raw.get("gripper", 0)
        return raw

    def cal_finish(self, lo: dict[str, int], hi: dict[str, int], grip: dict | None = None) -> None:
        self.calibrated = True
        self.cal_abort()

    def ident_begin(self) -> list[int]:
        self.cal_begin()
        self._cal_t0 = time.monotonic()
        return sorted(self.ids[j] for j in self.motors)

    def ident_read(self) -> dict[int, int]:
        """A simulated hand moves one joint after the other, in chain order."""
        t = time.monotonic() - (self._cal_t0 or 0.0)
        raw = {}
        for i, j in enumerate(self.motors):
            u = min(max((t - 0.5 - 1.2 * i) / 1.0, 0.0), 1.0)
            raw[self.ids[j]] = ENCODER_STEPS // 2 + int(600 * math.sin(math.pi * u))
        return raw

    def cal_abort(self) -> None:
        self.calibrating = False


class LeRobotArm(Arm):
    """An SO-101 follower or leader through LeRobot's SerialMotorsBus (lerobot 0.7.x).

    The 6-axis follower is LeRobot's SO101Follower with a bus of seven motors (IDs in chain order). Its calibration
    files live in their own folder (`so_follower_6axis`), so a 5-axis calibration with the same id never meets it."""

    real_servos = True

    def __init__(self, spec: ArmSpec):
        self.spec = spec
        self._dev = None  # SOFollower | SOLeader
        self._bus = None
        self._gripper = 10.0  # without a gripper servo: the simulated gripper, at the last goal

    @property
    def six(self) -> bool:
        return self.spec.role == "follower" and self.spec.axes == 6

    def _make(self):
        dev = self._make_device()
        if self.six or (self.spec.role == "follower" and (not self.spec.gripper_motor or self.spec.motor_ids)):
            from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

            body = MotorNormMode.DEGREES
            motors = {
                j: Motor(self.ids[j], "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else body)
                for j in self.motors
            }
            if dev.calibration and "gripper" not in motors:
                # a calibration made with the gripper servo serves the arm without it: the body joints are the same
                dev.calibration = {k: v for k, v in dev.calibration.items() if k != "gripper"}
            dev.bus = SerialMotorsBus(port=self.spec.port, motors=motors, calibration=dev.calibration)
        return dev

    def _check_calibration(self, dev) -> None:
        """A calibration made for the other arm, or before the servos were assigned anew, would drive the wrong
        motors."""
        if dev.calibration and set(dev.calibration) != set(dev.bus.motors):
            raise NotCalibrated(
                f"{self.spec.name}: its calibration ({Path(dev.calibration_fpath).name}) is for "
                f"{len(dev.calibration)} motors, this arm has {len(dev.bus.motors)}: calibrate the joints"
                + ("" if "gripper" in dev.calibration else ", or set its gripper servo to 'not fitted'")
            )
        moved = [k for k, c in (dev.calibration or {}).items() if k in dev.bus.motors and c.id != dev.bus.motors[k].id]
        if moved:
            raise NotCalibrated(
                f"{self.spec.name}: the servos were assigned anew since the joint calibration ({', '.join(moved)}): "
                "calibrate the joints"
            )

    def _no_seventh_motor(self) -> None:
        """A 6-axis arm also answers on IDs 1-6, with other joints behind them: in a 5-axis setup that would turn
        the wrong motors. Refuse it while nothing has been written yet."""
        if self.spec.role != "follower" or self.six or self.spec.motor_ids:
            return
        from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

        probe = SerialMotorsBus(port=self.spec.port, motors={"probe": Motor(7, "sts3215", MotorNormMode.RANGE_0_100)})
        probe.connect(handshake=False)
        try:
            answered = probe.ping("probe") is not None
        finally:
            probe.disconnect(disable_torque=False)
        if answered:
            raise ArmError(f"{self.spec.name}: a 7th motor answers, this is a 6-axis arm. Choose 6 axes in SETUP")

    def _make_device(self):
        if self.spec.role == "leader":
            from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

            cfg = SO101LeaderConfig(
                port=self.spec.port,
                id=self.spec.id or None,
                use_degrees=True,
                calibration_dir=Path(self.spec.calibration_dir) if self.spec.calibration_dir else None,
            )
            return SO101Leader(cfg)
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        cal_dir = Path(self.spec.calibration_dir) if self.spec.calibration_dir else None
        if cal_dir is None and self.six:
            from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

            cal_dir = HF_LEROBOT_CALIBRATION / "robots" / "so_follower_6axis"
        cfg = SO101FollowerConfig(
            port=self.spec.port, id=self.spec.id or None, use_degrees=True, calibration_dir=cal_dir
        )
        return SO101Follower(cfg)

    @property
    def calibration_path(self) -> Path | None:
        return None if self._dev is None else Path(self._dev.calibration_fpath)

    def connect(self) -> None:
        if self.calibrating:
            raise ArmError(f"{self.spec.name}: calibration running")
        if not self.spec.port:
            raise ArmError(f"{self.spec.name}: choose its USB port first")
        dev = self._make()
        self._check_calibration(dev)
        if not dev.calibration:
            how = (
                f"lerobot-calibrate --teleop.type=so101_leader --teleop.port={self.spec.port} --teleop.id={self.spec.id}"
                if self.spec.role == "leader"
                else f"cal joints {self.spec.name}"
            )
            raise NotCalibrated(f"{self.spec.name} is not calibrated ({dev.calibration_fpath.name} missing): {how}")
        self._no_seventh_motor()
        bus = dev.bus
        bus.connect()
        try:
            if not bus.is_calibrated:
                # calibration file differs from the motors: write the file's calibration (what LeRobot does when
                # the user keeps the file), never re-run the interactive calibration from here
                bus.write_calibration(dev.calibration)
            bus.disable_torque(num_retry=3)
            bus.configure_motors()
            for motor in bus.motors:
                bus.set_operating_mode("position", motor)
                if self.spec.role == "follower":
                    if motor == "gripper":  # the gripper keeps LeRobot's gains: it only opens and closes
                        bus.write("P_Coefficient", motor, dev.config.position_p_coefficient)
                        bus.write("I_Coefficient", motor, dev.config.position_i_coefficient)
                        bus.write("D_Coefficient", motor, dev.config.position_d_coefficient)
                        bus.write("Max_Torque_Limit", motor, 500)
                        bus.write("Protection_Current", motor, 250)
                        bus.write("Overload_Torque", motor, 25)
            if self.spec.role == "follower":
                self._write_accel(bus)
                self._write_gains(bus)
            present = bus.sync_read("Present_Position", normalize=False, num_retry=3)
            bus.sync_write("Goal_Position", present, normalize=False)
            # writing a goal turns an STS3215's torque on (firmware 3.10): off again, as promised above
            bus.disable_torque(num_retry=3)
        except Exception:
            bus.disconnect(disable_torque=True)
            raise
        self._dev, self._bus = dev, bus
        self.connected = True
        self.torque_on = False

    def _write_accel(self, bus) -> None:
        """Gentler than LeRobot's 254: the servo ramps to each new goal instead of jerking to it."""
        a = int(min(254, max(1, self.servo_accel)))
        for motor in bus.motors:
            if motor != "gripper":
                bus.write("Acceleration", motor, a)

    def apply_servo_accel(self) -> None:
        if self._bus is not None and self.spec.role == "follower":
            self._write_accel(self._bus)

    def _write_gains(self, bus) -> None:
        """The position loop inside each servo (settings, Hardware): stiffer or softer, more or less damped."""
        p, d, i = (int(min(254, max(0, v))) for v in self.servo_gains)
        for motor in bus.motors:
            if motor != "gripper":
                bus.write("P_Coefficient", motor, p)
                bus.write("D_Coefficient", motor, d)
                bus.write("I_Coefficient", motor, i)

    def apply_servo_gains(self) -> None:
        if self._bus is not None and self.spec.role == "follower":
            self._write_gains(self._bus)

    def disconnect(self) -> None:
        if self._bus is not None:
            self._bus.disconnect(disable_torque=True)
        self._dev = self._bus = None
        self.connected = False
        self.torque_on = False

    def read(self) -> dict[str, float]:
        if self._bus is None:
            raise ArmError(f"{self.spec.name} not connected")
        q = {k: float(v) for k, v in self._bus.sync_read("Present_Position", num_retry=2).items()}
        if "gripper" not in q:
            q["gripper"] = self._gripper
        return q

    def write(self, goal: dict[str, float]) -> None:
        if self._bus is None:
            raise ArmError(f"{self.spec.name} not connected")
        if not self.torque_on:
            return
        if "gripper" in goal and "gripper" not in self._bus.motors:
            self._gripper = min(100.0, max(0.0, float(goal["gripper"])))
        self._bus.sync_write(
            "Goal_Position", {k: self._half_step(k, v) for k, v in goal.items() if k in self._bus.motors}
        )

    def _half_step(self, motor: str, v: float) -> float:
        """LeRobot turns a goal into encoder steps with int(), which drops up to a whole step (0.09 deg), and a goal
        read back from the encoder one step whenever the float lands a hair below it: half a step more rounds."""
        if motor != "gripper":
            return float(v) + 180.0 / 4095
        c = (self._dev.calibration or {}).get("gripper") if self._dev is not None else None
        if c is None:
            return float(v)
        half = 50.0 / max(1, c.range_max - c.range_min)
        return float(v) + (-half if getattr(c, "drive_mode", 0) else half)  # drive_mode: it opens toward lower steps

    def torque(self, on: bool) -> None:
        if self._bus is None:
            raise ArmError(f"{self.spec.name} not connected")
        if on:
            present = self._bus.sync_read("Present_Position", normalize=False, num_retry=3)
            self._bus.sync_write("Goal_Position", present, normalize=False)
            self._bus.enable_torque(num_retry=3)
        else:
            self._bus.disable_torque(num_retry=3)
        self.torque_on = on

    # --- motor calibration: SerialMotorsBus.record_calibration, with the prompts replaced by the wizard's steps
    def cal_begin(self) -> None:
        if not self.spec.port or not self.spec.id:
            raise ArmError(f"{self.spec.name}: choose its USB port first")
        if self.torque_on:
            raise ArmError("turn torque off first (hold the arm: it drops)")
        self.disconnect()
        self._no_seventh_motor()
        dev = self._make()
        dev.bus.connect()
        try:
            dev.bus.disable_torque(num_retry=3)
            dev.bus.set_operating_mode("position")
        except Exception:
            dev.bus.disconnect(disable_torque=True)
            raise
        self._dev, self._bus, self._homing = dev, dev.bus, None
        self.calibrating = True

    def cal_middle(self) -> None:
        self._homing = self._bus.set_half_turn_homings()
        self.grip_homing = int(self._homing.get("gripper", 0))

    def cal_read(self) -> dict[str, int]:
        return {k: int(v) for k, v in self._bus.sync_read("Present_Position", normalize=False, num_retry=5).items()}

    GRIP_FORCE = 350  # of 1000: enough to move an empty gripper, gentle at its end stops
    _grip_limit: int | None = None  # the servo's own force limit, put back when the calibration ends

    def grip_home(self) -> tuple[int, int]:
        bus = self._bus
        if "gripper" not in bus.motors:
            raise ArmError(f"{self.spec.name}: its gripper servo is set to not fitted")
        bus.disable_torque("gripper", num_retry=3)  # its memory can only be written like that
        read = lambda: int(bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=5)["gripper"])  # noqa: E731
        before = read()
        self.grip_homing = int(bus.set_half_turn_homings("gripper")["gripper"])
        return before, read()

    def grip_on(self) -> None:
        bus = self._bus
        if self._grip_limit is None:
            self._grip_limit = int(bus.read("Torque_Limit", "gripper", normalize=False, num_retry=3))
        for what, v in (
            ("P_Coefficient", 16),
            ("I_Coefficient", 0),
            ("D_Coefficient", 32),
            ("Acceleration", 60),
            ("Torque_Limit", self.GRIP_FORCE),
        ):
            bus.write(what, "gripper", v, normalize=False, num_retry=3)
        now = bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=5)
        bus.sync_write("Goal_Position", {"gripper": int(now["gripper"])}, normalize=False)
        bus.enable_torque("gripper", num_retry=3)

    def grip_goal(self, raw: int) -> None:
        self._bus.sync_write("Goal_Position", {"gripper": int(raw)}, normalize=False)

    def grip_off(self) -> None:
        if self._bus is None or "gripper" not in self._bus.motors:
            return
        self._bus.disable_torque("gripper", num_retry=3)
        if self._grip_limit is not None:
            self._bus.write("Torque_Limit", "gripper", self._grip_limit, normalize=False, num_retry=3)
            self._grip_limit = None

    def _grip_calibration(self, grip: dict):
        from lerobot.motors import MotorCalibration

        return MotorCalibration(
            id=self._bus.motors["gripper"].id,
            drive_mode=int(grip["inverted"]),  # LeRobot turns it round in software: 0 is closed either way
            homing_offset=grip["homing"],
            range_min=grip["min"],
            range_max=grip["max"],
        )

    def _grip_check(self, grip: dict) -> None:
        """The encoder reads what the new calibration says it should, before it is saved."""
        raw = int(self._bus.sync_read("Present_Position", "gripper", normalize=False, num_retry=5)["gripper"])
        if abs((raw - grip["now"] + ENCODER_STEPS // 2) % ENCODER_STEPS - ENCODER_STEPS // 2) > 60:
            raise ArmError(
                f"{self.spec.name}: the gripper reads {raw} instead of {grip['now']} with its new calibration. "
                "Nothing was saved, do it again"
            )

    def grip_finish(self, grip: dict) -> None:
        bus, dev = self._bus, self._dev
        self.grip_off()
        cal = {**(dev.calibration or {}), "gripper": self._grip_calibration(grip)}
        bus.write_calibration({"gripper": cal["gripper"]}, cache=False)
        self._grip_check(grip)
        self._save(cal)

    def _save(self, cal: dict) -> None:
        dev = self._dev
        old = Path(dev.calibration_fpath)
        if old.exists():
            shutil.copy2(old, old.with_suffix(".json.bak"))  # other LeRobot programs may rely on the replaced one
        dev.calibration = cal
        dev._save_calibration()
        self.cal_abort()

    def cal_finish(self, lo: dict[str, int], hi: dict[str, int], grip: dict | None = None) -> None:
        from lerobot.motors import MotorCalibration

        bus = self._bus
        cal = {}
        moved = {}  # joints homed anew -> by how many steps their readings change
        for name, m in bus.motors.items():
            home, a, b = int(self._homing[name]), 0, bus.resolution(m.model) - 1  # turns all the way round
            if name in self.ranged:
                home, a, b = centred(home, int(lo[name]), int(hi[name]))
                if a != lo[name] and name != "gripper":
                    moved[name] = a - int(lo[name])
            cal[name] = MotorCalibration(id=m.id, drive_mode=0, homing_offset=home, range_min=a, range_max=b)
        before = self.cal_read() if moved else {}
        if grip is not None:
            self.grip_off()
            cal["gripper"] = self._grip_calibration(grip)
        bus.write_calibration(cal)
        after = self.cal_read() if moved else {}
        for j, d in moved.items():
            if abs((after[j] - before[j] - d + ENCODER_STEPS // 2) % ENCODER_STEPS - ENCODER_STEPS // 2) > 150:
                raise ArmError(f"{self.spec.name}: {j} does not read as expected. Nothing was saved, do it again")
        if grip is not None:
            self._grip_check(grip)
        self._save(cal)

    def ident_begin(self) -> list[int]:
        """Opens the bus on every servo ID that answers (1..12), torque off. Nothing moves."""
        if not self.spec.port:
            raise ArmError(f"{self.spec.name}: choose its USB port first")
        if self.torque_on:
            raise ArmError("turn torque off first (hold the arm: it drops)")
        self.disconnect()
        from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

        def bus_of(ids):
            m = {f"servo{i}": Motor(i, "sts3215", MotorNormMode.RANGE_0_100) for i in ids}
            return SerialMotorsBus(port=self.spec.port, motors=m)

        probe = bus_of(range(1, 13))
        probe.connect(handshake=False)
        try:
            found = [i for i in range(1, 13) if probe.ping(f"servo{i}", num_retry=1) is not None]
        finally:
            probe.disconnect(disable_torque=False)
        if found:
            bus = bus_of(found)
            bus.connect(handshake=False)
            try:
                bus.disable_torque(num_retry=3)
            except Exception:
                bus.disconnect(disable_torque=True)
                raise
            self._dev, self._bus = None, bus
            self.calibrating = True
        return found

    def ident_read(self) -> dict[int, int]:
        raw = self._bus.sync_read("Present_Position", normalize=False, num_retry=3)
        return {int(k.removeprefix("servo")): int(v) for k, v in raw.items()}

    def cal_abort(self) -> None:
        """Torque off, port closed. After a cancel the motors may hold a half-done calibration: the next connect
        writes the saved one back."""
        self.calibrating = False
        try:
            self.grip_off()
        except Exception:  # noqa: BLE001 - the bus is gone: disconnect says so if it matters
            pass
        self.disconnect()


def load_driver() -> None:
    """LeRobot takes seconds to import, more while the cameras run: done at startup, not at the first connect."""
    from lerobot.robots.so_follower import SO101Follower  # noqa: F401
    from lerobot.teleoperators.so_leader import SO101Leader  # noqa: F401


def make_arm(spec: ArmSpec, mock: bool) -> Arm:
    if mock or spec.kind == "mock":
        return MockArm(spec, q0={**READY_6, "gripper": 10.0} if spec.axes == 6 else None)
    return LeRobotArm(spec)


def list_serial_ports() -> list[dict]:
    """USB serial ports that could be SO-101 controller boards (Bluetooth/debug ports skipped)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    out = []
    for p in list_ports.comports():
        if "Bluetooth" in p.device or "debug-console" in p.device or "wlan" in p.device:
            continue
        out.append({"port": p.device, "serial": p.serial_number, "desc": p.description, "vid": p.vid, "pid": p.pid})
    return out
