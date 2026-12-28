"""Follower kinematics: lerobot's RobotKinematics (placo) on the so101_parallel URDF, plus the gripper map.

Joint values in and out are LeRobot's (degrees; gripper 0..100). `wrist_roll_offset_deg` maps LeRobot's
calibrated wrist-roll zero onto the URDF's (unknown until checked on the real arm with the 3D mirror).
IK: position weight 1, orientation weight soft (0.01..0.1). The rotation a 5-DoF arm cannot follow is left as
residual and reported, never special-cased.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from mami_lab.config.paths import URDF_DIR
from mami_lab.robots.arm import ARM_JOINTS
from mami_lab.robots.urdf_model import UrdfModel

DEFAULT_URDF = URDF_DIR / "so101_parallel" / "so101_parallel.urdf"


@dataclass
class GripperMap:
    """aperture (m, pad to pad) <-> LeRobot gripper value (0..100)."""

    closed_pct: float = 0.0
    open_pct: float = 100.0
    aperture_closed: float = 0.0
    aperture_open: float = 0.074

    def to_pct(self, aperture: float) -> float:
        u = np.clip((aperture - self.aperture_closed) / (self.aperture_open - self.aperture_closed), 0.0, 1.0)
        return float(np.clip(self.closed_pct + u * (self.open_pct - self.closed_pct), 0.0, 100.0))

    def to_aperture(self, pct: float) -> float:
        u = (pct - self.closed_pct) / (self.open_pct - self.closed_pct)
        return float(
            np.clip(
                self.aperture_closed + u * (self.aperture_open - self.aperture_closed),
                self.aperture_closed,
                self.aperture_open,
            )
        )


@dataclass
class IKResult:
    q: dict[str, float]  # LeRobot degrees (arm joints only)
    pos_err_m: float
    rot_err_deg: float
    residual_rotvec_B: list[float]  # rotation still needed at the TCP, in the base frame (axis * angle, rad)
    T_B_reached: np.ndarray


class ArmKinematics:
    axes = 5
    joints = ARM_JOINTS

    def __init__(self, urdf: str | None = None, wrist_roll_offset_deg: float = 0.0, gripper: GripperMap | None = None):
        from lerobot.model.kinematics import RobotKinematics

        self.urdf = str(urdf or DEFAULT_URDF)
        self.kin = RobotKinematics(self.urdf, "gripper_frame_link", list(ARM_JOINTS))
        self.model = UrdfModel.load(self.urdf)
        self.wrist_roll_offset_deg = wrist_roll_offset_deg
        self.gripper = gripper or GripperMap()
        lim = {}
        for j in ARM_JOINTS:
            jt = self.model.joints[j]
            lim[j] = (float(np.degrees(jt.lower)), float(np.degrees(jt.upper)))
        self.limits_urdf_deg = lim

    # LeRobot <-> URDF joint values
    def _to_urdf(self, q: dict[str, float]) -> np.ndarray:
        v = np.array([float(q.get(j, 0.0)) for j in ARM_JOINTS])
        v[4] += self.wrist_roll_offset_deg
        return v

    def _from_urdf(self, v: np.ndarray) -> dict[str, float]:
        v = np.asarray(v, float).copy()
        v[4] -= self.wrist_roll_offset_deg
        return {j: float(x) for j, x in zip(ARM_JOINTS, v, strict=True)}

    def urdf_joints(self, q: dict[str, float]) -> dict[str, float]:
        """URDF joint values for a 3D mirror: arm joints in rad, `gripper` = aperture in m (jaws mimic it)."""
        v = np.radians(self._to_urdf(q))
        out = {j: round(float(x), 5) for j, x in zip(ARM_JOINTS, v, strict=True)}
        out["gripper"] = round(self.gripper.to_aperture(float(q.get("gripper", 0.0))), 5)
        return out

    def limits(self) -> dict[str, tuple[float, float]]:
        """Joint limits in LeRobot degrees."""
        out = dict(self.limits_urdf_deg)
        lo, hi = out["wrist_roll"]
        out["wrist_roll"] = (lo - self.wrist_roll_offset_deg, hi - self.wrist_roll_offset_deg)
        return out

    @property
    def level_roll_deg(self) -> float:
        """The wrist roll (LeRobot degrees) with the gripper's rods level and its camera on top: the URDF's 0."""
        return -self.wrist_roll_offset_deg

    def fk(self, q: dict[str, float]) -> np.ndarray:
        return np.array(self.kin.forward_kinematics(self._to_urdf(q)))

    def ik(
        self, q_now: dict[str, float], T_B_target: np.ndarray, w_pos: float = 1.0, w_rot: float = 0.01, iters: int = 2
    ) -> IKResult:
        v = self._to_urdf(q_now)
        # lerobot 0.7.1's inverse_kinematics sets the joints but does not update the kinematics before its first
        # Newton step, which then starts from whatever pose the last call left (measured: 8% of reachable targets
        # diverged by 3-27 cm after an unrelated FK). Setting the state through forward_kinematics fixes that.
        self.kin.forward_kinematics(v)
        for _ in range(iters):
            v = np.asarray(
                self.kin.inverse_kinematics(v, T_B_target, position_weight=w_pos, orientation_weight=w_rot), float
            )
        T = np.array(self.kin.forward_kinematics(v))
        dp = float(np.linalg.norm(T[:3, 3] - T_B_target[:3, 3]))
        rv = Rotation.from_matrix(T_B_target[:3, :3] @ T[:3, :3].T).as_rotvec()
        return IKResult(self._from_urdf(v), dp, float(np.degrees(np.linalg.norm(rv))), [float(x) for x in rv], T)

    def track(
        self,
        q_now: dict[str, float],
        T_B_target: np.ndarray,
        most_deg: float,
        turn: float = 1.0,
        w_pos: float = 1.0,
        w_rot: float = 0.01,
    ) -> IKResult:
        """The joints for a hand to follow, a small step from the joints now (kinematics6 has more to decide here).
        `turn`: the weight of the orientation, less when the joints are at their top speed."""
        return self.ik(q_now, T_B_target, w_pos, w_rot * turn)


def make_kinematics(
    axes: int,
    wrist_roll_offset_deg: float = 0.0,
    gripper: GripperMap | None = None,
    accuracy=None,
    servo_ranges: dict[str, tuple[float, float]] | None = None,
):
    """The follower kinematics of the 5-axis arm (LeRobot's, placo) or of the 6-axis one (closed form, numpy). The
    measured accuracy corrections and the servo ranges apply to the 6-axis arm."""
    if axes == 6:
        from mami_lab.robots.kinematics6 import ArmKinematics6

        return ArmKinematics6(
            wrist_roll_offset_deg=wrist_roll_offset_deg, gripper=gripper, accuracy=accuracy, servo_ranges=servo_ranges
        )
    return ArmKinematics(wrist_roll_offset_deg=wrist_roll_offset_deg, gripper=gripper)


def urdf_url(axes: int) -> str:
    """Where the app loads the follower's URDF from."""
    return (
        "/assets/urdf/so101_6axis/so101_6axis.urdf" if axes == 6 else "/assets/urdf/so101_parallel/so101_parallel.urdf"
    )
