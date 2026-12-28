"""Mode 1, live leading: the MAMI drives a follower's TCP.

Clutch (default): on engage, snapshot the MAMI TCP (T_W_m0) and the robot TCP (T_W_r0). While engaged,
    p_target = p_r0 + s * (p_m - p_m0)            (translation in world axes, scaled)
    R_target = (R_m R_m0^T) R_r0                  (rotation since engage, in world axes)
Absolute: T_target = T_W_m (the MAMI pose itself; for working beside the robot).
Release means hold. The gripper follows the MAMI aperture in both mappings.
The arm glides to that target (robots/glide.py), also between two camera frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LeadParams:
    scale: float = 1.0
    w_pos: float = 1.0
    w_rot: float = 0.01  # measured: unreachable yaw of 20-90 deg costs 6-16 mm of position at 0.01, 25-51 mm at 0.05
    absolute: bool = False
    gripper_follow: bool = True
    mapping: dict[str, str] | None = None  # MAMI name -> arm name

    def arm_for(self, mami: str) -> str:
        m = self.mapping or {"left": "left", "right": "right"}
        return m.get(mami, mami)

    def to_dict(self) -> dict:
        return {
            "scale": self.scale,
            "w_pos": self.w_pos,
            "w_rot": self.w_rot,
            "absolute": self.absolute,
            "gripper_follow": self.gripper_follow,
            "mapping": self.mapping or {"left": "left", "right": "right"},
        }


KEEP_OFFSET_S = 0.5  # an interruption of following up to this long keeps the clutch's offset (control/loop.py)


class Clutch:
    """Relative following: the target is where the arm's TCP was at engage, moved as the MAMI moved since.

    Engaged by ENGAGE, from where the arm stands. An interruption while engaged (tracking lost, a refused move, a late
    heartbeat) keeps it: after a short one the arm catches up, as if nothing happened. After a longer one the control
    loop engages it again from the last target the arm followed, not from where the arm stands: the arm trails its
    target, and that gap would otherwise move the target away from the MAMI a little with every interruption."""

    def __init__(self) -> None:
        self.T_W_m0: np.ndarray | None = None
        self.T_W_r0: np.ndarray | None = None

    @property
    def engaged(self) -> bool:
        return self.T_W_m0 is not None

    def engage(self, T_W_mami: np.ndarray, T_W_robot: np.ndarray) -> None:
        self.T_W_m0 = T_W_mami.copy()
        self.T_W_r0 = T_W_robot.copy()

    def release(self) -> None:
        self.T_W_m0 = self.T_W_r0 = None

    def target(self, T_W_mami: np.ndarray, p: LeadParams) -> np.ndarray:
        if p.absolute:
            return T_W_mami.copy()
        if not self.engaged:
            raise RuntimeError("clutch not engaged")
        T = np.eye(4)
        T[:3, 3] = self.T_W_r0[:3, 3] + p.scale * (T_W_mami[:3, 3] - self.T_W_m0[:3, 3])
        T[:3, :3] = T_W_mami[:3, :3] @ self.T_W_m0[:3, :3].T @ self.T_W_r0[:3, :3]
        return T
