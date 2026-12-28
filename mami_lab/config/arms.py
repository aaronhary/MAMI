"""config/arms.yaml: followers and leaders, ports, LeRobot calibration ids, base registration, gripper map.

arms:
  left:  {role: follower, port: /dev/tty.usbmodemXXXX, id: my_follower, wrist_roll_offset_deg: 0,
          gripper: {closed_pct: 0, open_pct: 100}, T_W_B: [[4x4]] | null, leader: leader_left}
  leader_left: {role: leader, port: ..., id: ...}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from mami_lab.config import paths
from mami_lab.core.se3 import make_T


@dataclass
class ArmEntry:
    name: str
    role: str = "follower"
    port: str = ""
    id: str = ""
    kind: str = "so101"
    wrist_roll_offset_deg: float = 0.0
    gripper_closed_pct: float = 0.0
    gripper_open_pct: float = 100.0
    gripper_motor: bool = True  # False: the gripper servo is not fitted yet; the arm runs without it
    motor_ids: dict[str, int] | None = None  # joint -> servo ID, found by `cal servos`; None: never assigned
    T_W_B: np.ndarray | None = None
    base_residual_mm: float | None = None
    leader: str | None = None
    home: dict[str, float] = field(
        default_factory=lambda: {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 10.0,
        }
    )

    def to_dict(self) -> dict:
        d = {"role": self.role, "port": self.port, "id": self.id, "kind": self.kind}
        if self.role == "follower":
            d.update(
                {
                    "wrist_roll_offset_deg": self.wrist_roll_offset_deg,
                    "gripper": {"closed_pct": self.gripper_closed_pct, "open_pct": self.gripper_open_pct},
                    "gripper_motor": self.gripper_motor,
                    "motor_ids": self.motor_ids,
                    "T_W_B": None if self.T_W_B is None else np.round(self.T_W_B, 6).tolist(),
                    "base_residual_mm": self.base_residual_mm,
                    "leader": self.leader,
                    "home": self.home,
                }
            )
        return d


def arms_path() -> Path:
    return paths.config_dir() / "arms.yaml"


def load_arms(path: Path | None = None) -> dict[str, ArmEntry]:
    p = path or arms_path()
    if not p.exists():
        return {}
    raw = (yaml.safe_load(p.read_text()) or {}).get("arms") or {}
    out = {}
    for name, d in raw.items():
        g = d.get("gripper") or {}
        e = ArmEntry(
            name=name,
            role=d.get("role", "follower"),
            port=d.get("port", ""),
            id=str(d.get("id", "") or ""),
            kind=d.get("kind", "so101"),
            wrist_roll_offset_deg=float(d.get("wrist_roll_offset_deg", 0.0)),
            gripper_closed_pct=float(g.get("closed_pct", 0.0)),
            gripper_open_pct=float(g.get("open_pct", 100.0)),
            gripper_motor=bool(d.get("gripper_motor", True)),
            motor_ids={str(k): int(v) for k, v in d["motor_ids"].items()} if d.get("motor_ids") else None,
            T_W_B=None if d.get("T_W_B") is None else np.asarray(d["T_W_B"], float),
            base_residual_mm=d.get("base_residual_mm"),
            leader=d.get("leader"),
        )
        if d.get("home"):
            e.home.update({k: float(v) for k, v in d["home"].items()})
        out[name] = e
    return out


def save_arms(arms: dict[str, ArmEntry], path: Path | None = None) -> None:
    p = path or arms_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"arms": {n: a.to_dict() for n, a in arms.items()}}
    p.write_text(
        "# Arms: ports, LeRobot calibration ids, base registration. Written by `arm add` / `cal base`.\n"
        + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=140)
    )


@dataclass
class ArmLayout:
    """config/layout.yaml: which arms are controlled and (mock arms only) which way they face."""

    arms: str = "dual"  # dual | left | right (the name of the single arm)
    facing: str = "away"  # away | user, seen from the tracking camera. An arm with a measured base ignores it
    axes: int = 5  # 5: the SO-101; 6: the SO-101 with a rotating elbow. All followers of a setup are the same

    @staticmethod
    def path() -> Path:
        return paths.config_dir() / "layout.yaml"

    @classmethod
    def load(cls) -> ArmLayout:
        p = cls.path()
        d = (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}
        facing = d.get("facing")
        axes = d.get("axes")
        return cls(str(d.get("arms") or "dual"), facing if facing in FACINGS else "away", axes if axes in (5, 6) else 5)

    def save(self) -> None:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "# Arm layout. Written by `arm layout` / `arm facing` / `arm axes`.\n"
            + yaml.safe_dump({"arms": self.arms, "facing": self.facing, "axes": self.axes}, sort_keys=False)
        )


FACINGS = ("away", "user")


def assumed_base(name: str, facing: str, alone: bool = False) -> np.ndarray:
    """T_W_B of an arm whose position was not measured (cal base): on the table, facing the chosen way. "away": the
    arm stands in front of the operator and reaches away from them; "user": across the table, reaching toward them.

    Following a MAMI needs no more than that. It moves the arm from where it is by what the MAMI moves (the clutch), so
    the place cancels out and only the direction counts. The place matters for the picture and the workspace box."""
    yaw, y = (90, 0.0) if facing == "away" else (-90, 0.38)
    x = 0.0 if alone else {"left": -0.22, "right": 0.22}.get(name, 0.0)
    return make_T(Rotation.from_euler("z", yaw, degrees=True).as_matrix(), [x, y, 0.0])


def facing_of(T_W_B: np.ndarray | None) -> str | None:
    """Which way a registered base faces: the arm reaches along its base x axis, the user is at -y_W.
    None when it is not registered or faces mostly sideways."""
    if T_W_B is None:
        return None
    x, y = float(T_W_B[0, 0]), float(T_W_B[1, 0])
    if abs(y) < abs(x):
        return None
    return "away" if y > 0 else "user"


SETUP_FILES = ("arms.yaml", "layout.yaml", "cameras.yaml", "world.yaml")  # what starting the setup over puts aside


def servo_map_path(axes: int, calibration_id: str) -> Path:
    """config/servos/<5|6>axis/<calibration id>.yaml: the servos of the arm that calibration was made on. It stays
    when the setup starts over, like the LeRobot calibration it belongs to."""
    return paths.config_dir() / "servos" / f"{axes}axis" / f"{calibration_id}.yaml"


def load_servo_map(axes: int, calibration_id: str) -> dict | None:
    """{"gripper_motor": bool, "motor_ids": {joint: id} | None}, or None if none was stored for it."""
    p = servo_map_path(axes, calibration_id)
    if not calibration_id or not p.exists():
        return None
    d = yaml.safe_load(p.read_text()) or {}
    ids = d.get("motor_ids")
    return {
        "gripper_motor": bool(d.get("gripper_motor", True)),
        "motor_ids": {str(k): int(v) for k, v in ids.items()} if ids else None,
    }


def save_servo_map(axes: int, calibration_id: str, gripper_motor: bool, motor_ids: dict[str, int] | None) -> None:
    if not calibration_id:
        return
    p = servo_map_path(axes, calibration_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "# Which servo ID drives which joint, for the arm calibrated as this name. Written by `cal servos`.\n"
        + yaml.safe_dump({"gripper_motor": gripper_motor, "motor_ids": motor_ids}, sort_keys=False)
    )


def lerobot_calibration_ids(axes: int = 5) -> dict[str, list[str]]:
    """Calibration ids LeRobot already has on this machine (followers of the arm type / leaders)."""
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
    except ImportError:
        return {"followers": [], "leaders": []}
    f = HF_LEROBOT_CALIBRATION / "robots" / ("so_follower_6axis" if axes == 6 else "so_follower")
    lead = HF_LEROBOT_CALIBRATION / "teleoperators" / "so_leader"
    ids = lambda d: sorted(p.stem for p in d.glob("*.json") if p.stem != "None") if d.exists() else []  # noqa: E731
    return {"followers": ids(f), "leaders": ids(lead)}
