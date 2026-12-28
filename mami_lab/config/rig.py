"""Typed view of config/rig.yaml (geometry from CAD) and config/cubes.yaml (tag ID mapping)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from mami_lab.config import paths

FACE_NAMES = ("+x", "-x", "+y", "-y", "+z", "-z")


@dataclass(frozen=True)
class JawTag:
    family: str
    tag_id: int
    edge: float
    T_M_tag_cad: np.ndarray
    sign: float  # +1 left jaw (moves +a/2), -1 right jaw


@dataclass
class MamiGeometry:
    T_M_tcp: np.ndarray
    slide_axis: np.ndarray
    mid: float
    aperture_cad: float
    aperture_closed: float
    pinion_radius: float
    jaw_tags: dict[str, JawTag]  # "left" / "right"
    T_M_cube: np.ndarray
    T_cube_tcp: np.ndarray
    mount_face: str

    @property
    def top_face(self) -> str:
        """The side of the back cube that faces up when the MAMI is held level, its camera on top (+y of M)."""
        up = self.T_M_cube[1, :3]
        side = [i for i in range(3) if i != "xyz".index(self.mount_face[1])]
        i = max(side, key=lambda i: abs(up[i]))
        return ("+" if up[i] > 0 else "-") + "xyz"[i]

    def T_M_tag(self, side: str, aperture: float) -> np.ndarray:
        jt = self.jaw_tags[side]
        T = np.eye(4)
        T[:3, 3] = self.slide_axis * jt.sign * (aperture - self.aperture_cad) / 2
        return T @ jt.T_M_tag_cad


@dataclass
class CubeGeometry:
    edge: float
    tag_family: str
    tag_edge: float
    T_K_face: dict[str, np.ndarray]

    def T_K_tag(self, face: str, rot_quarter_turns: int) -> np.ndarray:
        R = np.eye(4)
        R[:3, :3] = Rotation.from_euler("z", 90 * rot_quarter_turns, degrees=True).as_matrix()
        return self.T_K_face[face] @ R


@dataclass
class CubeModel:
    """One physical cube: tag ID -> pose of the tag frame in the cube frame K."""

    name: str
    family: str
    edge: float
    T_K_tag: dict[int, np.ndarray]
    placement: dict[int, tuple[str, int]] = field(default_factory=dict)  # id -> (face, rot)
    source: str = "cad"  # "cad" | "refined"


@dataclass
class Rig:
    status: str
    mami: MamiGeometry
    cube: CubeGeometry
    raw: dict

    @property
    def confirmed(self) -> bool:
        return self.status == "confirmed"


def _m(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def load_rig(path: Path | None = None) -> Rig:
    path = path or paths.rig_dir() / "rig.yaml"
    d = yaml.safe_load(path.read_text())
    m, c = d["mami"], d["cube"]
    jaw_tags = {
        side: JawTag(
            family=v["family"],
            tag_id=int(v["id"]),
            edge=float(v["edge"]),
            T_M_tag_cad=_m(v["T_M_tag_at_cad"]),
            sign=1.0 if side == "left" else -1.0,
        )
        for side, v in m["jaw_tags"].items()
    }
    mami = MamiGeometry(
        T_M_tcp=_m(m["T_M_tcp"]),
        slide_axis=_m(m["slide_axis_M"]),
        mid=float(m["mid_plane_offset"]),
        aperture_cad=float(m["aperture"]["at_cad"]),
        aperture_closed=float(m["aperture"]["closed"]),
        pinion_radius=float(m["aperture"]["pinion_pitch_radius"]),
        jaw_tags=jaw_tags,
        T_M_cube=_m(m["back_cube"]["T_M_cube"]),
        T_cube_tcp=_m(m["back_cube"]["T_cube_tcp"]),
        mount_face=m["back_cube"]["mount_face"],
    )
    cube = CubeGeometry(
        edge=float(c["edge"]),
        tag_family=c["tag_family"],
        tag_edge=float(c["tag_edge"]),
        T_K_face={f: _m(v["T_K_face"]) for f, v in c["faces"].items()},
    )
    return Rig(d.get("status", "unconfirmed"), mami, cube, d)


def load_cubes(rig: Rig, path: Path | None = None) -> dict[str, CubeModel]:
    """config/cubes.yaml: written by the cube mapping wizard.

    cubes:
      world:      {role: world, tags: {3: {face: "+x", rot: 0}, ...}, refined: {3: [[4x4]], ...}}
      mami_left:  {role: mami_left, tags: {...}}
    """
    path = path or paths.config_dir() / "cubes.yaml"
    if not path.exists():
        return {}
    d = yaml.safe_load(path.read_text()) or {}
    out = {}
    for name, spec in (d.get("cubes") or {}).items():
        placement = {int(k): (v["face"], int(v["rot"])) for k, v in spec["tags"].items()}
        T = {k: rig.cube.T_K_tag(f, r) for k, (f, r) in placement.items()}
        source = "cad"
        if spec.get("use_refined") and spec.get("refined"):
            T.update({int(k): _m(v) for k, v in spec["refined"].items()})
            source = "refined"
        out[name] = CubeModel(name, rig.cube.tag_family, rig.cube.tag_edge, T, placement, source)
    return out


def save_cubes(models: dict[str, dict], path: Path | None = None) -> None:
    path = path or paths.config_dir() / "cubes.yaml"
    header = (
        "# Written by the cube mapping wizard (mami_lab.calibration.cube_mapping). Tag -> face and quarter turns.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump({"cubes": models}, sort_keys=False, default_flow_style=None, width=140))


def confirm_rig(path: Path | None = None) -> str:
    """Mark rig.yaml confirmed (after reviewing docs/cad_report.md). A later CAD rebuild keeps the status if the
    derived geometry is unchanged, else sets it to changed-since-confirmation."""
    path = path or (paths.rig_dir() / "rig.yaml")
    text = path.read_text()
    old = (yaml.safe_load(text) or {}).get("status")
    if old == "confirmed":
        return "rig.yaml is already confirmed"
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("status:"):
            lines[i] = "status: confirmed\n"
            break
    else:
        raise ValueError("rig.yaml has no status line: rebuild it with tools/cad_import.py build")
    path.write_text("".join(lines))
    return f"rig.yaml: {old} -> confirmed"
