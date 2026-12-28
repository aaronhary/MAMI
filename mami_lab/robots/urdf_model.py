"""Minimal URDF forward kinematics (numpy only): joint tree, mimic joints, link poses.

Used for previews, tests and the mock arm. IK stays with lerobot's RobotKinematics (placo).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _origin(el: ET.Element | None) -> np.ndarray:
    T = np.eye(4)
    if el is None:
        return T
    if el.get("rpy"):
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in el.get("rpy").split()]).as_matrix()
    if el.get("xyz"):
        T[:3, 3] = [float(v) for v in el.get("xyz").split()]
    return T


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    T_parent_joint: np.ndarray
    axis: np.ndarray
    lower: float = -np.inf
    upper: float = np.inf
    mimic: tuple[str, float, float] | None = None

    def motion(self, q: float) -> np.ndarray:
        T = np.eye(4)
        if self.type in ("revolute", "continuous"):
            T[:3, :3] = Rotation.from_rotvec(self.axis * q).as_matrix()
        elif self.type == "prismatic":
            T[:3, 3] = self.axis * q
        return T


@dataclass
class Visual:
    link: str
    filename: Path
    T_link_mesh: np.ndarray
    scale: np.ndarray
    rgba: tuple[float, float, float, float] | None = None


@dataclass
class UrdfModel:
    path: Path
    name: str
    root: str
    joints: dict[str, Joint] = field(default_factory=dict)
    visuals: list[Visual] = field(default_factory=list)
    inertials: dict[str, tuple[float, np.ndarray]] = field(default_factory=dict)  # link -> (mass kg, centre of mass)

    @classmethod
    def load(cls, path: str | Path) -> UrdfModel:
        path = Path(path)
        xml = ET.parse(path).getroot()
        joints: dict[str, Joint] = {}
        for j in xml.findall("joint"):
            ax = j.find("axis")
            lim = j.find("limit")
            mim = j.find("mimic")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0])
            if np.linalg.norm(axis) < 1e-12:  # fixed joints sometimes carry axis="0 0 0"
                axis = np.array([1.0, 0, 0])
            joints[j.get("name")] = Joint(
                name=j.get("name"),
                type=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                T_parent_joint=_origin(j.find("origin")),
                axis=axis / np.linalg.norm(axis),
                lower=float(lim.get("lower", "-inf")) if lim is not None else -np.inf,
                upper=float(lim.get("upper", "inf")) if lim is not None else np.inf,
                mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0)))
                if mim is not None
                else None,
            )
        children = {j.child for j in joints.values()}
        links = [lk.get("name") for lk in xml.findall("link")]
        roots = [lk for lk in links if lk not in children]
        if len(roots) != 1:
            raise ValueError(f"{path}: expected one root link, got {roots}")
        visuals = []
        for lk in xml.findall("link"):
            for v in lk.findall("visual"):
                m = v.find("geometry/mesh")
                if m is None:
                    continue
                col = v.find("material/color")
                visuals.append(
                    Visual(
                        link=lk.get("name"),
                        filename=(path.parent / m.get("filename").replace("package://", "")).resolve(),
                        T_link_mesh=_origin(v.find("origin")),
                        scale=np.array([float(s) for s in (m.get("scale") or "1 1 1").split()]),
                        rgba=tuple(float(c) for c in col.get("rgba").split()) if col is not None else None,
                    )
                )
        inertials = {}
        for lk in xml.findall("link"):
            m = lk.find("inertial/mass")
            if m is not None:
                o = lk.find("inertial/origin")
                com = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
                inertials[lk.get("name")] = (float(m.get("value")), com)
        return cls(path=path, name=xml.get("name"), root=roots[0], joints=joints, visuals=visuals, inertials=inertials)

    @property
    def actuated(self) -> list[str]:
        return [n for n, j in self.joints.items() if j.type != "fixed" and j.mimic is None]

    def joint_values(self, q: dict[str, float]) -> dict[str, float]:
        out = {}
        for n, j in self.joints.items():
            if j.type == "fixed":
                continue
            if j.mimic:
                src, mul, off = j.mimic
                out[n] = mul * q.get(src, 0.0) + off
            else:
                out[n] = q.get(n, 0.0)
        return out

    def fk(self, q: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """Pose of every link in the root link frame. q in radians (revolute) / metres (prismatic)."""
        vals = self.joint_values(q or {})
        by_parent: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        poses = {self.root: np.eye(4)}
        stack = [self.root]
        while stack:
            p = stack.pop()
            for j in by_parent.get(p, []):
                poses[j.child] = poses[p] @ j.T_parent_joint @ j.motion(vals.get(j.name, 0.0))
                stack.append(j.child)
        return poses

    def chain(self, tip: str) -> list[Joint]:
        by_child = {j.child: j for j in self.joints.values()}
        out = []
        link = tip
        while link in by_child:
            j = by_child[link]
            out.append(j)
            link = j.parent
        return out[::-1]
