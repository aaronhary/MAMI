"""GLB export with a node hierarchy the web scene can animate.

Coordinates stay in the source frame (metres, z up); the scene converts once at the root.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial


@dataclass
class GlbPart:
    name: str
    V: np.ndarray  # in the parent node's frame
    F: np.ndarray
    color: str


@dataclass
class GlbNode:
    name: str
    T_parent_node: np.ndarray
    parts: list[GlbPart] = field(default_factory=list)
    parent: str = "world"


def _rgba(c: str) -> list[float]:
    c = c.lstrip("#")
    return [int(c[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]


def write_glb(path: Path, nodes: list[GlbNode]) -> int:
    scene = trimesh.Scene(base_frame="world")
    n_tris = 0
    for node in nodes:
        scene.graph.update(frame_from=node.parent, frame_to=node.name, matrix=node.T_parent_node)
        for p in node.parts:
            T_node = node.T_parent_node
            Vl = (p.V - T_node[:3, 3]) @ T_node[:3, :3]  # into the node's local frame
            mat = PBRMaterial(
                name=f"{p.name}_mat", baseColorFactor=_rgba(p.color), metallicFactor=0.0, roughnessFactor=0.75
            )
            mesh = trimesh.Trimesh(Vl, p.F, process=False, visual=trimesh.visual.TextureVisuals(material=mat))
            scene.add_geometry(mesh, geom_name=p.name, node_name=f"{node.name}/{p.name}", parent_node_name=node.name)
            n_tris += len(p.F)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(scene.export(file_type="glb"))
    return n_tris
