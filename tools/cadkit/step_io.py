"""STEP reading (XCAF: names, colours, assembly tree), tessellation and B-rep queries.

Everything returned is in metres; OCCT reads STEP in millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ColorType, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

MM = 1e-3


@dataclass
class Node:
    """One instance of the assembly tree, placed in the file's root frame."""

    path: str
    name: str
    kind: str  # "assembly" | "part"
    depth: int
    T_root_node: list[list[float]]
    n_solids: int = 0
    bbox_min: list[float] | None = None
    bbox_max: list[float] | None = None
    volume_cm3: float | None = None
    color: str | None = None
    children: list[str] = field(default_factory=list)


@dataclass
class Part:
    name: str
    shape: object  # TopoDS_Shape placed in the file's root frame
    color: str | None


# ----------------------------------------------------------------------------- XCAF


def _label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return TCollection_AsciiString(attr.Get()).ToCString()
    return ""


def _loc_matrix(loc: TopLoc_Location) -> np.ndarray:
    trsf = loc.Transformation()
    m = np.eye(4)
    for r in range(3):
        for c in range(4):
            m[r, c] = trsf.Value(r + 1, c + 1)
    m[:3, 3] *= MM
    return m


def _np_to_loc(T: np.ndarray) -> TopLoc_Location:
    trsf = gp_Trsf()
    trsf.SetValues(
        T[0, 0], T[0, 1], T[0, 2], T[0, 3] / MM,
        T[1, 0], T[1, 1], T[1, 2], T[1, 3] / MM,
        T[2, 0], T[2, 1], T[2, 2], T[2, 3] / MM,
    )  # fmt: skip
    return TopLoc_Location(trsf)


def _color(label: TDF_Label) -> str | None:
    col = Quantity_Color()
    for ctype in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
        if XCAFDoc_ColorTool.GetColor_s(label, ctype, col):
            r, g, b = (round(255 * v) for v in (col.Red(), col.Green(), col.Blue()))
            return f"#{r:02x}{g:02x}{b:02x}"
    return None


def load_step(path: Path):
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetLayerMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise SystemExit(f"cannot read {path}")
    if not reader.Transfer(doc):
        raise SystemExit(f"cannot transfer {path}")
    return doc, XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())


def shape_stats(shape) -> tuple[int, list[float] | None, list[float] | None, float | None]:
    n = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        n += 1
        exp.Next()
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, True)
    if box.IsVoid():
        return n, None, None, None
    lo, hi = box.CornerMin(), box.CornerMax()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return n, [lo.X() * MM, lo.Y() * MM, lo.Z() * MM], [hi.X() * MM, hi.Y() * MM, hi.Z() * MM], props.Mass() / 1000.0


def walk(path: Path) -> tuple[list[Node], list[Part]]:
    """Flatten the tree. Returns all nodes and the leaf parts placed in the root frame."""
    doc, shape_tool = load_step(path)
    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    nodes: list[Node] = []
    parts: list[Part] = []

    def visit(label, inst_label, T_parent, parent_path, depth):
        name = (_label_name(inst_label) if inst_label is not None else "") or _label_name(label) or "<unnamed>"
        T = T_parent if inst_label is None else T_parent @ _loc_matrix(XCAFDoc_ShapeTool.GetLocation_s(inst_label))
        node_path = f"{parent_path}/{name}"
        is_asm = XCAFDoc_ShapeTool.IsAssembly_s(label)
        placed = XCAFDoc_ShapeTool.GetShape_s(label).Moved(_np_to_loc(T))
        n, bmin, bmax, vol = shape_stats(placed)
        color = (_color(inst_label) if inst_label is not None else None) or _color(label)
        node = Node(
            node_path, name, "assembly" if is_asm else "part", depth, T.round(9).tolist(), n, bmin, bmax, vol, color
        )
        nodes.append(node)
        if is_asm:
            comps = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(label, comps, False)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref)
                node.children.append(visit(ref, comp, T, node_path, depth + 1).path)
        else:
            parts.append(Part(name, placed, color))
        return node

    for i in range(1, roots.Length() + 1):
        visit(roots.Value(i), None, np.eye(4), "", 0)
    del doc
    return nodes, parts


def parts_by_name(path: Path) -> dict[str, Part]:
    _, parts = walk(path)
    out: dict[str, Part] = {}
    for p in parts:
        if p.name in out:
            raise SystemExit(f"{path.name}: part name {p.name!r} is not unique")
        out[p.name] = p
    return out


# ----------------------------------------------------------------------------- geometry


def _faces(shape):
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        yield TopoDS.Face(exp.Current())
        exp.Next()


def tessellate(shape, linear_mm: float = 0.05, angular_rad: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh (vertices in metres, faces with outward winding)."""
    BRepMesh_IncrementalMesh(shape, linear_mm, False, angular_rad, True)
    verts: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    offset = 0
    for face in _faces(shape):
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face, loc)
        if poly is None:
            continue
        trsf = loc.Transformation()
        n = poly.NbNodes()
        v = np.empty((n, 3))
        for i in range(1, n + 1):
            p = poly.Node(i).Transformed(trsf)
            v[i - 1] = (p.X(), p.Y(), p.Z())
        t = np.array([[tr.Value(1), tr.Value(2), tr.Value(3)] for tr in poly.Triangles()], dtype=np.int64) - 1
        if face.Orientation() == TopAbs_REVERSED:
            t = t[:, [0, 2, 1]]
        verts.append(v * MM)
        tris.append(t + offset)
        offset += n
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(verts), np.vstack(tris)


@dataclass
class PlaneFace:
    normal: np.ndarray  # outward unit normal
    centroid: np.ndarray  # metres
    area: float  # m^2
    bbox_min: np.ndarray
    bbox_max: np.ndarray


@dataclass
class CylinderFace:
    radius: float
    point: np.ndarray
    direction: np.ndarray
    area: float


def _face_props(face):
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    c = g.CentreOfMass()
    box = Bnd_Box()
    BRepBndLib.Add_s(face, box)
    lo, hi = box.CornerMin(), box.CornerMax()
    return (
        g.Mass() * MM * MM,
        np.array([c.X(), c.Y(), c.Z()]) * MM,
        np.array([lo.X(), lo.Y(), lo.Z()]) * MM,
        np.array([hi.X(), hi.Y(), hi.Z()]) * MM,
    )


def plane_faces(shape) -> list[PlaneFace]:
    out = []
    for face in _faces(shape):
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() != GeomAbs_Plane:
            continue
        d = surf.Plane().Axis().Direction()
        n = np.array([d.X(), d.Y(), d.Z()])
        if face.Orientation() == TopAbs_REVERSED:
            n = -n
        area, c, lo, hi = _face_props(face)
        out.append(PlaneFace(n, c, area, lo, hi))
    return out


def cylinder_faces(shape) -> list[CylinderFace]:
    out = []
    for face in _faces(shape):
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() != GeomAbs_Cylinder:
            continue
        cyl = surf.Cylinder()
        ax = cyl.Axis()
        p, d = ax.Location(), ax.Direction()
        area, *_ = _face_props(face)
        out.append(
            CylinderFace(cyl.Radius() * MM, np.array([p.X(), p.Y(), p.Z()]) * MM, np.array([d.X(), d.Y(), d.Z()]), area)
        )
    return out
