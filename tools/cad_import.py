#!/usr/bin/env python3
"""CAD import: STEP (assets/cad/) -> config/rig.yaml, GLB models and docs/cad_report.md.

Offline tool (brief section 2a). Run in the `mami-lab` env with the [tools] extra.

  python tools/cad_import.py tree    # print every STEP's assembly tree (for mapping roles)
  python tools/cad_import.py build   # needs config/cad_map.yaml; derives frames, writes outputs

Every number written comes from the geometry in assets/cad/ plus config/cad_map.yaml (part roles
and the 44 mm cube edge you stated). Rerunning is deterministic; changed values are
printed as a diff. Nothing downstream should use rig.yaml until its `status` is confirmed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import trimesh
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cadkit.glb import GlbNode, GlbPart, write_glb  # noqa: E402
from cadkit.register import axes_from_planes, register_symmetric  # noqa: E402
from cadkit.render import Mesh, Scene, render  # noqa: E402
from cadkit.step_io import cylinder_faces, parts_by_name, plane_faces, tessellate, walk  # noqa: E402
from cadkit.tagdef import define_tag_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "assets" / "cad"
CONFIG = ROOT / "config"
DOCS = ROOT / "docs"
IMG = ROOT / "assets" / "img" / "cad"
MODELS = ROOT / "frontend" / "public" / "models"
BUILD = ROOT / "build" / "cad"

GLB_TRIANGLE_BUDGET = 50_000  # per MAMI model (brief: iPhone)
FACE_NAMES = ["+x", "-x", "+y", "-y", "+z", "-z"]


# ----------------------------------------------------------------------------- small helpers


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tf(R: np.ndarray | None = None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return tf(R.T, -R.T @ t)


def mat_out(T: np.ndarray) -> list[list[float]]:
    return [[round(float(v), 7) + 0.0 for v in row] for row in T]


def vec_out(v) -> list[float]:
    return [round(float(x), 7) + 0.0 for x in v]


def unit(v):
    return v / np.linalg.norm(v)


def face_frame(normal: np.ndarray) -> np.ndarray:
    """Rotation-0 tag frame on a cube face: z = outward normal, y = 'up' (+z, or +y on the z faces)."""
    up = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.5 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, normal)
    return np.stack([x, up, normal], axis=1)


def decimate(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    if len(F) <= target:
        return V, F
    import fast_simplification

    v2, f2 = fast_simplification.simplify(
        V.astype(np.float32), F.astype(np.int32), target_reduction=1 - target / len(F)
    )
    return v2.astype(np.float64), f2.astype(np.int64)


def _apply(T, V):
    return V @ T[:3, :3].T + T[:3, 3]


# ----------------------------------------------------------------------------- tree


def cmd_tree(args) -> None:
    files = sorted(CAD.glob("*.step")) if not args.files else [Path(f) for f in args.files]
    out = {}
    for f in files:
        nodes, _ = walk(f)
        print(f"\n=== {f.name}  ({len(nodes)} nodes)")
        for n in nodes:
            size = (
                "-"
                if n.bbox_min is None
                else "("
                + ", ".join(f"{(b - a) * 1000:6.1f}" for a, b in zip(n.bbox_min, n.bbox_max, strict=True))
                + ") mm"
            )
            t = np.array(n.T_root_node)[:3, 3] * 1000
            print(
                f"{'  ' * n.depth + n.name:60.60s} solids {n.n_solids:3d}  size {size:28s} t ({t[0]:6.1f},{t[1]:6.1f},{t[2]:6.1f})  {n.color or ''}"
            )
        out[f.name] = [asdict(n) for n in nodes]
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "tree.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------- build: cube


def build_cube(cmap: dict, report: dict) -> dict:
    c = cmap["cube"]
    skel = parts_by_name(CAD / c["skeleton"]["source"])[c["skeleton"]["part"]]
    tile = parts_by_name(CAD / c["tile"]["source"])[c["tile"]["part"]]

    # cube centre from the skeleton's outermost planes; K keeps the skeleton STEP axes
    pf = plane_faces(skel.shape)
    big = max(f.area for f in pf)
    centre, half = np.zeros(3), np.zeros(3)
    for ax in range(3):
        pos = max(f.centroid[ax] for f in pf if f.normal[ax] > 0.999 and f.area > 0.5 * big)
        neg = min(f.centroid[ax] for f in pf if f.normal[ax] < -0.999 and f.area > 0.5 * big)
        centre[ax], half[ax] = (pos + neg) / 2, (pos - neg) / 2
    T_skel_K = tf(t=centre)

    # tile seat: the back of the plate (largest inward-facing plane) rests on the skeleton face
    tpf = plane_faces(tile.shape)
    outer = max((f for f in tpf if f.normal[2] < -0.999), key=lambda f: f.area)
    back = max((f for f in tpf if f.normal[2] > 0.999), key=lambda f: f.area)
    plate = back.centroid[2] - outer.centroid[2]
    tag_offset = float(np.mean(half)) + plate
    stated = c["edge_m"] / 2
    if abs(tag_offset - stated) > 1e-4:
        raise SystemExit(f"tile seat gives a {2 * tag_offset * 1000:.2f} mm cube, cad_map says {c['edge_m'] * 1000} mm")

    # tag on the example tile, read back with the runtime detector (visible face = tile z=0, facing -z)
    ex = c["example_tag"]
    k = 1e-3 if ex["stl_units"] == "mm" else 1.0
    black = trimesh.load(CAD / ex["black_stl"])
    white = trimesh.load(CAD / ex["white_stl"])
    tag = define_tag_frame(black.vertices * k, black.faces, np.array([0.0, 0.0, -1.0]), ex["family"], ex["id"])
    T_tile_tag = tag.T
    cv2.imwrite(str(IMG / "tile_tag_readback.png"), tag.image)

    faces = {}
    for name in FACE_NAMES:
        n = np.zeros(3)
        n["xyz".index(name[1])] = 1.0 if name[0] == "+" else -1.0
        T_K_face = tf(face_frame(n), tag_offset * n)
        faces[name] = {"T_K_face": T_K_face, "T_K_tile": T_K_face @ inv(T_tile_tag)}

    report["cube"] = {
        "skeleton_half_extent_mm": (half * 1000).round(3).tolist(),
        "skeleton_centre_in_step_mm": (centre * 1000).round(3).tolist(),
        "tile_plate_mm": round(plate * 1000, 3),
        "tag_offset_mm": round(tag_offset * 1000, 3),
        "example_tag_edge_mm": round(tag.edge * 1000, 3),
        "example_tag_centre_in_tile_mm": (T_tile_tag[:3, 3] * 1000).round(3).tolist(),
    }
    return {
        "skel": skel,
        "tile": tile,
        "T_skel_K": T_skel_K,
        "faces": faces,
        "tag_offset": tag_offset,
        "tag_family": ex["family"],
        "tag_edge": tag.edge,
        "T_tile_tag": T_tile_tag,
        "example_black": (black.vertices * k, black.faces),
        "example_white": (white.vertices * k, white.faces),
    }


# ----------------------------------------------------------------------------- build: MAMI


def _inlay_id(name: str) -> int:
    # the FeatureScript names inlay parts "AprilTag <id> black"
    return int(name.split()[1])


def build_mami(cmap: dict, cube: dict, report: dict) -> dict:
    m = cmap["mami"]
    parts = parts_by_name(CAD / m["source"])
    named = set()
    for side in ("left", "right"):
        j = m["jaws"][side]
        named |= {j["clamp"], j["tag_plate"], j["tag_inlay"], *j["also_moves"]}
    named |= (
        set(m["body"])
        | {m["mechanism"]["pinion"], m["back_cube"]["skeleton"], m["back_cube"]["mount"]}
        | set(m["ignore"])
    )
    missing = named - set(parts)
    if missing:
        raise SystemExit(f"cad_map names parts that are not in {m['source']}: {sorted(missing)}")
    unmapped = sorted(set(parts) - named)
    if unmapped:
        raise SystemExit(f"parts in {m['source']} without a role in cad_map.yaml: {unmapped}")

    mesh = {name: tessellate(p.shape, 0.1, 0.3) for name, p in parts.items()}

    # slide axis (rod), pointing from the right jaw to the left jaw
    rod = max(cylinder_faces(parts[m["mechanism"]["slide_axis_from"]].shape), key=lambda c: c.area)
    cl = mesh[m["jaws"]["left"]["clamp"]][0].mean(0)
    cr = mesh[m["jaws"]["right"]["clamp"]][0].mean(0)
    axis = unit(rod.direction) * np.sign(unit(rod.direction).dot(cl - cr))
    fV = mesh[m["mechanism"]["mid_plane_from"]][0]
    mid = float((fV @ axis).min() + (fV @ axis).max()) / 2

    # approach direction: frame -> clamps, perpendicular to the axis, snapped to the nearest M axis
    # (the part studio is modelled axis-aligned; the raw centroid direction is skewed by the
    # asymmetric frame and is reported, not used)
    raw = (cl + cr) / 2 - fV.mean(0)
    raw = unit(raw - raw.dot(axis) * axis)
    cands = [s * e for e in np.eye(3) for s in (1.0, -1.0) if abs(e.dot(axis)) < 1e-6]
    approach = max(cands, key=lambda c: c.dot(raw))

    # contact pads: innermost planes facing the other jaw; the one furthest along the approach
    pads = {}
    for side, sgn in (("left", -1.0), ("right", 1.0)):
        pf = [f for f in plane_faces(parts[m["jaws"][side]["clamp"]].shape) if f.normal.dot(axis) * sgn > 0.999]
        inner = min(abs(f.centroid.dot(axis) - mid) for f in pf)
        cands = [f for f in pf if abs(abs(f.centroid.dot(axis) - mid) - inner) < 1e-4]
        pads[side] = max(cands, key=lambda f: f.centroid.dot(approach))
    s_left = float(pads["left"].centroid.dot(axis) - mid)
    s_right = float(pads["right"].centroid.dot(axis) - mid)
    aperture_cad = s_left - s_right

    # TCP: between the pad centres, on the mid-plane; x = slide axis, z = approach
    origin = (pads["left"].centroid + pads["right"].centroid) / 2
    origin = origin + (mid - origin.dot(axis)) * axis
    T_M_tcp = tf(np.stack([axis, np.cross(approach, axis), approach], axis=1), origin)

    # jaw tags, read back from the inlays
    tags = {}
    for side in ("left", "right"):
        j = m["jaws"][side]
        V, F = tessellate(parts[j["tag_inlay"]].shape, 0.02, 0.1)
        Vp = mesh[j["tag_plate"]][0]
        n = max(plane_faces(parts[j["tag_inlay"]].shape), key=lambda f: f.area).normal
        n = n if (V.mean(0) - Vp.mean(0)).dot(n) > 0 else -n
        spec = next(
            t
            for t in report["cad_tags"]
            if t["part_studio"] == "MAMI-parts" and int(t["tag_id"]) == _inlay_id(j["tag_inlay"])
        )
        tg = define_tag_frame(V, F, n, spec["family"], int(spec["tag_id"]))
        tags[side] = tg
        cv2.imwrite(str(IMG / f"jaw_tag_{side}_readback.png"), tg.image)

    # back cube: register the standalone skeleton onto its placed copy
    sk_src = trimesh.Trimesh(*tessellate(cube["skel"].shape, 0.05, 0.2))
    sk_dst_shape = parts[m["back_cube"]["skeleton"]].shape
    sk_dst = trimesh.Trimesh(*tessellate(sk_dst_shape, 0.05, 0.2))

    def axes_of(shape):
        pf = plane_faces(shape)
        return axes_from_planes(np.array([f.normal for f in pf]), np.array([f.area for f in pf]))

    reg = register_symmetric(sk_src, sk_dst, axes_of(cube["skel"].shape), axes_of(sk_dst_shape))
    T_M_K = reg.best.T @ cube["T_skel_K"]
    T_cube_tcp = inv(T_M_K) @ T_M_tcp

    # which cube face sits on the mount
    q = trimesh.proximity.ProximityQuery(trimesh.Trimesh(*mesh[m["back_cube"]["mount"]]))
    seat_pts = np.array([_apply(T_M_K, cube["faces"][f]["T_K_face"][:3, 3][None])[0] for f in FACE_NAMES])
    _, dist, _ = q.on_surface(seat_pts)
    mount_face = FACE_NAMES[int(np.argmin(dist))]

    cam = mesh[m["wrist_camera_mount"]][0]
    report["mami"] = {
        "slide_axis_M": vec_out(axis),
        "mid_plane_mm": round(mid * 1000, 3),
        "approach_M": vec_out(approach),
        "approach_raw_M": vec_out(raw),
        "approach_snap_deg": round(float(np.degrees(np.arccos(np.clip(raw.dot(approach), -1, 1)))), 2),
        "pad_left": {
            "centre_mm": (pads["left"].centroid * 1000).round(3).tolist(),
            "area_mm2": round(pads["left"].area * 1e6, 1),
        },
        "pad_right": {
            "centre_mm": (pads["right"].centroid * 1000).round(3).tolist(),
            "area_mm2": round(pads["right"].area * 1e6, 1),
        },
        "aperture_cad_mm": round(aperture_cad * 1000, 3),
        "registration_rms_um": round(reg.best.rms * 1e6, 3),
        "registration_equivalent": [round(c.rms * 1e6, 3) for c in reg.equivalent],
        "registration_next_um": round(reg.others[0].rms * 1e6, 1) if reg.others else None,
        "mount_face": mount_face,
        "mount_face_distances_mm": {f: round(float(d) * 1000, 2) for f, d in zip(FACE_NAMES, dist, strict=True)},
        "camera_mount_bbox_mm": [(cam.min(0) * 1000).round(1).tolist(), (cam.max(0) * 1000).round(1).tolist()],
    }
    return {
        "parts": parts,
        "mesh": mesh,
        "axis": axis,
        "mid": mid,
        "s_left": s_left,
        "s_right": s_right,
        "aperture_cad": aperture_cad,
        "T_M_tcp": T_M_tcp,
        "tags": tags,
        "T_M_K": T_M_K,
        "T_cube_tcp": T_cube_tcp,
        "reg": reg,
        "mount_face": mount_face,
    }


# ----------------------------------------------------------------------------- outputs


def build_glbs(cmap: dict, cube: dict, mami: dict, report: dict) -> None:
    m = cmap["mami"]
    colors = {name: (p.color or "#aaaaaa") for name, p in mami["parts"].items()}
    tV, tF = decimate(*tessellate(cube["tile"].shape, 0.1, 0.3), 2500)
    sV, sF = decimate(*tessellate(cube["skel"].shape, 0.1, 0.3), 6000)

    # triangle budget: decimate the big parts proportionally, keep the small ones (tag inlays) exact
    names = [n for n in mami["parts"] if n not in m["ignore"] and n != m["back_cube"]["skeleton"]]
    small = {n for n in names if len(mami["mesh"][n][1]) < 1500}
    fixed = sum(len(mami["mesh"][n][1]) for n in small) + len(sF) + 5 * len(tF)
    big_total = sum(len(mami["mesh"][n][1]) for n in names if n not in small)
    scale = min(1.0, (GLB_TRIANGLE_BUDGET - fixed) / max(1, big_total))
    dec = {
        n: mami["mesh"][n] if n in small else decimate(*mami["mesh"][n], int(len(mami["mesh"][n][1]) * scale))
        for n in names
    }

    axis = mami["axis"]
    T_left = tf(t=axis * (mami["mid"] + mami["s_left"]))
    T_right = tf(t=axis * (mami["mid"] + mami["s_right"]))
    left, right = m["jaws"]["left"], m["jaws"]["right"]

    def parts(ns):
        return [GlbPart(n, *dec[n], colors[n]) for n in ns]

    def cube_parts(T_parent_K: np.ndarray, skip: set[str]) -> list[GlbPart]:
        out = [GlbPart("skeleton", _apply(T_parent_K @ inv(cube["T_skel_K"]), sV), sF, "#5a5a5a")]
        out += [
            GlbPart(f"tile_{f}", _apply(T_parent_K @ cube["faces"][f]["T_K_tile"], tV), tF, "#f4f2ec")
            for f in FACE_NAMES
            if f not in skip
        ]
        return out

    nodes = [
        GlbNode("body", np.eye(4), parts(m["body"] + [m["back_cube"]["mount"]])),
        GlbNode("jaw_left", T_left, parts([left["clamp"], left["tag_plate"], left["tag_inlay"], *left["also_moves"]])),
        GlbNode(
            "jaw_right", T_right, parts([right["clamp"], right["tag_plate"], right["tag_inlay"], *right["also_moves"]])
        ),
        GlbNode("pinion", np.eye(4), parts([m["mechanism"]["pinion"]])),
        GlbNode("back_cube", np.eye(4), cube_parts(mami["T_M_K"], {mami["mount_face"]})),
        GlbNode("frame_tcp", mami["T_M_tcp"]),
        GlbNode("frame_cube", mami["T_M_K"]),
        GlbNode("frame_tag_left", mami["tags"]["left"].T),
        GlbNode("frame_tag_right", mami["tags"]["right"].T),
    ]
    n_mami = write_glb(MODELS / "mami.glb", nodes)
    face_empties = [GlbNode(f"face_{f}", cube["faces"][f]["T_K_face"]) for f in FACE_NAMES]
    n_cube = write_glb(MODELS / "cube.glb", [GlbNode("cube", np.eye(4), cube_parts(np.eye(4), set())), *face_empties])
    report["glb"] = {"mami_triangles": n_mami, "cube_triangles": n_cube}


def build_renders(cmap: dict, cube: dict, mami: dict) -> None:
    m = cmap["mami"]
    sc = Scene()
    for name, p in mami["parts"].items():
        if name in m["ignore"]:
            continue
        V, F = decimate(*mami["mesh"][name], 6000)
        sc.meshes.append(
            Mesh(V, F, p.color or "#aaaaaa", 0.55 if name in ("handle", "frame", "camera-mount", "cube-mount") else 1.0)
        )
    T_M_K = mami["T_M_K"]
    tV, tF = decimate(*tessellate(cube["tile"].shape, 0.1, 0.3), 12000)
    for f in FACE_NAMES:
        if f != mami["mount_face"]:
            sc.meshes.append(Mesh(_apply(T_M_K @ cube["faces"][f]["T_K_tile"], tV), tF, "#f4f2ec", 0.85))
    a = mami["axis"]
    o = a * mami["mid"]
    sc.lines.append((o - a * 0.07, o + a * 0.07, (0, 122, 255)))
    sc.frames += [
        (np.eye(4), 0.03, "M"),
        (mami["T_M_tcp"], 0.025, "TCP"),
        (T_M_K, 0.03, "cube K"),
        (mami["tags"]["left"].T, 0.012, "tag 0"),
        (mami["tags"]["right"].T, 0.012, "tag 7"),
    ]
    sc.labels.append((o + a * 0.07, "slide axis"))
    for az, el, name in ((35, 25, "mami_iso"), (0, 0, "mami_side"), (90, 0, "mami_front"), (90, 80, "mami_top")):
        cv2.imwrite(
            str(IMG / f"{name}.png"),
            render(sc, az, el, title=f"MAMI ({name.split('_')[1]} view)   x red, y green, z blue"),
        )

    cs = Scene()
    sV, sF = decimate(*tessellate(cube["skel"].shape, 0.2, 0.4), 8000)
    cs.meshes.append(Mesh(_apply(inv(cube["T_skel_K"]), sV), sF, "#5a5a5a"))
    bV, bF = cube["example_black"]
    for f in FACE_NAMES:
        T = cube["faces"][f]["T_K_tile"]
        cs.meshes.append(Mesh(_apply(T, tV), tF, "#f4f2ec", 0.9))
        cs.meshes.append(Mesh(_apply(T, bV + [0.0, 0.0, -0.00025]), bF, "#111111"))
        Tf = cube["faces"][f]["T_K_face"]
        cs.frames.append((Tf, 0.012, ""))
        cs.labels.append((Tf[:3, 3] + Tf[:3, 2] * 0.012, f))
    cs.frames.append((np.eye(4), 0.035, "K"))
    for az, el, name in ((35, 25, "cube_iso"), (215, -25, "cube_iso_back")):
        cv2.imwrite(
            str(IMG / f"{name}.png"),
            render(
                cs, az, el, size=(900, 820), title=f"cube, example tag 10 on every face ({name.replace('cube_', '')})"
            ),
        )


def write_rig(cmap: dict, cube: dict, mami: dict, hashes: dict) -> dict:
    tags = mami["tags"]
    rig = {
        "generated_by": "tools/cad_import.py build",
        "status": "unconfirmed",
        "sources": hashes,
        "conventions": {
            "units": "m",
            "transforms": "T_A_B is the 4x4 pose of frame B in frame A (p_A = T_A_B p_B)",
            "tag_frame": "origin at tag centre, x right, y up, z out of the printed face (mami_lab.perception.tags)",
        },
        "mami": {
            "frame_M": "origin and axes of the Onshape part studio MAMI-parts",
            "T_M_tcp": mat_out(mami["T_M_tcp"]),
            "tcp": "midway between the finger-pad centres; x = slide axis toward the left jaw, z = approach",
            "slide_axis_M": vec_out(mami["axis"]),
            "mid_plane_offset": round(mami["mid"], 7) + 0.0,
            "aperture": {
                "definition": "distance between the finger pads along slide_axis_M",
                "at_cad": round(mami["aperture_cad"], 7),
                "closed": 0.0,
                "model": "symmetric: left pad at mid + a/2, right pad at mid - a/2",
                "pinion_pitch_radius": cmap["mami"]["mechanism"]["pinion_pitch_radius_m"],
                "pinion_angle": "theta = (a - a_closed) / (2 r), about +z_M",
            },
            "jaw_tags": {
                side: {
                    "family": tags[side].family,
                    "id": tags[side].tag_id,
                    "edge": round(tags[side].edge, 7),
                    "moves": ("+" if side == "left" else "-") + "a/2 along slide_axis_M",
                    "T_M_tag_at_cad": mat_out(tags[side].T),
                }
                for side in ("left", "right")
            },
            "back_cube": {
                "T_M_cube": mat_out(mami["T_M_K"]),
                "T_cube_tcp": mat_out(mami["T_cube_tcp"]),
                "mount_face": mami["mount_face"],
                "skeleton_symmetric_orientations": 1 + len(mami["reg"].equivalent),
            },
            "wrist_camera": {
                "mount_part": cmap["mami"]["wrist_camera_mount"],
                "T_M_camera": None,
                "note": "optics not in CAD; T_M_camera comes from the jaw-zero calibration",
            },
        },
        "cube": {
            "frame_K": "axes of the cube-skeleton STEP, origin at the skeleton centre",
            "edge": cmap["cube"]["edge_m"],
            "tag_family": cube["tag_family"],
            "tag_edge": round(cube["tag_edge"], 7),
            "tag_edge_nominal": 0.032,
            "faces": {f: {"T_K_face": mat_out(cube["faces"][f]["T_K_face"])} for f in FACE_NAMES},
            "face_rotation": "a tile seats at 0/90/180/270 deg about the face z axis; config/cubes.yaml stores it per tag",
            "T_tile_tag": mat_out(cube["T_tile_tag"]),
        },
    }
    path = CONFIG / "rig.yaml"
    old = yaml.safe_load(path.read_text()) if path.exists() else None
    if old and old.get("status") in ("confirmed", "changed-since-confirmation"):
        same = _changes({**old, "status": None}, {**rig, "status": None}) == []
        rig["status"] = "confirmed" if same else "changed-since-confirmation"
    header = "# GENERATED by tools/cad_import.py from assets/cad/ and config/cad_map.yaml. Do not edit by hand.\n"
    path.write_text(header + yaml.safe_dump(rig, sort_keys=False, default_flow_style=None, width=140))
    if old is None:
        print("rig.yaml: new")
    else:
        ch = _changes(old, rig)
        print("rig.yaml: no changes" if not ch else "rig.yaml changes:\n" + "\n".join(ch))
    return rig


def _flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(_flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def _changes(old, new) -> list[str]:
    a, b = _flat(old), _flat(new)
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if isinstance(va, float) and isinstance(vb, float):
            if abs(va - vb) > 1e-7:
                out.append(f"  {k}: {va} -> {vb}")
        elif va != vb:
            out.append(f"  {k}: {va} -> {vb}")
    return out


def write_report(cube: dict, mami: dict, report: dict, hashes: dict) -> None:
    r = report

    def mat(T):
        return "<br>".join("[" + ", ".join(f"{v:+.4f}" for v in row) + "]" for row in np.asarray(T)[:3, :3])

    def pos(T):
        return "(" + ", ".join(f"{v * 1000:+.2f}" for v in T[:3, 3]) + ") mm"

    eq = r["mami"]["registration_equivalent"]
    L = [
        "# CAD report",
        "",
        "Generated by `tools/cad_import.py build`. **Status: unconfirmed.** Nothing downstream uses",
        "`config/rig.yaml` until you confirm this report.",
        "",
        "Positions are in mm here (metres in `rig.yaml`). Renders: x red, y green, z blue; the blue line is the slide axis.",
        "",
        "## Sources",
        "",
        "| File | sha256 |",
        "|---|---|",
        *[f"| `{k}` | `{v[:16]}…` |" for k, v in hashes.items()],
        "",
        "## MAMI",
        "",
        "![iso](../assets/img/cad/mami_iso.png)",
        "",
        "| | |",
        "|---|---|",
        "| ![side](../assets/img/cad/mami_side.png) | ![front](../assets/img/cad/mami_front.png) |",
        "",
        "### Frames and geometry (frame M = the `MAMI-parts` part-studio origin)",
        "",
        "| Quantity | Rotation | Position / value | Derived from |",
        "|---|---|---|---|",
        f"| Slide axis | | {r['mami']['slide_axis_M']} | `rod` cylinder axis, pointing to the left jaw |",
        f"| Mid-plane | | x = {r['mami']['mid_plane_mm']} mm | centre of `frame` along the axis |",
        f"| Approach | | {r['mami']['approach_M']} | frame → clamps, snapped to the nearest M axis (raw {r['mami']['approach_raw_M']}, {r['mami']['approach_snap_deg']}° off) |",
        f"| Left pad centre | | {r['mami']['pad_left']['centre_mm']} mm, {r['mami']['pad_left']['area_mm2']} mm² | innermost plane of `clamp-left` facing the other jaw |",
        f"| Right pad centre | | {r['mami']['pad_right']['centre_mm']} mm, {r['mami']['pad_right']['area_mm2']} mm² | same, `clamp-right` |",
        f"| Aperture, CAD pose | | **{r['mami']['aperture_cad_mm']} mm** | pad to pad |",
        "| Aperture, closed | | 0 mm (pads meet at the mid-plane) | your description |",
        f"| **TCP** (proposal) | {mat(mami['T_M_tcp'])} | {pos(mami['T_M_tcp'])} | between the pad centres |",
        f"| Jaw tag 0 (left) | {mat(mami['tags']['left'].T)} | {pos(mami['tags']['left'].T)}, edge {mami['tags']['left'].edge * 1000:.3f} mm | inlay read back by the detector |",
        f"| Jaw tag 7 (right) | {mat(mami['tags']['right'].T)} | {pos(mami['tags']['right'].T)}, edge {mami['tags']['right'].edge * 1000:.3f} mm | same |",
        f"| **Back cube K** | {mat(mami['T_M_K'])} | {pos(mami['T_M_K'])} | skeleton registered onto `Body1`, RMS {r['mami']['registration_rms_um']} µm |",
        f"| **T_cube_tcp** | {mat(mami['T_cube_tcp'])} | {pos(mami['T_cube_tcp'])} | inv(T_M_cube) · T_M_tcp |",
        f"| Mount face | | {r['mami']['mount_face']} (in K) | face seat closest to `cube-mount`; distances {r['mami']['mount_face_distances_mm']} mm |",
        f"| Wrist camera mount | | bbox {r['mami']['camera_mount_bbox_mm']} mm | **approximate**: optics not in CAD; T_M_camera comes from the jaw-zero calibration |",
        "",
        "### Jaw tags read back from the CAD inlays",
        "",
        "Each inlay is rasterised as seen from outside the part and decoded by the runtime detector. "
        "That confirms the ID and the chirality, and puts the frame in the detector's own convention.",
        "",
        "| tag 0 (left) | tag 7 (right) |",
        "|---|---|",
        "| ![](../assets/img/cad/jaw_tag_left_readback.png) | ![](../assets/img/cad/jaw_tag_right_readback.png) |",
        "",
        "### Back-cube symmetry",
        "",
        f"The skeleton fits its placed copy in {1 + len(eq)} orientation(s) within 50 µm of the best ({r['mami']['registration_rms_um']} µm RMS)"
        + (f" (the extra ones at {eq} µm)" if eq else "")
        + f"; the next-best orientation is {r['mami']['registration_next_um']} µm off. "
        "The CAD therefore fixes where the cube sits, but the skeleton alone cannot say which physical tile is which CAD face.",
        "",
        "## Cube",
        "",
        "| | |",
        "|---|---|",
        "| ![](../assets/img/cad/cube_iso.png) | ![](../assets/img/cad/cube_iso_back.png) |",
        "",
        "| Quantity | Value | Derived from |",
        "|---|---|---|",
        f"| Skeleton | half-extent {r['cube']['skeleton_half_extent_mm']} mm, centre {r['cube']['skeleton_centre_in_step_mm']} mm in its STEP | outermost planes |",
        f"| Tile plate | {r['cube']['tile_plate_mm']} mm | outer face to back face of `MADOS-20C` |",
        f"| Tag plane offset | **{r['cube']['tag_offset_mm']} mm** from the centre | skeleton face + plate; matches your 44 mm cube |",
        f"| Tag edge (tag36h11) | **{r['cube']['example_tag_edge_mm']} mm** (nominal 32) | example tile `tag36h11_00010`, read back |",
        f"| Tag centre on the tile | {r['cube']['example_tag_centre_in_tile_mm']} mm | same |",
        "| Face frames | z = outward normal, y = +z (or +y on the z faces) at rotation 0 | convention; the mapping wizard finds each tag's 0/90/180/270° |",
        "",
        "![](../assets/img/cad/tile_tag_readback.png)",
        "",
        "## GLB models",
        "",
        f"- `frontend/public/models/mami.glb`: {r['glb']['mami_triangles']} triangles. Nodes `body`, `jaw_left`, `jaw_right` "
        "(origin on the slide axis at the pad, so the scene sets their offset along x to ±(a − a_cad)/2), "
        "`pinion` (rotates about z by (a − a_cad)/(2r)), `back_cube`, and empty frames "
        "`frame_tcp`, `frame_cube`, `frame_tag_left`, `frame_tag_right`.",
        f"- `frontend/public/models/cube.glb`: {r['glb']['cube_triangles']} triangles. Node `cube` and empty frames "
        "`face_+x` … `face_-z`. Tag textures follow once `config/cubes.yaml` exists (mapping wizard).",
        "- Coordinates stay in the source frames (metres, z up); the web scene converts once at its root.",
    ]
    (DOCS / "cad_report.md").write_text("\n".join(L) + "\n")


def cmd_build(args) -> None:
    map_path = CONFIG / "cad_map.yaml"
    if not map_path.exists():
        raise SystemExit("config/cad_map.yaml is missing: map the part roles first (run `tree`)")
    cmap = yaml.safe_load(map_path.read_text())
    IMG.mkdir(parents=True, exist_ok=True)
    ex = cmap["cube"]["example_tag"]
    used = [
        cmap["mami"]["source"],
        cmap["cube"]["skeleton"]["source"],
        cmap["cube"]["tile"]["source"],
        ex["black_stl"],
        ex["white_stl"],
    ]
    hashes = {u: sha256(CAD / u) for u in used}
    report: dict = {"cad_tags": yaml.safe_load((CONFIG / "cad_tags.yaml").read_text())["tags"]}
    print("cube ...", flush=True)
    cube = build_cube(cmap, report)
    print("mami ...", flush=True)
    mami = build_mami(cmap, cube, report)
    print("glb ...", flush=True)
    build_glbs(cmap, cube, mami, report)
    print("renders ...", flush=True)
    build_renders(cmap, cube, mami)
    write_rig(cmap, cube, mami, hashes)
    write_report(cube, mami, report, hashes)
    print(f"wrote config/rig.yaml, docs/cad_report.md, {MODELS.relative_to(ROOT)}/mami.glb and cube.glb")


def cmd_confirm(args) -> None:
    """Mark rig.yaml as confirmed after reviewing docs/cad_report.md (same as `mami-lab rig confirm`)."""
    from mami_lab.config.rig import confirm_rig

    print(confirm_rig(CONFIG / "rig.yaml"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tree", help="print the assembly tree of every STEP in assets/cad/")
    t.add_argument("files", nargs="*")
    t.set_defaults(func=cmd_tree)
    b = sub.add_parser("build", help="derive frames, write rig.yaml, GLBs and the report")
    b.set_defaults(func=cmd_build)
    c = sub.add_parser("confirm", help="mark rig.yaml confirmed after reviewing docs/cad_report.md")
    c.set_defaults(func=cmd_confirm)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
