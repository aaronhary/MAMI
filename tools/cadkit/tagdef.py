"""Define a tag frame from its CAD inlay by *reading* it with the runtime detector.

The inlay mesh is projected onto its plane, rasterised as seen from outside the part,
and passed through `mami_lab.perception.tags`. The detected canonical corners are mapped
back to 3D. This gives the tag centre, normal, in-plane orientation and edge length in
exactly the convention the live detector uses, and it checks the tag ID and chirality:
a tag seen from the wrong side does not decode.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mami_lab.perception.tags import PupilTagDetector


@dataclass
class TagFrame:
    family: str
    tag_id: int
    T: np.ndarray  # 4x4 pose of the tag frame in the mesh's frame
    edge: float  # measured black-border edge (m)
    corners: np.ndarray  # (4, 3) canonical corners in the mesh's frame
    image: np.ndarray  # the rasterised view (for the report)


def _basis(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.eye(3)[int(np.argmin(np.abs(z)))]
    u = a - a.dot(z) * z
    u /= np.linalg.norm(u)
    return u, np.cross(z, u)


def define_tag_frame(
    V: np.ndarray, F: np.ndarray, n_out: np.ndarray, family: str, tag_id: int, px_across: int = 800
) -> TagFrame:
    z = n_out / np.linalg.norm(n_out)
    u, v = _basis(z)
    c0 = V.mean(axis=0)
    h = float(((V - c0) @ z).max())  # the visible face is the outermost plane
    P = np.stack([(V - c0) @ u, (V - c0) @ v], axis=1)
    extent = float(np.ptp(P, axis=0).max())
    s = px_across / extent  # px per metre: the tag spans ~px_across pixels
    margin = int(0.35 * px_across)  # white quiet zone, wider than one cell for every family
    umin, vmax = P[:, 0].min(), P[:, 1].max()
    w = int(np.ceil((P[:, 0].max() - umin) * s)) + 2 * margin
    hgt = int(np.ceil((vmax - P[:, 1].min()) * s)) + 2 * margin
    img = np.full((hgt, w), 255, np.uint8)
    # viewed from outside: image x = +u, image y (down) = -v
    pix = np.stack([(P[:, 0] - umin) * s + margin, (vmax - P[:, 1]) * s + margin], axis=1)
    SHIFT = 4
    # one triangle at a time: fillPoly on a list uses even-odd filling, and the top and
    # bottom faces of the inlay overlap exactly, which would cancel out
    for t in F:
        cv2.fillConvexPoly(img, np.round(pix[t] * (1 << SHIFT)).astype(np.int32), 0, lineType=cv2.LINE_8, shift=SHIFT)

    det = PupilTagDetector(family, quad_decimate=1.0, min_margin=10.0)
    found = [d for d in det.detect(img)]
    if [d.tag_id for d in found] != [tag_id]:
        raise SystemExit(f"inlay should read as {family} id {tag_id}, detector found {[d.tag_id for d in found]}")
    cpx = found[0].corners
    pu = (cpx[:, 0] - margin) / s + umin
    pv = vmax - (cpx[:, 1] - margin) / s
    corners = c0 + np.outer(pu, u) + np.outer(pv, v) + h * z

    tl, tr, br, bl = corners
    x = (tr - tl) + (br - bl)
    y = (tl - bl) + (tr - br)
    x /= np.linalg.norm(x)
    zz = np.cross(x, y)
    zz /= np.linalg.norm(zz)
    if zz.dot(z) < 0.999:
        raise SystemExit(f"tag {tag_id}: detected frame normal disagrees with the face normal ({zz.dot(z):.4f})")
    y = np.cross(zz, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, zz], axis=1)
    T[:3, 3] = corners.mean(axis=0)
    edge = float(np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]))
    return TagFrame(family, tag_id, T, edge, corners, img)
