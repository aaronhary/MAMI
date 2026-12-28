"""Deterministic offline renders for the CAD report: orthographic, painter's algorithm, Lambert.

No OpenGL; output is identical across runs. Engineering colours for frames: x red, y green, z blue.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Mesh:
    V: np.ndarray  # metres
    F: np.ndarray
    color: str = "#bbbbbb"
    alpha: float = 1.0


@dataclass
class Scene:
    meshes: list[Mesh] = field(default_factory=list)
    frames: list[tuple[np.ndarray, float, str]] = field(default_factory=list)  # (T, axis length m, label)
    lines: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = field(default_factory=list)
    labels: list[tuple[np.ndarray, str]] = field(default_factory=list)


def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    return np.array([int(c[i : i + 2], 16) for i in (4, 2, 0)], dtype=np.float64)  # BGR


def render(scene: Scene, azim: float, elev: float, size: tuple[int, int] = (1100, 820), title: str = "") -> np.ndarray:
    a, e = np.radians(azim), np.radians(elev)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # toward the viewer
    r = np.cross([0.0, 0.0, 1.0], d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    W, H = size
    pts = np.vstack([m.V for m in scene.meshes] + [T[:3, 3][None] for T, _, _ in scene.frames])
    xy = np.stack([pts @ r, pts @ u], axis=1)
    lo, hi = xy.min(0), xy.max(0)
    scale = 0.84 * min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
    ctr = (lo + hi) / 2

    def to_px(P):
        q = np.stack([P @ r, P @ u], axis=1)
        return np.stack([(q[:, 0] - ctr[0]) * scale + W / 2, H / 2 - (q[:, 1] - ctr[1]) * scale], axis=1)

    img = np.full((H, W, 3), 255, np.uint8)
    tris, depth, cols = [], [], []
    for m in scene.meshes:
        if len(m.F) == 0:
            continue
        P = m.V[m.F]  # (n, 3, 3)
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        nn = np.linalg.norm(n, axis=1)
        ok = nn > 0
        shade = 0.38 + 0.62 * np.abs((n[ok] / nn[ok, None]) @ d)
        base = _hex(m.color)
        c = base[None] * shade[:, None]
        if m.alpha < 1:
            c = c * m.alpha + 255 * (1 - m.alpha)
        tris.append(to_px(P[ok].reshape(-1, 3)).reshape(-1, 3, 2))
        depth.append(P[ok].mean(axis=1) @ d)
        cols.append(np.clip(c, 0, 255))
    if tris:
        T_ = np.concatenate(tris)
        D_ = np.concatenate(depth)
        C_ = np.concatenate(cols)
        for i in np.argsort(D_, kind="stable"):  # far to near
            cv2.fillConvexPoly(img, np.round(T_[i] * 16).astype(np.int32), C_[i].tolist(), cv2.LINE_AA, 4)

    for p0, p1, col in scene.lines:
        a0, a1 = to_px(np.stack([p0, p1]))
        cv2.line(img, tuple(np.round(a0).astype(int)), tuple(np.round(a1).astype(int)), col, 2, cv2.LINE_AA)
    axis_cols = [(40, 40, 220), (40, 170, 40), (220, 90, 30)]
    for T, length, label in scene.frames:
        o = T[:3, 3]
        po = to_px(o[None])[0]
        for k in range(3):
            pk = to_px((o + T[:3, k] * length)[None])[0]
            cv2.arrowedLine(
                img,
                tuple(np.round(po).astype(int)),
                tuple(np.round(pk).astype(int)),
                axis_cols[k],
                3,
                cv2.LINE_AA,
                tipLength=0.18,
            )
        if label:
            _text(img, label, po + [8, -8])
    for p, text in scene.labels:
        _text(img, text, to_px(p[None])[0])
    if title:
        _text(img, title, np.array([16.0, 30.0]), scale=0.8)
    return img


def _text(img, text, at, scale=0.55):
    x, y = int(at[0]), int(at[1])
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
