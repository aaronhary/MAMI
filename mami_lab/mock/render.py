"""Synthetic camera images of AprilTag geometry, so mock mode runs the real detector and estimators.

Planar quads (cube faces, tiles, clamp pads) are filled flat; tags are warped from rendered tag images with
the exact homography. Painter's algorithm per quad; back faces are culled. Pinhole without distortion
(mock cameras use exact, known intrinsics).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import cv2
import numpy as np

from mami_lab.core.se3 import apply
from mami_lab.perception.camera_model import Intrinsics
from mami_lab.perception.tags import FAMILY_CELLS, render_tag


@dataclass(frozen=True)
class Quad:
    """A planar rectangle in its object frame: centre/axes from T_obj_quad, half sizes (hx, hy)."""

    T_obj_quad: np.ndarray
    hx: float
    hy: float
    color: tuple[int, int, int] = (235, 235, 235)  # BGR
    tag: tuple[str, int, float] | None = None  # (family, id, detector edge): draw this tag centred on the quad
    two_sided: bool = False

    @cached_property
    def corners(self) -> np.ndarray:
        h, w = self.hy, self.hx
        return np.array([[-w, h, 0], [w, h, 0], [w, -h, 0], [-w, -h, 0]], dtype=float)


@lru_cache(maxsize=256)
def _tag_bgr(family: str, tag_id: int) -> tuple[np.ndarray, np.ndarray]:
    img, corners = render_tag(family, tag_id, px_per_cell=12)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), corners


def _fill(img: np.ndarray, px: np.ndarray, color) -> None:
    cv2.fillConvexPoly(img, np.round(px * 16).astype(np.int32), color, cv2.LINE_AA, 4)


def _warp_into(img: np.ndarray, src: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> None:
    H, W = img.shape[:2]
    x0, y0 = np.floor(dst_pts.min(0)).astype(int) - 2
    x1, y1 = np.ceil(dst_pts.max(0)).astype(int) + 2
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    M = cv2.getPerspectiveTransform(src_pts.astype(np.float32), (dst_pts - [x0, y0]).astype(np.float32))
    roi = img[y0:y1, x0:x1]
    cv2.warpPerspective(src, M, (x1 - x0, y1 - y0), dst=roi, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)


def render(intr: Intrinsics, T_C_objs: list[tuple[np.ndarray, list[Quad]]], background: np.ndarray) -> np.ndarray:
    img = background.copy()
    items = []
    for T_C_obj, quads in T_C_objs:
        for q in quads:
            T = T_C_obj @ q.T_obj_quad
            n, c = T[:3, 2], T[:3, 3]
            if c[2] <= 0.02:
                continue
            if not q.two_sided and n @ (-c) <= 0:
                continue  # back face
            items.append((float(np.linalg.norm(c)), T, q))
    items.sort(key=lambda it: -it[0])  # far to near
    K = intr.K
    for _, T, q in items:
        P = apply(T, q.corners)
        if np.any(P[:, 2] <= 0.02):
            continue
        px = (P[:, :2] / P[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        _fill(img, px, q.color)
        if q.tag is not None:
            family, tid, edge = q.tag
            src, src_c = _tag_bgr(family, tid)
            black, total = FAMILY_CELLS[family]
            h = edge / 2 * total / black  # include the white border
            Pt = apply(T, np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=float))
            pt = (Pt[:, :2] / Pt[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            sh, sw = src.shape[:2]
            src_pts = np.array([[-0.5, -0.5], [sw - 0.5, -0.5], [sw - 0.5, sh - 0.5], [-0.5, sh - 0.5]])
            _warp_into(img, src, src_pts, pt)
    return img


def render_board(img: np.ndarray, intr: Intrinsics, T_C_board: np.ndarray, board: np.ndarray, px_per_m: float) -> None:
    """Draw a printed board (its image, centred on the board frame: x right, y down) into img."""
    h, w = board.shape[:2]
    hx, hy = w / 2 / px_per_m, h / 2 / px_per_m
    P = apply(T_C_board, np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], dtype=float))
    if np.any(P[:, 2] <= 0.02):
        return
    px = (P[:, :2] / P[:, 2:3]) * [intr.K[0, 0], intr.K[1, 1]] + [intr.K[0, 2], intr.K[1, 2]]
    src = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])
    _warp_into(img, board, src, px)


class TableView:
    """A textured table (z = 0 in W) seen from a moving camera."""

    EDGE, PX_PER_M = 1.6, 400.0

    def __init__(self, intr: Intrinsics):
        w, h = intr.size
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        K = intr.K
        self.rays_C = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1).astype(
            np.float32
        )
        n = int(self.EDGE * self.PX_PER_M)
        tex = np.full((n, n, 3), (92, 104, 112), np.uint8)
        grain = np.random.default_rng(7).normal(0, 7, (n // 4, 8)).astype(np.float32)
        grain = cv2.resize(grain, (n, n), interpolation=cv2.INTER_LINEAR)[..., None]
        tex = np.clip(tex + grain, 0, 255).astype(np.uint8)
        for k in range(0, n, int(0.1 * self.PX_PER_M)):  # 10 cm grid
            cv2.line(tex, (k, 0), (k, n), (74, 84, 92), 1)
            cv2.line(tex, (0, k), (n, k), (74, 84, 92), 1)
        self.tex = tex

    def render(self, T_W_C: np.ndarray) -> np.ndarray:
        d = self.rays_C @ T_W_C[:3, :3].T.astype(np.float32)
        k = np.float32(T_W_C[2, 3] * self.PX_PER_M) / np.maximum(-d[..., 2], np.float32(1e-3))  # above: far away
        x0, y0 = ((T_W_C[:2, 3] + self.EDGE / 2) * self.PX_PER_M).astype(np.float32)
        mx, my = x0 + k * d[..., 0], y0 + k * d[..., 1]
        return cv2.remap(self.tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(58, 56, 54))


def table_background(w: int, h: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (52, 56, 60), np.uint8)
    noise = rng.normal(0, 4, (h // 8 + 1, w // 8 + 1)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    img = np.clip(base.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # a faint grid on the "table" for parallax cues
    for x in range(0, w, 64):
        cv2.line(img, (x, h // 2), (x, h), (64, 68, 72), 1)
    for y in range(h // 2, h, 48):
        cv2.line(img, (0, y), (w, y), (64, 68, 72), 1)
    return img


NOISE_BANK = 6


@lru_cache(maxsize=4)
def _noise_bank(h: int, w: int, c: int, sigma: float) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Precomputed luminance noise split into positive and negative uint8 parts (for saturating add/subtract)."""
    rng = np.random.default_rng(1234)
    pos, neg = [], []
    for _ in range(NOISE_BANK):
        n = np.rint(rng.normal(0, sigma, (h, w))).astype(np.int16)
        p = np.clip(n, 0, 255).astype(np.uint8)
        m = np.clip(-n, 0, 255).astype(np.uint8)
        pos.append(cv2.merge([p] * c) if c > 1 else p)
        neg.append(cv2.merge([m] * c) if c > 1 else m)
    return tuple(pos), tuple(neg)


def add_sensor_noise(img: np.ndarray, rng: np.random.Generator, sigma: float = 2.0) -> np.ndarray:
    """Per-pixel luminance noise, a fresh draw from a small precomputed bank each frame.

    Fresh normals cost ~18 ms per 1280x720 frame (1.6 cores for three 30 fps mock cameras); the bank plus
    OpenCV's saturating uint8 arithmetic costs ~1 ms and still gives frame-to-frame detector jitter.
    """
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    pos, neg = _noise_bank(h, w, c, float(sigma))
    k = int(rng.integers(NOISE_BANK))
    out = cv2.add(img, pos[k])
    return cv2.subtract(out, neg[k], dst=out)
