"""Cube pose: one PnP over the corners of every visible tag of a cube (never averaged per tag).

Pixels are undistorted to normalized coordinates first, so pinhole and fisheye cameras
share the solver. The reprojection error is reported in pixels through the full model.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mami_lab.config.rig import CubeModel
from mami_lab.core.se3 import T_to_rotvec, apply, rotvec_to_T
from mami_lab.perception.camera_model import Intrinsics
from mami_lab.perception.tags import TagDetection, tag_object_points


@dataclass
class PoseResult:
    T_C_obj: np.ndarray  # pose of the object frame in the camera frame
    rms_px: float
    n_tags: int
    tag_ids: tuple[int, ...]
    ambiguous: bool = False  # single planar tag whose two IPPE solutions are close in error


MAX_RMS_SHARE = 0.03  # of a tag's edge: 1 mm on the cube


def tag_size_px(corners: np.ndarray) -> float:
    """Longest edge of the tags in the picture. `corners`: (4 n, 2)."""
    c = np.asarray(corners, float).reshape(-1, 4, 2)
    return float(np.linalg.norm(c - np.roll(c, 1, axis=1), axis=2).max())


def max_rms(corners: np.ndarray, floor_px: float) -> float:
    """The reprojection error still accepted. What is a millimetre off on the cube (tiles with play, a lens that is
    only roughly known) is more pixels off the closer the cube is, so it grows with the size of the tags."""
    return max(floor_px, MAX_RMS_SHARE * tag_size_px(corners))


def correspondences(model: CubeModel, dets: list[TagDetection]) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    obj, img, ids = [], [], []
    corners_tag = tag_object_points(model.edge)
    for d in dets:
        T = model.T_K_tag.get(d.tag_id)
        if T is None or d.family != model.family:
            continue
        obj.append(apply(T, corners_tag))
        img.append(d.corners)
        ids.append(d.tag_id)
    if not obj:
        return np.zeros((0, 3)), np.zeros((0, 2)), ()
    return np.vstack(obj), np.vstack(img), tuple(ids)


def solve_pnp(
    obj: np.ndarray,
    img_px: np.ndarray,
    intr: Intrinsics,
    T_guess: np.ndarray | None = None,
    n_planes: int = 1,
) -> tuple[np.ndarray, float, bool]:
    """Pose of the object in the camera frame. Returns (T, rms_px, ambiguous)."""
    norm = intr.normalize(img_px).astype(np.float64)
    I3, z = np.eye(3), np.zeros(4)
    ambiguous = False
    if T_guess is not None:
        rv, tv = T_to_rotvec(T_guess)
        ok, rv, tv = cv2.solvePnP(obj, norm, I3, z, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            T_guess = None
    if T_guess is None:
        if n_planes == 1 and len(obj) == 4:
            n, rvs, tvs, errs = cv2.solvePnPGeneric(obj, norm, I3, z, flags=cv2.SOLVEPNP_IPPE)
            errs = np.ravel(errs)
            k = int(np.argmin(errs))
            rv, tv = rvs[k], tvs[k]
            if n > 1:
                ambiguous = float(np.max(errs)) < 1.5 * float(np.min(errs)) + 1e-12
        else:
            ok, rv, tv = cv2.solvePnP(obj, norm, I3, z, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                raise ValueError("PnP failed")
    rv, tv = cv2.solvePnPRefineLM(obj, norm, I3, z, rv, tv)
    T = rotvec_to_T(rv, tv)
    reproj = intr.project(apply(T, obj))
    rms = float(np.sqrt(np.mean(np.sum((reproj - img_px) ** 2, axis=1))))
    return T, rms, ambiguous


class CubePoseEstimator:
    """Pose of one cube per frame, warm-started from the previous solution."""

    def __init__(self, model: CubeModel, max_rms_px: float = 2.5, min_tags: int = 1):
        self.model = model
        self.max_rms_px = max_rms_px
        self.min_tags = min_tags
        self._last: np.ndarray | None = None

    def reset(self) -> None:
        self._last = None

    def __call__(self, dets: list[TagDetection], intr: Intrinsics) -> PoseResult | None:
        obj, img, ids = correspondences(self.model, dets)
        if len(ids) < self.min_tags:
            return None
        n_planes = len({self.model.placement.get(i, (str(i), 0))[0] for i in ids})
        limit = max_rms(img, self.max_rms_px)
        best = None
        for guess in [self._last, None] if self._last is not None else [None]:
            try:
                T, rms, amb = solve_pnp(obj, img, intr, guess, n_planes)
            except (ValueError, cv2.error):
                continue
            if T[2, 3] <= 0:
                continue  # behind the camera
            if best is None or rms < best[1] - 1e-9:
                best = (T, rms, amb)
            if rms <= limit:
                break
        if best is None or best[1] > limit:
            self._last = None
            return None
        self._last = best[0]
        return PoseResult(best[0], best[1], len(ids), ids, best[2] and len(ids) == 1)
