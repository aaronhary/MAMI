"""AprilTag detection behind one interface, with a canonical corner order.

Canonical corner order (every detector is mapped to it):
    0 = top-left, 1 = top-right, 2 = bottom-right, 3 = bottom-left
of the *upright* tag as OpenCV's `generateImageMarker` renders it for the family.

Canonical tag frame (see docs/frames.md):
    origin at the tag centre, x to the tag's right, y to the tag's top, z out of the
    printed face toward the viewer (right-handed). With edge length L (the black-border
    edge the detector measures), the corners in the tag frame are
    TL (-L/2, +L/2, 0), TR (+L/2, +L/2, 0), BR (+L/2, -L/2, 0), BL (-L/2, -L/2, 0).

Because CAD tag frames are derived by running these same detectors on a rendering of
the CAD inlay (tools/cad_import.py), the convention is consistent end to end even if a
detector's native corner order or "upright" differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Protocol

import cv2
import numpy as np

# Black-border edge in cells, and total cells including the white border.
FAMILY_CELLS: dict[str, tuple[int, int]] = {
    "tag16h5": (6, 8),
    "tag25h9": (7, 9),
    "tag36h11": (8, 10),
}
_CV_DICT = {
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def detector_edge_from_overall(family: str, size_overall: float) -> float:
    """Edge length the detector measures (black border) from the overall printed size."""
    black, total = FAMILY_CELLS[family]
    return size_overall * black / total


def tag_object_points(edge: float) -> np.ndarray:
    """(4, 3) canonical corners in the tag frame."""
    h = edge / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


@dataclass(frozen=True)
class TagDetection:
    family: str
    tag_id: int
    corners: np.ndarray  # (4, 2) float64 pixels, canonical order
    hamming: int
    margin: float  # decision margin (pupil); NaN where the detector has none

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)


class TagDetector(Protocol):
    family: str

    def detect(self, gray: np.ndarray) -> list[TagDetection]: ...


def render_tag(family: str, tag_id: int, px_per_cell: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Upright tag image with white border, and its canonical corners (black-border corners)."""
    black, total = FAMILY_CELLS[family]
    d = cv2.aruco.getPredefinedDictionary(_CV_DICT[family])
    inner = cv2.aruco.generateImageMarker(d, tag_id, black * px_per_cell)
    border = (total - black) // 2 * px_per_cell
    img = cv2.copyMakeBorder(inner, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    # Corners on the outer edge of the black border, in pixel-centre convention.
    lo, hi = border - 0.5, border + black * px_per_cell - 0.5
    corners = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], dtype=np.float64)
    return img, corners


def _match_permutation(found: np.ndarray, truth: np.ndarray) -> tuple[int, ...]:
    """perm such that found[perm[k]] corresponds to truth[k]."""
    return tuple(int(np.argmin(np.linalg.norm(found - t, axis=1))) for t in truth)


class _Canonicalizer:
    """Learns, per detector and family, how its native corner order maps to canonical."""

    def __init__(self, detect_native, family: str):
        perms = set()
        for tag_id in (0, 1, 5):
            img, truth = render_tag(family, tag_id)
            img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            dets = [d for d in detect_native(img) if d[0] == tag_id]
            if len(dets) != 1:
                raise RuntimeError(f"detector cannot read a rendered {family} id {tag_id}")
            perms.add(_match_permutation(dets[0][1], truth + 40))
        if len(perms) != 1:
            raise RuntimeError(f"inconsistent corner order across ids for {family}: {perms}")
        self.perm = np.array(perms.pop())

    def __call__(self, corners: np.ndarray) -> np.ndarray:
        return corners[self.perm]


def _pupil_detector(**params):
    """pupil_apriltags.Detector, freed in the right order. Its own `__del__` frees the tag families first and then the
    detector, which still reads them: now and then that crashed the whole process when a camera got another role."""
    from pupil_apriltags import Detector

    class SafeDetector(Detector):
        def __del__(self):
            ptr, self.tag_detector_ptr = getattr(self, "tag_detector_ptr", None), None
            if ptr is None:
                return
            for free, what in [
                (self.libc.apriltag_detector_destroy, ptr),
                *((getattr(self.libc, f"{name}_destroy"), family) for name, family in self.tag_families.items()),
            ]:
                free.restype = None
                free(what)

    return SafeDetector(**params)


class PupilTagDetector:
    """pupil-apriltags (the AprilTag 3 C library)."""

    def __init__(
        self,
        family: str,
        *,
        ids: set[int] | None = None,
        quad_decimate: float = 2.0,
        decode_sharpening: float = 0.25,
        nthreads: int = 2,
        max_hamming: int = 0,
        min_margin: float = 20.0,
    ):
        self.family = family
        self.ids = ids
        self.max_hamming = max_hamming
        self.min_margin = min_margin
        self._det = _pupil_detector(
            families=family,
            nthreads=nthreads,
            quad_decimate=quad_decimate,
            refine_edges=True,
            decode_sharpening=decode_sharpening,
        )
        self._canon = _Canonicalizer(self._native, family)

    def _native(self, gray: np.ndarray):
        return [
            (r.tag_id, np.asarray(r.corners, dtype=np.float64), r.hamming, r.decision_margin)
            for r in self._det.detect(gray)
        ]

    def detect(self, gray: np.ndarray) -> list[TagDetection]:
        out = []
        for tag_id, corners, hamming, margin in self._native(gray):
            if hamming > self.max_hamming or margin < self.min_margin:
                continue
            if self.ids is not None and tag_id not in self.ids:
                continue
            out.append(TagDetection(self.family, int(tag_id), self._canon(corners), int(hamming), float(margin)))
        return out


class OpenCVTagDetector:
    """OpenCV aruco with the AprilTag dictionaries."""

    def __init__(self, family: str, *, ids: set[int] | None = None, subpix: bool = True):
        self.family = family
        self.ids = ids
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX if subpix else cv2.aruco.CORNER_REFINE_NONE
        self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(_CV_DICT[family]), params)
        self._canon = _Canonicalizer(self._native, family)

    def _native(self, gray: np.ndarray):
        corners, ids, _ = self._det.detectMarkers(gray)
        if ids is None:
            return []
        return [
            (int(i), c.reshape(4, 2).astype(np.float64), 0, float("nan"))
            for c, i in zip(corners, ids.ravel(), strict=True)
        ]

    def detect(self, gray: np.ndarray) -> list[TagDetection]:
        out = []
        for tag_id, corners, _h, _m in self._native(gray):
            if self.ids is not None and tag_id not in self.ids:
                continue
            out.append(TagDetection(self.family, tag_id, self._canon(corners), 0, float("nan")))
        return out


@cache
def default_detector(family: str, backend: str = "pupil") -> TagDetector:
    if backend == "pupil":
        return PupilTagDetector(family, quad_decimate=1.0)
    if backend == "opencv":
        return OpenCVTagDetector(family)
    raise ValueError(backend)
