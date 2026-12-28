"""ChArUco intrinsics calibration (pinhole or fisheye), plus a printable board."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mami_lab.perception.camera_model import Intrinsics


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 9
    squares_y: int = 6
    square: float = 0.030  # m, as printed (measure it!)
    marker: float = 0.022
    dictionary: int = cv2.aruco.DICT_5X5_100

    def board(self) -> cv2.aruco.CharucoBoard:
        d = cv2.aruco.getPredefinedDictionary(self.dictionary)
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square, self.marker, d)

    def image(self, px_per_m: float = 6000.0, margin_px: int = 60) -> np.ndarray:
        w = int(self.squares_x * self.square * px_per_m)
        h = int(self.squares_y * self.square * px_per_m)
        return self.board().generateImage((w + 2 * margin_px, h + 2 * margin_px), marginSize=margin_px)


class CharucoCollector:
    """Accumulates ChArUco corners over frames; rejects near-duplicate views."""

    def __init__(self, spec: BoardSpec, min_corners: int = 12):
        self.spec = spec
        self.board = spec.board()
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.min_corners = min_corners
        self.obj: list[np.ndarray] = []
        self.img: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None
        self._centres: list[np.ndarray] = []

    def detect(self, gray: np.ndarray):
        corners, ids, _, _ = self.detector.detectBoard(gray)
        return corners, ids

    def add(self, gray: np.ndarray, min_move_px: float = 25.0) -> int:
        """Returns the number of corners added (0 if rejected)."""
        self.size = (gray.shape[1], gray.shape[0])
        corners, ids = self.detect(gray)
        if ids is None or len(ids) < self.min_corners:
            return 0
        obj, img = self.board.matchImagePoints(corners, ids)
        c = img.reshape(-1, 2).mean(0)
        if any(np.linalg.norm(c - p) < min_move_px for p in self._centres):
            return 0
        self._centres.append(c)
        self.obj.append(obj.reshape(-1, 1, 3).astype(np.float64))
        self.img.append(img.reshape(-1, 1, 2).astype(np.float64))
        return len(ids)

    def calibrate(self, model: str = "pinhole") -> Intrinsics:
        if len(self.obj) < 8:
            raise ValueError(f"need at least 8 views, have {len(self.obj)}")
        assert self.size is not None
        if model == "fisheye":
            return self._fisheye()
        rms, K, D, _, _ = self._pinhole()
        return Intrinsics("pinhole", K, D.ravel()[:5], self.size, float(rms))

    def _pinhole(self):
        obj32 = [o.astype(np.float32) for o in self.obj]  # pinhole calibration wants float32
        img32 = [i.astype(np.float32) for i in self.img]
        return cv2.calibrateCamera(obj32, img32, self.size, None, None)

    def _fisheye(self) -> Intrinsics:
        """From a single start value OpenCV's fisheye fit aborts with an assertion or ends far off for about one set
        of good views in ten. Try several starts and keep the best fit."""
        w, h = self.size
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)

        def starts():
            yield None  # OpenCV's own
            yield self._pinhole()[1]
            for half_fov in (50, 65, 40, 80):
                f = w / 2 / np.radians(half_fov)
                yield np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

        best = None
        for K0 in starts():
            K, fl = (np.eye(3), flags) if K0 is None else (K0.copy(), flags | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS)
            try:
                rms, K, D, _, _ = cv2.fisheye.calibrate(self.obj, self.img, self.size, K, np.zeros((4, 1)), flags=fl, criteria=crit)  # fmt: skip
            except cv2.error:
                continue
            if np.isfinite(rms) and (best is None or rms < best[0]):
                best = (float(rms), K, D)
            if best is not None and best[0] < 0.5:
                break
        if best is None:
            raise ValueError("no lens model fits these views: redo it with the board tilted and near the corners too")
        return Intrinsics("fisheye", best[1], best[2].ravel(), self.size, best[0])
