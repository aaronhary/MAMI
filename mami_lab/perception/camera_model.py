"""Camera intrinsics: OpenCV pinhole (k1 k2 p1 p2 k3) or fisheye (k1..k4).

Stored per stable camera ID in config/intrinsics/<id>.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from mami_lab.config import paths


@dataclass
class Intrinsics:
    model: str  # "pinhole" | "fisheye"
    K: np.ndarray  # 3x3
    dist: np.ndarray  # (5,) pinhole or (4,) fisheye
    size: tuple[int, int]  # (width, height) the calibration was made at
    rms: float | None = None
    approximate: bool = False  # a guess, not a calibration

    def scaled(self, width: int, height: int) -> Intrinsics:
        """Same camera at another resolution with the same aspect (UVC scaling)."""
        sx, sy = width / self.size[0], height / self.size[1]
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Intrinsics(self.model, K, self.dist.copy(), (width, height), self.rms, self.approximate)

    def zoomed(self, factor: float) -> Intrinsics:
        """Same camera with another focal length."""
        K = self.K.copy()
        K[0, 0] *= factor
        K[1, 1] *= factor
        return Intrinsics(self.model, K, self.dist.copy(), self.size, self.rms, self.approximate)

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.size[0] / 2 / self.K[0, 0])))

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> undistorted normalized image coordinates (N,2)."""
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        if self.model == "fisheye":
            out = cv2.fisheye.undistortPoints(pts, self.K, self.dist)
        else:
            out = cv2.undistortPoints(pts, self.K, self.dist)
        return out.reshape(-1, 2)

    def project(self, P_cam: np.ndarray) -> np.ndarray:
        """Points in the camera frame (N,3) -> pixels (N,2)."""
        P = np.asarray(P_cam, dtype=np.float64).reshape(-1, 1, 3)
        z = np.zeros(3)
        if self.model == "fisheye":
            out, _ = cv2.fisheye.projectPoints(P, z, z, self.K, self.dist)
        else:
            out, _ = cv2.projectPoints(P, z, z, self.K, self.dist)
        return out.reshape(-1, 2)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "size": list(self.size),
            "K": self.K.round(6).tolist(),
            "dist": self.dist.round(8).tolist(),
            "rms_px": None if self.rms is None else round(float(self.rms), 4),
            "approximate": self.approximate,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Intrinsics:
        return cls(
            d["model"],
            np.asarray(d["K"], float),
            np.asarray(d["dist"], float),
            tuple(d["size"]),
            d.get("rms_px"),
            d.get("approximate", False),
        )

    @classmethod
    def guess(cls, width: int, height: int, hfov_deg: float = 78.0) -> Intrinsics:
        """Uncalibrated placeholder from a horizontal field of view. Marked approximate."""
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
        return cls("pinhole", K, np.zeros(5), (width, height), None, True)


def _safe(camera_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", camera_id)


def intrinsics_path(camera_id: str) -> Path:
    return paths.intrinsics_dir() / f"{_safe(camera_id)}.yaml"


def load_intrinsics(camera_id: str) -> Intrinsics | None:
    p = intrinsics_path(camera_id)
    if not p.exists():
        return None
    return Intrinsics.from_dict(yaml.safe_load(p.read_text()))


def save_intrinsics(camera_id: str, intr: Intrinsics, extra: dict | None = None) -> Path:
    p = intrinsics_path(camera_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {"camera_id": camera_id, **intr.to_dict(), **(extra or {})}
    p.write_text(yaml.safe_dump(d, sort_keys=False, default_flow_style=None))
    return p
