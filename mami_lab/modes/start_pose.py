"""The MAMI's start pose: it stands on the table on the front of its handle's bottom and on the bottoms of both clamps,
fingers pointing the way its arm faces (parallel to the arm's base). ENGAGE shows it; frontend/src/scene/rest.ts draws
the same pose.

An arm whose base was never measured (`cal base`) stands at an assumed place in W, and W's axes come from the world
cube, not from the arm: moving the MAMI forward can move such an arm sideways. Laid in the start pose at ENGAGE, the
MAMI tells which way the arm faces. `alignment` turns W about z and shifts it so that the MAMI lies exactly in the start
pose beside its arm; lead mode and the 3D scene then use the MAMI's pose in that frame.

Measured on mami.glb (frame M: fingers +z, handle -y, jaws along x): tilted 42.5 deg about x, the handle's bottom front
edge and both clamp bottoms share one plane, 58.3 mm from the M origin.
"""

from __future__ import annotations

import math

import numpy as np

TILT = math.radians(42.5)
LIFT = 0.0583  # M origin above the table
BESIDE = {"away": 0.26, "user": 0.45}  # from the base toward the operator, as in rest.ts
FLAT_DEG = 15.0  # lying like that: its up within this of W's z
UP_M = np.array([0.0, math.cos(TILT), -math.sin(TILT)])
FWD_M = np.array([0.0, math.sin(TILT), math.cos(TILT)])
Z = np.array([0.0, 0.0, 1.0])


def _level(v: np.ndarray) -> np.ndarray | None:
    v = np.array([v[0], v[1], 0.0])
    n = float(np.linalg.norm(v))
    return None if n < 1e-6 else v / n


def rest_pose(T_W_B: np.ndarray, facing: str | None) -> np.ndarray:
    """T_W_M of the start pose beside the arm with base T_W_B (the table at the base's height)."""
    f = _level(T_W_B[:3, 0])
    if f is None:
        f = np.array([1.0, 0.0, 0.0])
    left = np.cross(Z, f)
    s, c = math.sin(TILT), math.cos(TILT)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = left, s * f + c * Z, c * f - s * Z
    side = BESIDE["user"] if facing == "user" else -BESIDE["away"]
    T[:3, 3] = T_W_B[:3, 3] + side * f + LIFT * Z
    return T


def tilt_deg(T_W_M: np.ndarray) -> float:
    """How far the MAMI is from lying in the start pose, about a level axis (its heading not counted)."""
    up = T_W_M[:3, :3] @ UP_M
    return math.degrees(math.acos(max(-1.0, min(1.0, float(up @ Z)))))


def alignment(T_W_tcp: np.ndarray, T_M_tcp: np.ndarray, T_W_B: np.ndarray, facing: str | None) -> np.ndarray | None:
    """T_A_W: W turned about z and shifted so that the MAMI, lying on the table, lies in the start pose beside the
    arm. None when it does not lie like that (then its heading says nothing about the arm's)."""
    T_W_M = T_W_tcp @ np.linalg.inv(T_M_tcp)
    if tilt_deg(T_W_M) > FLAT_DEG:
        return None
    f_m = _level(T_W_M[:3, :3] @ FWD_M)
    f_b = _level(T_W_B[:3, 0])
    if f_m is None or f_b is None:
        return None
    a = math.atan2(f_b[1], f_b[0]) - math.atan2(f_m[1], f_m[0])
    A = np.eye(4)
    A[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    A[:3, 3] = rest_pose(T_W_B, facing)[:3, 3] - A[:3, :3] @ T_W_M[:3, 3]
    return A
