"""SE(3) helpers. Conventions (docs/frames.md):

* T_A_B is the 4x4 pose of frame B in frame A: p_A = T_A_B @ p_B.
* Quaternions are [x, y, z, w] (scipy order), unit norm, w >= 0 when canonicalised.
* A "pose7" is [x, y, z, qx, qy, qz, qw].
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def make_T(R: np.ndarray | None = None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Transform points (N,3) or a single point (3,)."""
    P = np.asarray(P, dtype=float)
    return P @ T[:3, :3].T + T[:3, 3]


def quat_canonical(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    return -q if q[3] < 0 else q


def _quat_xyzw(R) -> tuple[float, float, float, float]:
    """Unit quaternion of a rotation matrix (Shepperd), w >= 0. Plain floats: about 15 times faster than scipy, and
    poses are converted many times per control tick."""
    (a, b, c), (d, e, f), (g, h, i) = (map(float, r) for r in R)
    tr = a + e + i
    if tr > 0:
        s = 2.0 * (tr + 1.0) ** 0.5
        x, y, z, w = (h - f) / s, (c - g) / s, (d - b) / s, 0.25 * s
    elif a > e and a > i:
        s = 2.0 * (1.0 + a - e - i) ** 0.5
        x, y, z, w = 0.25 * s, (b + d) / s, (c + g) / s, (h - f) / s
    elif e > i:
        s = 2.0 * (1.0 + e - a - i) ** 0.5
        x, y, z, w = (b + d) / s, 0.25 * s, (f + h) / s, (c - g) / s
    else:
        s = 2.0 * (1.0 + i - a - e) ** 0.5
        x, y, z, w = (c + g) / s, (f + h) / s, 0.25 * s, (d - b) / s
    n = (x * x + y * y + z * z + w * w) ** 0.5
    if w < 0:
        n = -n
    return x / n, y / n, z / n, w / n


def T_to_pose7(T: np.ndarray) -> np.ndarray:
    return np.array([float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), *_quat_xyzw(T[:3, :3])])


def pose7_to_T(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return make_T(Rotation.from_quat(p[3:7]).as_matrix(), p[:3])


def rotvec_to_T(rvec, tvec) -> np.ndarray:
    return make_T(Rotation.from_rotvec(np.ravel(rvec)).as_matrix(), np.ravel(tvec))


def T_to_rotvec(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


def rot_angle(R: np.ndarray) -> float:
    """Angle of a rotation matrix (rad)."""
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def pose_distance(T1: np.ndarray, T2: np.ndarray) -> tuple[float, float]:
    """(translation distance m, rotation angle rad) between two poses."""
    D = inv(T1) @ T2
    return float(np.linalg.norm(D[:3, 3])), rot_angle(D[:3, :3])


def interpolate_pose(T0: np.ndarray, T1: np.ndarray, alpha: float) -> np.ndarray:
    """Lerp position, slerp orientation; alpha in [0, 1]."""
    rots = Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]]))
    R = Slerp([0.0, 1.0], rots)([alpha]).as_matrix()[0]
    return make_T(R, (1 - alpha) * T0[:3, 3] + alpha * T1[:3, 3])


def resample_poses(t_src: np.ndarray, poses7: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Resample pose7 rows at t_dst: lerp positions, slerp orientations. t_dst is clamped to t_src."""
    t_src = np.asarray(t_src, dtype=float)
    t_dst = np.clip(np.asarray(t_dst, dtype=float), t_src[0], t_src[-1])
    pos = np.stack([np.interp(t_dst, t_src, poses7[:, k]) for k in range(3)], axis=1)
    if len(t_src) == 1:
        quat = np.repeat(poses7[:1, 3:7], len(t_dst), axis=0)
    else:
        quat = Slerp(t_src, Rotation.from_quat(poses7[:, 3:7]))(t_dst).as_quat()
    quat = np.array([quat_canonical(q) for q in quat])
    return np.concatenate([pos, quat], axis=1)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """T_W_C of an OpenCV camera (z forward, x right, y down) at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.stack([x, y, z], axis=1), eye)
