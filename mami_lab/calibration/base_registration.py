"""Robot base registration in the world frame (robot-world / hand-eye).

A cube is fixed to the robot's gripper at an unknown offset X = T_flange_cube. The robot
visits N poses; forward kinematics gives F_i = T_base_flange_i and the POV camera gives
C_i = T_W_cube_i. Solve  T_W_base @ F_i @ X = C_i  for T_W_base and X.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from mami_lab.core.se3 import T_to_rotvec, inv, pose_distance, rotvec_to_T


@dataclass
class BaseRegistration:
    T_W_base: np.ndarray
    T_flange_cube: np.ndarray
    residual_mm: list[float]
    residual_deg: list[float]

    @property
    def rms_mm(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.residual_mm))))


def _closed_form(F: list[np.ndarray], C: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Start values (T_W_base, X). Between two poses the flange and the cube turn by the same angle, about axes that
    differ by X's rotation only: aligning the axes of all pairs gives R_X, then R_W_base, then both translations."""
    a, b = [], []
    for i in range(len(F)):
        for j in range(i + 1, len(F)):
            va = Rotation.from_matrix(F[i][:3, :3].T @ F[j][:3, :3]).as_rotvec()
            vb = Rotation.from_matrix(C[i][:3, :3].T @ C[j][:3, :3]).as_rotvec()
            if 0.1 < np.linalg.norm(va) < 2.9 and np.linalg.norm(vb) < 2.9:  # near half a turn the axis may flip
                a.append(va)
                b.append(vb)
    if len(a) < 2 or np.linalg.svd(np.array(a), compute_uv=False)[1] < 0.2:
        raise ValueError("the poses are too similar: turn the gripper in different directions")
    R_X = Rotation.align_vectors(np.array(a), np.array(b))[0].as_matrix()
    R_B = Rotation.from_matrix([c[:3, :3] @ R_X.T @ f[:3, :3].T for f, c in zip(F, C, strict=True)]).mean().as_matrix()
    A = np.vstack([np.hstack([np.eye(3), R_B @ f[:3, :3]]) for f in F])
    y = np.concatenate([c[:3, 3] - R_B @ f[:3, 3] for f, c in zip(F, C, strict=True)])
    t = np.linalg.lstsq(A, y, rcond=None)[0]
    B, X = np.eye(4), np.eye(4)
    B[:3, :3], B[:3, 3] = R_B, t[:3]
    X[:3, :3], X[:3, 3] = R_X, t[3:]
    return B, X


def register_base(F: list[np.ndarray], C: list[np.ndarray], T_W_base0: np.ndarray | None = None) -> BaseRegistration:
    if len(F) < 4:
        raise ValueError("need at least 4 robot poses")
    if T_W_base0 is None:
        T_W_base0, X0 = _closed_form(F, C)
    else:
        X0 = inv(F[0]) @ inv(T_W_base0) @ C[0]
    a = np.r_[T_to_rotvec(T_W_base0)[0], T_to_rotvec(T_W_base0)[1], T_to_rotvec(X0)[0], T_to_rotvec(X0)[1]]

    def fun(x):
        B, X = rotvec_to_T(x[:3], x[3:6]), rotvec_to_T(x[6:9], x[9:12])
        res = []
        for f, c in zip(F, C, strict=True):
            D = inv(c) @ B @ f @ X
            res += [*(D[:3, 3] * 1000), *np.degrees(T_to_rotvec(D)[0]) * 0.5]  # 1 mm ~ 2 deg
        return np.array(res)

    sol = least_squares(fun, a, method="lm")
    B, X = rotvec_to_T(sol.x[:3], sol.x[3:6]), rotvec_to_T(sol.x[6:9], sol.x[9:12])
    dmm, ddeg = [], []
    for f, c in zip(F, C, strict=True):
        dt, dr = pose_distance(B @ f @ X, c)
        dmm.append(round(dt * 1000, 3))
        ddeg.append(round(float(np.degrees(dr)), 3))
    return BaseRegistration(B, X, dmm, ddeg)
