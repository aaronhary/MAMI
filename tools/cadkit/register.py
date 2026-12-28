"""Rigid registration of a cube-like part onto its placed copy (24 symmetry candidates + ICP).

Residuals are exact point-to-surface distances (samples on the source, closest point on
the target mesh), so a perfect copy registers to ~0, and orientations that are equivalent
under the part's own symmetry show up as several candidates with the same residual.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def cube_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map the coordinate axes onto themselves."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs, strict=True)):
                R[i, p] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def axes_from_planes(normals: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Right-handed axes (columns): largest plane's normal, then the largest one perpendicular to it."""
    order = np.argsort(areas)[::-1]
    a1 = normals[order[0]]
    a2 = next(normals[i] for i in order if abs(normals[i].dot(a1)) < 0.02)
    a2 = a2 - a2.dot(a1) * a1
    a2 /= np.linalg.norm(a2)
    return np.stack([a1, a2, np.cross(a1, a2)], axis=1)


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """T (4x4) minimising |T P - Q|."""
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cq - R @ cp
    return T


def apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


def icp_to_surface(P: np.ndarray, target: trimesh.Trimesh, T0: np.ndarray, iters: int = 30) -> tuple[np.ndarray, float]:
    q = trimesh.proximity.ProximityQuery(target)
    T = T0.copy()
    for _ in range(iters):
        closest, d, _ = q.on_surface(apply(T, P))
        keep = d <= np.percentile(d, 98)
        T_new = kabsch(P[keep], closest[keep])
        step = np.abs(T_new - T).max()
        T = T_new
        if step < 1e-9:
            break
    _, d, _ = q.on_surface(apply(T, P))
    return T, float(np.sqrt(np.mean(d**2)))


@dataclass
class Candidate:
    T: np.ndarray
    rms: float


@dataclass
class Registration:
    best: Candidate
    equivalent: list[Candidate]  # other orientations within `tol` of the best: the part's own symmetry
    others: list[Candidate]


def register_symmetric(
    source: trimesh.Trimesh,
    target: trimesh.Trimesh,
    axes_src: np.ndarray,
    axes_dst: np.ndarray,
    n_samples: int = 1500,
    tol: float = 5e-5,
    refine_top: int = 6,
) -> Registration:
    P, _ = trimesh.sample.sample_surface_even(source, n_samples, seed=7)
    Q, _ = trimesh.sample.sample_surface_even(target, 20 * n_samples, seed=8)
    tree = cKDTree(Q)
    # stage 1: every axis-aligned orientation, cheap point-to-point ICP
    coarse = []
    for S in cube_rotations():
        T = np.eye(4)
        T[:3, :3] = axes_dst @ S @ axes_src.T
        T[:3, 3] = target.bounds.mean(0) - T[:3, :3] @ source.bounds.mean(0)
        for _ in range(15):
            d, idx = tree.query(apply(T, P))
            T = kabsch(P, Q[idx])
        coarse.append((float(np.sqrt(np.mean(tree.query(apply(T, P))[0] ** 2))), T))
    coarse.sort(key=lambda c: c[0])
    # stage 2: exact point-to-surface ICP on the most promising ones
    cands: list[Candidate] = []
    for _, T0 in coarse[:refine_top]:
        T, rms = icp_to_surface(P, target, T0)
        if any(np.linalg.norm(T[:3, :3] - c.T[:3, :3]) < 0.05 for c in cands):
            continue  # converged to an orientation we already have
        cands.append(Candidate(T, rms))
    cands.sort(key=lambda c: c.rms)
    best = cands[0]
    equivalent = [c for c in cands[1:] if c.rms - best.rms < tol]
    others = [c for c in cands[1:] if c.rms - best.rms >= tol]
    return Registration(best, equivalent, others)
