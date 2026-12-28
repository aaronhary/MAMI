"""MAMI opening from the wrist camera.

Two ways. `JawSweep` (from `cal jaw`: open and close the gripper once) reads the opening straight from where the tags are
in the picture and needs no lens calibration. Without it, and with a calibrated lens, the tags are fitted in 3D:

The jaws move symmetrically along one axis, so the opening is a single number. With the
camera mount pose T_C_M known (jaw-zero calibration), the aperture is fitted to all visible
jaw-tag corners at once (1-DoF). Without it, a 7-DoF fit (T_C_M and aperture) is used.
The residual of the 1-DoF fit, compared with a free 7-DoF fit, flags a shifted camera mount.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from mami_lab.config.rig import MamiGeometry
from mami_lab.core.se3 import T_to_rotvec, apply, inv, rotvec_to_T
from mami_lab.perception.camera_model import Intrinsics
from mami_lab.perception.cube import solve_pnp
from mami_lab.perception.tags import TagDetection, tag_object_points

APERTURE_MIN = -0.003  # allow a little negative for noise around "closed"
APERTURE_MAX = 0.12


@dataclass
class JawResult:
    aperture: float  # m, pad to pad
    rms_px: float
    n_tags: int
    jaw_pos: tuple[float, float]  # (s_left, s_right) along the slide axis, m
    T_C_M: np.ndarray | None = None  # set by the 7-DoF fit
    mount_shift_px: float | None = None  # 1-DoF rms minus free-fit rms
    quality: str = "ok"  # see JAW_QUALITY


# How far a jaw measurement can be trusted. Codes go into the recorded rows (column "q").
#   ok                 calibrated by a sweep of the jaws, or calibrated wrist intrinsics and camera mount
#   no_mount           calibrated intrinsics, camera pose fitted freely each frame (needs both tags; less robust)
#   approx_intrinsics  neither the jaws nor the lens are calibrated: there is no aperture
#   bad_fit            reprojection error or aperture implausible: rejected, never used
JAW_QUALITY = {"ok": 0, "no_mount": 1, "approx_intrinsics": 2, "bad_fit": 3}


@dataclass
class JawGate:
    max_rms_px: float = 3.0
    min_aperture: float = -0.005  # m, pads may read slightly negative when squeezed
    max_aperture: float = 0.12  # m, generous: the real maximum is not measured yet


def grade_jaw(r: JawResult, intrinsics_approx: bool, mount_calibrated: bool, gate: JawGate | None = None) -> str:
    g = gate or JawGate()
    if not np.isfinite(r.aperture) or r.rms_px > g.max_rms_px or not g.min_aperture <= r.aperture <= g.max_aperture:
        return "bad_fit"
    if intrinsics_approx:
        return "approx_intrinsics"
    if not mount_calibrated:
        return "no_mount"
    return "ok"


class JawModel:
    def __init__(self, geom: MamiGeometry):
        self.g = geom
        self.tag_ids = {jt.tag_id: side for side, jt in geom.jaw_tags.items()}
        self.family = next(iter(geom.jaw_tags.values())).family

    def corners_M(self, side: str, aperture: float) -> np.ndarray:
        jt = self.g.jaw_tags[side]
        return apply(self.g.T_M_tag(side, aperture), tag_object_points(jt.edge))

    def split(self, dets: list[TagDetection]) -> list[tuple[str, np.ndarray]]:
        return [
            (self.tag_ids[d.tag_id], d.corners) for d in dets if d.family == self.family and d.tag_id in self.tag_ids
        ]

    def jaw_positions(self, aperture: float) -> tuple[float, float]:
        return (self.g.mid + aperture / 2, self.g.mid - aperture / 2)

    def _residual(self, T_C_M: np.ndarray, aperture: float, obs, intr: Intrinsics) -> np.ndarray:
        res = []
        for side, px in obs:
            res.append((intr.project(apply(T_C_M, self.corners_M(side, aperture))) - px).ravel())
        return np.concatenate(res)

    def fit_aperture(self, dets: list[TagDetection], intr: Intrinsics, T_C_M: np.ndarray) -> JawResult | None:
        """1-DoF fit with a known camera mount pose."""
        obs = self.split(dets)
        if not obs:
            return None
        f = lambda a: float(np.sum(self._residual(T_C_M, a, obs, intr) ** 2))  # noqa: E731
        r = minimize_scalar(f, bounds=(APERTURE_MIN, APERTURE_MAX), method="bounded", options={"xatol": 1e-6})
        a = float(r.x)
        rms = float(np.sqrt(f(a) / (4 * len(obs))))
        return JawResult(a, rms, len(obs), self.jaw_positions(a))

    def fit_free(
        self,
        dets: list[TagDetection],
        intr: Intrinsics,
        T_C_M_guess: np.ndarray | None = None,
        a_guess: float | None = None,
    ) -> JawResult | None:
        """7-DoF fit (mount pose and aperture). Needs both tags to be well conditioned."""
        obs = self.split(dets)
        if not obs:
            return None
        a0 = self.g.aperture_cad if a_guess is None else a_guess
        if T_C_M_guess is None:
            obj = np.vstack([self.corners_M(s, a0) for s, _ in obs])
            img = np.vstack([px for _, px in obs])
            T_C_M_guess, _, _ = solve_pnp(obj, img, intr, None, n_planes=len(obs))
        rv, tv = T_to_rotvec(T_C_M_guess)
        x0 = np.concatenate([rv, tv, [a0]])

        def fun(x):
            return self._residual(rotvec_to_T(x[:3], x[3:6]), x[6], obs, intr)

        lo = np.r_[[-np.inf] * 6, APERTURE_MIN]
        hi = np.r_[[np.inf] * 6, APERTURE_MAX]
        r = least_squares(fun, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method="trf", x_scale="jac")
        T = rotvec_to_T(r.x[:3], r.x[3:6])
        a = float(r.x[6])
        rms = float(np.sqrt(np.mean(r.fun**2) * 2))
        return JawResult(a, rms, len(obs), self.jaw_positions(a), T_C_M=T)

    def calibrate_mount(
        self, frames: list[list[TagDetection]], intr: Intrinsics, aperture: float
    ) -> tuple[np.ndarray, float]:
        """T_C_M from frames at a known aperture (jaw-zero: closed). Joint PnP over all frames."""
        obj, img = [], []
        for dets in frames:
            for side, px in self.split(dets):
                obj.append(self.corners_M(side, aperture))
                img.append(px)
        if not obj:
            raise ValueError("no jaw tags seen")
        T, rms, _ = solve_pnp(np.vstack(obj), np.vstack(img), intr, None, n_planes=2)
        return T, rms


@dataclass
class JawSweep:
    """The opening from the distance between the two jaw tags in the picture.

    The camera sits fixed on the MAMI and the jaws slide apart symmetrically, so that distance grows evenly with the
    opening, and each tag stays on its own line. `paths` holds these lines (tag id -> 3x2, quadratic in the distance):
    one visible tag is enough, and a misread one is noticed. All lengths are shares of the picture's width."""

    closed: float
    open: float
    aperture_open: float  # m
    paths: dict[int, np.ndarray]
    MAX_OFF = 0.02  # how far a tag may be off its line

    @classmethod
    def fit(cls, samples: list[dict[int, np.ndarray]], aperture_open: float) -> JawSweep:
        """`samples`: centres of both tags while the gripper opens and closes fully."""
        a, b = sorted(samples[0])
        P = {k: np.array([s[k] for s in samples], float) for k in (a, b)}
        d = np.linalg.norm(P[a] - P[b], axis=1)
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(d, 5), axis=1) if len(d) >= 5 else d
        lo, hi = float(smooth.min()), float(smooth.max())
        # "fully closed" and "fully open" must be reached every time: end a little before the stops
        m = 0.02 * (hi - lo)
        X = np.stack([np.ones_like(d), d, d * d], axis=1)
        paths = {}
        for k, p in P.items():
            w = np.ones(len(d))
            for _ in range(4):  # a misread tag has no say
                c = np.linalg.lstsq(X * w[:, None], p * w[:, None], rcond=None)[0]
                w = 1 / (1 + (np.linalg.norm(X @ c - p, axis=1) / 0.005) ** 2)
            paths[k] = c
        return cls(lo + m, hi - m, aperture_open, paths)

    def _at(self, tag: int, d: np.ndarray) -> np.ndarray:
        d = np.atleast_1d(d)
        return np.stack([np.ones_like(d), d, d * d], axis=1) @ self.paths[tag]

    def __call__(self, dets: list[TagDetection], width: int, mid: float = 0.0) -> JawResult | None:
        P = {d.tag_id: d.corners.mean(axis=0) / width for d in dets if d.tag_id in self.paths}
        if not P:
            return None
        ids, dist, off = list(P), None, np.inf
        if len(P) == 2:
            dist = float(np.linalg.norm(P[ids[0]] - P[ids[1]]))
            off = max(float(np.linalg.norm(self._at(k, dist)[0] - P[k])) for k in ids)
        if off > self.MAX_OFF:  # one tag only, or one of them is misread
            margin = 0.1 * (self.open - self.closed)
            grid = np.linspace(self.closed - margin, self.open + margin, 400)
            errs = {k: np.linalg.norm(self._at(k, grid) - P[k], axis=1) for k in ids}
            k = min(ids, key=lambda k: errs[k].min())
            ids, dist, off = [k], float(grid[errs[k].argmin()]), float(errs[k].min())
        a = float(np.clip((dist - self.closed) / (self.open - self.closed), 0.0, 1.0)) * self.aperture_open
        quality = "ok" if off <= self.MAX_OFF else "bad_fit"
        return JawResult(a, off * width, len(ids), (mid + a / 2, mid - a / 2), quality=quality)

    def to_dict(self) -> dict:
        return {
            "closed": round(self.closed, 5),
            "open": round(self.open, 5),
            "aperture_open_m": self.aperture_open,
            "paths": {int(k): np.round(v, 6).tolist() for k, v in self.paths.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> JawSweep:
        paths = {int(k): np.asarray(v, float) for k, v in d["paths"].items()}
        return cls(float(d["closed"]), float(d["open"]), float(d["aperture_open_m"]), paths)


class JawEstimator:
    """Live estimator for one MAMI's wrist camera."""

    def __init__(
        self,
        model: JawModel,
        T_C_M: np.ndarray | None = None,
        shift_warn_px: float = 1.5,
        sweep: JawSweep | None = None,
    ):
        self.model = model
        self.sweep = sweep
        self.T_C_M = T_C_M
        self.shift_warn_px = shift_warn_px
        self._free_guess: np.ndarray | None = None

    def measure(self, dets: list[TagDetection], intr: Intrinsics) -> JawResult | None:
        """The opening and how far it can be trusted."""
        if self.sweep is not None:
            return self.sweep(dets, intr.size[0], self.model.g.mid)
        if intr.approximate:  # a 3D fit through a guessed wide-angle lens gives nonsense: only say that tags are there
            n = len(self.model.split(dets))
            return JawResult(np.nan, np.nan, n, (np.nan, np.nan), quality="approx_intrinsics") if n else None
        r = self(dets, intr)
        if r is not None:
            r.quality = grade_jaw(r, False, self.T_C_M is not None)
        return r

    def __call__(self, dets: list[TagDetection], intr: Intrinsics) -> JawResult | None:
        if self.T_C_M is None:
            r = self.model.fit_free(dets, intr, self._free_guess)
            if r is not None and r.n_tags == 2:
                self._free_guess = r.T_C_M
            return r
        r = self.model.fit_aperture(dets, intr, self.T_C_M)
        if r is not None and r.n_tags == 2:
            free = self.model.fit_free(dets, intr, self.T_C_M, r.aperture)
            if free is not None:
                r.mount_shift_px = max(0.0, r.rms_px - free.rms_px)
        return r

    def camera_in_M(self) -> np.ndarray | None:
        return None if self.T_C_M is None else inv(self.T_C_M)
