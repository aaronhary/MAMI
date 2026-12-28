"""Per-episode quality checks: tracked fraction and static jitter per MAMI (or joint samples and motion per arm),
dropped frames, duration."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mami_lab.perception.jaw import JAW_QUALITY
from mami_lab.perception.tracker import MAMI_NAMES
from mami_lab.robots.arm import JOINTS


@dataclass
class QAThresholds:
    min_tracked: float = 0.9
    max_static_jitter_mm: float = 1.5
    max_drop_frac: float = 0.02
    min_duration_s: float = 1.0
    min_joint_motion_deg: float = 2.0  # arms: below this nothing was demonstrated


@dataclass
class QAReport:
    duration_s: float
    tracked: dict[str, float]  # per MAMI; per arm: fraction of the episode with joint samples
    static_jitter_mm: dict[str, float | None]
    dropped: dict[str, dict]
    flags: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.flags

    def to_dict(self) -> dict:
        return {
            "duration_s": round(self.duration_s, 2),
            "tracked": self.tracked,
            "static_jitter_mm": self.static_jitter_mm,
            "dropped": self.dropped,
            "flags": self.flags,
            "ok": self.ok,
        }


def static_jitter_mm(
    t: np.ndarray, p: np.ndarray, ok: np.ndarray, speed_mm_s: float = 8.0, min_len_s: float = 0.5
) -> float | None:
    """Median over static segments of the position std (mm). A segment is static when the 0.25 s smoothed speed
    stays under `speed_mm_s` for at least `min_len_s`."""
    if ok.sum() < 10:
        return None
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
    k = max(1, int(0.25 / dt))
    pk = np.array([np.convolve(p[:, i], np.ones(k) / k, mode="same") for i in range(3)]).T
    v = np.linalg.norm(np.gradient(pk, dt, axis=0), axis=1) * 1000
    static = (v < speed_mm_s) & ok
    stds = []
    i = 0
    n = len(t)
    while i < n:
        if not static[i]:
            i += 1
            continue
        j = i
        while j < n and static[j]:
            j += 1
        if (j - i) * dt >= min_len_s:
            seg = p[i:j] - pk[i:j]  # remove the slow drift, keep the jitter
            stds.append(float(np.sqrt((seg**2).sum(axis=1).mean()) * 1000))
        i = j
    return round(float(np.median(stds)), 3) if stds else None


def run_qa(res: dict, recording_summary: dict, th: QAThresholds | None = None) -> QAReport:
    th = th or QAThresholds()
    grid = res["grid"]
    dur = float(grid[-1] - grid[0]) if len(grid) > 1 else 0.0
    tracked, jitter, flags = {}, {}, []
    for i, a in enumerate(res.get("arms") or ()):
        frac = float((res["tracking"][:, i] > 0.5).mean()) if len(grid) else 0.0
        tracked[a] = round(frac, 3)
        if frac < th.min_tracked:
            flags.append(f"{a}: joints read for {frac:.1%} < {th.min_tracked:.0%}")
        n = len(res.get("joints") or JOINTS)
        q = res["state"][:, i * n : (i + 1) * n]
        if len(q) and float(np.ptp(q, axis=0).max()) < th.min_joint_motion_deg:
            flags.append(f"{a}: the arm did not move")
    for i, m in enumerate(MAMI_NAMES if "arms" not in res else ()):
        ok = res["tracking"][:, i] > 0.5
        frac = float(ok.mean()) if len(ok) else 0.0
        tracked[m] = round(frac, 3)
        jitter[m] = static_jitter_mm(grid, res["state"][:, i * 8 : i * 8 + 3].astype(float), ok)
        if 0 < frac < th.min_tracked:
            flags.append(f"{m}: tracked {frac:.1%} < {th.min_tracked:.0%}")
        if (res.get("jaw_quality") or {}).get(m) == JAW_QUALITY["approx_intrinsics"]:
            flags.append(f"{m}: gripper opening not calibrated (run cal jaw)")
        if jitter[m] is not None and jitter[m] > th.max_static_jitter_mm:
            flags.append(f"{m}: static jitter {jitter[m]:.2f} mm > {th.max_static_jitter_mm} mm")
    if "arms" not in res and all(v == 0 for v in tracked.values()):
        flags.append("no MAMI tracked at all")
    dropped = {}
    for role, c in (recording_summary.get("cameras") or {}).items():
        n = c.get("frames", 0)
        lost = c.get("gap_frames", 0) + c.get("queue_drops", 0)
        frac = lost / max(1, n + lost)
        dropped[role] = {"frames": n, "lost": lost, "frac": round(frac, 4)}
        if frac > th.max_drop_frac:
            flags.append(f"{role}: {frac:.1%} frames dropped (max {th.max_drop_frac:.0%})")
    if dur < th.min_duration_s:
        flags.append(f"short episode ({dur:.1f} s)")
    return QAReport(dur, tracked, jitter, dropped, flags)
