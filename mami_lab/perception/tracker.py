"""World-frame tracking of MAMIs and cubes.

T_W_tcp = T_W_C . T_C_cube . T_cube_tcp, with T_W_C = inv(T_C_world . T_K_W). The main camera ("pov") needs the world
cube in the same frame: moved by hand, without it, it gives no world poses (state "lost"), never a guess.
`pov_static: true` (tripod) allows reusing its last T_C_W.

More overview cameras ("pov_2", "pov_3", ...) stand still on tripods: each finds its place in W once it sees the world
cube, and keeps it while the world cube is out of its view. All of them track every cube. A cube follows one camera at
a time; when that one has not seen it for `handoff_ms`, the next camera that sees it takes over. So a hand in front of
one camera does not interrupt the tracking, and two cameras that disagree by a millimetre or two do not make it jitter.

States: tracked (pose updated within stale_ms), stale (older, up to lost_ms; the last pose is shown, never
extrapolated), lost.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from mami_lab.config import paths
from mami_lab.core.filters import OneEuro, PoseFilter
from mami_lab.core.se3 import T_to_pose7, inv, make_T, rot_angle
from mami_lab.core.sync import now_ns
from mami_lab.perception.cube import PoseResult, tag_size_px
from mami_lab.perception.jaw import JAW_QUALITY
from mami_lab.perception.pipeline import Observation

MAMI_NAMES = ("left", "right")
POSE_KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw")


def _pose_cols(prefix: str, T: np.ndarray) -> dict[str, float]:
    return {prefix + k: float(v) for k, v in zip(POSE_KEYS, T_to_pose7(T), strict=True)}


FLIP_M, FLIP_DEG = 0.05, 10.0  # an ambiguous world fit farther than this from the camera's last place is its mirror


def _near(T_C_W: np.ndarray, last: np.ndarray | None) -> bool:
    """A one-tag world fit can be the mirror solution, which turns every pose in W. With no last place to compare
    with it is refused as well: the first place comes from a fit that is not ambiguous."""
    if last is None:
        return False
    d = inv(T_C_W) @ last
    return float(np.linalg.norm(d[:3, 3])) < FLIP_M and math.degrees(rot_angle(d[:3, :3])) < FLIP_DEG


@dataclass
class TrackingParams:
    stale_ms: float = 100.0
    lost_ms: float = 1500.0  # poses arrive 200 ms old, at times 600, while tracking is fine
    pos_min_cutoff: float = 1.5
    pos_beta: float = 4.0
    rot_min_cutoff: float = 1.5
    rot_beta: float = 0.3
    jaw_min_cutoff: float = 5.0  # Hz: the opening is read to 0.1 mm, so hardly any smoothing is needed
    jaw_beta: float = 40.0  # per m/s: none when the gripper moves
    pov_static: bool = False
    world_cube: str = "world"
    handoff_ms: float = 70.0  # a cube's camera has not seen it for this long: another camera may take it over
    switch_ratio: float = 1.5  # another camera sees the cube this much better ...
    switch_ms: float = 250.0  # ... for this long: it takes the cube over, though the first one still sees it
    blend_ms: float = 400.0  # after a handover the cameras' difference fades out over this time instead of jumping

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class WorldDef:
    """W relative to the world cube frame K: T_K_W. Default: W = K (unconfirmed)."""

    cube: str = "world"
    T_K_W: np.ndarray = field(default_factory=lambda: np.eye(4))
    confirmed: bool = False

    @staticmethod
    def path() -> Path:
        return paths.config_dir() / "world.yaml"

    @classmethod
    def load(cls) -> WorldDef:
        p = cls.path()
        if not p.exists():
            return cls()
        d = yaml.safe_load(p.read_text()) or {}
        return cls(
            d.get("cube", "world"),
            np.asarray(d.get("T_K_W", np.eye(4).tolist()), float),
            bool(d.get("confirmed", False)),
        )

    def save(self) -> None:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "# World frame W in the world cube frame K. Written by `cal world`.\n"
            + yaml.safe_dump(
                {"cube": self.cube, "confirmed": self.confirmed, "T_K_W": np.round(self.T_K_W, 7).tolist()},
                sort_keys=False,
            )
        )


def world_from_view(T_C_K: np.ndarray, cube_edge: float, tag_faces: set[str] | None = None) -> np.ndarray:
    """Propose T_K_W from one view of the world cube: z up, x = the cube axis closest to the camera's right, origin at
    the centre of the bottom face (table plane).

    Up is opposite the one side without a tag, the one the cube stands on. With more than one such side it is the
    cube axis closest to the vertical of a camera that looks 40 degrees down: right for any camera between level and
    almost straight down. (The image's own up is the table's far direction as soon as the camera looks down steeply.)
    """
    R = T_C_K[:3, :3]  # columns: cube axes in the camera frame
    axes = np.concatenate([R, -R], axis=1)  # 6 signed axes
    bare = [f for f in ("+x", "+y", "+z", "-x", "-y", "-z") if tag_faces is not None and f not in tag_faces]
    if len(bare) == 1:
        iz = (("+x", "+y", "+z", "-x", "-y", "-z").index(bare[0]) + 3) % 6
    else:
        iz = int(np.argmax(axes.T @ [0.0, -np.cos(np.radians(40)), -np.sin(np.radians(40))]))
    z = axes[:, iz]
    cand = [i for i in range(6) if abs(axes[:, i] @ z) < 0.5]
    ix = max(cand, key=lambda i: axes[:, i] @ np.array([1.0, 0, 0]))
    x = axes[:, ix]
    y = np.cross(z, x)
    R_C_W = np.stack([x, y, z], axis=1)
    R_K_W = R.T @ R_C_W
    R_K_W = np.round(R_K_W)  # exact signed permutation
    T = np.eye(4)
    T[:3, :3] = R_K_W
    T[:3, 3] = -R_K_W[:, 2] * cube_edge / 2
    return T


@dataclass
class Track:
    name: str
    T_W: np.ndarray | None = None  # filtered
    T_W_raw: np.ndarray | None = None
    t_pose_ns: int | None = None
    rms_px: float | None = None
    n_tags: int = 0
    trail: list[list[float]] = field(default_factory=list)
    source: str | None = None  # the overview camera it follows now
    scores: dict[str, tuple[float, int]] = field(default_factory=dict)  # camera -> how well it saw the cube, when
    challenge: tuple[str, int] | None = None  # a camera that has seen it clearly better since ...
    switched: bool = False  # the last sighting taken came from another camera than the one before
    blend: tuple[np.ndarray, np.ndarray, int] | None = None  # after a handover: what is left of the jump, and since

    def state(self, now: int, p: TrackingParams) -> tuple[str, float | None]:
        if self.t_pose_ns is None:
            return "lost", None
        age = (now - self.t_pose_ns) / 1e6
        if age <= p.stale_ms:
            return "tracked", age
        if age <= p.lost_ms:
            return "stale", age
        return "lost", age


@dataclass
class CamPlace:
    """Where an overview camera is in W: from the last frame in which it saw the world cube."""

    T_C_W: np.ndarray | None = None
    t_world_ns: int | None = None


@dataclass
class JawTrack:
    aperture: float | None = None
    aperture_raw: float | None = None
    jaw_pos: tuple[float, float] | None = None
    t_ns: int | None = None
    rms_px: float | None = None
    n_tags: int = 0
    mount_shift_px: float | None = None
    quality: str | None = None  # of the last accepted measurement (JAW_QUALITY)
    rejected: int = 0  # bad fits since start
    t_reject_ns: int | None = None


class Tracker:
    def __init__(
        self,
        T_cube_tcp: np.ndarray,
        world: WorldDef,
        params: TrackingParams | None = None,
        mami_cubes: dict[str, str] | None = None,
    ):
        self.T_cube_tcp = T_cube_tcp
        self.world = world
        self.p = params or TrackingParams(world_cube=world.cube)
        self.mami_cubes = mami_cubes or {f"mami_{n}": n for n in MAMI_NAMES}  # cube name -> MAMI name
        self.mamis: dict[str, Track] = {n: Track(n) for n in MAMI_NAMES}
        self.jaws: dict[str, JawTrack] = {n: JawTrack() for n in MAMI_NAMES}
        self.cubes: dict[str, Track] = {}
        self.T_C_W: np.ndarray | None = None  # of the main camera
        self.t_world_ns: int | None = None  # the world cube was last seen, by any overview camera
        self.cams: dict[str, CamPlace] = {}  # every overview camera, the main one too
        self._filters: dict[str, PoseFilter] = {}
        self._jaw_filters: dict[str, OneEuro] = {}
        self._lock = threading.Lock()
        self.listeners: list = []  # fn(kind, rows) on each processed observation (rows: list of flat dicts)

    def _filter(self, name: str) -> PoseFilter:
        if name not in self._filters:
            p = self.p
            self._filters[name] = PoseFilter(p.pos_min_cutoff, p.pos_beta, p.rot_min_cutoff, p.rot_beta)
        return self._filters[name]

    def set_params(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                if not hasattr(self.p, k):
                    raise KeyError(k)
                setattr(self.p, k, type(getattr(self.p, k))(v))
            self._filters.clear()
            self._jaw_filters.clear()

    def forget_camera(self, role: str) -> None:
        """An overview camera was removed or given another device: its place is no longer known."""
        with self._lock:
            self.cams.pop(role, None)
            for tr in [*self.mamis.values(), *self.cubes.values()]:
                tr.scores.pop(role, None)
                if tr.source == role:
                    tr.source = None
            if role == "pov":
                self.T_C_W = None

    def _take(self, tr: Track, role: str, t: int, score: float) -> bool:
        """Whether this camera's sighting of the cube counts: it is the cube's camera, that one lost it, or this one has
        seen it clearly better for a while (more tags, bigger in the picture, a calibrated lens). Cameras never agree to
        the millimetre: switching on every frame would make the cube jitter between them."""
        tr.scores[role] = (score, t)
        cur = tr.source
        if cur not in (None, role) and tr.t_pose_ns is not None and (t - tr.t_pose_ns) / 1e6 <= self.p.handoff_ms:
            if score <= self.p.switch_ratio * tr.scores.get(cur, (0.0, 0))[0]:
                if tr.challenge is not None and tr.challenge[0] == role:
                    tr.challenge = None
                return False
            if tr.challenge is None or tr.challenge[0] != role:
                tr.challenge = (role, t)
            if (t - tr.challenge[1]) / 1e6 < self.p.switch_ms:
                return False
        tr.switched = cur is not None and cur != role
        if cur != role:
            tr.challenge = None
        tr.source = role
        return True

    def _blend(self, tr: Track, raw: np.ndarray, t: int) -> np.ndarray:
        """After a handover the new camera's view, reached gradually: two cameras disagree by millimetres to
        centimetres (lenses, placement), and an arm following the cube must not jump by that."""
        if tr.switched and tr.T_W_raw is not None and tr.t_pose_ns is not None:
            if (t - tr.t_pose_ns) / 1e6 <= self.p.lost_ms:
                D = tr.T_W_raw @ inv(raw)
                tr.blend = (Rotation.from_matrix(D[:3, :3]).as_rotvec(), D[:3, 3].copy(), t)
        tr.switched = False
        if tr.blend is None:
            return raw
        r, d, t0 = tr.blend
        k = math.exp(-max(0.0, (t - t0) / 1e6) / max(1.0, self.p.blend_ms / 3))
        if k < 0.01:
            tr.blend = None
            return raw
        return make_T(Rotation.from_rotvec(r * k).as_matrix(), d * k) @ raw

    @staticmethod
    def _view_score(res: PoseResult, obs: Observation, sees_world: bool) -> float:
        """How well a camera sees a cube: more faces (one tag alone leaves the tilt uncertain), bigger in the
        picture, a calibrated lens, a camera that sees the world cube right now."""
        corners = [d.corners for d in obs.dets if d.tag_id in res.tag_ids]
        edge = min(tag_size_px(np.vstack(corners)), 150.0) if corners else 50.0
        s = min(res.n_tags, 3) * edge / (1.0 + res.rms_px)
        if res.n_tags == 1:
            s *= 0.3 if res.ambiguous else 0.5
        if obs.intrinsics_approx:
            s *= 0.5
        if not sees_world:
            s *= 0.7
        return s

    def update_pov(self, obs: Observation) -> None:
        t = obs.t_cap_ns
        ts = t * 1e-9
        rows: list[dict] = []
        role = obs.role
        with self._lock:
            cam = self.cams.setdefault(role, CamPlace())
            world_res = obs.cubes.get(self.world.cube)
            if (
                world_res is not None
                and world_res.ambiguous
                and not _near(world_res.T_C_obj @ self.world.T_K_W, cam.T_C_W)
            ):
                world_res = None  # one tag whose mirror fit fits as well, far from the camera's last place: a flip
            if world_res is not None:
                cam.T_C_W, cam.t_world_ns = world_res.T_C_obj @ self.world.T_K_W, t
                self.t_world_ns = max(t, self.t_world_ns or 0)
                T_C_W = cam.T_C_W
            elif cam.T_C_W is not None and (role != "pov" or self.p.pov_static):
                T_C_W = cam.T_C_W  # on a tripod: where it was when it last saw the world cube
            else:
                T_C_W = None
            if role == "pov":
                self.T_C_W = cam.T_C_W
            if T_C_W is None:
                rows.append({"t_ns": t, "kind": "pov", "name": obs.role, "world": 0, "n_tags": len(obs.dets)})
            else:
                rows.append(
                    {
                        "t_ns": t,
                        "kind": "pov",
                        "name": obs.role,
                        "world": int(world_res is not None),
                        "n_tags": len(obs.dets),
                        **_pose_cols("", inv(T_C_W)),
                    }
                )
        if T_C_W is None:
            self._notify("pov", rows)
            return  # no world: nothing to update (tracks age into stale / lost)
        with self._lock:
            T_W_C = inv(T_C_W)
            for name, res in obs.cubes.items():
                T_W_cube = T_W_C @ res.T_C_obj
                if name in self.mami_cubes:
                    mname = self.mami_cubes[name]
                    tr = self.mamis.setdefault(mname, Track(mname))
                    if not self._take(tr, role, t, self._view_score(res, obs, world_res is not None)):
                        continue
                    raw = self._blend(tr, T_W_cube @ self.T_cube_tcp, t)
                    f = self._filter("mami:" + mname)
                    if tr.t_pose_ns is None or (t - tr.t_pose_ns) / 1e6 > self.p.lost_ms:
                        f.reset()
                    tr.T_W_raw = raw
                    tr.T_W = f(ts, raw)
                    tr.t_pose_ns, tr.rms_px, tr.n_tags = t, res.rms_px, res.n_tags
                    tr.trail.append([round(float(v), 4) for v in tr.T_W[:3, 3]])
                    del tr.trail[:-90]
                    rows.append(
                        {
                            "t_ns": t,
                            "kind": "mami",
                            "name": mname,
                            "rms": res.rms_px,
                            "n_tags": res.n_tags,
                            **_pose_cols("", raw),
                            **_pose_cols("f", tr.T_W),
                        }
                    )
                else:
                    tr = self.cubes.setdefault(name, Track(name))
                    if not self._take(tr, role, t, self._view_score(res, obs, world_res is not None)):
                        continue
                    if name != self.world.cube:
                        T_W_cube = self._blend(tr, T_W_cube, t)
                    tr.T_W_raw = T_W_cube
                    tr.T_W = T_W_cube if name == self.world.cube else self._filter("cube:" + name)(ts, T_W_cube)
                    tr.t_pose_ns, tr.rms_px, tr.n_tags = t, res.rms_px, res.n_tags
                    rows.append(
                        {
                            "t_ns": t,
                            "kind": "cube",
                            "name": name,
                            "rms": res.rms_px,
                            "n_tags": res.n_tags,
                            **_pose_cols("", T_W_cube),
                        }
                    )
        self._notify("pov", rows)

    def _notify(self, kind: str, rows: list[dict]) -> None:
        for fn in list(self.listeners):
            try:
                fn(kind, rows)
            except Exception:  # noqa: BLE001 - a listener must never break tracking
                pass

    def update_jaw(self, mami: str, obs: Observation) -> None:
        if obs.jaw is None:
            return
        t = obs.t_cap_ns
        with self._lock:
            jt = self.jaws.setdefault(mami, JawTrack())
            if obs.jaw.quality == "bad_fit":
                # never let an implausible fit through: the jaw just goes stale/lost like an unseen tag
                jt.rejected += 1
                jt.t_reject_ns = t
                return
            jt.quality = obs.jaw.quality
            if not np.isfinite(obs.jaw.aperture):  # not calibrated: the tags are there, the opening is not known
                jt.aperture = jt.aperture_raw = jt.jaw_pos = jt.rms_px = None
                jt.t_ns, jt.n_tags = t, obs.jaw.n_tags
                return
            f = self._jaw_filters.setdefault(mami, OneEuro(self.p.jaw_min_cutoff, self.p.jaw_beta))
            if jt.t_ns is None or (t - jt.t_ns) / 1e6 > self.p.lost_ms:
                f.reset()
            a = float(f(t * 1e-9, np.array([obs.jaw.aperture]))[0])
            jt.aperture_raw = obs.jaw.aperture
            jt.aperture = a
            jt.jaw_pos = obs.jaw.jaw_pos
            jt.t_ns, jt.rms_px, jt.n_tags = t, obs.jaw.rms_px, obs.jaw.n_tags
            jt.mount_shift_px = obs.jaw.mount_shift_px
            row = {
                "t_ns": t,
                "kind": "jaw",
                "name": mami,
                "aperture": obs.jaw.aperture,
                "aperture_f": a,
                "jaw_l": obs.jaw.jaw_pos[0],
                "jaw_r": obs.jaw.jaw_pos[1],
                "rms": obs.jaw.rms_px,
                "n_tags": obs.jaw.n_tags,
                "mount_shift": obs.jaw.mount_shift_px,
                "q": JAW_QUALITY.get(obs.jaw.quality, 3),
            }
        self._notify("jaw", [row])

    def mami_pose(self, name: str, now: int | None = None) -> tuple[str, np.ndarray | None, float | None, int | None]:
        """(state, filtered T_W_tcp or None when lost, age ms, capture time ns of the frame it came from)."""
        now = now or now_ns()
        with self._lock:
            tr = self.mamis.get(name)
            if tr is None:
                return "lost", None, None, None
            st, age = tr.state(now, self.p)
            return st, (None if tr.T_W is None or st == "lost" else tr.T_W.copy()), age, tr.t_pose_ns

    def aperture(self, name: str, now: int | None = None) -> tuple[str, float | None]:
        """(state, filtered aperture m). State "uncalibrated" when neither jaws nor lens are."""
        now = now or now_ns()
        with self._lock:
            jt = self.jaws.get(name)
            if jt is None or jt.t_ns is None:
                return "lost", None
            age = (now - jt.t_ns) / 1e6
            st = "tracked" if age <= self.p.stale_ms else ("stale" if age <= self.p.lost_ms else "lost")
            if st != "lost" and jt.quality == "approx_intrinsics":
                st = "uncalibrated"
            return st, (jt.aperture if st != "lost" else None)

    def snapshot(self, now: int | None = None) -> dict:
        now = now or now_ns()
        with self._lock:
            out = {"mamis": {}, "cubes": {}, "world": {}}
            for n, tr in self.mamis.items():
                st, age = tr.state(now, self.p)
                jt = self.jaws.get(n, JawTrack())
                jage = None if jt.t_ns is None else (now - jt.t_ns) / 1e6
                jst = (
                    "lost"
                    if jage is None
                    else ("tracked" if jage <= self.p.stale_ms else ("stale" if jage <= self.p.lost_ms else "lost"))
                )
                out["mamis"][n] = {
                    "state": st,
                    "age_ms": None if age is None else round(age, 1),
                    "T_W_tcp": None
                    if tr.T_W is None or st == "lost"
                    else [round(float(v), 5) for v in T_to_pose7(tr.T_W)],
                    "rms_px": None if tr.rms_px is None else round(tr.rms_px, 2),
                    "n_tags": tr.n_tags,
                    "source": tr.source if st != "lost" else None,
                    "trail": tr.trail[-60:] if st != "lost" else [],
                    "jaw": {
                        "state": jst,
                        "age_ms": None if jage is None else round(jage, 1),
                        "aperture_m": None if jt.aperture is None or jst == "lost" else round(jt.aperture, 5),
                        "jaw_pos": None
                        if jt.jaw_pos is None or jst == "lost"
                        else [round(float(v), 5) for v in jt.jaw_pos],
                        "rms_px": None if jt.rms_px is None else round(jt.rms_px, 2),
                        "mount_shift_px": None if jt.mount_shift_px is None else round(jt.mount_shift_px, 2),
                        "quality": jt.quality,
                        "rejected": jt.rejected,
                        "rejecting": jt.t_reject_ns is not None
                        and (jt.t_ns is None or jt.t_reject_ns > jt.t_ns)
                        and (now - jt.t_reject_ns) / 1e6 <= self.p.lost_ms,
                    },
                }
            for n, tr in self.cubes.items():
                st, age = tr.state(now, self.p)
                out["cubes"][n] = {
                    "state": st,
                    "age_ms": None if age is None else round(age, 1),
                    "T_W": None if tr.T_W is None or st == "lost" else [round(float(v), 5) for v in T_to_pose7(tr.T_W)],
                    "rms_px": None if tr.rms_px is None else round(tr.rms_px, 2),
                    "n_tags": tr.n_tags,
                    "source": tr.source if st != "lost" else None,
                }
            wage = None if self.t_world_ns is None else (now - self.t_world_ns) / 1e6
            out["world"] = {
                "cube": self.world.cube,
                "confirmed": self.world.confirmed,
                "visible": wage is not None and wage <= self.p.stale_ms,
                "age_ms": None if wage is None else round(wage, 1),
                "T_W_C": None if self.T_C_W is None else [round(float(v), 5) for v in T_to_pose7(inv(self.T_C_W))],
            }
            out["cams"] = {
                r: {
                    "placed": c.T_C_W is not None,  # it saw the world cube once: it can track
                    "sees_world": c.t_world_ns is not None and (now - c.t_world_ns) / 1e6 <= self.p.stale_ms,
                    "T_W_C": None if c.T_C_W is None else [round(float(v), 5) for v in T_to_pose7(inv(c.T_C_W))],
                }
                for r, c in self.cams.items()
            }
            return out
