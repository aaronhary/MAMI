"""Camera roles: which physical camera (by stable uid) plays which role, and the running sources.

config/cameras.yaml:
    cameras:
      "<uid>": {role: wrist_left, width: 1920, height: 1080, fps: 30, name: "..."}
Roles: wrist_left, wrist_right, pov, robot_<anything>. A role is held by at most one camera.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from mami_lab.cameras.devices import CameraDevice, list_cameras
from mami_lab.cameras.phone import PhoneLink, PhoneSource, phone_of
from mami_lab.cameras.source import FrameSource, UvcSource
from mami_lab.config import paths

ROLE_RE = re.compile(r"^(wrist_left|wrist_right|pov|pov_[2-9]|robot_[a-z0-9_]+)$")  # pov_2..9: more overview cameras
DEFAULT_MODE = {"wrist": (1920, 1080, 30), "pov": (1920, 1080, 30), "robot": (1280, 720, 30)}


def valid_role(role: str) -> bool:
    return bool(ROLE_RE.match(role))


def role_kind(role: str) -> str:
    return "wrist" if role.startswith("wrist") else ("pov" if role == "pov" or role.startswith("pov_") else "robot")


@dataclass
class CameraAssignment:
    uid: str
    role: str
    width: int
    height: int
    fps: float
    name: str = ""


def cameras_path() -> Path:
    return paths.config_dir() / "cameras.yaml"


def load_assignments(path: Path | None = None) -> dict[str, CameraAssignment]:
    p = path or cameras_path()
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text()) or {}
    out = {}
    for uid, d in (raw.get("cameras") or {}).items():
        if not d or not d.get("role"):
            continue
        out[d["role"]] = CameraAssignment(
            uid=str(uid),
            role=d["role"],
            width=int(d.get("width", 1280)),
            height=int(d.get("height", 720)),
            fps=float(d.get("fps", 30)),
            name=d.get("name", ""),
        )
    return out


def save_assignments(assign: dict[str, CameraAssignment], path: Path | None = None) -> None:
    p = path or cameras_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "cameras": {
            a.uid: {"role": a.role, "width": a.width, "height": a.height, "fps": a.fps, "name": a.name}
            for a in sorted(assign.values(), key=lambda a: a.role)
        }
    }
    p.write_text(
        "# Camera roles by stable uid. Written by `cam role` / settings.\n" + yaml.safe_dump(data, sort_keys=False)
    )


def open_uvc(a: CameraAssignment, dev: CameraDevice) -> FrameSource:
    return UvcSource(a.role, a.uid, dev.cv_index, a.width, a.height, a.fps)


class CameraManager:
    """Owns the running sources, keyed by role. `lister` and `opener` are swapped for simulated cameras."""

    def __init__(
        self,
        sources: dict[str, FrameSource] | None = None,
        persist: bool = True,
        lister: Callable[[], list[CameraDevice]] = list_cameras,
        opener: Callable[[CameraAssignment, CameraDevice], FrameSource] = open_uvc,
    ):
        self.lister, self.opener = lister, opener
        self.sources: dict[str, FrameSource] = dict(sources or {})
        self.assignments: dict[str, CameraAssignment] = {}
        self.wired: list[CameraDevice] = []  # as of the last scan
        self.phones: dict[str, PhoneLink] = {}
        self.persist = persist
        self._lock = threading.Lock()

    # --- discovery and roles
    @property
    def devices(self) -> list[CameraDevice]:
        """The wired cameras, and the phones that are sending or have a role."""
        used = {a.uid for a in self.assignments.values()}
        links = [p for p in list(self.phones.values()) if p.alive or p.uid in used]
        return self.wired + [p.device(100 + i) for i, p in enumerate(links)]

    def refresh_devices(self) -> list[CameraDevice]:
        found = self.lister()
        # probing by index (no AVFoundation) cannot open a camera that is already running here: keep those
        running = {a.uid for r, a in self.assignments.items() if r in self.roles() and a.uid.startswith("index:")}
        found += [d for d in self.wired if d.uid in running - {f.uid for f in found}]
        self.wired = sorted(found, key=lambda d: d.cv_index)
        return self.devices

    def device(self, key: str) -> CameraDevice | None:
        """Find a device by uid, cv index ("0"), or a case-insensitive name fragment."""
        if not self.wired:
            self.refresh_devices()
        devs = self.devices
        for d in devs:
            if d.uid == key or str(d.cv_index) == key:
                return d
        matches = [d for d in devs if key.lower() in d.name.lower()]
        return matches[0] if len(matches) == 1 else None

    def load_and_open(self) -> None:
        self.assignments = load_assignments()
        self.refresh_devices()
        for a in self.assignments.values():
            self._open(a)

    def _open(self, a: CameraAssignment) -> FrameSource | None:
        dev = next((d for d in self.devices if d.uid == a.uid), None)
        if dev is None:
            return None
        phone = phone_of(a.uid)
        src = (
            self.opener(a, dev) if phone is None else PhoneSource(a.role, self.phones[phone], a.width, a.height, a.fps)
        )
        self.add_source(src)
        return src

    def assign(
        self, key: str, role: str, width: int | None = None, height: int | None = None, fps: float | None = None
    ) -> CameraAssignment:
        if not valid_role(role):
            raise ValueError(f"invalid role {role!r}: use wrist_left, wrist_right, pov or robot_<name>")
        dev = self.device(key)
        if dev is None:
            raise ValueError(f"no camera matches {key!r}; run `cam list`")
        w0, h0, f0 = DEFAULT_MODE[role_kind(role)]
        if phone_of(dev.uid):
            w0, h0, f0 = dev.modes[0]
        w, h = width or w0, height or h0
        if not dev.supports(w, h):
            w, h, f = dev.modes[0]
            f0 = min(f0, f)
        a = CameraAssignment(dev.uid, role, w, h, fps or f0, dev.name)
        # a camera holds one role; a role is held by one camera
        for r, other in list(self.assignments.items()):
            if other.uid == dev.uid or r == role:
                self.assignments.pop(r)
                self.stop_role(r)
        self.assignments[role] = a
        if self.persist:
            save_assignments(self.assignments)
        self._open(a)
        return a

    def role_of_phone(self, phone: str) -> CameraAssignment | None:
        """The role a phone has, whichever of its lenses got it."""
        return next((a for a in self.assignments.values() if phone_of(a.uid) == phone), None)

    def unassign(self, role: str) -> None:
        self.assignments.pop(role, None)
        self.stop_role(role)
        if self.persist:
            save_assignments(self.assignments)

    def stop_role(self, role: str) -> None:
        with self._lock:
            src = self.sources.pop(role, None)
        if src:
            src.stop()

    # --- access
    def get(self, role: str) -> FrameSource | None:
        with self._lock:
            return self.sources.get(role)

    def roles(self) -> list[str]:
        with self._lock:
            return sorted(self.sources)

    def add_source(self, src: FrameSource) -> None:
        with self._lock:
            old = self.sources.pop(src.role, None)
        if old:
            old.stop()
        src.start()
        with self._lock:
            self.sources[src.role] = src

    def stop_all(self) -> None:
        with self._lock:
            srcs = list(self.sources.values())
        for s in srcs:
            s.stop()

    def status(self) -> dict:
        out = {}
        with self._lock:
            items = list(self.sources.items())
        for role, s in items:
            st = s.snapshot_stats()
            out[role] = {
                "uid": s.uid,
                "kind": s.kind,
                "fps": st.fps,
                "target_fps": s.fps,
                "frames": st.frames,
                "dropped": st.dropped,
                "opened": st.opened,
                "error": st.error,
                "size": st.size,
                **st.extra,
            }
        return out
