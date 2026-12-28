"""A phone as a camera: its browser sends pictures (POST /api/phone/frame), and here they become a FrameSource.

Every lens is a camera of its own (uid `phone:<phone>:<lens>`), because every lens needs its own calibration. A role
belongs to the phone, though: choosing another lens on the phone moves the role to that lens (Runtime.phone_frame).
"""

from __future__ import annotations

import re
import time

import cv2
import numpy as np

from mami_lab.cameras.devices import CameraDevice
from mami_lab.cameras.source import FrameSource
from mami_lab.core.sync import LatestSlot, now_ns

ID_RE = re.compile(r"^[a-z0-9]{6,32}$")
LENS_RE = re.compile(r"^[a-z0-9-]{1,48}$")
MODES = [(1280, 720, 30.0), (1920, 1080, 30.0)]  # the first one is the default: what Wi-Fi carries at full rate
GONE_S = 5.0  # a phone that sends nothing for this long is no longer offered as a camera
MAX_LAG_NS = int(1e9)  # a capture time further back than this is a clock error, not a slow network


def phone_uid(phone: str, lens: str) -> str:
    return f"phone:{phone}:{lens}"


def phone_of(uid: str) -> str | None:
    """The phone's id if `uid` is a phone camera."""
    return uid.split(":")[1] if uid.startswith("phone:") and uid.count(":") == 2 else None


class PhoneLink:
    """One phone and the lens in use. The API puts JPEGs in, the PhoneSource of its role takes the newest."""

    def __init__(self, phone: str, lens: str, label: str):
        self.phone, self.lens, self.label = phone, lens, label
        self.frames: LatestSlot[bytes] = LatestSlot()
        self.seen = time.monotonic()
        self._seq = -1
        self._t_ns = 0

    @property
    def uid(self) -> str:
        return phone_uid(self.phone, self.lens)

    @property
    def alive(self) -> bool:
        return time.monotonic() - self.seen < GONE_S

    def push(self, seq: int, jpeg: bytes, t_cap_ns: int | None = None) -> bool:
        """False: older than a picture already here (requests overtake each other), or a repeat."""
        idle, self.seen = time.monotonic() - self.seen, time.monotonic()
        if seq <= self._seq and idle < 2.0:
            return False
        now = now_ns()
        t = t_cap_ns if t_cap_ns is not None and now - MAX_LAG_NS < t_cap_ns <= now else now
        self._seq, self._t_ns = seq, max(t, self._t_ns + 1)  # capture times only go forward
        self.frames.put(jpeg, self._t_ns)
        return True

    def device(self, index: int) -> CameraDevice:
        return CameraDevice(self.uid, f"Phone (MAMI page) · {self.label}", index, model="phone", modes=list(MODES))


class PhoneSource(FrameSource):
    kind = "phone"
    NO_FRAMES = "the phone is not sending: open MAMI Lab on it"

    def __init__(self, role: str, link: PhoneLink, width: int, height: int, fps: float):
        super().__init__(role, link.uid, width, height, fps)
        self.link = link
        self._got = 0

    def _open(self) -> None:
        item = self.link.frames.get()
        self._got = 0 if item is None else item.seq  # start with the next picture, not with an old one

    def _read_frame(self) -> np.ndarray | None:
        item = self.link.frames.wait_newer(self._got, timeout=0.25)
        if item is None:
            return None
        self._got = item.seq
        self.t_frame_ns = item.t_ns
        return cv2.imdecode(np.frombuffer(item.value, np.uint8), cv2.IMREAD_COLOR)
