"""Frame sources: the common interface for real (UVC) and mock cameras.

A source owns one capture thread. It stamps each frame with `time.monotonic_ns()` right after the frame
arrives, keeps only the newest frame in a LatestSlot (no queue growth), and calls taps (the recorder) with
every frame from the capture thread. Taps must be fast and never block.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from mami_lab.core.sync import LatencyMeter, LatestSlot, RateMeter, now_ns


@dataclass(frozen=True)
class Frame:
    role: str
    seq: int
    t_cap_ns: int
    image: np.ndarray  # BGR uint8

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]


Tap = Callable[[Frame], None]


@dataclass
class SourceStats:
    fps: float = 0.0
    frames: int = 0
    dropped: int = 0  # gaps longer than 1.5 nominal periods, in missing frames (after the warm-up)
    read_ms_p50: float | None = None
    opened: bool = False
    error: str | None = None
    size: tuple[int, int] | None = None
    extra: dict = field(default_factory=dict)


class FrameSource:
    """Base class: subclasses implement `_open()`, `_read()` and `_close()`."""

    kind = "base"
    # cameras deliver the first frames irregularly (auto exposure, buffer fill); gaps then are not drops
    WARMUP_S = 1.0
    SILENT_S = 1.5  # without a frame for this long, the camera has a problem worth showing
    NO_FRAMES = "no frames (camera unplugged or busy?)"

    def __init__(self, role: str, uid: str, width: int, height: int, fps: float):
        self.role, self.uid = role, uid
        self.width, self.height, self.fps = width, height, fps
        self.latest: LatestSlot[Frame] = LatestSlot()
        self._taps: list[Tap] = []
        self._taps_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rate = RateMeter(2.0)
        self._read = LatencyMeter(300)
        self.stats = SourceStats()
        self._seq = 0
        self._last_t: int | None = None
        self.t_frame_ns: int | None = None  # set by `_read_frame` when it knows the capture time (else: now)

    # --- subclass hooks
    def _open(self) -> None:
        raise NotImplementedError

    def _read_frame(self) -> np.ndarray | None:
        raise NotImplementedError

    def _close(self) -> None:
        pass

    # --- public
    def add_tap(self, tap: Tap) -> None:
        with self._taps_lock:
            self._taps.append(tap)

    def remove_tap(self, tap: Tap) -> None:
        with self._taps_lock:
            if tap in self._taps:
                self._taps.remove(tap)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"cam:{self.role}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def snapshot_stats(self) -> SourceStats:
        self.stats.fps = round(self._rate.rate(), 2)
        self.stats.read_ms_p50 = self._read.percentiles(50)[0]
        return self.stats

    def _run(self) -> None:
        try:
            self._open()
            self.stats.opened = True
            self.stats.error = None
        except Exception as e:  # noqa: BLE001 - reported to the UI
            self.stats.opened = False
            self.stats.error = str(e)
            return
        nominal_ns = 1e9 / max(self.fps, 1e-3)
        t_first: int | None = None
        t_alive = now_ns()
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                self.t_frame_ns = None
                img = self._read_frame()
                t = t_now = now_ns()
                if img is None:
                    if t_now - t_alive > self.SILENT_S * 1e9:
                        self.stats.error = self.NO_FRAMES
                    time.sleep(0.01)
                    continue
                t_alive, self.stats.error = t_now, None
                if self.t_frame_ns is not None:
                    t = self.t_frame_ns
                self._read.add((time.perf_counter() - t0) * 1000)
                if t_first is None:
                    t_first = t
                warm = (t - t_first) / 1e9 >= self.WARMUP_S
                if warm and self._last_t is not None and t - self._last_t > 1.5 * nominal_ns:
                    self.stats.dropped += int(round((t - self._last_t) / nominal_ns)) - 1
                self._last_t = t
                self._seq += 1
                frame = Frame(self.role, self._seq, t, img)
                self.stats.frames += 1
                self.stats.size = frame.size
                self._rate.tick(t)
                self.latest.put(frame, t)
                with self._taps_lock:
                    taps = list(self._taps)
                for tap in taps:
                    tap(frame)
        finally:
            self._close()
            self.stats.opened = False


class UvcSource(FrameSource):
    """A UVC camera through OpenCV's AVFoundation backend (any backend elsewhere)."""

    kind = "uvc"

    def __init__(self, role: str, uid: str, cv_index: int, width: int, height: int, fps: float):
        super().__init__(role, uid, width, height, fps)
        self.cv_index = cv_index
        self._cap: cv2.VideoCapture | None = None

    def _open(self) -> None:
        api = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.cv_index, api)
        if not cap.isOpened():
            raise RuntimeError(
                f"cannot open camera {self.uid} (index {self.cv_index}). On macOS, grant Camera permission to the "
                "app that runs Python (System Settings > Privacy & Security > Camera)."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.stats.extra["negotiated"] = f"{w}x{h}"
        cap.read()  # the AVFoundation session must be running before frame durations stick
        self.stats.extra["fps_lock"] = lock_frame_rate(self.uid)

    def _read_frame(self) -> np.ndarray | None:
        ok, img = self._cap.read()
        return img if ok else None

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def lock_frame_rate(uid: str) -> str:
    """Stop auto-exposure from lowering the frame rate (macOS / AVFoundation).

    Sets activeVideoMaxFrameDuration to activeVideoMinFrameDuration. Measured: the MacBook camera goes from
    ~17 fps to 30 fps in a dark room. UVC cameras that lower their rate internally (AE priority) are not
    affected; they need more light. Returns a short status for the UI.
    """
    if sys.platform != "darwin" or uid.startswith(("index:", "mock")):
        return "n/a"
    try:
        import AVFoundation as AVF

        d = AVF.AVCaptureDevice.deviceWithUniqueID_(uid)
        if d is None:
            return "device not found"
        ok, _ = d.lockForConfiguration_(None)
        if not ok:
            return "busy"
        try:
            d.setActiveVideoMaxFrameDuration_(d.activeVideoMinFrameDuration())
        finally:
            d.unlockForConfiguration()
        return "locked"
    except Exception as e:  # noqa: BLE001 - best effort
        return f"failed: {e}"
