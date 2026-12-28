"""Perception workers: one thread per camera, running at camera rate (dropping frames when busy). The work itself runs
in a process of its own (process.py), or here in that thread (MAMI_PERCEPTION=thread).

wrist_<side>: jaw tags (tag16h5) -> aperture and jaw positions of MAMI <side>.
pov:          cube tags (tag36h11) -> pose of every known cube in the camera frame (one PnP per cube).
Results are stamped with the frame's capture time and written to LatestSlots; the tracker consumes them.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from mami_lab.cameras.source import Frame, FrameSource
from mami_lab.core.sync import LatencyMeter, LatestSlot, RateMeter, now_ns
from mami_lab.perception.camera_model import Intrinsics, load_intrinsics
from mami_lab.perception.cube import CubePoseEstimator, PoseResult
from mami_lab.perception.jaw import JawEstimator, JawResult
from mami_lab.perception.tags import TagDetection, TagDetector, default_detector


@dataclass
class Observation:
    role: str
    seq: int
    t_cap_ns: int
    t_done_ns: int
    size: tuple[int, int]
    dets: list[TagDetection]
    detect_ms: float
    jaw: JawResult | None = None
    cubes: dict[str, PoseResult] = field(default_factory=dict)
    intrinsics_approx: bool = True


PHONE_HFOV = {"ultra-wide": 104.0, "wide": 66.0, "tele": 25.0}  # lens of a phone -> typical field of view of its video


class IntrinsicsProvider:
    """Calibrated intrinsics by camera uid, else an approximate guess. Scaled to the frame size."""

    def __init__(self, hfov_guess: dict[str, float] | None = None):
        self.hfov_guess = hfov_guess or {"wrist": 100.0, "pov": 72.0, "robot": 70.0}
        self._cache: dict[tuple[str, int, int], Intrinsics] = {}
        self._lock = threading.Lock()

    def invalidate(self, uid: str | None = None) -> None:
        with self._lock:
            if uid is None:
                self._cache.clear()
            else:
                for k in [k for k in self._cache if k[0] == uid]:
                    self._cache.pop(k)

    def get(self, uid: str, kind: str, width: int, height: int) -> Intrinsics:
        key = (uid, width, height)
        with self._lock:
            hit = self._cache.get(key)
        if hit is not None:
            return hit
        intr = load_intrinsics(uid)
        if intr is None:
            lens = uid.rpartition(":")[2] if uid.startswith("phone:") else ""
            intr = Intrinsics.guess(width, height, PHONE_HFOV.get(lens) or self.hfov_guess.get(kind, 75.0))
        elif tuple(intr.size) != (width, height):
            intr = intr.scaled(width, height)
        with self._lock:
            self._cache[key] = intr
        return intr


Processor = Callable[[Frame, np.ndarray], Observation]


class WorkerBase:
    """One camera role's perception: a thread that turns the newest frame of `source` into an Observation (never
    queues), its meters and listeners. PerceptionWorker works in that thread, process.RemoteWorker in the perception
    process."""

    def __init__(self, source: FrameSource):
        self.source = source
        self.out: LatestSlot[Observation] = LatestSlot()
        self.rate = RateMeter(2.0)
        self.detect_ms = LatencyMeter(300)
        self.total_ms = LatencyMeter(300)  # capture -> result
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.listeners: list[Callable[[Observation], None]] = []

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"perc:{self.source.role}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        raise NotImplementedError

    def _deliver(self, obs: Observation) -> None:
        self.out.put(obs, obs.t_cap_ns)
        self.rate.tick()
        self.detect_ms.add(obs.detect_ms)
        self.total_ms.add((obs.t_done_ns - obs.t_cap_ns) / 1e6)
        for fn in list(self.listeners):
            fn(obs)

    def set_estimators(self, estimators: dict[str, CubePoseEstimator]) -> None:
        """The POV camera's cubes."""
        raise NotImplementedError

    def set_jaw(self, **changes) -> None:
        """A wrist camera's jaw estimator: sweep=, T_C_M=."""
        raise NotImplementedError


class PerceptionWorker(WorkerBase):
    """Runs `process` on the newest frame of `source`, in this process."""

    def __init__(self, source: FrameSource, process: Processor):
        super().__init__(source)
        self.process = process

    def set_estimators(self, estimators: dict[str, CubePoseEstimator]) -> None:
        self.process.set_estimators(estimators)

    def set_jaw(self, **changes) -> None:
        for k, v in changes.items():
            setattr(self.process.estimator, k, v)

    def _run(self) -> None:
        seq = 0
        while not self._stop.is_set():
            item = self.source.latest.wait_newer(seq, timeout=0.25)
            if item is None:
                continue
            seq = item.seq
            frame: Frame = item.value
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY) if frame.image.ndim == 3 else frame.image
            try:
                obs = self.process(frame, gray)
                self.error = None
            except Exception as e:  # noqa: BLE001 - keep the worker alive, surface the error
                self.error = f"{type(e).__name__}: {e}"
                time.sleep(0.05)
                continue
            self._deliver(obs)


class WristProcessor:
    def __init__(
        self, role: str, uid: str, estimator: JawEstimator, detector: TagDetector, intrinsics: IntrinsicsProvider
    ):
        self.role, self.uid = role, uid
        self.estimator = estimator
        self.detector = detector
        self.intrinsics = intrinsics

    def __call__(self, frame: Frame, gray: np.ndarray) -> Observation:
        t0 = time.perf_counter()
        dets = self.detector.detect(gray)
        det_ms = (time.perf_counter() - t0) * 1000
        h, w = gray.shape[:2]
        intr = self.intrinsics.get(self.uid, "wrist", w, h)
        jaw = self.estimator.measure(dets, intr) if dets else None
        return Observation(
            self.role,
            frame.seq,
            frame.t_cap_ns,
            now_ns(),
            (w, h),
            dets,
            det_ms,
            jaw=jaw,
            intrinsics_approx=intr.approximate,
        )


class PovProcessor:
    def __init__(
        self,
        role: str,
        uid: str,
        estimators: dict[str, CubePoseEstimator],
        detector: TagDetector,
        intrinsics: IntrinsicsProvider,
    ):
        self.role, self.uid = role, uid
        self.estimators = estimators
        self.detector = detector
        self.intrinsics = intrinsics
        self._lock = threading.Lock()

    def set_estimators(self, estimators: dict[str, CubePoseEstimator]) -> None:
        with self._lock:
            self.estimators = estimators

    def __call__(self, frame: Frame, gray: np.ndarray) -> Observation:
        t0 = time.perf_counter()
        dets = self.detector.detect(gray)
        det_ms = (time.perf_counter() - t0) * 1000
        h, w = gray.shape[:2]
        intr = self.intrinsics.get(self.uid, "pov", w, h)
        cubes = {}
        with self._lock:
            ests = dict(self.estimators)
        for name, est in ests.items():
            r = est(dets, intr)
            if r is not None:
                cubes[name] = r
        return Observation(
            self.role,
            frame.seq,
            frame.t_cap_ns,
            now_ns(),
            (w, h),
            dets,
            det_ms,
            cubes=cubes,
            intrinsics_approx=intr.approximate,
        )


def make_wrist_detector(family: str, ids: list[int]) -> TagDetector:
    # tag16h5 has a small Hamming distance: hamming 0, a high decision margin and an ID whitelist
    return default_detector(family) if not ids else _pupil(family, ids, min_margin=20.0 if family == "tag16h5" else 5.0)


def make_pov_detector(family: str) -> TagDetector:
    return _pupil(family, None, min_margin=5.0)


def _pupil(family: str, ids, min_margin: float) -> TagDetector:
    from mami_lab.perception.tags import PupilTagDetector

    return PupilTagDetector(family, ids=ids, quad_decimate=2.0, min_margin=min_margin)


def detections_for_ui(dets: list[TagDetection], size: tuple[int, int], max_n: int = 32) -> list[list[float]]:
    """[[id, x0, y0, ..., x3, y3], ...] in normalised image coordinates (0..1), 4 decimals."""
    w, h = size
    out = []
    for d in dets[:max_n]:
        c = (d.corners / np.array([w, h])).ravel()
        out.append([int(d.tag_id), *(round(float(v), 4) for v in c)])
    return out
