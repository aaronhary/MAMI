"""Thread primitives: monotonic clock, latest-value slots, rate and latency meters."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def now_ns() -> int:
    return time.monotonic_ns()


def now_s() -> float:
    return time.monotonic_ns() * 1e-9


@dataclass(frozen=True)
class Stamped[T]:
    t_ns: int  # monotonic capture time
    seq: int
    value: T


class LatestSlot[T]:
    """Holds only the newest value. Readers never block writers; waiters can block for a newer seq."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._item: Stamped[T] | None = None
        self._seq = 0

    def put(self, value: T, t_ns: int | None = None) -> Stamped[T]:
        with self._cv:
            self._seq += 1
            self._item = Stamped(now_ns() if t_ns is None else t_ns, self._seq, value)
            self._cv.notify_all()
            return self._item

    def get(self) -> Stamped[T] | None:
        return self._item

    def wait_newer(self, seq: int, timeout: float | None = None) -> Stamped[T] | None:
        with self._cv:
            if not self._cv.wait_for(lambda: self._seq > seq, timeout=timeout):
                return None
            return self._item


class RateMeter:
    """Events per second over a sliding window."""

    def __init__(self, window_s: float = 2.0):
        self.window_ns = int(window_s * 1e9)
        self._t: deque[int] = deque()
        self._lock = threading.Lock()

    def tick(self, t_ns: int | None = None) -> None:
        t = now_ns() if t_ns is None else t_ns
        with self._lock:
            self._t.append(t)
            while self._t and t - self._t[0] > self.window_ns:
                self._t.popleft()

    def rate(self) -> float:
        with self._lock:
            if len(self._t) < 2:
                return 0.0
            t = now_ns()
            while self._t and t - self._t[0] > self.window_ns:
                self._t.popleft()
            if len(self._t) < 2:
                return 0.0
            return (len(self._t) - 1) / ((self._t[-1] - self._t[0]) * 1e-9)


class LatencyMeter:
    """Rolling percentiles of a latency in milliseconds."""

    def __init__(self, n: int = 600):
        self._v: deque[float] = deque(maxlen=n)
        self._lock = threading.Lock()

    def add(self, ms: float) -> None:
        with self._lock:
            self._v.append(float(ms))

    def percentiles(self, *ps: float) -> list[float | None]:
        with self._lock:
            if not self._v:
                return [None for _ in ps]
            arr = np.fromiter(self._v, dtype=float)
        return [round(float(np.percentile(arr, p)), 1) for p in ps]
