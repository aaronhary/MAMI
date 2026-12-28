"""Perception in a process of its own: the tag detection and the pose estimates, apart from the control loop.

The rest of the bridge (control loop, cameras, tracker, API) runs in one Python interpreter, in which only one thread
runs Python at a time. Detection and the pose estimates cost 20 to 60 ms of a camera's frame, much of it Python around
the C detector; in the same interpreter they took turns with the control loop, and the POV camera's poses came at 6 to
9 Hz instead of 20. Here they run in a child process:

- bridge: per camera role a thread (`perc:<role>`) takes the newest frame, writes it in grey into shared memory, sends
  a small message and waits for the Observation; then it fills `out`, the meters and calls the listeners, as
  pipeline.PerceptionWorker does. One frame per role is in flight at a time, so the child never reads a buffer while it
  is written. The intrinsics come from the bridge's IntrinsicsProvider, sent along when they change.
- child: per role a thread runs pipeline.PovProcessor or WristProcessor on that buffer.

`RemoteWorker` has PerceptionWorker's interface. A child that dies is started again with the next frame, and every role
opened there again with its current settings. MAMI_PERCEPTION=thread keeps everything in threads, as before.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import shared_memory

import cv2
import numpy as np

from mami_lab.cameras.source import FrameSource
from mami_lab.perception.pipeline import IntrinsicsProvider, WorkerBase

REPLY_TIMEOUT_S = 10.0  # a frame the child has not answered by then: the child is stuck, it is started again
RESTART_PAUSE_S = 1.0  # after the child ended, before the next one starts


def use_process() -> bool:
    return os.environ.get("MAMI_PERCEPTION", "process") != "thread"


@dataclass
class _Frame:
    """What the processors read of a frame besides its pixels."""

    seq: int
    t_cap_ns: int


class _Given:
    """The processors' intrinsics provider in the child: the intrinsics the bridge sent with the frame."""

    value = None

    def get(self, *_args):
        return self.value


# ---------------------------------------------------------------------------------------------------- the child
def _attach(name: str) -> shared_memory.SharedMemory:
    """The bridge's buffer, without this process taking charge of it (on macOS and Linux the resource tracker would
    otherwise remove it when the child ends)."""
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python 3.13
    except TypeError:
        shm = shared_memory.SharedMemory(name=name)
        if os.name != "nt":
            from multiprocessing import resource_tracker

            resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001 - the documented workaround
        return shm


def _build(spec: dict):
    from mami_lab.perception.pipeline import PovProcessor, WristProcessor, make_pov_detector, make_wrist_detector

    given = _Given()
    if spec["kind"] == "pov":
        det = make_pov_detector(spec["family"])
        return PovProcessor(spec["role"], spec["uid"], spec["estimators"], det, given), given
    det = make_wrist_detector(spec["family"], spec["ids"])
    return WristProcessor(spec["role"], spec["uid"], spec["estimator"], det, given), given


def _configure(proc, changes: dict) -> None:
    for k, v in changes.items():
        if k == "estimators":
            proc.set_estimators(v)
        else:  # the jaw estimator's sweep or mount
            setattr(proc.estimator, k, v)


def _serve_role(role: str, inbox: queue.Queue, reply: Callable[[tuple], None]) -> None:
    proc = given = shm = None
    while True:
        msg = inbox.get()
        if msg is None:
            break
        try:
            if msg[0] == "open":
                proc, given = _build(msg[2])
            elif msg[0] == "config":
                _configure(proc, msg[2])
            elif msg[0] == "frame":
                _, _, seq, t_cap_ns, shape, name, intr = msg
                if intr is not None:
                    given.value = intr
                if shm is None or shm.name != name:
                    if shm is not None:
                        shm.close()
                    shm = _attach(name)
                gray = np.ndarray(shape, np.uint8, buffer=shm.buf)
                try:
                    obs = proc(_Frame(seq, t_cap_ns), gray)
                finally:
                    del gray  # the buffer may be closed only when no array uses it
                reply(("obs", role, seq, obs))
        except Exception as e:  # noqa: BLE001 - reported to the bridge, the role goes on
            reply(("error", role, msg[2] if msg[0] == "frame" else -1, f"{type(e).__name__}: {e}"))
    if shm is not None:
        shm.close()


def child_main(conn, cv_threads: int) -> None:
    """The perception process: one thread per role; messages from the bridge in order."""
    cv2.setNumThreads(cv_threads)
    lock = threading.Lock()

    def reply(msg: tuple) -> None:
        with lock:
            conn.send(msg)

    inboxes: dict[str, queue.Queue] = {}
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break  # the bridge is gone
        if msg[0] == "quit":
            break
        role = msg[1]
        if msg[0] == "close":
            box = inboxes.pop(role, None)
            if box is not None:
                box.put(None)
            continue
        if role not in inboxes:
            inboxes[role] = queue.Queue()
            threading.Thread(
                target=_serve_role, args=(role, inboxes[role], reply), name=f"perc:{role}", daemon=True
            ).start()
        inboxes[role].put(msg)
    for box in inboxes.values():
        box.put(None)


# ---------------------------------------------------------------------------------------------------- the bridge
class PerceptionHost:
    """Starts the perception process (when the first frame is sent) and talks to it; starts it again if it ended."""

    def __init__(self, log: Callable[[str, str, str], None] | None = None, cv_threads: int = -1):
        self.log = log
        self.cv_threads = cv_threads
        self._lock = threading.Lock()  # sending, and the process' life
        self._proc = None
        self._conn = None
        self._gen = 0  # one more for each process started
        self._workers: dict[str, RemoteWorker] = {}
        self._stopping = False
        self.starts = 0

    def _ensure(self) -> None:
        """The process runs (with the lock held)."""
        if self._proc is not None:
            return
        if self._stopping:
            raise OSError("perception stopped")
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=child_main, args=(child, self.cv_threads), name="mami-perception", daemon=True)
        proc.start()
        child.close()
        self._proc, self._conn = proc, parent
        self._gen += 1
        self.starts += 1
        threading.Thread(target=self._read, args=(parent, proc, self._gen), name="perc-host", daemon=True).start()

    def _read(self, conn, proc, gen: int) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            w = self._workers.get(msg[1])
            if w is not None:
                w._replies.put(msg)
        proc.join(2.0)
        # a pause before the next one: no tight loop if it cannot start, and none when the bridge itself is ending
        time.sleep(RESTART_PAUSE_S)
        with self._lock:
            if self._gen != gen:
                return  # already replaced
            self._proc = self._conn = None
            stopping = self._stopping
            workers = list(self._workers.values())
        if not stopping:
            if self.log:
                self.log(
                    "warn", "perception", f"the perception process ended (exit code {proc.exitcode}): starting it again"
                )
            for w in workers:
                w._replies.put(("lost", w.role, -1, None))

    def start(self) -> None:
        """Starts the process now rather than with the first frame."""
        with self._lock:
            self._ensure()

    def add(self, w: RemoteWorker) -> None:
        with self._lock:
            self._workers[w.role] = w

    def remove(self, w: RemoteWorker) -> None:
        with self._lock:
            if self._workers.get(w.role) is w:
                del self._workers[w.role]
                if self._conn is not None and w._gen == self._gen:
                    try:
                        self._conn.send(("close", w.role))
                    except OSError:
                        pass

    def frame(self, w: RemoteWorker, seq: int, t_cap_ns: int, shape: tuple, name: str, intr) -> None:
        with self._lock:
            self._ensure()
            if w._gen != self._gen:  # a new process: the role opens there first
                self._conn.send(("open", w.role, w.spec))
                w._gen, w._intr_sent = self._gen, None
            self._conn.send(("frame", w.role, seq, t_cap_ns, shape, name, None if intr is w._intr_sent else intr))
            w._intr_sent = intr

    def configure(self, w: RemoteWorker, changes: dict) -> None:
        with self._lock:
            w.spec.update(changes)  # what a new process opens the role with
            if self._conn is not None and w._gen == self._gen:
                self._conn.send(("config", w.role, changes))

    def restart(self) -> None:
        """Ends a process that does not answer; the next frame starts a new one."""
        with self._lock:
            proc = self._proc
        if proc is not None:
            proc.kill()  # its reader sees the pipe close and lets the workers know

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
            proc, conn = self._proc, self._conn
            self._proc = self._conn = None
            self._gen += 1
        if conn is not None:
            try:
                conn.send(("quit",))
            except OSError:
                pass
        if proc is not None:
            proc.join(2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(1.0)
        if conn is not None:
            conn.close()


class RemoteWorker(WorkerBase):
    """PerceptionWorker's interface, the work done in the perception process."""

    def __init__(self, host: PerceptionHost, source: FrameSource, spec: dict, intrinsics: IntrinsicsProvider):
        super().__init__(source)
        self.host, self.spec, self.intrinsics = host, dict(spec), intrinsics
        self.role = source.role
        self._replies: queue.Queue = queue.Queue()
        self._gen = 0  # the process the role is open in
        self._intr_sent = None
        self._shm: shared_memory.SharedMemory | None = None
        self._shape = (0, 0)

    def set_estimators(self, estimators: dict) -> None:
        self.host.configure(self, {"estimators": estimators})

    def set_jaw(self, **changes) -> None:
        self.host.configure(self, changes)

    def start(self) -> None:
        self.host.add(self)
        super().start()

    def stop(self, timeout: float = 2.0) -> None:
        super().stop(timeout)
        self.host.remove(self)
        self._free()

    def _buffer(self, h: int, w: int) -> np.ndarray:
        if self._shm is None or self._shape != (h, w):
            old = self._shm
            self._shm = shared_memory.SharedMemory(create=True, size=h * w)
            self._shape = (h, w)
            if old is not None:  # the child is done with it: one frame in flight, and it answered
                old.close()
                old.unlink()
        return np.ndarray((h, w), np.uint8, buffer=self._shm.buf)

    def _free(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except (BufferError, FileNotFoundError):
                pass
            self._shm = None

    def _run(self) -> None:
        seq = 0
        kind = self.spec["kind"]
        while not self._stop.is_set():
            item = self.source.latest.wait_newer(seq, timeout=0.25)
            if item is None:
                continue
            seq = item.seq
            frame = item.value
            img = frame.image
            h, w = img.shape[:2]
            view = self._buffer(h, w)
            if img.ndim == 3:
                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY, dst=view)
            else:
                np.copyto(view, img)
            del view
            while not self._replies.empty():  # left from before: a lost process, a frame given up on
                self._replies.get_nowait()
            try:
                intr = self.intrinsics.get(self.spec["uid"], kind, w, h)
                self.host.frame(self, frame.seq, frame.t_cap_ns, (h, w), self._shm.name, intr)
            except OSError as e:  # stopping, or the process could not start
                self.error = f"perception process: {e}"
                time.sleep(0.5)
                continue
            msg = self._wait(frame.seq)
            if msg is None or msg[0] == "lost":
                continue
            if msg[0] == "error":
                self.error = msg[3]
                time.sleep(0.05)
                continue
            self.error = None
            self._deliver(msg[3])

    def _wait(self, seq: int) -> tuple | None:
        """The child's answer for frame seq; None when stopping, or if it took too long (the child is started again)."""
        deadline = time.monotonic() + REPLY_TIMEOUT_S
        while not self._stop.is_set():
            try:
                msg = self._replies.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() > deadline:
                    self.error = f"no answer from the perception process in {REPLY_TIMEOUT_S:.0f} s: restarting it"
                    self.host.restart()
                    return None
                continue
            if msg[0] == "lost" or msg[2] == seq:
                return msg
            if msg[0] == "error" and msg[2] == -1:  # opening the role, or changing its settings, failed
                self.error = msg[3]
            # else an answer to a frame given up on: dropped
        return None
