"""Raw session recording: what the cameras and the tracker produced, before any resampling.

<sessions>/<id>/
  cam_<role>.mp4         H.264 (VideoToolbox if available, else libx264), one frame per captured frame
  cam_<role>.ts.parquet  frame_index, seq, t_cap_ns   (the true timing; the MP4 rate is nominal)
  poses.parquet          rows by `kind`: tracker (pov frames with world visibility, mami poses raw + filtered,
                         cubes, jaws) and arm (q_<joint> measured, cmd_<joint> commanded, every control tick)
  meta.json              source (mami | arms), the MAMIs and arms in use, task, times, cameras (uid, size,
                         intrinsics), arm bases, rig hash, versions, mock flag

Taps run on capture threads, so they only enqueue (bounded; a full queue drops and counts the frame).
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mami_lab.cameras.source import Frame, FrameSource

pa.table({"x": [0]})  # pyarrow loads pandas with its first table: now, not while an episode is being closed

_CODECS = ("h264_videotoolbox", "libx264")


def pick_codec() -> str:
    for c in _CODECS:
        try:
            av.codec.Codec(c, "w")
            return c
        except Exception:  # noqa: BLE001
            continue
    return "mpeg4"


class VideoWriter:
    """Encodes one camera's frames on its own thread. The tap (called on the capture thread) never blocks.

    With `size` known up front the encoder is opened before the first frame: opening a VideoToolbox session holds
    the GIL for ~100 ms, which would otherwise stall every capture thread right after `rec start`.
    """

    def __init__(
        self,
        path: Path,
        role: str,
        fps: float,
        codec: str | None = None,
        max_queue: int = 90,
        size: tuple[int, int] | None = None,
    ):
        self.path, self.role, self.fps = path, role, fps
        self.codec = codec or pick_codec()
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.rows: list[tuple[int, int, int]] = []  # frame_index, seq, t_cap_ns
        self.dropped = 0
        self.error: str | None = None
        self.size = size
        self.ready = threading.Event()
        self._container = self._stream = None
        self._thread = threading.Thread(target=self._run, name=f"rec:{role}", daemon=True)
        self._closed = threading.Event()
        self._thread.start()

    def tap(self, frame: Frame) -> None:
        if self._closed.is_set():
            return
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            self.dropped += 1

    def close(self, timeout: float = 30.0) -> None:
        self._closed.set()
        self.q.put(None)
        self._thread.join(timeout)

    def _open(self, w: int, h: int) -> None:
        w, h = w - (w % 2), h - (h % 2)
        self.size = (w, h)
        self._container = av.open(str(self.path), "w")
        st = self._container.add_stream(self.codec, rate=int(round(self.fps)))
        st.codec_context.width, st.codec_context.height = w, h
        st.codec_context.pix_fmt = "yuv420p"
        if self.codec == "h264_videotoolbox":
            # the raw file is the master that export re-encodes (AV1, crf 30): keep it well above that quality
            st.codec_context.bit_rate = int(min(20e6, w * h * self.fps * 0.3))
        elif self.codec == "libx264":
            st.codec_context.options = {"crf": "18", "preset": "veryfast"}
        st.codec_context.open()
        self._stream = st

    def _run(self) -> None:
        n = 0
        try:
            if self.size is not None:
                self._open(*self.size)
            self.ready.set()
            while True:
                fr = self.q.get()
                if fr is None:
                    break
                img = fr.image
                if self._stream is None:
                    self._open(img.shape[1], img.shape[0])
                w, h = self.size
                if img.shape[1] != w or img.shape[0] != h:
                    img = img[:h, :w] if img.shape[1] >= w and img.shape[0] >= h else cv2.resize(img, (w, h))
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
                vf.pts = n
                for pk in self._stream.encode(vf):
                    self._container.mux(pk)
                self.rows.append((n, fr.seq, fr.t_cap_ns))
                n += 1
            if self._stream is not None:
                for pk in self._stream.encode():
                    self._container.mux(pk)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.ready.set()
            if self._container is not None:
                self._container.close()

    def write_timestamps(self, path: Path) -> None:
        arr = np.array(self.rows, dtype=np.int64).reshape(-1, 3)
        pq.write_table(pa.table({"frame_index": arr[:, 0], "seq": arr[:, 1], "t_cap_ns": arr[:, 2]}), path)


@dataclass
class RawSession:
    root: Path
    meta: dict
    sources: dict[str, FrameSource]
    writers: dict[str, VideoWriter] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    t_start_ns: int | None = None
    t_stop_ns: int | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def on_rows(self, kind: str, rows: list[dict]) -> None:
        if self.t_start_ns is None or self.t_stop_ns is not None:
            return
        with self._lock:
            self.rows.extend(r for r in rows if r["t_ns"] >= self.t_start_ns)

    def start(self) -> None:
        from mami_lab.core.sync import now_ns

        self.root.mkdir(parents=True, exist_ok=False)
        codec = pick_codec()
        for role, src in self.sources.items():
            it = src.latest.get()
            size = (it.value.image.shape[1], it.value.image.shape[0]) if it is not None else None
            self.writers[role] = VideoWriter(self.root / f"cam_{role}.mp4", role, src.fps, codec, size=size)
        # encoders open before any frame is tapped, so the start of the episode is not stalled
        for w in self.writers.values():
            w.ready.wait(5.0)
        # opening them holds the GIL; capture threads then deliver a catch-up burst of frames with read-time stamps.
        # Let that pass (two frame periods of the slowest camera) so the episode starts on evenly spaced frames.
        slowest = min((s.fps for s in self.sources.values()), default=30.0)
        time.sleep(min(0.25, 2.0 / max(slowest, 1.0)))
        for role, src in self.sources.items():
            src.add_tap(self.writers[role].tap)
        self.t_start_ns = now_ns()
        self.meta.update(
            {"t_start_ns": self.t_start_ns, "wall_start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "codec": codec}
        )

    def stop(self) -> dict:
        from mami_lab.core.sync import now_ns

        self.t_stop_ns = now_ns()
        for role, src in self.sources.items():
            src.remove_tap(self.writers[role].tap)
        summary = {"cameras": {}}
        for role, w in self.writers.items():
            w.close()
            w.write_timestamps(self.root / f"cam_{role}.ts.parquet")
            ts = np.array([r[2] for r in w.rows], dtype=np.int64)
            gaps = 0
            if len(ts) > 1:
                d = np.diff(ts) / 1e9
                nominal = 1.0 / max(w.fps, 1e-3)
                gaps = int(np.sum(np.maximum(np.round(d / nominal) - 1, 0)))
            summary["cameras"][role] = {
                "frames": len(w.rows),
                "queue_drops": w.dropped,
                "gap_frames": gaps,
                "error": w.error,
            }
        with self._lock:
            rows = list(self.rows)
        write_rows(self.root / "poses.parquet", rows)
        self.meta.update(
            {
                "t_stop_ns": self.t_stop_ns,
                "duration_s": (self.t_stop_ns - self.t_start_ns) / 1e9,
                "wall_stop": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "recording": summary,
            }
        )
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=1, default=_json_default))
        return summary

    def discard(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def write_rows(path: Path, rows: list[dict]) -> None:
    cols: dict[str, list] = {}
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols[k] = []
                keys.append(k)
    for k in keys:
        if k in ("kind", "name"):
            cols[k] = [r.get(k) for r in rows]
        elif k == "t_ns":
            cols[k] = [int(r[k]) for r in rows]
        else:
            cols[k] = [np.nan if r.get(k) is None else float(r[k]) for r in rows]
    if not rows:
        cols = {"t_ns": [], "kind": [], "name": []}
    pq.write_table(pa.table(cols), path)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
