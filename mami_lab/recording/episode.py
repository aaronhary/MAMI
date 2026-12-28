"""Episode state machine: idle -> armed -> recording -> stopped -> (save | discard) -> idle.

save: QA on the resampled episode (about a second), then back to idle; the LeRobot v3 export is queued and runs
in a niced child process, one episode at a time and in order, so the next episode can be armed and recorded
meanwhile (`exporting` in the status counts queued + running exports; `episode.saved` fires when one is in the
dataset). discard: the raw session is deleted. Raw sessions are kept after export (they are the source of truth
for re-exports and replay).

An episode is made of the MAMIs (`source` mami: their poses, their cameras) or of the arms (`source` arms: joint
states, their cameras). Each source has its own dataset. The raw session holds poses and joints either way.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from mami_lab.cameras.source import FrameSource
from mami_lab.config import paths
from mami_lab.recording.export import (
    SOURCES,
    ExportConfig,
    dataset_mismatch,
    export_in_subprocess,
    load_session,
    resample_session,
)
from mami_lab.recording.qa import QAThresholds, run_qa
from mami_lab.recording.raw import RawSession


class RecError(RuntimeError):
    pass


@dataclass
class DatasetConfig:
    source: str = "mami"  # what the episodes are made of: mami | arms
    repo_ids: dict[str, str] = field(default_factory=lambda: {"mami": "local/mami-demos", "arms": "local/arm-demos"})
    fps: int = 30
    image_width: int = 640
    private: bool = True
    auto_export: bool = True

    @property
    def repo_id(self) -> str:
        return self.repo_ids[self.source]

    @repo_id.setter
    def repo_id(self, v: str) -> None:
        self.repo_ids[self.source] = v

    def root(self) -> Path:
        return paths.datasets_dir() / self.repo_id.replace("/", "__")

    def to_dict(self) -> dict:
        return {
            "repo_id": self.repo_id,
            "fps": self.fps,
            "image_width": self.image_width,
            "private": self.private,
            "auto_export": self.auto_export,
            "root": str(self.root()),
        }


@dataclass
class EpisodeManager:
    sources: Callable[[str], dict[str, FrameSource]]  # source -> cameras by role; raises RecError if not ready
    listeners: list[list]  # where rows come from: the tracker's and the control loop's listener lists
    meta_fn: Callable[[str], dict]
    rig_bundle_fn: Callable[[str], dict]
    emit: Callable[[str, dict], None]
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    qa: QAThresholds = field(default_factory=QAThresholds)
    state: str = "idle"
    task: str = ""
    session: RawSession | None = None
    last_summary: dict | None = None
    last_qa: dict | None = None
    episode_count: int = 0
    busy: str | None = None
    exporting: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _export_q: queue.Queue = field(default_factory=queue.Queue)
    _export_thread: threading.Thread | None = None

    def status(self) -> dict:
        t = 0.0
        if self.session is not None and self.session.t_start_ns and self.state == "recording":
            from mami_lab.core.sync import now_ns

            t = ((self.session.t_stop_ns or now_ns()) - self.session.t_start_ns) / 1e9
        return {
            "state": self.state,
            "source": self.dataset.source,
            "task": self.task,
            "t_s": round(t, 1),
            "episode": self.episode_count,
            "session": None if self.session is None else self.session.root.name,
            "busy": self.busy,
            "exporting": self.exporting,
            "last_qa": self.last_qa,
            "dataset": self.dataset.to_dict(),
        }

    def set_source(self, source: str) -> None:
        with self._lock:
            if source not in SOURCES:
                raise RecError(f"source is one of {', '.join(SOURCES)}")
            if self.state not in ("idle", "armed"):
                raise RecError(f"cannot change the source while {self.state}")
            self.dataset.source = source
        self.emit("rec.state", self.status())

    def _listen(self, sess: RawSession, on: bool) -> None:
        for fns in self.listeners:
            if on:
                fns.append(sess.on_rows)
            elif sess.on_rows in fns:
                fns.remove(sess.on_rows)

    def arm(self, task: str) -> None:
        with self._lock:
            if self.state not in ("idle", "armed"):
                raise RecError(f"cannot arm while {self.state}")
            if not task.strip():
                raise RecError('give a task, e.g. rec arm "pick the red cube"')
            self.task = task.strip()
            self.state = "armed"
        self.emit("rec.state", self.status())

    def start(self) -> None:
        with self._lock:
            if self.state != "armed":
                raise RecError('arm first: rec arm "<task>"')
            source = self.dataset.source
            srcs = self.sources(source)
            if not srcs:
                raise RecError("no cameras to record")
            meta = self.meta_fn(source)
            ds = self.dataset
            arms = meta["arms"] if source == "arms" else None
            if ds.auto_export and (why := dataset_mismatch(ds.root(), ds.repo_id, set(srcs), arms, ds.fps)):
                raise RecError(why)  # now, not after the episode
            sid = time.strftime("%Y%m%d_%H%M%S")
            root = paths.sessions_dir() / sid
            n = 1
            while root.exists():
                n += 1
                root = paths.sessions_dir() / f"{sid}_{n}"
            meta = {"task": self.task, "session": root.name, "source": source, **meta}
            sess = RawSession(root, meta, srcs)
            sess.start()
            self._listen(sess, True)
            self.session = sess
            self.state = "recording"
        self.emit("rec.state", self.status())

    def stop(self) -> dict:
        with self._lock:
            if self.state != "recording" or self.session is None:
                raise RecError("not recording")
            self._listen(self.session, False)
            self.last_summary = self.session.stop()
            self.state = "stopped"
        self.emit("rec.state", self.status())
        return self.last_summary

    def discard(self) -> None:
        with self._lock:
            if self.state == "recording":
                if self.session:
                    self._listen(self.session, False)
                    self.session.stop()
            if self.state not in ("recording", "stopped", "armed"):
                raise RecError(f"nothing to discard ({self.state})")
            if self.session is not None:
                self.session.discard()
            self.session = None
            self.state = "idle"
        self.emit("rec.state", self.status())

    def save(self, wait: bool = False) -> None:
        """QA now, export queued. wait=True blocks until this episode is in the dataset (tests, scripts)."""
        with self._lock:
            if self.state == "recording":
                pass
            elif self.state != "stopped" or self.session is None:
                raise RecError("nothing to save: rec stop first")
        if self.state == "recording":
            self.stop()
        with self._lock:
            sess = self.session
            summary = self.last_summary or {}
            task = self.task
            self.state = "saving"
            self.busy = "qa"
        self.emit("rec.state", self.status())
        done = threading.Event()
        th = threading.Thread(target=self._save_worker, args=(sess, summary, task, done), name="rec:save", daemon=True)
        th.start()
        if wait:
            th.join()
            done.wait()

    def export_session(self, name: str, wait: bool = False) -> None:
        """Queue the export of a raw session that is not in the dataset yet (after a failure, or auto_export off)."""
        root = paths.sessions_dir() / name
        if not (root / "meta.json").exists():
            raise RecError(f"no raw session {name}")
        if (root / "export.json").exists():
            raise RecError(f"{name} is already in the dataset (export.json exists)")
        meta = json.loads((root / "meta.json").read_text())
        qa = json.loads((root / "qa.json").read_text()) if (root / "qa.json").exists() else None
        done = threading.Event()
        result = {"session": name, **({"qa": qa} if qa else {})}
        self._enqueue_export(root, meta.get("task", ""), result, done, meta.get("source", "mami"))
        if wait:
            done.wait()

    def _export_config(self) -> ExportConfig:
        return ExportConfig(fps=self.dataset.fps, image_width=self.dataset.image_width)

    def _save_worker(self, sess: RawSession, summary: dict, task: str, done: threading.Event) -> None:
        result: dict = {"session": sess.root.name}
        queued = False
        try:
            res = resample_session(load_session(sess.root), self._export_config())
            qa = run_qa(res, summary, self.qa).to_dict()
            result["qa"] = qa
            self.last_qa = qa
            (sess.root / "qa.json").write_text(json.dumps(qa, indent=1))
            if not qa["ok"]:
                self.emit("qa.flagged", {"session": sess.root.name, "flags": qa["flags"]})
            if self.dataset.auto_export:
                self._enqueue_export(sess.root, task, result, done, sess.meta["source"])
                queued = True
            else:
                self.emit("episode.saved", {**result, "export": None, "note": "raw only (dataset.auto_export off)"})
        except Exception as e:  # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {e}"
            self.emit("episode.error", result)
        finally:
            with self._lock:
                self.busy = None
                self.session = None
                self.state = "idle"
            if not queued:
                done.set()
            self.emit("rec.state", self.status())

    def _enqueue_export(self, root: Path, task: str, result: dict, done: threading.Event, source: str) -> None:
        # the target dataset, export settings and rig/calibration are those of save time: a `set dataset.*` or a
        # recalibration while exports are queued must not redirect or relabel earlier episodes
        target = replace(self.dataset, source=source)
        job = {
            "root": root,
            "task": task,
            "result": result,
            "done": done,
            "repo_id": target.repo_id,
            "ds_root": target.root(),
            "cfg": self._export_config(),
            "rig": self.rig_bundle_fn(source),
        }
        with self._lock:
            self.exporting += 1
            if self._export_thread is None or not self._export_thread.is_alive():
                self._export_thread = threading.Thread(target=self._export_worker, name="rec:export", daemon=True)
                self._export_thread.start()
        self._export_q.put(job)
        self.emit("rec.progress", {"stage": "export", "session": root.name, "queued": self.exporting})

    def _export_worker(self) -> None:
        while True:
            job = self._export_q.get()
            root, result, done = job["root"], job["result"], job["done"]
            try:
                info = export_in_subprocess(root, job["repo_id"], job["ds_root"], job["task"], job["cfg"], job["rig"])
                (root / "export.json").write_text(json.dumps(info, indent=1))
                name, data = "episode.saved", {**result, "export": info}
            except Exception as e:  # noqa: BLE001
                name, data = "episode.error", {**result, "error": f"{type(e).__name__}: {e}"}
            with self._lock:  # the counts are right by the time anyone hears of it
                self.exporting -= 1
                self.episode_count += name == "episode.saved"
            try:
                self.emit(name, data)
                self.emit("rec.state", self.status())
            finally:
                done.set()


def push_dataset(cfg: DatasetConfig, token: str | None = None) -> dict:
    """Push the local dataset to the Hub (private by default), then make sure meta/rig.json is there."""
    from huggingface_hub import HfApi
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = cfg.root()
    if not (root / "meta" / "info.json").exists():
        raise RecError(f"no dataset at {root}")
    if cfg.repo_id.startswith("local/"):
        raise RecError("set a Hub repo id first: set dataset.repo_id <user>/<name>")
    ds = LeRobotDataset(cfg.repo_id, root=root)
    ds.push_to_hub(private=cfg.private)
    api = HfApi(token=token)
    have = api.file_exists(cfg.repo_id, "meta/rig.json", repo_type="dataset")
    uploaded = False
    if not have and (root / "meta" / "rig.json").exists():
        api.upload_file(
            path_or_fileobj=str(root / "meta" / "rig.json"),
            path_in_repo="meta/rig.json",
            repo_id=cfg.repo_id,
            repo_type="dataset",
        )
        uploaded = True
    return {
        "repo_id": cfg.repo_id,
        "private": cfg.private,
        "rig_json_in_push": have,
        "rig_json_uploaded_separately": uploaded,
    }
