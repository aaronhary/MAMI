"""Raw session -> one LeRobot v3 episode, made of the MAMIs' poses or of the arms' joints (meta.json: source).

One common clock at a fixed fps over the span all cameras cover. Images: the nearest captured frame per camera.

Source mami (robot-agnostic). Poses: lerp/slerp between the bracketing tracked samples (raw, unfiltered). A MAMI counts as tracked at a clock
tick when tracked samples exist within `max_gap_s` on both sides; otherwise its tracking flag is 0 and the last
known value is held. action[t] = state[t+1] (the last frame repeats).
  observation.images.<role>   video (h, w, 3) for each recorded camera role (wrist_left, wrist_right, pov)
  observation.state           float32[16]  per MAMI (left, right): x y z qx qy qz qw aperture_m, in W
  action                      float32[16]  the same layout at t+1
  observation.jaw_pos         float32[4]   left.s_l left.s_r right.s_l right.s_r (m, along the slide axis)
  observation.tracking        float32[2]   1 tracked, 0 lost (left, right)

Source arms (LeRobot's SO-101 layout: degrees, gripper 0..100). Joints are sampled every control tick and lerped.
  observation.images.<role>   video for each recorded camera role (robot_left, robot_right, pov)
  observation.state           float32[6n]  measured joints: <joint>.pos, or <arm>_<joint>.pos with two arms
  action                      float32[6n]  the joints commanded at the same tick (the measured ones while limp)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from mami_lab.core.se3 import quat_canonical
from mami_lab.perception.tracker import MAMI_NAMES, POSE_KEYS
from mami_lab.robots.arm import JOINTS

SOURCES = ("mami", "arms")
STATE_NAMES = [f"{m}.{k}" for m in MAMI_NAMES for k in (*POSE_KEYS, "aperture_m")]
JAW_NAMES = [f"{m}.{s}" for m in MAMI_NAMES for s in ("s_l", "s_r")]


@dataclass
class ExportConfig:
    fps: int = 30
    image_width: int = 640  # resized keeping the aspect ratio
    max_gap_s: float = 0.1
    # threads per camera encoder; kept low so an export running beside live capture doesn't starve it
    encoder_threads: int | None = 2


def joint_names(arms: list[str], joints: tuple[str, ...] | list[str] = JOINTS) -> list[str]:
    """LeRobot's names: plain for one arm (so_follower), prefixed for two (bi_so_follower)."""
    return [f"{a}_{j}.pos" if len(arms) > 1 else f"{j}.pos" for a in arms for j in joints]


def features_for(
    cams: dict[str, tuple[int, int]], arms: list[str] | None = None, joints: tuple[str, ...] | list[str] = JOINTS
) -> dict:
    """arms: the recorded arms of an arms episode; None: a MAMI episode. joints: the arms' (5 or 6 axes)."""
    names = STATE_NAMES if arms is None else joint_names(arms, joints)
    f = {
        "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
        "action": {"dtype": "float32", "shape": (len(names),), "names": names},
    }
    if arms is None:
        f["observation.jaw_pos"] = {"dtype": "float32", "shape": (4,), "names": JAW_NAMES}
        f["observation.tracking"] = {"dtype": "float32", "shape": (2,), "names": list(MAMI_NAMES)}
    for role, (h, w) in sorted(cams.items()):
        f[f"observation.images.{role}"] = {
            "dtype": "video",
            "shape": (h, w, 3),
            "names": ["height", "width", "channels"],
        }
    return f


def dataset_mismatch(root: Path, repo_id: str, roles: set[str], arms: list[str] | None, fps: int) -> str | None:
    """Why an episode cannot be added to the dataset at `root`: all its episodes have the same cameras and joints."""
    info = root / "meta" / "info.json"
    if not info.exists():
        return None
    d = json.loads(info.read_text(encoding="utf-8"))
    names = STATE_NAMES if arms is None else joint_names(arms)
    if list(d["features"]["observation.state"]["names"]) != names:
        robot = "mami" if arms is None else ("so_follower" if len(arms) == 1 else "bi_so_follower")
        return f"{repo_id} holds episodes of another kind ({d.get('robot_type')}, not {robot}): choose another dataset name"
    pre = "observation.images."
    have = {k.removeprefix(pre) for k in d["features"] if k.startswith(pre)}
    if have != roles:
        return (
            f"{repo_id} holds episodes with other cameras ({', '.join(sorted(have))}; "
            f"not {', '.join(sorted(roles))}): choose another dataset name"
        )
    if d["fps"] != fps:
        return f"{repo_id} has {d['fps']} frames per second, not {fps}: choose another dataset name"
    return None


def _target_size(w: int, h: int, width: int) -> tuple[int, int]:
    if w <= width:
        return w - w % 2, h - h % 2
    hh = int(round(h * width / w))
    return width, hh - hh % 2


def _slerp(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


def resample_track(t_s: np.ndarray, vals: np.ndarray, grid: np.ndarray, max_gap: float, quat_cols: slice | None = None):
    """Interpolate rows `vals` (n, d) sampled at t_s onto grid; returns (out (m, d), tracked (m,))."""
    m, d = len(grid), vals.shape[1] if vals.ndim == 2 else 1
    out = np.zeros((m, d))
    ok = np.zeros(m, dtype=bool)
    if len(t_s) == 0:
        return out, ok
    order = np.argsort(t_s)
    t_s, vals = t_s[order], vals[order]
    last = vals[0]
    for i, t in enumerate(grid):
        j = int(np.searchsorted(t_s, t))
        lo, hi = j - 1, j
        if 0 <= lo and hi < len(t_s) and t_s[hi] - t_s[lo] <= 2 * max_gap and t - t_s[lo] <= max_gap * 2:
            u = (t - t_s[lo]) / max(t_s[hi] - t_s[lo], 1e-9)
            v = vals[lo] + u * (vals[hi] - vals[lo])
            if quat_cols is not None:
                v[quat_cols] = _slerp(vals[lo][quat_cols], vals[hi][quat_cols], u)
            out[i], ok[i] = v, True
            last = v
        elif hi < len(t_s) and abs(t_s[hi] - t) <= max_gap / 2:
            out[i], ok[i] = vals[hi], True
            last = vals[hi]
        elif lo >= 0 and abs(t - t_s[lo]) <= max_gap / 2:
            out[i], ok[i] = vals[lo], True
            last = vals[lo]
        else:
            out[i] = last
    return out, ok


class _FrameStream:
    """Sequential decoder that returns frame k (non-decreasing k)."""

    def __init__(self, path: Path, size: tuple[int, int]):
        self.c = av.open(str(path))
        self.it = self.c.decode(video=0)
        self.k = -1
        self.cur: np.ndarray | None = None
        self.size = size

    def get(self, k: int) -> np.ndarray:
        while self.k < k:
            try:
                fr = next(self.it)
            except StopIteration:
                break
            self.k += 1
            if self.k >= k:
                img = fr.to_ndarray(format="rgb24")
                if (img.shape[1], img.shape[0]) != self.size:
                    img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
                self.cur = img
        if self.cur is None:
            raise RuntimeError("video has no frames")
        return self.cur

    def close(self) -> None:
        self.c.close()


def load_session(session: Path) -> dict:
    meta = json.loads((session / "meta.json").read_text())
    cams = {}
    for p in sorted(session.glob("cam_*.ts.parquet")):
        role = p.name[len("cam_") : -len(".ts.parquet")]
        t = pq.read_table(p).to_pydict()
        cams[role] = {"t_s": np.asarray(t["t_cap_ns"], dtype=np.int64) / 1e9, "mp4": session / f"cam_{role}.mp4"}
    rows = pq.read_table(session / "poses.parquet").to_pandas() if (session / "poses.parquet").exists() else None
    return {"meta": meta, "cams": cams, "rows": rows}


def resample_session(sess: dict, cfg: ExportConfig) -> dict:
    cams = sess["cams"]
    if not cams:
        raise ValueError("session has no camera streams")
    t0 = max(c["t_s"][0] for c in cams.values() if len(c["t_s"]))
    t1 = min(c["t_s"][-1] for c in cams.values() if len(c["t_s"]))
    if t1 - t0 < 2.0 / cfg.fps:
        raise ValueError("session too short")
    grid = np.arange(t0, t1, 1.0 / cfg.fps)
    frame_idx = {}
    for role, c in cams.items():
        ts = c["t_s"]
        j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
        pick = np.where(np.abs(ts[j - 1] - grid) <= np.abs(ts[j] - grid), j - 1, j)
        frame_idx[role] = pick
    clock = {"grid": grid, "frame_idx": frame_idx}
    if sess["meta"].get("source", "mami") == "arms":
        return clock | _resample_arms(sess, grid, cfg)
    return clock | _resample_mamis(sess, grid, cfg)


def _resample_arms(sess: dict, grid: np.ndarray, cfg: ExportConfig) -> dict:
    arms = list(sess["meta"]["arms"])
    joints = list(sess["meta"].get("joints") or JOINTS)
    rows = sess["rows"]
    state, action, sampled = [], [], []
    for a in arms:
        r = None if rows is None or not len(rows) else rows[(rows["kind"] == "arm") & (rows["name"] == a)]
        if r is None or not len(r):
            raise ValueError(f"no joint data of {a}: was it connected?")
        t = r["t_ns"].to_numpy() / 1e9
        for out, prefix in ((state, "q_"), (action, "cmd_")):
            vals, ok = resample_track(t, r[[prefix + j for j in joints]].to_numpy(float), grid, cfg.max_gap_s)
            out.append(vals)
        sampled.append(ok)
    return {
        "arms": arms,
        "joints": joints,
        "state": np.hstack(state).astype(np.float32),
        "action": np.hstack(action).astype(np.float32),
        "tracking": np.stack(sampled, axis=1).astype(np.float32),
    }


def _resample_mamis(sess: dict, grid: np.ndarray, cfg: ExportConfig) -> dict:
    rows = sess["rows"]
    used = sess["meta"].get("mamis", MAMI_NAMES)  # single-arm layout: only one MAMI counts
    state = np.zeros((len(grid), len(STATE_NAMES)))
    jaw = np.zeros((len(grid), 4))
    tracking = np.zeros((len(grid), 2))
    jaw_q: dict[str, int | None] = {}
    for mi, m in enumerate(MAMI_NAMES):
        if rows is not None and len(rows) and m in used:
            r = rows[(rows["kind"] == "mami") & (rows["name"] == m)]
            vals = r[list(POSE_KEYS)].to_numpy(float) if len(r) else np.zeros((0, 7))
            pose, ok = resample_track(r["t_ns"].to_numpy() / 1e9, vals, grid, cfg.max_gap_s, slice(3, 7))
            j = rows[(rows["kind"] == "jaw") & (rows["name"] == m)]
            jv = j[["aperture", "jaw_l", "jaw_r"]].to_numpy(float) if len(j) else np.zeros((0, 3))
            jaws, _ = resample_track(j["t_ns"].to_numpy() / 1e9, jv, grid, cfg.max_gap_s * 2)
            jaw_q[m] = int(np.nanmax(j["q"].to_numpy(float))) if len(j) and "q" in j.columns else None
        else:
            pose, ok, jaws = np.zeros((len(grid), 7)), np.zeros(len(grid), bool), np.zeros((len(grid), 3))
            jaw_q[m] = None
        if ok.any():
            pose[:, 3:7] = np.array(
                [quat_canonical(q) if np.linalg.norm(q) > 0 else [0, 0, 0, 1.0] for q in pose[:, 3:7]]
            )
        else:
            pose[:, 6] = 1.0
        state[:, mi * 8 : mi * 8 + 7] = pose
        state[:, mi * 8 + 7] = jaws[:, 0]
        jaw[:, mi * 2 : mi * 2 + 2] = jaws[:, 1:3]
        tracking[:, mi] = ok
    action = np.vstack([state[1:], state[-1:]])
    return {
        "state": state.astype(np.float32),
        "action": action.astype(np.float32),
        "jaw_pos": jaw.astype(np.float32),
        "tracking": tracking.astype(np.float32),
        "jaw_quality": jaw_q,  # worst JAW_QUALITY code per MAMI in the episode (None: no jaw rows)
    }


def _quiet_svt() -> None:
    # SVT-AV1 prints a 20-line banner per encoder straight to stderr; keep only its warnings and errors
    os.environ.setdefault("SVT_LOG", "2")


def export_episode(
    session: Path, repo_id: str, root: Path, task: str, cfg: ExportConfig | None = None, rig_bundle: dict | None = None
) -> dict:
    """Append the session as one episode to the dataset at `root` (created on first use)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = cfg or ExportConfig()
    _quiet_svt()
    sess = load_session(session)
    res = resample_session(sess, cfg)
    sizes = {}
    for role, c in sess["cams"].items():
        cont = av.open(str(c["mp4"]))
        st = cont.streams.video[0]
        w, h = st.codec_context.width, st.codec_context.height
        cont.close()
        sizes[role] = _target_size(w, h, cfg.image_width)
    arms = res.get("arms")
    feats = features_for({r: (s[1], s[0]) for r, s in sizes.items()}, arms, res.get("joints") or JOINTS)
    robot = "mami" if arms is None else ("so_follower" if len(arms) == 1 else "bi_so_follower")
    # Stream frames straight into per-camera encoder threads (no PNG round-trip, no process pool, so nothing
    # re-imports __main__). Offline conversion must never drop a frame: block on a full queue instead.
    enc = {
        "streaming_encoding": True,
        "encoder_drop_on_full": False,
        "encoder_threads": cfg.encoder_threads,
    }
    if (root / "meta" / "info.json").exists():
        if why := dataset_mismatch(root, repo_id, set(sizes), arms, cfg.fps):
            raise ValueError(why)
        ds = LeRobotDataset.resume(repo_id, root=root, **enc)
    else:
        ds = LeRobotDataset.create(
            repo_id, fps=cfg.fps, features=feats, root=root, robot_type=robot, use_videos=True, **enc
        )
    streams = {r: _FrameStream(c["mp4"], sizes[r]) for r, c in sess["cams"].items()}
    try:
        for i in range(len(res["grid"])):
            frame = {
                "observation.state": res["state"][i],
                "action": res["action"][i],
                "task": task,
            }
            if arms is None:
                frame["observation.jaw_pos"] = res["jaw_pos"][i]
                frame["observation.tracking"] = res["tracking"][i]
            for r, s in streams.items():
                frame[f"observation.images.{r}"] = s.get(int(res["frame_idx"][r][i]))
            ds.add_frame(frame)
        ds.save_episode()
        episode_index = ds.num_episodes - 1 if hasattr(ds, "num_episodes") else None
    finally:
        for s in streams.values():
            s.close()
        ds.finalize()
    if rig_bundle is not None:
        (root / "meta").mkdir(parents=True, exist_ok=True)
        (root / "meta" / "rig.json").write_text(json.dumps(rig_bundle, indent=1, default=str))
    return {
        "frames": len(res["grid"]),
        "episode_index": episode_index,
        "root": str(root),
        "repo_id": repo_id,
        "tracked_frac": res["tracking"].mean(axis=0).round(3).tolist(),
    }


# ---------------------------------------------------------------------------------------------- subprocess
def export_in_subprocess(
    session: Path,
    repo_id: str,
    root: Path,
    task: str,
    cfg: ExportConfig,
    rig_bundle: dict | None,
    timeout_s: float = 1800,
) -> dict:
    """Run export_episode in a child process at lower priority.

    Encoding three AV1 streams in the bridge process would compete for the GIL with capture, perception and the
    control loop (slower export, and frame drops if the next episode is already recording)."""
    import subprocess

    args = [sys.executable, "-m", "mami_lab.recording.export", str(session), repo_id, str(root), task]
    args += ["--fps", str(cfg.fps), "--width", str(cfg.image_width), "--max-gap", str(cfg.max_gap_s)]
    if rig_bundle is not None:
        rig_path = session / "rig_bundle.json"
        rig_path.write_text(json.dumps(rig_bundle, indent=1, default=str))
        args += ["--rig", str(rig_path)]
    env = dict(os.environ, SVT_LOG=os.environ.get("SVT_LOG", "2"))

    if sys.platform == "win32":
        low = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    else:
        low = {"preexec_fn": lambda: os.nice(10)}  # runs in the child before exec
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, env=env, check=False, **low)
    if p.returncode != 0:
        tail = "\n".join((p.stderr or "").strip().splitlines()[-8:])
        raise RuntimeError(f"export failed (exit {p.returncode}): {tail}")
    for line in reversed((p.stdout or "").strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError("export printed no result")


def _main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="export one raw session as an episode of a LeRobot v3 dataset")
    ap.add_argument("session", type=Path)
    ap.add_argument("repo_id")
    ap.add_argument("root", type=Path)
    ap.add_argument("task")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--max-gap", type=float, default=0.1)
    ap.add_argument("--rig", type=Path, default=None)
    a = ap.parse_args()
    cfg = ExportConfig(fps=a.fps, image_width=a.width, max_gap_s=a.max_gap)
    rig = json.loads(a.rig.read_text()) if a.rig else None
    info = export_episode(a.session, a.repo_id, a.root, a.task, cfg, rig)
    print(json.dumps(info, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
