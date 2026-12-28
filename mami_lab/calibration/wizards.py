"""Calibration wizards: collect -> solve -> save, driven by commands (`cal <kind> ...`) and shown in the UI.

intrinsics <cam>  ChArUco views (auto-captured when the board moves); fisheye model for wrist cameras.
cube <name>       tag -> face/rotation mapping from views of one cube (cube mapping wizard, brief 2a.5).
refine <name>     bundle adjustment of the tag poses on a mapped cube, kept only if held-out error drops.
world             W from one view of the world cube on the table (z up, x to the camera's right, origin under the cube).
base <arm>        hand-eye registration: a cube on the gripper, the arm moved by hand (torque off) to N poses.
jaw <mami>        gripper opening from the tags' places in the wrist picture: open and close it once.
mount <mami>      camera mount pose T_C_M from wrist views at a known aperture; needs a calibrated lens.
joints <arm>      motor calibration (LeRobot's): the middle and the range of every joint, moved by hand.
gripper <arm>     the gripper's part of that alone: its motor moves it while a button is held, both ends are marked.
None of them moves an arm; the gripper's motor moves only while a button is held (also within `joints`).
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from mami_lab.calibration.base_registration import register_base
from mami_lab.calibration.cube_mapping import CubeWatch, map_cube, on_one_cube, refine_cube, turned
from mami_lab.calibration.gripper import GripperJog
from mami_lab.calibration.intrinsics import BoardSpec, CharucoCollector
from mami_lab.config import paths
from mami_lab.config.rig import CubeModel, load_cubes, save_cubes
from mami_lab.perception.camera_model import save_intrinsics
from mami_lab.perception.cube import tag_size_px
from mami_lab.perception.jaw import JawSweep
from mami_lab.perception.tracker import WorldDef, world_from_view
from mami_lab.robots.arm import ENCODER_STEPS
from mami_lab.robots.kinematics import GripperMap


class WizardError(RuntimeError):
    pass


@dataclass
class Wizard:
    kind: str
    target: str
    rt: object
    state: str = "collecting"  # collecting | solved | saved | cancelled | failed
    samples: int = 0
    need: int = 1
    message: str = ""
    result: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "target": self.target,
            "state": self.state,
            "samples": self.samples,
            "need": self.need,
            "message": self.message,
            "result": self.result,
        }

    def capture(self) -> dict:
        raise WizardError(f"{self.kind}: captures automatically")

    def solve(self) -> dict:
        raise NotImplementedError

    def save(self) -> dict:
        raise NotImplementedError

    def cancel(self) -> None:
        self.state = "cancelled"
        self.stop()

    def stop(self) -> None:
        pass


# ---------------------------------------------------------------------------- intrinsics
class IntrinsicsWizard(Wizard):
    def __init__(self, rt, role: str, spec: BoardSpec | None = None):
        super().__init__("intrinsics", role, rt, need=15)
        src = rt.cameras.get(role)
        if src is None:
            raise WizardError(f"no camera with role {role}")
        self.src = src
        self.model = "fisheye" if role.startswith("wrist") else "pinhole"
        self.collector = CharucoCollector(spec or BoardSpec())
        self.intr = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cal:intr:{role}", daemon=True)
        self._thread.start()
        self.message = f"show the ChArUco board ({self.collector.spec.squares_x}x{self.collector.spec.squares_y}) at many angles and distances"

    def _run(self) -> None:
        import cv2

        seq = 0
        while not self._stop.is_set():
            item = self.src.latest.wait_newer(seq, timeout=0.5)
            if item is None:
                continue
            seq = item.seq
            gray = cv2.cvtColor(item.value.image, cv2.COLOR_BGR2GRAY)
            n = self.collector.add(gray, min_move_px=0.04 * gray.shape[1])
            if n:
                self.samples = len(self.collector.obj)
                self.rt.event("calib.progress", self.status())
            time.sleep(0.25)

    def stop(self) -> None:
        self._stop.set()

    def solve(self) -> dict:
        self.stop()
        self.intr = self.collector.calibrate(self.model)
        self.state = "solved"
        self.result = {
            "model": self.intr.model,
            "rms_px": round(self.intr.rms, 3),
            "fx": round(float(self.intr.K[0, 0]), 1),
            "fy": round(float(self.intr.K[1, 1]), 1),
            "cx": round(float(self.intr.K[0, 2]), 1),
            "cy": round(float(self.intr.K[1, 2]), 1),
            "views": self.samples,
            "ok": self.intr.rms < 1.0,
        }
        self.message = f"rms {self.intr.rms:.3f} px over {self.samples} views" + (
            "" if self.intr.rms < 1.0 else " (high: recapture?)"
        )
        return self.result

    def save(self) -> dict:
        if self.intr is None:
            raise WizardError("solve first")
        p = save_intrinsics(
            self.src.uid,
            self.intr,
            {
                "role": self.target,
                "board": self.collector.spec.__dict__ | {"dictionary": int(self.collector.spec.dictionary)},
            },
        )
        self.rt.intrinsics.invalidate(self.src.uid)
        self.state = "saved"
        return {"path": str(p)}


# ---------------------------------------------------------------------------- cube mapping / refinement
class _PovCollector(Wizard):
    """Collects POV tag detections (one list per frame) while at least `min_tags` cube tags are visible and the cube
    hardly moves: a fast one is blurred, and its tags are not where the corners say."""

    min_tags = 2
    MAX_SPEED = 1.0  # tag edges per second

    def __init__(self, kind, target, rt, need: int, ids: set[int] | None = None, exclude: set[int] | None = None):
        super().__init__(kind, target, rt, need=need)
        self.ids, self.exclude = ids, exclude or set()
        self.frames: list = []
        self._last_t = 0.0
        self._before: tuple[int, dict[int, np.ndarray]] = (0, {})  # capture time and corners of the previous frame
        self._fast_t = 0.0
        w = rt.workers.get("pov")
        if w is None:
            raise WizardError("no POV camera running")
        self.worker = w
        w.listeners.append(self._on_obs)

    def _on_obs(self, obs) -> None:
        if self.state != "collecting":
            return
        dets = [d for d in obs.dets if d.tag_id not in self.exclude and (self.ids is None or d.tag_id in self.ids)]
        (t0, before), now = self._before, {d.tag_id: d.corners for d in dets}
        self._before = (obs.t_cap_ns, now)
        if len(dets) < self.min_tags or time.monotonic() - self._last_t < 0.2:
            return
        dt = (obs.t_cap_ns - t0) / 1e9
        if not before.keys() & now.keys() or not 0 < dt < 0.5:
            return  # just came into view
        moved = [np.linalg.norm(now[k] - before[k], axis=1).mean() / tag_size_px(now[k]) for k in now if k in before]
        if max(moved) / dt > self.MAX_SPEED:
            self._fast_t = time.monotonic()
            return
        self._take(dets)
        self._last_t = time.monotonic()
        if self.samples % 5 == 0:
            self.rt.event("calib.progress", self.status())

    def _take(self, dets: list) -> None:
        self.frames.append(dets)
        self.samples = len(self.frames)

    def status(self) -> dict:
        now = time.monotonic()
        fast = self.state == "collecting" and now - self._fast_t < 1.0 and now - self._last_t > 0.6
        return {**super().status(), "fast": fast}

    def stop(self) -> None:
        if self._on_obs in self.worker.listeners:
            self.worker.listeners.remove(self._on_obs)

    def _intr(self):
        src = self.rt.cameras.get("pov")
        w, h = src.stats.size or (src.width, src.height)
        return self.rt.intrinsics.get(src.uid, "pov", w, h)


class CubeMapWizard(_PovCollector):
    def __init__(self, rt, name: str, anchor_id: int | None = None, anchor_face: str = "+x"):
        others = {tid for n, m in rt.cube_models.items() if n != name for tid in m.T_K_tag}
        super().__init__("cube", name, rt, need=40, exclude=others)
        self.anchor_id, self.anchor_face = anchor_id, anchor_face
        self.on_mami = name in rt.tracker.mami_cubes
        self.mapping = None
        self.top: int | None = None  # on a MAMI: the tag that faces up
        self.same_frame = False  # the cube frame is the one of the mapping it replaces
        self._watch: CubeWatch | None = None
        self.message = f"rotate the '{name}' cube slowly so every pair of neighbouring tiles is seen together"

    def _take(self, dets: list) -> None:
        super()._take(dets)
        self._watch = self._watch or CubeWatch(self._intr(), self.rt.rig.cube)
        self._watch.add(dets)

    def status(self) -> dict:
        sides = {"seen": self._watch.sides() if self._watch else 0, "need": 5 if self.on_mami else 2}
        return {**super().status(), "sides": sides}

    def solve(self) -> dict:
        self.stop()
        frames, others = on_one_cube(self.frames, self._intr(), self.rt.rig.cube)
        if others:
            self.rt.log("info", "calib", f"ignored tags {others}: not on the cube that was turned")
        res = map_cube(frames, self._intr(), self.rt.rig.cube, self.anchor_face, self.anchor_id)
        self.mapping = res
        if res.ok:
            self._orient()
        self._report()
        if not res.ok:
            self._keep_frames()
        return self.result

    def _keep_frames(self) -> None:
        """What the camera read (corners, no pictures), to find out later why the mapping failed."""
        intr = self._intr()
        p = paths.data_dir() / "calibration" / f"cube_{self.target}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            frames = [[[d.tag_id, np.round(d.corners, 2).tolist()] for d in f] for f in self.frames]
            p.write_text(json.dumps({"intrinsics": intr.to_dict(), "result": self.result, "frames": frames}))
        except OSError as e:
            self.rt.log("warn", "calib", f"could not keep the tag corners: {e}")
            return
        self.rt.log("info", "calib", f"tag corners of the failed calibration: {p}")

    def _orient(self) -> None:
        """The views fix the cube only up to its 24 orientations. Keep the one of the previous mapping; on a MAMI the
        mount side has no tag, and the tag on top says which way round it is."""
        res, mami = self.mapping, self.rt.rig.mami
        old = self.rt.cube_models.get(self.target)
        old = dict(old.placement) if old is not None else {}
        ways = [res.placements] if self.anchor_id is not None else turned(res.placements, self.rt.rig.cube)
        if self.on_mami:
            ways = [w for w in ways if mami.mount_face not in {p.face for p in w.values()}]
            if len(res.placements) != 5 or not ways:
                n = len(res.placements)
                res.problems.append(
                    f"tag on the mount side {mami.mount_face}" if n == 5 else f"{n} of the 5 sides with a tag were seen"
                )
                res.ok = False
                return
        same = [w for w in ways if {k: (p.face, p.rot) for k, p in w.items()} == old]
        self.same_frame = bool(same)
        res.placements = (same or ways)[0]
        if self.on_mami and (same or self.anchor_id is not None):
            self.top = next(k for k, p in res.placements.items() if p.face == mami.top_face)

    def _sides(self) -> list[int]:
        """On a MAMI: the tags of which one faces up."""
        mount = self.rt.rig.mami.mount_face
        return sorted(k for k, p in self.mapping.placements.items() if p.face[1] != mount[1])

    def set_top(self, tag: int) -> dict:
        if not self.on_mami or self.state != "solved":
            raise WizardError("only after solving the cube of a MAMI")
        if tag not in self._sides():
            raise WizardError(f"tag {tag} is not on one of the four sides: {self._sides()}")
        mami = self.rt.rig.mami
        self.mapping.placements = next(
            w
            for w in turned(self.mapping.placements, self.rt.rig.cube)
            if w[tag].face == mami.top_face and mami.mount_face not in {p.face for p in w.values()}
        )
        self.top = tag
        self._report()
        return self.result

    def _report(self) -> None:
        res = self.mapping
        self.state = "solved" if res.ok else "failed"
        self.result = {
            "ok": res.ok,
            "root": res.root,
            "frame_rms_px": round(res.frame_rms_px, 3),
            "problems": res.problems,
            "placements": {
                int(k): {
                    "face": p.face,
                    "rot": p.rot,
                    "residual_mm": round(p.residual_mm, 2),
                    "residual_deg": round(p.residual_deg, 2),
                    "n_obs": p.n_obs,
                    "fit": p.fit,
                }
                for k, p in res.placements.items()
            },
        }
        if res.intr is not None:
            self.result["hfov_deg"] = round(res.intr.hfov_deg, 1)
        self.message = "ok" if res.ok else "refused: " + "; ".join(res.problems)
        if res.ok and self.on_mami:
            self.result |= {"sides": self._sides(), "top": self.top}
            if self.top is None:
                tags = ", ".join(map(str, self._sides()))
                self.message = f"hold the MAMI level, its camera on top. Which tag faces up ({tags})? cal top <tag>"

    def save(self) -> dict:
        if self.mapping is None or not self.mapping.ok:
            raise WizardError("nothing valid to save (residuals too large or not solved)")
        if self.on_mami and self.top is None:
            raise WizardError("which tag faces up? cal top <tag>")
        p = paths.config_dir() / "cubes.yaml"
        data = (yaml.safe_load(p.read_text()) or {}).get("cubes", {}) if p.exists() else {}
        data[self.target] = {"tags": self.mapping.to_yaml(), "frame_rms_px": round(self.mapping.frame_rms_px, 3)}
        save_cubes(data)
        if (intr := self.mapping.intr) is not None:
            uid = self.rt.cameras.get("pov").uid
            save_intrinsics(uid, intr, {"role": "pov", "from": f"the views of the '{self.target}' cube (cal cube)"})
            self.rt.intrinsics.invalidate(uid)
        self.rt.reload_cubes()
        world = self.rt.tracker.world
        if self.target == world.cube and world.confirmed and not self.same_frame:
            # the origin was measured in the old cube frame
            wd = WorldDef(world.cube, world.T_K_W, confirmed=False)
            wd.save()
            self.rt.set_world(wd)
            self.rt.log("warn", "calib", "the world cube's tags changed: set the world origin again (cal world)")
        self.state = "saved"
        return {"path": str(p), "tags": sorted(self.mapping.placements)}


class RefineWizard(_PovCollector):
    def __init__(self, rt, name: str):
        model: CubeModel | None = rt.cube_models.get(name)
        if model is None:
            raise WizardError(f"cube '{name}' is not mapped yet (cal cube {name})")
        super().__init__("refine", name, rt, need=60, ids=set(model.T_K_tag))
        self.model = model
        self.ref = None
        self.message = f"move the '{name}' cube through many views; about 60 frames"

    def solve(self) -> dict:
        self.stop()
        self.ref = refine_cube(self.model, self.frames, self._intr())
        self.state = "solved"
        self.result = {
            "accepted": self.ref.accepted,
            "heldout_rms_cad": round(self.ref.heldout_rms_cad, 3),
            "heldout_rms_refined": round(self.ref.heldout_rms_refined, 3),
            "deviations": {
                int(k): {"mm": round(v[0], 2), "deg": round(v[1], 2)} for k, v in self.ref.deviations.items()
            },
        }
        self.message = (
            "refined geometry lowers held-out error"
            if self.ref.accepted
            else "refined geometry does not help: keeping CAD"
        )
        return self.result

    def save(self) -> dict:
        if self.ref is None:
            raise WizardError("solve first")
        p = paths.config_dir() / "cubes.yaml"
        data = (yaml.safe_load(p.read_text()) or {}).get("cubes", {})
        entry = data[self.target]
        entry["refined"] = {int(k): np.round(v, 7).tolist() for k, v in self.ref.T_K_tag.items()}
        entry["use_refined"] = bool(self.ref.accepted)
        entry["refinement"] = self.result
        save_cubes(data)
        self.rt.reload_cubes()
        self.state = "saved"
        return {"use_refined": entry["use_refined"]}


# ---------------------------------------------------------------------------- world
class WorldWizard(Wizard):
    def __init__(self, rt, cube: str = "world"):
        super().__init__("world", cube, rt, need=1)
        if cube not in rt.cube_models:
            raise WizardError(f"cube '{cube}' is not mapped (cal cube {cube})")
        self.proposal = None
        self.message = "place the world cube on the table in view of the POV camera, then: cal capture"

    def capture(self) -> dict:
        w = self.rt.workers.get("pov")
        item = w.out.get() if w else None
        if item is None or self.target not in item.value.cubes:
            raise WizardError(f"the '{self.target}' cube is not visible")
        seen = item.value.cubes[self.target]
        if seen.n_tags < 2:  # one tag alone fits almost as well mirrored
            raise WizardError("turn the world cube until the camera reads two of its sides")
        faces = {f for f, _ in self.rt.cube_models[self.target].placement.values()}
        self.proposal = world_from_view(seen.T_C_obj, self.rt.rig.cube.edge, faces)
        self.samples = 1
        self.state = "solved"
        self.result = {
            "T_K_W": np.round(self.proposal, 6).tolist(),
            "note": "z up, x to the camera's right, origin on the table under the cube",
        }
        return self.result

    def solve(self) -> dict:
        return self.capture()

    def save(self) -> dict:
        if self.proposal is None:
            raise WizardError("capture first")
        wd = WorldDef(self.target, self.proposal, confirmed=True)
        wd.save()
        self.rt.set_world(wd)
        self.state = "saved"
        return {"path": str(WorldDef.path())}


# ---------------------------------------------------------------------------- base registration
class BaseWizard(Wizard):
    def __init__(self, rt, arm: str, cube: str = "calib"):
        super().__init__("base", arm, rt, need=8)
        if arm not in rt.control.arms:
            raise WizardError(f"no arm '{arm}'")
        if cube not in rt.cube_models:
            raise WizardError(f"map the tags of the arm cube first (cal cube {cube})")
        if not rt.tracker.world.confirmed:
            raise WizardError("set the world origin first (cal world)")
        self.cube = cube
        self.F: list[np.ndarray] = []
        self.C: list[np.ndarray] = []
        self.poses: list[dict[str, float]] = []  # joints of the captured ones
        self.tried = 0  # poses held still for a capture, seen well or not
        self.reg = None
        self.message = (
            f"fix the '{cube}' cube to the {arm} gripper, turn torque off, move the arm by hand to a new pose "
            f"and run `cal capture` (8+ varied poses)"
        )

    def capture(self) -> dict:
        ch = self.rt.control.arms[self.target]
        if ch.q is None or ch.kin is None:
            raise WizardError("arm not connected / no joint reading")
        before = ch.q
        time.sleep(0.4)  # joints and camera see the same pose only while the arm stands still
        body = [j for j in ch.arm.joints if j != "gripper"]
        if ch.q is None or max(abs(ch.q[j] - before[j]) for j in body) > 0.5:
            raise WizardError("hold the arm still while capturing")
        q = dict(ch.q)
        if any(max(abs(q[j] - p[j]) for j in body) < 10 for p in self.poses):
            raise WizardError("this pose is captured already: move the arm to a new one")
        self.tried += 1
        snap = self.rt.tracker.snapshot()
        c = snap["cubes"].get(self.cube)
        if not c or c["state"] != "tracked" or c["T_W"] is None:
            raise WizardError(f"cube '{self.cube}' not tracked in W (world cube visible?)")
        if c["n_tags"] < 2:
            # one tag alone fits almost as well mirrored, tens of degrees off
            raise WizardError(f"turn the arm until the camera reads two sides of the '{self.cube}' cube")
        from mami_lab.core.se3 import pose7_to_T

        self.poses.append(q)
        self.F.append(ch.kin.fk(q))
        self.C.append(pose7_to_T(np.asarray(c["T_W"])))
        self.samples = len(self.F)
        self.rt.event("calib.progress", self.status())
        return {"samples": self.samples}

    def solve(self) -> dict:
        self.reg = register_base(self.F, self.C)
        self.state = "solved"
        self.result = {
            "rms_mm": round(self.reg.rms_mm, 2),
            "residual_mm": [round(v, 2) for v in self.reg.residual_mm],
            "residual_deg": [round(v, 2) for v in self.reg.residual_deg],
            "ok": self.reg.rms_mm < 5.0 and max(self.reg.residual_deg) < 5.0,
        }
        self.message = f"error {self.reg.rms_mm:.1f} mm over {len(self.F)} poses"
        return self.result

    def save(self) -> dict:
        if self.reg is None:
            raise WizardError("solve first")
        self.rt.save_base(self.target, self.reg.T_W_base, self.reg.rms_mm)
        self.state = "saved"
        return {"arm": self.target}


# ---------------------------------------------------------------------------- motor calibration
class JointsWizard(Wizard):
    """`lerobot-calibrate` as a wizard: capture with every joint in the middle of its range, then move each joint
    through its whole range. Saved as the LeRobot calibration of the arm's id. The arm is limp throughout; the gripper
    may be moved by its motor instead (calibration/gripper.py)."""

    # Travel from which a joint counts as moved through its range: 70 % of what an SO-101 can do. LeRobot takes the
    # middle of the measured range as 0 deg, so half a range would put the zero off. A gripper may be a different one.
    MIN_DEG = {"shoulder_pan": 154, "shoulder_lift": 140, "elbow_flex": 136, "wrist_flex": 133, "gripper": 50}
    # The 6-axis arm's stops are known (kinematics6.py), and its angles count from them: it has to have been at both.
    # Measured on it: pan 214-217, lift 207-209, elbow 189-200, wrist flex 204-206, wrist roll 333-345 deg (two tabs, 332
    # in the CAD).
    MIN_DEG_6 = {"shoulder_pan": 200, "shoulder_lift": 197, "elbow_flex": 180, "wrist_flex": 194, "wrist_roll": 325}
    MIN_DEG_6["gripper"] = MIN_DEG["gripper"]
    MAX_DEG = 354  # more is more than its stops allow: turned on past the encoder's end

    def __init__(self, rt, arm: str):
        if arm not in rt.control.arms:
            raise WizardError(f"no arm '{arm}'")
        self.arm = rt.control.arms[arm].arm
        self.ranged = self.arm.ranged  # without the gripper while its servo is not fitted
        super().__init__("joints", arm, rt, need=len(self.ranged))
        self.min_deg = self.MIN_DEG_6 if self.arm.spec.axes == 6 else self.MIN_DEG
        self.jog = GripperJog(self.arm) if "gripper" in self.ranged else None
        self.phase = "middle"  # middle | range
        self.now: dict[str, int] = {}
        self.lo: dict[str, int] = {}
        self.hi: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._op(self.arm.cal_begin)
        self.message = "put every joint in the middle of its range, then: cal capture"

    def _op(self, fn, *args):
        """On the control thread: it owns the serial ports."""
        try:
            return self.rt.control.submit(lambda loop: fn(*args)).result(20)
        except Exception as e:  # noqa: BLE001 - serial errors of any kind end up in the UI
            who = "" if str(e).startswith(f"{self.target}: ") else f"{self.target}: "
            raise WizardError(f"{who}{e}") from None

    def status(self) -> dict:
        done = set(self._done())
        joints = {  # every servo, in chain order; the wrist twist turns all the way round: no end stops to find
            j: {
                **self._shown(j),
                "deg": self._deg(j),
                "need": self.min_deg.get(j),
                "done": j in done or j not in self.ranged,
                "free": j not in self.ranged,
            }
            for j in self.arm.motors
            if j in self.now
        }
        grip = self.jog.status() if self.jog is not None and self.phase == "range" else None
        return {**super().status(), "phase": self.phase, "steps": ENCODER_STEPS, "joints": joints, "grip": grip}

    def _deg(self, j: str) -> int:
        return round((self.hi[j] - self.lo[j]) * 360 / ENCODER_STEPS)

    def _shown(self, j: str) -> dict:
        """Its range for a bar one turn wide, pushed back in where it was counted on past the encoder's end."""
        d = max(0, -self.lo[j]) or min(0, ENCODER_STEPS - 1 - self.hi[j])
        return {"lo": self.lo[j] + d, "hi": self.hi[j] + d, "now": self.now[j] + d}

    def _done(self) -> list[str]:
        return [
            j
            for j in self.ranged
            if (self._grip_done() if j == "gripper" else j in self.lo and self._deg(j) >= self.min_deg[j])
        ]

    def _grip_done(self) -> bool:
        if self.jog is None or self.jog.why_not() is not None:
            return False
        return bool(self.jog.ends) or self.jog.status()["travel_deg"] >= self.min_deg["gripper"]

    def _read(self, dt: float) -> dict[str, int]:
        """On the control thread: where every joint is, and the gripper's motor one step on."""
        now = self.arm.cal_read()
        if self.jog is not None:
            self.jog.tick(now["gripper"], time.monotonic(), dt, self.rt.control.estop != "off")
        return now

    def capture(self) -> dict:
        if self.phase != "middle":
            raise WizardError("now move every joint through its whole range, then: cal solve")
        self._op(self.arm.cal_middle)
        self.now = self._op(self.arm.cal_read)
        self.lo, self.hi = dict(self.now), dict(self.now)
        self.phase = "range"
        self.message = "move every joint through its whole range, then: cal solve"
        self._thread = threading.Thread(target=self._run, name=f"cal:joints:{self.target}", daemon=True)
        self._thread.start()
        return {"phase": self.phase}

    def _run(self) -> None:
        t = time.monotonic()
        while not self._stop.wait(0.03):
            dt, t = time.monotonic() - t, time.monotonic()
            try:
                now = self._op(self._read, dt)
            except WizardError as e:
                self.message = str(e)
                continue
            # counted on past the encoder's end: a joint may start anywhere in its range
            half = ENCODER_STEPS // 2
            now = {j: self.now[j] + (v - self.now[j] + half) % ENCODER_STEPS - half for j, v in now.items()}
            self.lo = {j: min(v, self.lo[j]) for j, v in now.items()}
            self.hi = {j: max(v, self.hi[j]) for j, v in now.items()}
            self.now = now
            self.samples = len(self._done())

    def _stop_reading(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def solve(self) -> dict:
        if self.phase != "range":
            raise WizardError("capture the middle position first: cal capture")
        self._stop_reading()
        short = [j for j in self.ranged if j not in self._done()]
        wrapped = [j for j in self.ranged if j != "gripper" and self._deg(j) > self.MAX_DEG]
        if short == ["gripper"] and (self.jog.used or self.jog.ends):
            why = self.jog.why_not()
            self.stop()
            raise WizardError(why or "gripper: not moved through its whole range")
        if short or wrapped:
            self.stop()
            raise WizardError(
                "not moved to both stops: "
                + ", ".join(j if j == "gripper" else f"{j} ({self._deg(j)} of {self.min_deg[j]} deg)" for j in short)
                if short
                else f"turned further than its stops allow: {', '.join(wrapped)}. Do it again"
            )
        self.state = "solved"
        self.result = {
            "ok": True,
            "range_deg": {j: self.jog.status()["travel_deg"] if j == "gripper" else self._deg(j) for j in self.ranged},
        }
        self.message = "every joint measured"
        return self.result

    def save(self) -> dict:
        if self.state != "solved":
            raise WizardError("solve first")
        self._op(self.arm.cal_finish, self.lo, self.hi, None if self.jog is None else self.jog.calibration())
        self.state = "saved"
        self.rt.joints_calibrated(self.target)
        self.rt.forget_bases(self.target, "the joints were calibrated again")
        return {"arm": self.target}

    def stop(self) -> None:
        self._stop_reading()
        if self.arm.calibrating:
            self._op(self.arm.cal_abort)


class GripperWizard(Wizard):
    """The gripper alone, for an arm whose joints are calibrated: its motor moves it while a button is held, both ends
    are marked. Only the gripper's part of the calibration is replaced. The arm's other motors are off."""

    _op, _read, _stop_reading = JointsWizard._op, JointsWizard._read, JointsWizard._stop_reading

    def __init__(self, rt, arm: str):
        if arm not in rt.control.arms:
            raise WizardError(f"no arm '{arm}'")
        self.arm = rt.control.arms[arm].arm
        if "gripper" not in self.arm.ranged:
            raise WizardError("the gripper servo is set to not fitted")
        super().__init__("gripper", arm, rt, need=2)
        if not self.arm.connected:
            self._op(self.arm.connect)  # refuses an arm without a calibration, or with another one's
        self._op(self.arm.cal_begin)
        try:
            self._op(self.arm.grip_home)
        except WizardError:
            self._op(self.arm.cal_abort)
            raise
        self.jog = GripperJog(self.arm)
        self.message = "close the gripper and mark it, open it and mark it, then: cal solve"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cal:gripper:{arm}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        t = time.monotonic()
        while not self._stop.wait(0.03):
            dt, t = time.monotonic() - t, time.monotonic()
            try:
                self._op(self._read, dt)
            except WizardError as e:
                self.message = str(e)
                continue
            self.samples = 2 if self.jog.why_not() is None and self.jog.ends else min(1, len(self.jog.ends))

    def status(self) -> dict:
        return {**super().status(), "grip": self.jog.status()}

    def solve(self) -> dict:
        why = "gripper: closed and open not set" if not self.jog.ends else self.jog.why_not()
        if why:
            self.stop()
            raise WizardError(why)
        self._stop_reading()
        self.state = "solved"
        self.result = {"ok": True, "range_deg": {"gripper": self.jog.status()["travel_deg"]}}
        self.message = "gripper measured"
        return self.result

    def save(self) -> dict:
        if self.state != "solved":
            raise WizardError("solve first")
        try:
            self._op(self.arm.grip_finish, self.jog.calibration())
        except WizardError:
            self.stop()
            raise
        self.state = "saved"
        self.rt.joints_calibrated(self.target)
        return {"arm": self.target}

    def stop(self) -> None:
        self._stop_reading()
        if self.arm.calibrating:
            self._op(self.arm.cal_abort)


class ServosWizard(Wizard):
    """Which servo is which joint: each joint is moved by hand in turn, and the servo whose position changes is that
    joint's. Saved as the arm's servo IDs (config/arms.yaml); the servos keep theirs. The arm is limp throughout."""

    MOVED = 250  # encoder steps (22 deg) one servo turns while the others stay: that joint was moved
    _op = JointsWizard._op

    def __init__(self, rt, arm: str):
        if arm not in rt.control.arms:
            raise WizardError(f"no arm '{arm}'")
        self.arm = rt.control.arms[arm].arm
        self.order = list(self.arm.motors)  # chain order, the gripper last
        super().__init__("servos", arm, rt, need=len(self.order))
        self.ids: dict[str, int] = {}
        found = self._op(self.arm.ident_begin)
        if len(found) != len(self.order):
            if self.arm.calibrating:
                self._op(self.arm.cal_abort)
            have = ", ".join(map(str, found)) or "none"
            hint = "" if self.arm.spec.gripper_motor else " (the gripper servo is set to not fitted)"
            if len(found) < len(self.order):
                hint += (
                    ". One missing: its cable is out, or two servos share an id (a new servo comes as id 1) and their "
                    "replies collide: give one another id, with only that servo connected"
                )
            raise WizardError(f"{len(found)} servos answer (IDs {have}), this arm has {len(self.order)}{hint}")
        self.found = found
        self.base = self._op(self.arm.ident_read)
        self.moved = dict.fromkeys(found, 0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"cal:servos:{arm}", daemon=True)
        self._thread.start()
        self._ask()

    @property
    def current(self) -> str | None:
        return None if len(self.ids) >= len(self.order) else self.order[len(self.ids)]

    def _ask(self) -> None:
        if self.current is not None:
            self.message = f"move the {self.current.replace('_', ' ')} back and forth by hand"

    def status(self) -> dict:
        return {**super().status(), "order": self.order, "ids": self.ids, "current": self.current}

    def _run(self) -> None:
        while not self._stop.wait(0.03) and self.state == "collecting":
            try:
                now = self._op(self.arm.ident_read)
            except WizardError as e:
                self.message = str(e)
                continue
            free = [i for i in self.found if i not in self.ids.values()]
            for i in free:
                d = abs(now[i] - self.base[i]) % ENCODER_STEPS
                self.moved[i] = max(self.moved[i], min(d, ENCODER_STEPS - d))
            ranked = sorted(free, key=lambda i: -self.moved[i])
            best, second = ranked[0], (self.moved[ranked[1]] if len(ranked) > 1 else 0)
            if self.moved[best] < self.MOVED or self.moved[best] < 3 * second:
                continue
            self.ids[self.current] = best
            self.samples = len(self.ids)
            if len(self.ids) == len(self.order) - 1:  # the one left is the last joint's
                self.ids[self.current] = next(i for i in free if i != best)
                self.samples = len(self.ids)
            self.base, self.moved = now, dict.fromkeys(self.found, 0)
            if self.current is None:
                self._finish()
            else:
                self._ask()

    def _finish(self) -> None:
        self._stop.set()
        if self.arm.calibrating:
            self._op(self.arm.cal_abort)
        chain = {j: i + 1 for i, j in enumerate(self.arm.joints)}
        swapped = [j for j in self.order if self.ids[j] != chain[j]]
        self.state = "solved"
        self.result = {"ok": True, "ids": dict(self.ids), "changed": swapped}
        self.message = (
            "every servo found, in chain order"
            if not swapped
            else "every servo found: " + ", ".join(f"{j.replace('_', ' ')} is servo {self.ids[j]}" for j in swapped)
        )

    def solve(self) -> dict:
        if self.state != "solved":
            raise WizardError(self.message)
        return self.result

    def save(self) -> dict:
        if self.state != "solved":
            raise WizardError("not every joint was moved yet")
        self.rt.set_motor_ids(self.target, dict(self.ids))
        self.state = "saved"
        return {"arm": self.target, "ids": self.ids}

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(5)
        if self.arm.calibrating:
            self._op(self.arm.cal_abort)


# ---------------------------------------------------------------------------- jaws
def _jaw_distances(seen, ids) -> np.ndarray:
    a, b = sorted(ids)
    return np.array([np.linalg.norm(s[a] - s[b]) for s in seen])


def _jaw_travel(d: np.ndarray) -> float:
    return float(np.subtract(*np.percentile(d, [98, 2])))


def _there_and_back(d: np.ndarray, min_travel: float) -> bool:
    """From one end to the other and back again."""
    lo, hi = np.percentile(d, [2, 98])
    end = np.where(d < lo + 0.15 * (hi - lo), -1, np.where(d > hi - 0.15 * (hi - lo), 1, 0))
    return hi - lo >= min_travel and np.count_nonzero(np.diff(end[end != 0])) >= 2


class JawLearner:
    """A MAMI's gripper opening, learnt while it is used: once its camera has seen the jaws closed, open and closed
    again, the sweep is fitted and saved as `cal jaw` saves it. A wider movement later fits it again, so a first one
    that did not open fully is made good. Runs while the MAMI's camera has no sweep saved by `cal jaw`."""

    WINDOW = 900  # tag sightings kept: about 30 s at 30 fps
    MIN_TRAVEL = 0.05  # of the picture's width, as `cal jaw`

    def __init__(self, rt, mami: str, worker, uid: str):
        self.rt, self.mami, self.worker, self.uid = rt, mami, worker, uid
        self.ids = {jt.tag_id for jt in rt.rig.mami.jaw_tags.values()}
        self.seen: deque = deque(maxlen=self.WINDOW)
        self.travel = 0.0
        self.n = 0
        worker.listeners.append(self._on_obs)

    def _on_obs(self, obs) -> None:
        at = {d.tag_id: d.corners.mean(axis=0) / obs.size[0] for d in obs.dets if d.tag_id in self.ids}
        if len(at) != 2:
            return
        self.seen.append(at)
        self.n += 1
        if self.n % 15 or len(self.seen) < 60:
            return
        d = _jaw_distances(self.seen, self.ids)
        travel = _jaw_travel(d)
        if travel < max(self.MIN_TRAVEL, 1.05 * self.travel) or not _there_and_back(d, self.MIN_TRAVEL):
            return
        try:
            sweep = JawSweep.fit(list(self.seen), GripperMap().aperture_open)
            _save_jaw(self.mami, self.uid, sweep=sweep.to_dict())
        except Exception as e:  # noqa: BLE001 - tried again with the next movement
            self.rt.log("warn", "calib", f"gripper of MAMI {self.mami}: not learnt: {e}")
            return
        first = self.travel == 0.0
        self.travel = travel
        self.rt.set_jaw_sweep(self.mami, sweep)
        self.rt.log("info", "calib", f"gripper of MAMI {self.mami} {'learnt' if first else 'learnt again, wider'}")

    def stop(self) -> None:
        if self._on_obs in self.worker.listeners:
            self.worker.listeners.remove(self._on_obs)


class JawWizard(Wizard):
    """Open and close the gripper fully: the distance of its tags in the picture then tells the opening."""

    MIN_TRAVEL = 0.05  # of the picture's width

    def __init__(self, rt, mami: str, open_mm: float | None = None):
        super().__init__("jaw", mami, rt, need=60)
        self.role = f"wrist_{mami}"
        w = rt.workers.get(self.role)
        if w is None:
            raise WizardError(f"no {self.role} camera running")
        self.worker = w
        self.aperture_open = GripperMap().aperture_open if open_mm is None else open_mm / 1000
        self.ids = {jt.tag_id for jt in rt.rig.mami.jaw_tags.values()}
        self.seen: list[dict[int, np.ndarray]] = []
        self.sweep = None
        w.listeners.append(self._on_obs)
        self.message = "close the gripper fully, open it fully, close it again; then: cal solve"

    def _on_obs(self, obs) -> None:
        if self.state != "collecting":
            return
        at = {d.tag_id: d.corners.mean(axis=0) / obs.size[0] for d in obs.dets if d.tag_id in self.ids}
        if len(at) == 2:
            self.seen.append(at)
            if self.samples < self.need - 1:
                self.samples += 1
            elif len(self.seen) % 5 == 0:
                self.samples = self.need if self._there_and_back() else self.need - 1

    def _distances(self) -> np.ndarray:
        return _jaw_distances(self.seen, self.ids)

    def _travel(self) -> float:
        return _jaw_travel(self._distances())

    def _there_and_back(self) -> bool:
        return _there_and_back(self._distances(), self.MIN_TRAVEL)

    def stop(self) -> None:
        if self._on_obs in self.worker.listeners:
            self.worker.listeners.remove(self._on_obs)

    def solve(self) -> dict:
        if len(self.seen) < 20:
            raise WizardError("both tags of the gripper were hardly seen: wipe the lens, more light")
        if (travel := self._travel()) < self.MIN_TRAVEL:
            raise WizardError("the gripper hardly moved: open and close it fully")
        self.stop()
        self.sweep = JawSweep.fit(self.seen, self.aperture_open)
        self.state = "solved"
        self.result = {"ok": True, "travel": round(travel, 3), "open_mm": round(self.aperture_open * 1000, 1)}
        self.message = f"the tags move {100 * travel:.0f} % of the picture between closed and open"
        return self.result

    def save(self) -> dict:
        if self.sweep is None:
            raise WizardError("solve first")
        p = _save_jaw(self.target, self.rt.cameras.get(self.role).uid, sweep=self.sweep.to_dict())
        self.rt.set_jaw_sweep(self.target, self.sweep)
        self.state = "saved"
        return {"path": str(p)}


class MountWizard(Wizard):
    SETTLE_S = 1.0  # frames still on their way, and a hand that has just closed the jaws

    def __init__(self, rt, mami: str, aperture_mm: float = 0.0):
        super().__init__("mount", mami, rt, need=20)
        role = f"wrist_{mami}"
        w = rt.workers.get(role)
        if w is None:
            raise WizardError(f"no {role} camera running")
        if self._lens(rt, role).approximate:
            raise WizardError(f"calibrate the lens of this camera first (cal intrinsics {role})")
        self.worker, self.role = w, role
        self.aperture = aperture_mm / 1000.0
        self.frames: list = []
        self.T_C_M = None
        w.listeners.append(self._on_obs)
        self.message = (
            f"hold the jaws {'closed' if aperture_mm == 0 else f'at {aperture_mm} mm'} and still; collecting frames"
        )

    @staticmethod
    def _lens(rt, role: str):
        src = rt.cameras.get(role)
        return rt.intrinsics.get(src.uid, "wrist", *(src.stats.size or (src.width, src.height)))

    def _on_obs(self, obs) -> None:
        if self.state != "collecting" or time.time() - self.started < self.SETTLE_S:
            return
        ids = {jt.tag_id for jt in self.rt.rig.mami.jaw_tags.values()}
        dets = [d for d in obs.dets if d.tag_id in ids]
        if len(dets) == 2:
            self.frames.append(dets)
            self.samples = len(self.frames)
            if self.samples >= self.need:
                self.stop()
                self.rt.event("calib.progress", self.status())

    def stop(self) -> None:
        if self._on_obs in self.worker.listeners:
            self.worker.listeners.remove(self._on_obs)

    def solve(self) -> dict:
        from mami_lab.perception.jaw import JawModel

        self.stop()
        intr = self._lens(self.rt, self.role)
        self.T_C_M, rms = JawModel(self.rt.rig.mami).calibrate_mount(self.frames, intr, self.aperture)
        self.state = "solved"
        self.result = {
            "rms_px": round(rms, 3),
            "frames": self.samples,
            "ok": rms < 1.5,
        }
        self.message = f"mount fit rms {rms:.2f} px"
        return self.result

    def save(self) -> dict:
        if self.T_C_M is None:
            raise WizardError("solve first")
        if not self.result["ok"]:
            raise WizardError(f"the jaws do not fit the picture (error {self.result['rms_px']:.1f} px): redo it")
        p = _save_jaw(
            self.target,
            self.rt.cameras.get(self.role).uid,
            aperture_m=self.aperture,
            T_C_M=np.round(self.T_C_M, 7).tolist(),
            fit=self.result,
        )
        self.rt.set_jaw_mount(self.target, self.T_C_M)
        self.state = "saved"
        return {"path": str(p)}


def jaw_path(mami: str) -> Path:
    return paths.config_dir() / "jaw" / f"{mami}.yaml"


def _read_jaw(mami: str) -> dict:
    p = jaw_path(mami)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def _save_jaw(mami: str, uid: str, **values) -> Path:
    old = _read_jaw(mami)
    if old.get("camera_uid") != uid or not old.get("fit", {}).get("ok", True):
        old = {}  # of another camera, or a fit that was none
    p = jaw_path(mami)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "# Gripper opening of this MAMI. sweep: opening from the tags' places in the picture (`cal jaw`).\n"
        "# T_C_M: pose of the MAMI frame M in the camera frame, with a calibrated lens only (`cal mount`).\n"
        + yaml.safe_dump(old | {"camera_uid": uid} | values, sort_keys=False)
    )
    return p


def load_jaw_sweep(mami: str, uid: str) -> JawSweep | None:
    d = _read_jaw(mami)
    return JawSweep.from_dict(d["sweep"]) if "sweep" in d and d.get("camera_uid") == uid else None


def load_jaw_mount(mami: str) -> np.ndarray | None:
    d = _read_jaw(mami)
    if "T_C_M" not in d or not d.get("fit", {}).get("ok", True):
        return None  # none, or saved by an earlier version although it did not fit
    return np.asarray(d["T_C_M"], float)


__all__ = [
    "Wizard",
    "WizardError",
    "IntrinsicsWizard",
    "CubeMapWizard",
    "RefineWizard",
    "WorldWizard",
    "BaseWizard",
    "JawWizard",
    "MountWizard",
    "JointsWizard",
    "ServosWizard",
    "load_jaw_mount",
    "load_jaw_sweep",
    "load_cubes",
]
