"""The bridge's runtime: builds and owns every component; no web framework imports here.

Real mode: cameras from config/cameras.yaml (stable uids), arms from config/arms.yaml (LeRobot), cubes from
config/cubes.yaml, world from config/world.yaml, wrist mounts from config/jaw/*.yaml.
Mock mode: the synthetic MockWorld (rendered cameras through the real perception), MockArms with registered bases,
and a separate calibration/data directory so the real calibration is never touched.
"""

from __future__ import annotations

import contextlib
import json
import platform
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np
import yaml

from mami_lab import __version__
from mami_lab.calibration.wizards import JawLearner, Wizard, load_jaw_mount, load_jaw_sweep
from mami_lab.cameras.manager import CameraManager, role_kind
from mami_lab.cameras.phone import PhoneLink
from mami_lab.config import hardware as hwcfg
from mami_lab.config import paths
from mami_lab.config.arms import (
    SETUP_FILES,
    ArmEntry,
    ArmLayout,
    assumed_base,
    facing_of,
    lerobot_calibration_ids,
    load_arms,
    load_servo_map,
    save_arms,
    save_servo_map,
)
from mami_lab.config.rig import CubeModel, Rig, load_cubes, load_rig, save_cubes
from mami_lab.control.loop import ArmChannel, ControlLoop
from mami_lab.core.se3 import inv
from mami_lab.core.sync import now_ns
from mami_lab.modes.lead import LeadParams
from mami_lab.perception.cube import CubePoseEstimator
from mami_lab.perception.jaw import JawEstimator, JawModel, JawSweep
from mami_lab.perception.pipeline import (
    IntrinsicsProvider,
    PerceptionWorker,
    PovProcessor,
    WorkerBase,
    WristProcessor,
    detections_for_ui,
    make_pov_detector,
    make_wrist_detector,
)
from mami_lab.perception.process import PerceptionHost, RemoteWorker, use_process
from mami_lab.perception.tracker import MAMI_NAMES, Tracker, TrackingParams, WorldDef
from mami_lab.recording.episode import DatasetConfig, EpisodeManager, RecError
from mami_lab.recording.export import joint_names
from mami_lab.robots import hwtest, playtest, showoff
from mami_lab.robots.accuracy import accuracy_for, servo_ranges_deg
from mami_lab.robots.arm import AXES, READY_6, Arm, ArmSpec, joints_of, list_serial_ports, load_driver, make_arm
from mami_lab.robots.kinematics import ArmKinematics, GripperMap, make_kinematics, urdf_url
from mami_lab.robots.safety import MotionParams, SafetyParams


def event_text(name: str, data: dict) -> str | None:
    """The terminal line for an event worth logging (None: UI-only event)."""
    sess = data.get("session", "")
    if name == "control.start_pose":
        return data.get("msg")
    if name == "episode.saved":
        exp = data.get("export")
        qa = data.get("qa") or {}
        verdict = "QA ok" if qa.get("ok") else ("QA flagged" if qa else "no QA")
        if not exp:
            return f"saved {sess} raw only · {verdict}" + (f" ({data['note']})" if data.get("note") else "")
        return (
            f"saved {sess} -> {exp.get('repo_id')} episode {exp.get('episode_index')} "
            f"({exp.get('frames')} frames) · {verdict}"
        )
    if name == "hw.test":
        r = data.get("result") or {}
        if data.get("state") != "done":
            return f"hardware test on {data.get('arm')} stopped: {data.get('why') or '?'}"
        return (
            f"hardware test on {data.get('arm')}: stops within {r.get('hold_mm')} mm, shakes {r.get('jitter_move_mm')} mm"
            f" moving / {r.get('jitter_hold_mm')} mm holding"
        )
    if name == "hw.animate":
        if data.get("state") != "done":
            return f"show on {data.get('arm')} stopped: {data.get('why') or '?'}"
        return f"show on {data.get('arm')}: done"
    if name == "hw.play":
        st = data.get("state")
        if st == "aborted":
            return f"joint play on {data.get('arm')} stopped: {data.get('why') or '?'}"
        return f"joint play on {data.get('arm')}: " + ("torque off, hands off" if st == "rest" else "done")
    if name == "episode.error":
        return f"episode {sess} failed: {data.get('error', '?')}"
    if name == "qa.flagged":
        return f"QA {sess}: " + "; ".join(data.get("flags", []))
    if name == "control.estop":
        return {"hold": "E-STOP: holding", "torque_off": "E-STOP: TORQUE OFF", "off": "E-STOP reset: arms hold"}.get(
            data.get("state"), f"E-STOP: {data.get('state')}"
        )
    if name in ("control.deadman", "control.control.error"):
        return str(data.get("msg", json.dumps(data, default=str)[:300]))
    if name == "control.leader.error":
        return f"leader {data.get('leader')}: {data.get('msg')}"
    return None


# what a phone gets to know while it is no camera of ours
NO_ROLE = {
    "role": None,
    "want": [1280, 720, 2],
    "fps": 0.0,
    "locked": None,
    "recording": False,
    "tags": [],
    "names": {},
    "track": {},
}


class Runtime:
    def __init__(self, mock: bool = False, mock_arms: bool = False, mock_occlusions: bool = False):
        self.mock_occlusions = mock_occlusions
        self._always_mock_arms = mock_arms
        self._dirs = (paths.config_dir(), paths.data_dir())  # of the real hardware
        self.t0 = time.time()
        self.logs: deque = deque(maxlen=500)
        self.listeners: list[Callable[[dict], None]] = []  # receives log/event messages
        self.lan: dict[str, str] = {}  # {"http": url, "https": url}: where other devices reach this bridge
        self.switching = False  # between the demo and the hardware: nothing else may be asked of the bridge
        self._lock = threading.RLock()
        self._build(mock)

    def _build(self, mock: bool) -> None:
        """Every component, not started yet."""
        self.mock = mock
        self.mock_arms = mock or self._always_mock_arms
        paths.set_dirs(*self._dirs)
        if mock:
            paths.use_mock_dirs()
            # the simulated images are many small jobs: sharing each out costs more than doing it
            cv2.setNumThreads(1)
        self.rig: Rig = load_rig()
        self.intrinsics = IntrinsicsProvider()
        self.cameras = CameraManager(persist=not mock)
        self.workers: dict[str, WorkerBase] = {}
        # detection and pose estimates in a process of their own: here they took turns with the control loop
        self.perception = PerceptionHost(self.log, cv_threads=1 if mock else -1) if use_process() else None
        self.world_mock = None
        self.cube_models: dict[str, CubeModel] = {}
        self.jaw_model = JawModel(self.rig.mami)
        self.jaw_mounts: dict[str, np.ndarray | None] = {}
        self.jaw_sweeps: dict[str, JawSweep | None] = {}
        self.jaw_learners: dict[str, JawLearner] = {}  # MAMIs whose gripper is learnt while it is used
        self.wizard: Wizard | None = None
        self.health_cache: dict = {}
        self._kin_cache: dict[str, ArmKinematics] = {}
        self.layout = ArmLayout()
        self.layout_chosen = False  # single or dual was decided once
        self.arm_entries: dict[str, ArmEntry] = {}

        world = WorldDef.load()
        if mock:
            from mami_lab.mock.scenario import T_K_W_MOCK

            world = WorldDef("world", T_K_W_MOCK, confirmed=True)
        self.tracker = Tracker(self.rig.mami.T_cube_tcp, world, TrackingParams(world_cube=world.cube))
        hw, self.hw_tests = hwcfg.load()
        self.hw_play, self.hw_mounts = hwcfg.load_play()
        self.play: playtest.PlaySession | None = None  # the joint play measurement (Settings > Hardware)
        self.control = ControlLoop(self.tracker, safety=SafetyParams(), lead=LeadParams(), motion=MotionParams(**hw))
        self.control.T_M_tcp = self.rig.mami.T_M_tcp
        self.control.events.append(lambda n, d: self.event("control." + n, d))
        self.recorder = EpisodeManager(
            sources=self._record_sources,
            listeners=[self.tracker.listeners, self.control.sample_listeners],
            meta_fn=self._session_meta,
            rig_bundle_fn=self.rig_bundle,
            emit=self.event,
            dataset=DatasetConfig(),
        )

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.perception is not None:
            self.perception.start()  # it takes a second or two to load: ready before the first frame
        self.reload_cubes()
        if not self.mock_arms:
            try:
                load_driver()
            except ImportError as e:
                self.log("warn", "robots", f"no arm driver: {e}")
        if self.mock:
            self._start_mock_cameras()
        else:
            self.cameras.load_and_open()
        for role in self.cameras.roles():
            self._start_worker(role)
        self._setup_arms()
        self.control.start()
        self.log("info", "runtime", f"mami-lab {__version__} started ({'mock' if self.mock else 'hardware'} mode)")
        if not self.rig.confirmed:
            self.log(
                "warn", "rig", "rig.yaml is UNCONFIRMED: review docs/cad_report.md, then run `mami-lab rig confirm`"
            )

    def stop(self) -> None:
        if self.recorder.state == "recording":
            try:
                self.recorder.stop()
            except Exception:  # noqa: BLE001
                pass
        if self.wizard:
            self.wizard.stop()
        for w in self.workers.values():
            w.stop()
        if self.perception is not None:
            self.perception.stop()
        self.control.stop()
        for ch in self.control.arms.values():
            try:
                if ch.arm.connected:
                    ch.arm.disconnect()
            except Exception:  # noqa: BLE001
                pass
        self.cameras.stop_all()

    def switch(self, mock: bool) -> None:
        """To the demo (mock) or to the real hardware, without a restart. Raises ValueError when that can't be done
        now. Clients stay connected and keep the control token."""
        if mock == self.mock:
            return
        why = self._busy()
        if why:
            raise ValueError(why)
        with self._lock:
            if self.switching:
                raise ValueError("already switching")
            self.switching = True
        try:
            self.stop()  # before start() loads the arm driver: next to the running demo that takes ten times as long
            if self.mock:
                cv2.setNumThreads(-1)  # back to as many as there are
            try:
                self._build(mock)
                self.start()
            except Exception as e:
                self.log("error", "runtime", f"cannot switch: {e}")
                self.stop()
                self._build(not mock)
                self.start()
                raise
        finally:
            self.switching = False
        self.event("config.changed", {"mock": mock})

    def reset_setup(self) -> str:
        """The setup from scratch: its files (layout, arm ports and positions, camera roles, the world cube's place)
        are moved to config/backup/<time>/ and everything is built again, as at a start. What stays: the joint
        calibrations with their servo assignment, the lenses, the cubes' tag maps, the grippers' jaw calibrations.
        Raises ValueError when it cannot be done now. Returns where the old files went."""
        why = self._busy()
        if why:
            raise ValueError(why)
        with self._lock:
            if self.switching:
                raise ValueError("already switching")
            self.switching = True
        try:
            self.stop()
            if self.mock:
                cv2.setNumThreads(-1)
            cfg = paths.config_dir()  # of this mode: the demo has its own
            dest = cfg / "backup" / time.strftime("%Y%m%d-%H%M%S")
            for name in SETUP_FILES:
                if (cfg / name).exists():
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(cfg / name), str(dest / name))
            self._build(self.mock)
            self.start()
        finally:
            self.switching = False
        self.log("info", "runtime", f"setup started over; its old files: {dest if dest.exists() else 'none'}")
        self.event("config.changed", {"reset": True})
        return str(dest)

    # ------------------------------------------------------------------ mock
    def _start_mock_cameras(self) -> None:
        from mami_lab.mock.scenario import MockWorld, mock_devices, mock_source

        world = self.world_mock = MockWorld(self.rig, occlusions=self.mock_occlusions)
        world.arm_state = self.control.last_status
        world.calibrating = self._calibrating
        self.cameras.lister = mock_devices
        self.cameras.opener = lambda a, dev: mock_source(a.role, a.uid, world)
        for dev in self.cameras.refresh_devices():
            role = dev.uid.removeprefix("mock:")
            self.cameras.assign(dev.uid, role)
            src = self.cameras.get(role)
            if not role.startswith("robot_"):  # those start uncalibrated, as a new camera does
                self.intrinsics_override(dev.uid, src.intr)
        for side in ("left", "right"):
            self.jaw_mounts[side] = world.T_C_M_wrist

    def _simulated_hand(self, ch: ArmChannel) -> dict[str, float] | None:
        """Moves a limp mock arm to the next pose of its base calibration (control thread)."""
        if self._calibrating() != ("base", ch.name) or ch.T_W_B is None:
            return None
        return self.world_mock.hand_pose(ch.name, ch.T_W_B, ch.kin.fk, self.wizard.tried, self.layout.axes)

    def _calibrating(self) -> tuple[str, str] | None:
        w = self.wizard
        return (w.kind, w.target) if w is not None and w.state == "collecting" else None

    def intrinsics_override(self, uid: str, intr) -> None:
        with self.intrinsics._lock:
            self.intrinsics._cache[(uid, intr.size[0], intr.size[1])] = intr

    # ------------------------------------------------------------------ perception
    def reload_cubes(self) -> None:
        if self.mock:
            from mami_lab.mock.scenario import mock_cube_models

            models = mock_cube_models(self.rig)
            models.update(load_cubes(self.rig))  # mock-dir cubes.yaml (from wizard runs in mock mode)
        else:
            models = load_cubes(self.rig)
        self.cube_models = models
        for role, w in self.workers.items():  # every overview camera tracks every cube
            if role_kind(role) == "pov":
                w.set_estimators({n: CubePoseEstimator(m) for n, m in models.items()})

    def _start_worker(self, role: str) -> None:
        src = self.cameras.get(role)
        if src is None:
            return
        old = self.workers.pop(role, None)
        if old:
            old.stop()
        if role_kind(role) == "pov":
            spec = {
                "kind": "pov",
                "role": role,
                "uid": src.uid,
                "family": self.rig.cube.tag_family,
                "estimators": {n: CubePoseEstimator(m) for n, m in self.cube_models.items()},
            }
            if self.perception is not None:
                w = RemoteWorker(self.perception, src, spec, self.intrinsics)
            else:
                det = make_pov_detector(spec["family"])
                w = PerceptionWorker(src, PovProcessor(role, src.uid, spec["estimators"], det, self.intrinsics))
            w.listeners.append(self.tracker.update_pov)
        elif role.startswith("wrist_"):
            mami = role.removeprefix("wrist_")
            if mami not in self.jaw_mounts:
                self.jaw_mounts[mami] = load_jaw_mount(mami)
            self.jaw_sweeps[mami] = load_jaw_sweep(mami, src.uid)
            ids = [jt.tag_id for jt in self.rig.mami.jaw_tags.values()]
            fam = next(iter(self.rig.mami.jaw_tags.values())).family
            spec = {
                "kind": "wrist",
                "role": role,
                "uid": src.uid,
                "family": fam,
                "ids": set(ids),
                "estimator": JawEstimator(self.jaw_model, self.jaw_mounts[mami], sweep=self.jaw_sweeps[mami]),
            }
            if self.perception is not None:
                w = RemoteWorker(self.perception, src, spec, self.intrinsics)
            else:
                det = make_wrist_detector(fam, spec["ids"])
                w = PerceptionWorker(src, WristProcessor(role, src.uid, spec["estimator"], det, self.intrinsics))
            w.listeners.append(lambda obs, m=mami: self.tracker.update_jaw(m, obs))
            if (old_learner := self.jaw_learners.pop(mami, None)) is not None:
                old_learner.stop()
            if self.jaw_sweeps[mami] is None:  # none saved for this camera: learnt from the first open and close
                self.jaw_learners[mami] = JawLearner(self, mami, w, src.uid)
        else:
            return  # robot_* cameras: recorded and shown, no perception
        w.start()
        self.workers[role] = w

    def forget_cube(self, name: str) -> None:
        """Removes an extra cube. Raises ValueError for the ones the tracking needs."""
        if name == self.tracker.world.cube or name in self.tracker.mami_cubes:
            raise ValueError(f"the '{name}' cube is needed: calibrate it again instead")
        p = paths.config_dir() / "cubes.yaml"
        data = (yaml.safe_load(p.read_text()) or {}).get("cubes", {}) if p.exists() else {}
        if data.pop(name, None) is None:
            raise ValueError(f"no cube '{name}'")
        save_cubes(data)
        self.reload_cubes()
        self.event("config.changed", {"cube": name})

    def set_world(self, wd: WorldDef) -> None:
        self.tracker.world = wd
        self.tracker.p.world_cube = wd.cube
        self.forget_bases(None, "the world origin changed")

    def set_jaw_sweep(self, mami: str, sweep: JawSweep) -> None:
        self.jaw_sweeps[mami] = sweep
        w = self.workers.get(f"wrist_{mami}")
        if w is not None:
            w.set_jaw(sweep=sweep)

    def set_jaw_mount(self, mami: str, T_C_M: np.ndarray) -> None:
        self.jaw_mounts[mami] = T_C_M
        w = self.workers.get(f"wrist_{mami}")
        if w is not None:
            w.set_jaw(T_C_M=T_C_M)

    def cameras_changed(self) -> None:
        """After a role was given, moved or dropped: every role has the worker of its current camera."""
        for role, w in list(self.workers.items()):
            if self.cameras.get(role) is not w.source:
                self.workers.pop(role).stop()
                self.tracker.forget_camera(role)  # another device, or none: its place in the world is not known
        for role in self.cameras.roles():
            if role not in self.workers:
                self._start_worker(role)
        self.event("config.changed", {"cameras": self.cameras.roles()})

    def cameras_locked(self) -> str | None:
        """Why no camera may change now, or None."""
        if self.recorder.state == "recording":
            return "stop the recording first"
        if (
            self.wizard is not None
            and self.wizard.state == "collecting"
            and self.wizard.kind not in ("joints", "gripper")
        ):
            return "finish or cancel the calibration first"
        return None

    def phone_frame(
        self, phone: str, lens: str, label: str, seq: int, jpeg: bytes, t_cap_ns: int | None = None
    ) -> dict:
        """A picture from a phone; the answer is what the phone shows on top of its own view. A new phone becomes the
        tracking camera if there is none."""
        if self.switching:  # a new phone must not become a camera of a bridge that is half built
            return dict(NO_ROLE, locked="one moment")
        cams = self.cameras
        locked = "release the arms first" if self.control.status()["engaged"] else self.cameras_locked()
        link = cams.phones.get(phone)
        if link is None or (link.lens != lens and locked is None):
            with self._lock:
                link = cams.phones.get(phone)
                if link is None or link.lens != lens:
                    link = self._phone_camera(phone, lens, label, locked)
        if link.lens == lens:  # else: another lens was chosen, but the cameras may not change now
            link.push(seq, jpeg, t_cap_ns)
        return self._phone_view(phone, locked)

    def _phone_camera(self, phone: str, lens: str, label: str, locked: str | None) -> PhoneLink:
        cams = self.cameras
        for k in [k for k, p in cams.phones.items() if not p.alive and cams.role_of_phone(k) is None]:
            cams.phones.pop(k)
        had = cams.role_of_phone(phone)
        link = cams.phones[phone] = PhoneLink(phone, lens, label)
        role = had.role if had else ("pov" if "pov" not in cams.assignments and locked is None else None)
        if role:
            cams.assign(link.uid, role, *((had.width, had.height, had.fps) if had else ()))
        self.log("info", "camera", f"phone connected ({label})" + (f" -> {role}" if role else ""))
        self.cameras_changed()
        return link

    def _phone_view(self, phone: str, locked: str | None) -> dict:
        now = now_ns()
        out = NO_ROLE | {"locked": locked, "recording": self.recorder.state == "recording", "names": {}}
        a = self.cameras.role_of_phone(phone)
        if a is None:
            return out
        out["single"] = self.layout.arms != "dual"
        src = self.cameras.get(a.role)
        out |= {"role": a.role, "want": [a.width, a.height, a.fps]}
        out["fps"] = 0.0 if src is None else src.snapshot_stats().fps
        snap = self.tracker.snapshot(now)
        used = self.in_use()[0]
        w = self.workers.get(a.role)
        item = None if w is None else w.out.get()
        obs = item.value if item is not None and now - item.t_ns < 0.5e9 else None
        if obs is not None:
            out["tags"] = detections_for_ui(obs.dets, obs.size)
        if role_kind(a.role) == "pov":
            out["track"] = {"world": "tracked" if snap["world"]["visible"] else "lost"}
            out["track"] |= {m: snap["mamis"][m]["state"] if m in snap["mamis"] else "lost" for m in used}
            for cube in obs.cubes if obs is not None else ():
                ids = self.cube_models[cube].T_K_tag if cube in self.cube_models else {}
                pts = [d.corners / obs.size for d in obs.dets if d.tag_id in ids]
                if pts:
                    box = np.concatenate([np.min(pts, (0, 1)), np.max(pts, (0, 1))])
                    out["names"][self.tracker.mami_cubes.get(cube, cube)] = box.round(4).tolist()
        elif a.role.startswith("wrist_"):
            m = a.role.removeprefix("wrist_")
            jaw = snap["mamis"].get(m, {}).get("jaw", {})
            out["track"] = {"jaw": jaw.get("state", "lost")}
            out["aperture_m"] = jaw.get("aperture_m") if jaw.get("quality") == "ok" else None
        return out

    # ------------------------------------------------------------------ arms
    def kinematics(self, entry: ArmEntry) -> ArmKinematics | None:
        axes = self.layout.axes
        real = entry.kind != "mock" and not self.mock_arms and entry.role == "follower"
        acc, stale = accuracy_for(axes, entry.id) if real else (None, None)
        if stale:
            self.log("warn", "robots", stale)
        try:
            return make_kinematics(
                axes,
                wrist_roll_offset_deg=entry.wrist_roll_offset_deg,
                gripper=GripperMap(entry.gripper_closed_pct, entry.gripper_open_pct),
                accuracy=acc,
                servo_ranges=servo_ranges_deg(axes, entry.id) if real else None,
            )
        except Exception as e:  # noqa: BLE001
            self.log("error", "robots", f"kinematics unavailable: {e}")
            return None

    def _make_arm(self, e: ArmEntry) -> Arm:
        follower = e.role == "follower"
        axes = self.layout.axes if follower else 5  # leaders are the 5-axis SO-101 leader
        spec = ArmSpec(
            e.name,
            e.role,
            e.port,
            e.id,
            e.kind,
            axes=axes,
            gripper_motor=e.gripper_motor or not follower,
            motor_ids=e.motor_ids if follower else None,
        )
        return make_arm(spec, self.mock_arms)

    def _add_arm(self, e: ArmEntry) -> None:
        dev = self._make_arm(e)
        if e.role == "leader":
            self.control.submit(lambda loop: loop.add_leader(e.name, dev)).result(5)
        else:
            T, measured = self._base(e)
            kin, home = self._model(e, dev)
            ch = ArmChannel(e.name, dev, kin, T, e.leader, home, base_measured=measured)
            self.control.submit(lambda loop: loop.add_arm(ch)).result(5)

    def _model(self, e: ArmEntry, dev: Arm) -> tuple[ArmKinematics | None, dict[str, float]]:
        """(kinematics, HOME) of a follower. Both depend on its joint calibration: where its stops are is where the
        angles count from."""
        ready = READY_6 if dev.spec.axes == 6 else {}  # the 6-axis zero pose is singular: see READY_6
        home = {j: float(e.home.get(j, ready.get(j, 10.0 if j == "gripper" else 0.0))) for j in dev.joints}
        kin = self.kinematics(e)
        if kin is not None:
            home["wrist_roll"] += kin.level_roll_deg  # HOME's wrist roll counts from level (rods horizontal)
        return kin, home

    def _new_model(self, name: str) -> None:
        """The follower's joint calibration is another one now: its kinematics and HOME anew."""
        kin, home = self._model(self.arm_entries[name], self.control.arms[name].arm)
        self.control.submit(lambda loop: loop.set_model(name, kin, home)).result(5)

    def _base(self, e: ArmEntry) -> tuple[np.ndarray, bool]:
        """(T_W_B, measured). An arm whose position was not measured stands where the layout says."""
        if e.T_W_B is not None:
            return e.T_W_B, True
        return assumed_base(e.name, self.layout.facing, alone=self.layout.arms == e.name), False

    def _assume_bases(self) -> None:
        """After the layout changed: move the arms whose position is only assumed."""
        for n, ch in self.control.arms.items():
            if not ch.base_measured and n in self.arm_entries:
                T, measured = self._base(self.arm_entries[n])
                self.control.submit(lambda loop, n=n, T=T, m=measured: loop.set_base(n, T, m)).result(5)

    def _setup_arms(self) -> None:
        self.layout = ArmLayout.load()
        if self.mock:
            self.layout.arms = "dual"  # the demo always starts with both: the app does not ask
        self.layout_chosen = self.mock or ArmLayout.path().exists()
        if self.mock_arms:
            from mami_lab.mock.scenario import ARM_BASES

            entries = {
                n: ArmEntry(n, kind="mock", port=f"simulated-{n}", id=n, T_W_B=T)
                for n, T in ARM_BASES[self.layout.facing].items()
            }
            stored = load_arms()
            for n, e in stored.items():  # a base registered in mock mode overrides the default
                if n in entries and e.T_W_B is not None:
                    entries[n].T_W_B = e.T_W_B
        else:
            entries = load_arms()
            known = lerobot_calibration_ids(self.layout.axes)["followers"]
            for e in entries.values():
                if e.role == "follower" and e.id and e.id not in known:
                    # a calibration not made yet: only servos assigned for it, never another arm's (configure_arm)
                    e.motor_ids = (load_servo_map(self.layout.axes, e.id) or {}).get("motor_ids")
            if {n for n, e in entries.items() if e.role == "follower"} <= {"left", "right"}:
                for n in ("left", "right"):  # to be given a port in the app
                    entries.setdefault(n, ArmEntry(n))
        self.arm_entries = entries
        for e in sorted(entries.values(), key=lambda e: e.role != "leader"):  # leaders first
            self._add_arm(e)
        if self.mock_arms:
            for ch in self.control.arms.values():
                self._ready_mock(ch)
        if self.layout.arms != "dual":
            if self.layout.arms in self.control.arms:
                self.control.select(self.layout.arms)
                self.log("info", "robots", f"single-arm layout: only {self.layout.arms} (arm layout dual for all)")
            else:
                self.layout.arms = "dual"
                self._assume_bases()

    def _ready_mock(self, ch: ArmChannel) -> None:
        ch.arm.connect()  # mock arms appear connected, torque off
        if self.world_mock is not None and ch.kin is not None:
            ch.arm.hand = lambda ch=ch: self._simulated_hand(ch)

    def _busy(self) -> str | None:
        """Why the arms cannot be rebuilt now (demo or hardware, 5 or 6 axes), or None."""
        rec = self.recorder.status()
        if self.control.status()["engaged"]:
            return "release the arms first (engaged)"
        if rec["state"] != "idle" or rec["exporting"]:
            return "finish the recording first"
        if self.wizard is not None and self.wizard.state == "collecting":
            return "finish or cancel the calibration first"
        powered = [] if self.mock_arms else [n for n, ch in self.control.arms.items() if ch.arm.torque_on]
        if powered:
            return f"turn the motors off first, hold the arm: {', '.join(powered)}"
        return None

    def set_axes(self, axes: int) -> None:
        """5 or 6 axes for every follower of this setup; the demo and the hardware each keep their own. The followers
        get the devices and kinematics of that arm; one that was connected is connected again. Cameras and tracking
        go on. Raises ValueError when it cannot be changed now."""
        if axes not in AXES:
            raise ValueError("5 or 6 axes")
        if axes == self.layout.axes:
            if not self.mock and not ArmLayout.path().exists():
                self.layout.save()
            return
        why = self._busy()
        if why:
            raise ValueError(why)
        if self.wizard is not None:
            self.wizard.stop()
            self.wizard = None
        self.layout.axes = axes
        self.layout.save()
        for name, e in self.arm_entries.items():
            old = self.control.arms.get(name)
            if e.role != "follower" or old is None:
                continue
            was = old.arm.connected
            if was:
                self.control.submit(lambda loop, a=old.arm: a.disconnect()).result(5)
            self._add_arm(e)
            ch = self.control.arms[name]
            if self.mock_arms:
                self._ready_mock(ch)
            elif was:
                try:
                    self.control.submit(lambda loop, n=name: loop.connect(n)).result(20)
                except Exception as err:  # noqa: BLE001 - shown in the setup; the user connects it again there
                    self.log("warn", "robots", f"{name}: not connected as a {axes}-axis arm: {err}")
        self.event("config.changed", {"axes": axes})

    def set_gripper_motor(self, name: str, fitted: bool) -> None:
        """Whether the follower's gripper servo is fitted. Without it the arm runs on its body servos and the gripper
        is only simulated. A connected arm is connected again (torque off). Raises ValueError when it cannot be
        changed now."""
        e = self.arm_entries.get(name)
        if e is None or e.role != "follower" or name not in self.control.arms:
            raise ValueError(f"no arm '{name}'")
        if e.gripper_motor == fitted:
            return
        why = self._busy()
        if why:
            raise ValueError(why)
        if (
            self.wizard is not None
            and self.wizard.kind in ("joints", "servos", "gripper")
            and self.wizard.target == name
        ):
            self.wizard.cancel()  # it holds the arm's bus
            self.wizard = None
        e.gripper_motor = fitted
        if not self.mock_arms:
            stored = load_arms()
            stored.setdefault(name, ArmEntry(name)).gripper_motor = fitted
            save_arms(stored)
            save_servo_map(self.layout.axes, e.id, e.gripper_motor, e.motor_ids)
        self._rebuild_arm(name)
        self.log(
            "info", "robots", f"{name}: gripper servo {'fitted' if fitted else 'not fitted, the gripper is simulated'}"
        )
        self.event("config.changed", {"arm": name})

    def set_motor_ids(self, name: str, ids: dict[str, int]) -> None:
        """Which servo ID drives which joint of the follower (from `cal servos`). Its joint calibration then has to be
        made again if an ID changed."""
        e = self.arm_entries.get(name)
        if e is None or e.role != "follower" or name not in self.control.arms:
            raise ValueError(f"no arm '{name}'")
        if len(set(ids.values())) != len(ids):
            raise ValueError("two joints on one servo")
        e.motor_ids = {**(e.motor_ids or {}), **ids}
        if not self.mock_arms:
            stored = load_arms()
            stored.setdefault(name, ArmEntry(name)).motor_ids = e.motor_ids
            save_arms(stored)
            save_servo_map(self.layout.axes, e.id, e.gripper_motor, e.motor_ids)
        self._rebuild_arm(name)
        self.log("info", "robots", f"{name}: servos " + ", ".join(f"{j} {i}" for j, i in e.motor_ids.items()))
        self.event("config.changed", {"arm": name})

    def _rebuild_arm(self, name: str) -> None:
        """The follower's device made anew from its entry; one that was connected is connected again (torque off)."""
        e = self.arm_entries[name]
        ch = self.control.arms[name]
        was = ch.arm.connected
        if was:
            self.control.submit(lambda loop: ch.arm.disconnect()).result(5)
        dev = self._make_arm(e)
        self.control.submit(lambda loop: loop.replace_arm(name, dev, e.leader)).result(5)
        if self.mock_arms:
            self._ready_mock(ch)
        elif was:
            try:
                self.control.submit(lambda loop: loop.connect(name)).result(20)
            except Exception as err:  # noqa: BLE001 - shown in the setup; the user connects it again there
                self.log("warn", "robots", f"{name}: not connected again: {err}")

    def set_layout(self, arms: str | None = None, facing: str | None = None) -> None:
        """Which arms are controlled, and which way they face. Raises ValueError when it cannot be changed."""
        if self.control.status()["engaged"]:
            raise ValueError("release the arms first (engaged)")
        if self.recorder.state == "recording":
            raise ValueError("stop the recording first")
        if arms not in (None, "dual") and arms not in self.control.arms:
            raise ValueError(f"no arm '{arms}' (arm list)")
        now = self.layout_status()
        if facing is not None and now["facing_fixed"]:
            raise ValueError("the arm's position is measured: after moving the arm, run cal base <arm> again")
        if facing is not None and facing != now["facing"]:
            if self.mock_arms:
                from mami_lab.mock.scenario import ARM_BASES

                for n, T in ARM_BASES[facing].items():
                    self.arm_entries[n].T_W_B = T
                    self.control.submit(lambda loop, n=n, T=T: loop.set_base(n, T)).result(5)
            self.layout.facing = facing
        if arms is not None and arms != now["arms"]:
            self.control.submit(lambda loop: loop.select(None if arms == "dual" else arms)).result(5)
            self.layout.arms = arms
        self.layout_chosen |= arms is not None
        self._assume_bases()
        self.layout.save()

    def layout_status(self) -> dict:
        used = [ch for n, ch in self.control.arms.items() if self.layout.arms in ("dual", n)]
        facings = {facing_of(ch.T_W_B) for ch in used}
        return {
            "arms": self.layout.arms,
            "chosen": self.layout_chosen,
            "facing": facings.pop() if len(facings) == 1 else None,  # None: unknown, sideways or mixed
            "facing_fixed": not self.mock_arms and all(ch.base_measured for ch in used),
            "axes": self.layout.axes,
        }

    def configure_arm(self, name: str, port: str, id: str, role: str = "follower", leader: str | None = None) -> None:
        """Give an arm its USB port and LeRobot calibration id, effective at once. Raises ValueError if it is in use."""
        devs = {n: ch.arm for n, ch in self.control.arms.items()} | self.control.leaders
        new = name not in self.arm_entries
        e = self.arm_entries.get(name) or ArmEntry(name, role)
        if e.role != role:
            raise ValueError(f"{name} is a {e.role}: use another name")
        changed = [o for o in self.arm_entries.values() if port and o.port == port and o is not e]
        for c in [*changed, *([] if new else [e])]:
            if devs[c.name].connected or devs[c.name].calibrating:
                raise ValueError(f"disconnect {c.name} first")
        for c in changed:
            c.port = ""  # a port belongs to one arm
        e.port, e.id, e.leader = port, id, leader or e.leader
        lib = load_servo_map(self.layout.axes, id) if role == "follower" else None
        known = ["left", "right"] if self.mock_arms else lerobot_calibration_ids(self.layout.axes)["followers"]
        if role == "follower" and id and id not in known:
            e.motor_ids = None  # a new calibration: its servos are assigned again, never taken over from the last one
        elif lib is not None:  # the servos of the arm this calibration was made on
            e.gripper_motor, e.motor_ids = lib["gripper_motor"], lib["motor_ids"]
        stored = load_arms()
        self.arm_entries[name] = e
        for c in [*changed, e]:
            s = stored.setdefault(c.name, ArmEntry(c.name, c.role))
            s.port, s.id, s.leader = c.port, c.id, c.leader
            s.gripper_motor, s.motor_ids = c.gripper_motor, c.motor_ids
        if not self.mock_arms:
            save_arms(stored)
        if new:
            self._add_arm(e)
        for c in [*changed, *([] if new else [e])]:
            dev = self._make_arm(c)
            if c.role == "leader":
                self.control.submit(lambda loop, c=c, dev=dev: loop.add_leader(c.name, dev)).result(5)
            else:
                self.control.submit(lambda loop, c=c, dev=dev: loop.replace_arm(c.name, dev, c.leader)).result(5)
                self._new_model(c.name)
        self.event("config.changed", {"arm": name})

    def joints_calibrated(self, arm: str) -> None:
        """After `cal joints`: connect the arm with its new calibration (torque stays off). The servo assignment is
        stored with the calibration's name, so that choosing that name again brings both back."""
        e = self.arm_entries.get(arm)
        if e is not None and not self.mock_arms:
            save_servo_map(self.layout.axes, e.id, e.gripper_motor, e.motor_ids)
        if e is not None and e.role == "follower":
            self._new_model(arm)
        try:
            self.control.submit(lambda loop: loop.connect(arm)).result(20)
        except Exception as e:  # noqa: BLE001 - the calibration is saved; connecting can be retried
            self.log("warn", "robots", f"{arm}: calibrated, but not connected: {e}")

    def hardware(self, scan: bool = False) -> dict:
        """What can be chosen from in the setup: USB ports, LeRobot calibrations, cameras."""
        if scan or not self.cameras.wired:
            self.cameras.refresh_devices()
        if self.mock_arms:
            ports = [{"port": f"simulated-{n}", "desc": ""} for n in ("left", "right")]
            ids = {"followers": ["left", "right"], "leaders": []}
        else:
            ports, ids = list_serial_ports(), lerobot_calibration_ids(self.layout.axes)
        return {"ports": ports, "calibrations": ids, "cameras": [d.to_dict() for d in self.cameras.devices]}

    def save_base(self, arm: str, T_W_B: np.ndarray, rms_mm: float) -> None:
        entries = load_arms()
        e = entries.get(arm) or self.arm_entries.get(arm) or ArmEntry(arm)
        e.T_W_B, e.base_residual_mm = T_W_B, round(rms_mm, 2)
        entries[arm] = e
        save_arms(entries)
        self.arm_entries[arm] = e

        self.control.submit(lambda loop: loop.set_base(arm, T_W_B)).result(2)

    def forget_bases(self, arm: str | None, why: str) -> None:
        """Drops measured arm positions (all, or one arm's) that no longer hold; the arms go on with the assumed ones.
        The simulated arms stand where the simulation puts them."""
        if self.mock_arms:
            return
        entries = load_arms()
        gone = [n for n, e in entries.items() if e.T_W_B is not None and arm in (None, n)]
        if not gone:
            return
        for n in gone:
            for e in (entries[n], self.arm_entries.get(n)):
                if e is not None:
                    e.T_W_B = e.base_residual_mm = None
        save_arms(entries)

        bases = {n: self._base(self.arm_entries.get(n) or entries[n]) for n in gone}

        def apply(loop):
            for n, (T, measured) in bases.items():
                if n in loop.arms:
                    loop.set_base(n, T, measured)

        self.control.submit(apply).result(2)
        self.log("warn", "calib", f"{why}: the measured position of {', '.join(gone)} is dropped, check its facing")

    # ------------------------------------------------------------------ recording
    def in_use(self) -> tuple[list[str], list[str]]:
        """(MAMIs, arms) of the layout: all of them, or the single arm and the MAMI that drives it."""
        one = self.layout.arms
        if one == "dual":
            return list(MAMI_NAMES), sorted(self.control.arms)
        return [m for m in MAMI_NAMES if self.control.lead.arm_for(m) == one], [one]

    def _record_roles(self, source: str) -> list[str]:
        """The tracking camera plus the cameras on what the episode is made of (MAMIs or arms)."""
        mamis, arms = self.in_use()
        unused = {f"robot_{a}" for a in self.control.arms if a not in arms}
        out = []
        for role in self.cameras.roles():
            if role_kind(role) == "pov" or (role.startswith("wrist_") and source == "mami" and role[6:] in mamis):
                out.append(role)
            elif role.startswith("robot_") and source == "arms" and role not in unused:
                out.append(role)
        return out

    def _record_sources(self, source: str) -> dict:
        if source == "arms":
            off = [a for a in self.in_use()[1] if not self.control.arms[a].arm.connected]
            if off:
                raise RecError(f"connect the arms first: {', '.join(off)}")
        srcs = {r: self.cameras.get(r) for r in self._record_roles(source)}
        for role, src in srcs.items():
            if src.latest.get() is None:
                raise RecError(f"camera {role} gives no image" + (f": {src.stats.error}" if src.stats.error else ""))
        return srcs

    def _session_meta(self, source: str) -> dict:
        cams = {}
        for role in self._record_roles(source):
            src = self.cameras.get(role)
            w, h = src.stats.size or (src.width, src.height)
            intr = self.intrinsics.get(src.uid, role_kind(role), w, h)
            cams[role] = {"uid": src.uid, "size": [w, h], "fps": src.fps, "intrinsics": intr.to_dict()}
        mamis, arms = self.in_use()
        return {
            "mock": self.mock,
            "mamis": mamis,
            "arms": arms,
            "axes": self.layout.axes,
            "joints": list(joints_of(self.layout.axes)),
            # measured ones only: an assumed position must not end up in a dataset as if it were known
            "T_W_B": {
                a: np.round(ch.T_W_B, 6).tolist() if ch.base_measured and ch.T_W_B is not None else None
                for a in arms
                for ch in [self.control.arms[a]]
            },
            "cameras": cams,
            "software": self.versions(),
            "rig_status": self.rig.status,
            "rig_sources": self.rig.raw.get("sources", {}),
        }

    def rig_bundle(self, source: str = "mami") -> dict:
        """meta/rig.json: everything needed to interpret the dataset without this repo's config."""
        m = self.rig.mami
        meta = self._session_meta(source)
        layout = "per MAMI (left, right): x y z qx qy qz qw aperture_m, TCP in W; quaternion xyzw"
        if source == "arms":
            layout = f"{' '.join(joint_names(meta['arms'], meta['joints']))}; degrees, gripper 0..100"
        cubes = {}
        for n, cm in self.cube_models.items():
            cubes[n] = {
                "source": cm.source,
                "placement": {int(k): list(v) for k, v in cm.placement.items()},
                "T_K_tag": {int(k): np.round(v, 7).tolist() for k, v in cm.T_K_tag.items()},
            }
        return {
            "format": "mami-rig/1",
            "conventions": self.rig.raw.get("conventions"),
            "source": source,
            "state_layout": layout,
            "mami": {
                "T_cube_tcp": np.round(m.T_cube_tcp, 7).tolist(),
                "T_M_tcp": np.round(m.T_M_tcp, 7).tolist(),
                "T_M_cube": np.round(m.T_M_cube, 7).tolist(),
                "slide_axis_M": m.slide_axis.tolist(),
                "aperture": {
                    "definition": "pad-to-pad distance along the slide axis (m)",
                    "closed": m.aperture_closed,
                    "pinion_pitch_radius": m.pinion_radius,
                    "jaw_pos": "s_l = mid + a/2, s_r = mid - a/2 along slide_axis_M",
                    "mid": m.mid,
                },
                "jaw_tags": {
                    s: {
                        "family": jt.family,
                        "id": jt.tag_id,
                        "edge_m": jt.edge,
                        "T_M_tag_at_cad": np.round(jt.T_M_tag_cad, 7).tolist(),
                    }
                    for s, jt in m.jaw_tags.items()
                },
                "jaw_sweeps": {k: None if v is None else v.to_dict() for k, v in self.jaw_sweeps.items()},
                "wrist_mounts": {
                    k: (None if v is None else np.round(v, 7).tolist()) for k, v in self.jaw_mounts.items()
                },
            },
            "cube": {
                "edge_m": self.rig.cube.edge,
                "tag_family": self.rig.cube.tag_family,
                "tag_edge_m": self.rig.cube.tag_edge,
                "T_K_face": {f: np.round(T, 7).tolist() for f, T in self.rig.cube.T_K_face.items()},
            },
            "cubes": cubes,
            "world": {
                "cube": self.tracker.world.cube,
                "T_K_W": np.round(self.tracker.world.T_K_W, 7).tolist(),
                "confirmed": self.tracker.world.confirmed,
            },
            "arm_bases_T_W_B": meta["T_W_B"],
            "cameras": meta["cameras"],
            "step_sha256": self.rig.raw.get("sources", {}),
            "rig_status": self.rig.status,
            "software": self.versions(),
        }

    # ------------------------------------------------------------------ logging / events
    def log(self, level: str, src: str, msg: str, echo: str | None = None, client: str | None = None) -> None:
        m = {"type": "log", "t": round(time.time() - self.t0, 3), "level": level, "src": src, "msg": msg}
        if echo:
            m["echo"] = echo
        if client:
            m["client"] = client
        self.logs.append(m)
        for fn in list(self.listeners):
            fn(m)

    def event(self, name: str, data: dict) -> None:
        m = {"type": "event", "name": name, "data": data, "t": round(time.time() - self.t0, 3)}
        for fn in list(self.listeners):
            fn(m)
        text = event_text(name, data)
        if text is not None:
            lvl = (
                "error"
                if "error" in name
                else ("warn" if name in ("control.estop", "control.deadman", "qa.flagged") else "info")
            )
            self.log(lvl, name.split(".")[0], text)

    # ------------------------------------------------------------------ state
    def versions(self) -> dict:
        out = {"mami_lab": __version__, "python": platform.python_version()}
        try:
            import lerobot

            out["lerobot"] = getattr(lerobot, "__version__", "?")
        except ImportError:
            out["lerobot"] = None
        return out

    def state(self) -> dict:
        now = now_ns()
        snap = self.tracker.snapshot(now)
        cams = self.cameras.status()
        for role, c in cams.items():
            src = self.cameras.get(role)
            if src is not None:
                w, h = src.stats.size or (src.width, src.height)
                c["calibrated"] = not self.intrinsics.get(src.uid, role_kind(role), w, h).approximate
        dets = {}
        for role, w in list(self.workers.items()):
            if role not in cams:  # its camera just moved to another role: the worker goes with the next change
                continue
            item = w.out.get()
            p50, p95 = w.total_ms.percentiles(50, 95)
            cams[role]["perc"] = {
                "hz": round(w.rate.rate(), 1),
                "detect_ms": w.detect_ms.percentiles(50)[0],
                "lat_ms_p50": p50,
                "lat_ms_p95": p95,
                "error": w.error,
            }
            if item is not None and (now - item.t_ns) < 0.5e9:
                obs = item.value
                dets[role] = {
                    "size": list(obs.size),
                    "tags": detections_for_ui(obs.dets, obs.size),
                    "approx": obs.intrinsics_approx,
                }
                if role_kind(role) == "pov":
                    src = self.cameras.get(role)
                    if src is not None:
                        intr = self.intrinsics.get(src.uid, "pov", *obs.size)
                        fy = float(intr.K[1, 1])
                        dets[role]["vfov_deg"] = round(float(np.degrees(2 * np.arctan(obs.size[1] / 2 / fy))), 2)
        ctl = self.control.status()
        align = ctl.pop("mami_align")
        return {
            "type": "state",
            "t": round(time.time() - self.t0, 3),
            "mock": self.mock,
            "mode": ctl.pop("mode"),
            "estop": ctl.pop("estop"),
            "engaged": ctl.pop("engaged"),
            "arms": ctl.pop("arms"),
            "layout": self.layout_status(),
            "control": ctl,
            # the MAMI's pose as lead mode uses it: in W turned to its arm's start pose (modes/start_pose.py)
            "mamis": {m: v | {"align": align.get(m)} for m, v in snap["mamis"].items()},
            "cubes": snap["cubes"],
            "world": snap["world"],
            "views": snap["cams"],  # every overview camera: placed in the world, sees the world cube
            "cams": cams,
            "dets": dets,
            "rec": self.recorder.status(),
            "wizard": None if self.wizard is None else self.wizard.status(),
            "hwplay": None if self.play is None else self.play.status(),
        }

    # ------------------------------------------------------------------ hardware (Settings > Hardware)
    def hw_settings(self) -> dict:
        m = self.control.motion
        return {k: getattr(m, k) for k in hwcfg.KEYS}

    def save_hardware(self) -> None:
        hwcfg.save(self.hw_settings(), self.hw_tests, play=self.hw_play, mounts=self.hw_mounts)

    def hw_defaults(self) -> None:
        d = hwcfg.defaults()

        def op(loop: ControlLoop) -> None:
            for k in ("servo_correct", "servo_ki", "servo_dynamic"):
                setattr(loop.motion, k, d[k])
            loop.set_servo_accel(d["servo_accel"])
            loop.set_servo_gains(d["servo_p"], d["servo_d"], d["servo_i"])

        self.control.submit(op).result(5)
        self.save_hardware()

    def hw_test(self, arm: str) -> float:
        """Plan the hardware test from where the arm is told to be and start it; its duration in seconds."""
        return self._hw_run(arm, "test")

    def hw_animate(self, arm: str) -> float:
        """The show (robots/showoff.py), played like the test; nothing is measured. Its duration in seconds."""
        return self._hw_run(arm, "show")

    def _hw_run(self, arm: str, what: str) -> float:
        ch = self.control.arms.get(arm)
        if ch is None:
            raise KeyError(f"no arm '{arm}'")
        if ch.kin is None:
            raise RuntimeError(f"{arm}: no kinematics, the {what} cannot check its poses")
        if not ch.arm.connected:
            raise RuntimeError(f"{arm}: not connected")
        if self.control.mode != "basic":
            raise RuntimeError(f"the {what} runs in basic mode (mode basic)")
        if self.play_active():
            raise RuntimeError("the joint play is being measured: finish or cancel it first")
        if self.control.hwtest.get("state") == "running":
            raise RuntimeError("the arm is in a test or show already")
        limp = not ch.arm.torque_on  # a limp arm rests where it is: torque on holds it there, off again afterwards
        if limp:
            self.control.submit(lambda loop: loop.torque(arm, True)).result(5)
            time.sleep(0.1)
        try:
            q_cmd = self.control.submit(lambda loop: dict(loop._ch(arm).q_cmd or {})).result(5)
            if not q_cmd:
                raise RuntimeError(f"{arm}: no joint reading yet")
            planner = (
                hwtest.Planner(ch.kin, ch.arm.joints)
                if what == "test"
                else showoff.Show(ch.kin, ch.arm.joints, self.control.safety.vmax_deg_s, self.control.motion.servo_p)
            )
            segs = planner.plan(q_cmd)  # ValueError: a pose that does not fit
            T = self.control.submit(lambda loop: loop.start_test(arm, segs, what)).result(5)
        except Exception:
            if limp:
                self.control.submit(lambda loop: loop.torque(arm, False)).result(5)
            raise
        settings = self.hw_settings()
        threading.Thread(target=self._hw_watch, args=(arm, settings, T, limp, what), daemon=True).start()
        return T

    def _hw_watch(self, arm: str, settings: dict, T: float, limp: bool = False, what: str = "test") -> None:
        end = time.monotonic() + T + 30.0
        while self.control.hwtest.get("state") == "running":
            if time.monotonic() > end:
                self.control.submit(lambda loop: loop.stop_test("took too long")).result(5)
                break
            time.sleep(0.2)
        rec = self.control.submit(lambda loop: loop.take_test_recording(arm)).result(5)
        st = dict(self.control.hwtest)
        if limp and st.get("state") == "done":  # back where it rested: limp again, as it was
            time.sleep(0.5)
            self.control.submit(lambda loop: loop.torque(arm, False)).result(5)
        if what == "show":
            self.event("hw.animate", {"arm": arm, "state": st.get("state"), "why": st.get("why")})
            return
        if st.get("state") != "done" or len(rec) < 50:
            self.event("hw.test", {"arm": arm, "state": "aborted", "why": st.get("why")})
            return
        ch = self.control.arms[arm]
        try:
            res = hwtest.analyse(
                [r[0] for r in rec], [r[1] for r in rec], [r[2] for r in rec], ch.kin, [r[3] for r in rec]
            )
        except Exception as e:  # noqa: BLE001
            self.event("hw.test", {"arm": arm, "state": "aborted", "why": f"analysis failed: {e}"})
            return
        self.hw_tests.append(hwcfg.test_entry(arm, settings, res, T))
        self.save_hardware()
        self.event("hw.test", {"arm": arm, "state": "done", "result": res})
        self.event("config.changed", {"key": "hardware"})

    # ------------------------------------------------------------------ joint play (Settings > Hardware)
    def play_active(self) -> bool:
        return self.play is not None and self.play.active

    def end_effector_cubes(self) -> list[str]:
        return sorted(n for n in self.cube_models if n != self.tracker.world.cube)

    def play_start(self, arm: str, cube: str | None = None) -> dict:
        """Measure how far each joint moves freely (robots/playtest.py). Nothing moves: the torque goes off (a powered
        arm sinks under its weight, so the user steadies it) and the user moves one joint at a time. With a tag cube on
        the arm and a stationary camera, the camera's pose of it too: the cube is found by itself (`cube` names one)."""
        if self.play_active():
            raise RuntimeError("the joint play is being measured already")
        if self.control.hwtest.get("state") == "running":
            raise RuntimeError("a hardware test is running")
        ch = self.control.arms.get(arm)
        if ch is None:
            raise KeyError(f"no arm '{arm}'")
        if ch.kin is None:
            raise RuntimeError(f"{arm}: no kinematics")
        if not ch.arm.connected:
            raise RuntimeError(f"{arm}: not connected")
        if self.control.teleop:
            raise RuntimeError("teleop is on: stop it first")
        if self.control.estop != "off":
            raise RuntimeError("the e-stop is on")
        cube, track, T_E, mount = self._play_camera(arm, cube)
        if ch.arm.torque_on:
            self.control.submit(lambda loop: loop.torque(arm, False)).result(5)
        T_W_B = ch.T_W_B if ch.T_W_B is not None and ch.base_measured else None
        sess = playtest.PlaySession(arm, ch.arm.joints, ch.kin.fk, T_W_B, cube, track, T_E, mount)
        if self.play is not None:
            self._play_unhook(self.play)
        self.play = sess
        self.control.sample_listeners.append(sess.on_arm)
        if track is not None:
            self.tracker.listeners.append(sess.on_cam)
        threading.Thread(target=self._play_watch, args=(sess,), daemon=True).start()
        self.event("hw.play", {"arm": arm, "state": "rest"})
        return sess.status()

    def _play_camera(self, arm: str, cube: str | None):
        """(cube, its row in the tracker, tracked frame -> cube, its mount on the arm), or all None: the camera part
        needs a tag cube on the arm (the one whose mount is measured, else the only one), a stationary camera, and the
        arm's base or that mount measured. A cube named but not usable is refused; one looked for is just left out."""
        named = cube is not None
        cubes = self.end_effector_cubes()
        m = self.hw_mounts.get(arm) or {}
        if not named:
            cube = m.get("cube") if m.get("cube") in cubes else cubes[0] if len(cubes) == 1 else None
        if cube is None:
            return None, None, None, None
        ch = self.control.arms[arm]
        mount = np.array(m["T_tcp_cube"], float) if m.get("cube") == cube else None
        why = (
            f"no tag cube '{cube}' (the world cube cannot be one)"
            if cube not in cubes
            else "no stationary camera runs: the cube needs one that sees it and the world cube"
            if not any(role_kind(r) == "pov" for r in self.workers)
            else f"{arm}: neither its base nor where the cube sits on it is measured (Calibrate > base)"
            if mount is None and (ch.T_W_B is None or not ch.base_measured)
            else None
        )
        if why:
            if named:
                raise ValueError(why) if cube not in cubes else RuntimeError(why)
            return None, None, None, None
        if cube in self.tracker.mami_cubes:  # tracked as a MAMI: its TCP, back to the cube
            return cube, ("mami", self.tracker.mami_cubes[cube]), inv(self.tracker.T_cube_tcp), mount
        return cube, ("cube", cube), None, mount

    def _play_unhook(self, sess: playtest.PlaySession) -> None:
        for lst, fn in ((self.control.sample_listeners, sess.on_arm), (self.tracker.listeners, sess.on_cam)):
            with contextlib.suppress(ValueError):
                lst.remove(fn)

    def _play_interrupted(self, arm: str) -> str | None:
        if self.control.estop != "off":
            return "the e-stop was pressed"
        ch = self.control.arms.get(arm)
        if ch is None or not ch.arm.connected:
            return "the arm was disconnected"
        if ch.arm.torque_on:
            return "the torque went on"
        if self.control.teleop:
            return "teleop went on"
        return None

    def _play_abort(self, sess: playtest.PlaySession, why: str) -> None:
        sess.set_phase("aborted", why=why)
        self._play_unhook(sess)
        self.event("hw.play", {"arm": sess.arm, "state": "aborted", "why": why})

    def _play_watch(self, sess: playtest.PlaySession) -> None:
        arm = sess.arm
        try:
            t0 = time.monotonic()
            while sess.phase == "rest" and time.monotonic() - t0 < playtest.REST_S:
                if why := self._play_interrupted(arm):
                    self._play_abort(sess, why)
                    return
                time.sleep(0.05)
            if sess.phase != "rest":  # cancelled
                return
            sess.set_phase("joint", sess.joints[0])
            while sess.active:
                if why := self._play_interrupted(arm):
                    self._play_abort(sess, why)
                    return
                time.sleep(0.05)
        except Exception as e:  # noqa: BLE001
            self._play_abort(sess, f"failed: {e}")

    def play_joint(self, joint: str) -> None:
        s = self.play
        if s is None or s.phase != "joint":
            raise RuntimeError("no joint is being measured now")
        if joint not in s.joints:
            raise ValueError(f"no joint '{joint}' (one of {', '.join(s.joints)})")
        s.set_phase("joint", joint)

    def play_finish(self, save: bool) -> str:
        """Done (save) or cancel. The torque stays off."""
        s = self.play
        if s is None or not s.active:
            raise RuntimeError("no joint play measurement is running")
        if s.phase == "rest" or not save:
            self._play_abort(s, "cancelled")
            return "cancelled"
        s.set_phase("done")
        self._play_unhook(s)
        if any(r.get("play_deg") is not None for r in s.results.values()):
            self.hw_play.append(s.summary())
            self.save_hardware()
            s.saved = True
            self.event("config.changed", {"key": "hardware"})
        self.event("hw.play", {"arm": s.arm, "state": "done"})
        return "saved" if s.saved else "nothing measured to save"

    def play_close(self) -> None:
        if self.play_active():
            raise RuntimeError("the measurement is still running: finish or cancel it first")
        if self.play is not None:
            self._play_unhook(self.play)
        self.play = None

    def hw_summary(self) -> dict:
        d, s = hwcfg.defaults(), self.hw_settings()
        arms = {}
        for n, ch in self.control.arms.items():
            tests = [t for t in self.hw_tests if t.get("arm") == n]
            last = tests[-1] if tests else None
            acc = getattr(ch.kin, "accuracy", None)
            model = (acc.meta or {}).get("error_after_mm") if acc is not None else None
            est = hwtest.estimate(s, d, last)
            hold = est["values"].get("hold_mm")
            est["values"]["total_mm"] = (
                None if model is None or hold is None else round(float(np.hypot(model, hold)), 2)
            )
            arms[n] = {
                "estimate": est,
                "model_mm": model,
                "last": last,
                "previous": tests[-2] if len(tests) > 1 else None,
                "same": next((t for t in reversed(tests) if t.get("settings") == s), None),
                "play": [m for m in self.hw_play if m.get("arm") == n][-2:],
                "mount_cube": (self.hw_mounts.get(n) or {}).get("cube"),
                "base_measured": ch.T_W_B is not None and ch.base_measured,
            }
        return {"settings": s, "defaults": d, "ranges": hwcfg.RANGES, "arms": arms, "cubes": self.end_effector_cubes()}

    def config_summary(self) -> dict:
        ids = lerobot_calibration_ids(self.layout.axes)

        def arm(n: str, e: ArmEntry) -> dict:
            ch = self.control.arms.get(n)
            if self.mock_arms:
                ok = ch is None or ch.arm.calibrated
            else:
                ok = bool(e.id) and e.id in ids["leaders" if e.role == "leader" else "followers"]
            reach = getattr(ch.kin, "reach", None) if ch is not None else None
            return e.to_dict() | {"kind": e.kind, "calibrated": ok, "reach": reach and reach.to_dict()}

        return {
            "mock": self.mock,
            "versions": self.versions(),
            "rig": {
                "status": self.rig.status,
                "sources": self.rig.raw.get("sources", {}),
                "T_cube_tcp": np.round(self.rig.mami.T_cube_tcp, 6).tolist(),
                "cube_edge_m": self.rig.cube.edge,
                "tag_family": self.rig.cube.tag_family,
                "jaw_tags": {
                    s: {"family": j.family, "id": j.tag_id, "edge_m": round(j.edge, 6)}
                    for s, j in self.rig.mami.jaw_tags.items()
                },
                "report": "docs/cad_report.md",
            },
            "cubes": {
                n: {
                    "source": m.source,
                    "family": m.family,
                    "tag_edge_m": m.edge,
                    "tags": sorted(int(k) for k in m.T_K_tag),
                    # column-major 4x4 (three.js Matrix4.fromArray) of each tag frame in the cube frame K
                    "T_K_tag": {
                        int(k): np.asarray(T, float).T.reshape(-1).round(6).tolist() for k, T in m.T_K_tag.items()
                    },
                }
                for n, m in self.cube_models.items()
            },
            "mami": {
                "T_M_tcp": self.rig.mami.T_M_tcp.T.reshape(-1).round(6).tolist(),
                "T_M_cube": self.rig.mami.T_M_cube.T.reshape(-1).round(6).tolist(),
                "aperture_cad": self.rig.mami.aperture_cad,
                "pinion_radius": self.rig.mami.pinion_radius,
                "cubes": dict(self.tracker.mami_cubes),
            },
            "world": {"cube": self.tracker.world.cube, "confirmed": self.tracker.world.confirmed},
            "tracking": self.tracker.p.to_dict(),
            "lead": self.control.lead.to_dict(),
            "safety": self.control.safety.to_dict(),
            "motion": self.control.motion.to_dict(),
            "hardware": self.hw_summary(),
            "dataset": self.recorder.dataset.to_dict(),
            "jaws": {m: (self.jaw_sweeps.get(m) or self.jaw_mounts.get(m)) is not None for m in MAMI_NAMES},
            "arms": {n: arm(n, e) for n, e in self.arm_entries.items()},
            "lerobot_calibrations": ids,
            "camera_roles": {r: {"uid": s.uid} for r, s in ((r, self.cameras.get(r)) for r in self.cameras.roles())},
            "lan": self.lan,
            "dirs": {"config": str(paths.config_dir()), "data": str(paths.data_dir())},
            "urdf": urdf_url(self.layout.axes),
            "axes": self.layout.axes,
            "joints": list(joints_of(self.layout.axes)),
        }

    # ------------------------------------------------------------------ health (boot overlay)
    def health(self) -> list[dict]:
        checks = []

        def add(name, ok, detail, fix=None, warn=False):
            checks.append({"name": name, "ok": bool(ok), "warn": bool(warn and not ok), "detail": detail, "fix": fix})

        add("bridge", True, f"mami-lab {__version__}" + (" (mock)" if self.mock else ""))
        add(
            "rig geometry",
            self.rig.confirmed,
            f"rig.yaml {self.rig.status}",
            "review docs/cad_report.md, then: mami-lab rig confirm",
            warn=True,
        )
        if self.mock_arms:
            add("serial ports", True, "mock arms")
            add("arm calibrations", True, "mock arms")
        else:
            ports = list_serial_ports()
            add(
                "serial ports",
                bool(ports),
                f"{len(ports)} found" if ports else "none",
                "plug in the arm controller (USB) and check the cable; on macOS ports look like /dev/cu.usbmodem* or /dev/cu.wchusbserial*",
                warn=True,
            )
            ids = lerobot_calibration_ids()
            need = [e.id for e in self.arm_entries.values() if e.id]
            missing = [i for i in need if i not in ids["followers"] + ids["leaders"]]
            add(
                "arm calibrations",
                not missing and bool(need),
                (f"missing {missing}" if missing else (f"{len(need)} configured" if need else "no arms configured")),
                "SETUP: choose the arm's port and calibration, then calibrate its joints (cal joints <arm>)",
                warn=True,
            )
        cams = self.cameras.status()
        if not cams:
            add("cameras", False, "no camera roles assigned", "cam list, then cam role <cam> <role>", warn=True)
        for role, c in sorted(cams.items()):
            fps = c.get("fps") or 0
            ok = c.get("opened") and fps > 0.5 * float(c.get("target_fps") or 30)
            detail = f"{fps:.1f} fps" if c.get("opened") else (c.get("error") or "not open")
            add(
                f"camera {role}",
                ok,
                detail,
                "open MAMI Lab on the phone and keep the page in front"
                if c.get("kind") == "phone"
                else "check the cable / camera permission (System Settings > Privacy > Camera); low fps: add light",
                warn=bool(c.get("opened")),
            )
        for role in sorted(cams):
            src = self.cameras.get(role)
            if src is None:
                continue
            w, h = src.stats.size or (src.width, src.height)
            intr = self.intrinsics.get(src.uid, role_kind(role), w, h)
            add(
                f"intrinsics {role}",
                not intr.approximate,
                "calibrated" if not intr.approximate else "approximate (guess)",
                f"cal intrinsics {role}",
                warn=True,
            )
        snap = self.tracker.snapshot()
        add(
            "world cube",
            snap["world"]["visible"],
            "visible" if snap["world"]["visible"] else "not visible",
            "put the world cube in view of the POV camera; map it first: cal cube world",
            warn=True,
        )
        hf = _hf_user()
        add(
            "HF authentication",
            hf is not None,
            hf or "not logged in",
            "hf auth login (only needed for push)",
            warn=True,
        )
        self.health_cache = {"t": time.time(), "checks": checks}
        return checks


def _hf_user() -> str | None:
    try:
        from huggingface_hub import HfFolder, whoami

        if not HfFolder.get_token():
            return None
        return whoami().get("name")
    except Exception:  # noqa: BLE001 - offline or not logged in
        try:
            from huggingface_hub import get_token

            return "token present (offline)" if get_token() else None
        except Exception:  # noqa: BLE001
            return None
