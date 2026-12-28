"""The command set (brief section 8, terminal), bound to a Runtime. Motion and state changes need the control
token; `estop` never does. Handlers run in a worker thread (never on the asyncio loop)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from mami_lab.commands.registry import Arg, CommandError, Registry
from mami_lab.config import paths
from mami_lab.config.hardware import KEYS as HW_KEYS
from mami_lab.config.hardware import RANGES as HW_RANGES
from mami_lab.robots.arm import ALL_JOINTS

R = Registry()
ARM_ARG = Arg("arm", help="arm name (left, right, ...)")


@dataclass
class Ctx:
    client: str = "terminal"
    has_token: bool = True


def _wait(fut, timeout=10.0):
    try:
        return fut.result(timeout)
    except CommandError:
        raise
    except TimeoutError:
        raise CommandError("timeout", "the arms do not answer: check power and USB, then try again") from None
    except (RuntimeError, ValueError, KeyError) as e:
        raise CommandError("refused", str(e).strip("'")) from None


# ---------------------------------------------------------------------------- general
@R.add("help", [Arg("topic", optional=True)], "list commands (help <group> for one group)")
def _help(rt, ctx, topic=None):
    return {"text": R.help_text(topic)}


@R.add("status", [], "one-line status of mode, arms, MAMIs, recording")
def _status(rt, ctx):
    s = rt.state()
    arms = (
        ", ".join(f"{n}:{'on' if a['torque'] else 'off' if a['connected'] else 'disc'}" for n, a in s["arms"].items())
        or "none"
    )
    mamis = ", ".join(f"{n}:{m['state']}" for n, m in s["mamis"].items())
    return {"text": f"mode {s['mode']} | estop {s['estop']} | arms {arms} | mamis {mamis} | rec {s['rec']['state']}"}


@R.add(
    "demo",
    [Arg("on", "bool")],
    "on: simulated cameras, MAMIs and arms; off: the real hardware. Takes effect at once",
    needs_token=True,
)
def _demo(rt, ctx, on):
    try:
        rt.switch(on)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": "demo: everything is simulated" if on else "real hardware"}


@R.add(
    "setup.reset",
    [],
    "start the setup from scratch: layout, arm ports, camera roles and the world cube's place are put aside "
    "(config/backup/); joint calibrations with their servos, lenses, cubes and jaws stay",
    needs_token=True,
)
def _setup_reset(rt, ctx):
    try:
        where = rt.reset_setup()
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"setup from scratch (old files: {where})"}


@R.add("health", [], "re-run the boot health checks")
def _health(rt, ctx):
    checks = rt.health()
    lines = [
        f"{'ok ' if c['ok'] else ('-- ' if c['warn'] else '!! ')}{c['name']:<22} {c['detail']}"
        + ("" if c["ok"] or not c["fix"] else f"  -> {c['fix']}")
        for c in checks
    ]
    return {"text": "\n".join(lines), "checks": checks}


# ---------------------------------------------------------------------------- arms
@R.add("arm.list", [], "arms, ports and LeRobot calibration ids")
def _arm_list(rt, ctx):
    from mami_lab.config.arms import lerobot_calibration_ids
    from mami_lab.robots.arm import list_serial_ports

    st = rt.control.status()
    lines = []
    for n, a in st["arms"].items():
        e = rt.arm_entries.get(n)
        lines.append(
            f"{n:<8} {'connected' if a['connected'] else 'disconnected':<12} torque {'on ' if a['torque'] else 'off'}  "
            f"{(e.port if e else '') or '-':<28} id={(e.id if e else '') or '-'}  position {'measured' if a['registered'] else 'assumed'}"
        )
    for n, ld in st["leaders"].items():
        lines.append(f"{n:<8} leader {'connected' if ld['connected'] else 'disconnected'}")
    ports = list_serial_ports()
    lines.append("ports: " + (", ".join(p["port"] for p in ports) or "none"))
    ids = lerobot_calibration_ids()
    lines.append(f"lerobot calibrations: followers {ids['followers']} leaders {ids['leaders']}")
    return {
        "text": "\n".join(lines) if lines else "no arms configured (arm add ...)",
        "arms": {
            n: {
                "port": (rt.arm_entries[n].port if n in rt.arm_entries else None),
                "id": (rt.arm_entries[n].id if n in rt.arm_entries else None),
            }
            for n in st["arms"]
        },
        "ports": ports,
        "calibrations": ids,
    }


@R.add(
    "arm.add",
    [
        Arg("name"),
        Arg("port"),
        Arg("id", help="LeRobot calibration id"),
        Arg("role", "choice", ("follower", "leader"), optional=True, default="follower"),
        Arg("leader", optional=True, help="leader name driving this follower in teleop"),
    ],
    "add an arm, or change its port and calibration id (saved in config/arms.yaml)",
    needs_token=True,
)
def _arm_add(rt, ctx, name, port, id, role="follower", leader=None):
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise CommandError("bad_arg", "arm names: small letters, digits and _")
    if not re.fullmatch(r"[\w.-]*", id):
        raise CommandError("bad_arg", "calibration names: letters, digits, . _ and -")  # it becomes a file name
    try:
        rt.configure_arm(name, port, id, role, leader)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"{name} ({role}): port {port or '-'}, calibration {id or '-'}"}


@R.add("arm.connect", [ARM_ARG], "connect (torque stays off; nothing moves)", needs_token=True)
def _arm_connect(rt, ctx, arm):
    _wait(rt.control.submit(lambda loop: loop.connect(arm)), 20)
    return {"text": f"{arm} connected, torque off"}


@R.add("arm.disconnect", [ARM_ARG], "disconnect (torque off first)", needs_token=True)
def _arm_disconnect(rt, ctx, arm):
    def op(loop):
        a = loop.leaders.get(arm) or loop._ch(arm).arm
        a.disconnect()

    _wait(rt.control.submit(op))
    return {"text": f"{arm} disconnected"}


@R.add("arm.torque", [ARM_ARG, Arg("on", "bool")], "torque on|off (on holds the current pose)", needs_token=True)
def _arm_torque(rt, ctx, arm, on):
    _wait(rt.control.submit(lambda loop: loop.torque(arm, on)))
    return {"text": f"{arm} torque {'on' if on else 'off'}"}


@R.add("arm.home", [ARM_ARG], "move to the home pose (velocity limited)", needs_token=True)
def _arm_home(rt, ctx, arm):
    _wait(rt.control.submit(lambda loop: loop.home(arm)))
    return {"text": f"{arm} homing"}


@R.add(
    "arm.set",
    [ARM_ARG, Arg("joint", "choice", ALL_JOINTS), Arg("value", "float", help="degrees (gripper 0..100)")],
    "set one joint target (basic mode, torque on)",
    needs_token=True,
)
def _arm_set(rt, ctx, arm, joint, value):
    q = _wait(rt.control.submit(lambda loop: loop.set_joint_target(arm, {joint: value})))
    return {"target": q}


@R.add(
    "arm.layout",
    [Arg("arms", help="dual, or the name of the one arm to control")],
    "control both arms or a single one (the other holds)",
    needs_token=True,
)
def _arm_layout(rt, ctx, arms):
    try:
        rt.set_layout(arms=arms)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": "controlling both arms" if arms == "dual" else f"controlling only {arms}"}


@R.add(
    "arm.axes",
    [Arg("axes", "choice", ("5", "6"), help="5: the SO-101; 6: with a rotating elbow")],
    "the arms' type, for every arm of this setup (demo and hardware each keep their own). Takes effect at once",
    needs_token=True,
)
def _arm_axes(rt, ctx, axes):
    try:
        rt.set_axes(int(axes))
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"{axes}-axis arms"}


@R.add(
    "arm.gripper",
    [ARM_ARG, Arg("fitted", "bool", help="off: no gripper servo yet, the arm runs without it")],
    "whether the arm's gripper servo is fitted; without it the gripper is only simulated",
    needs_token=True,
)
def _arm_gripper(rt, ctx, arm, fitted):
    try:
        rt.set_gripper_motor(arm, fitted)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"{arm}: gripper servo {'fitted' if fitted else 'not fitted (simulated)'}"}


@R.add(
    "arm.facing",
    [Arg("facing", "choice", ("away", "user"))],
    "arms reach away from or toward the user (for arms whose position is not measured by cal base)",
    needs_token=True,
)
def _arm_facing(rt, ctx, facing):
    try:
        rt.set_layout(facing=facing)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"arms face {'away from' if facing == 'away' else 'toward'} the user"}


@R.add("arm.teleop", [Arg("on", "bool")], "leader -> follower teleoperation (basic mode)", needs_token=True)
def _arm_teleop(rt, ctx, on):
    _wait(rt.control.submit(lambda loop: loop.set_teleop(on)))
    return {"text": f"teleop {'on' if on else 'off'}"}


# ---------------------------------------------------------------------------- cameras
@R.add("cam.list", [], "cameras with stable ids, modes and roles")
def _cam_list(rt, ctx):
    devs = rt.cameras.refresh_devices()
    roles = {a.uid: r for r, a in rt.cameras.assignments.items()}
    lines = [
        f"[{d.cv_index}] {d.name:<28} uid={d.uid}  role={roles.get(d.uid, '-')}  modes={', '.join(f'{w}x{h}@{f:.0f}' for w, h, f in d.modes[:3])}"
        for d in devs
    ]
    for role, c in rt.cameras.status().items():
        lines.append(
            f"running {role:<12} {c['kind']:<5} {c['fps']:>5.1f}/{c['target_fps']:.0f} fps  size={c['size']}  {c.get('error') or ''}"
        )
    return {"text": "\n".join(lines) or "no cameras", "devices": [d.to_dict() for d in devs]}


def _cameras_free(rt):
    if (why := rt.cameras_locked()) is not None:
        raise CommandError("refused", why)


@R.add(
    "cam.role",
    [
        Arg("cam", help="uid, OpenCV index or a name fragment"),
        Arg("role", help="wrist_left | wrist_right | pov | robot_<name>"),
        Arg("width", "int", optional=True),
        Arg("height", "int", optional=True),
        Arg("fps", "float", optional=True),
    ],
    "assign a camera to a role (saved by stable uid)",
    needs_token=True,
)
def _cam_role(rt, ctx, cam, role, width=None, height=None, fps=None):
    _cameras_free(rt)
    try:
        a = rt.cameras.assign(cam, role, width, height, fps)
    except ValueError as e:
        raise CommandError("bad_arg", str(e)) from None
    rt.cameras_changed()
    return {"text": f"{a.name} -> {role} ({a.width}x{a.height}@{a.fps:.0f})"}


@R.add("cam.unassign", [Arg("role")], "stop a camera role", needs_token=True)
def _cam_unassign(rt, ctx, role):
    _cameras_free(rt)
    rt.cameras.unassign(role)
    rt.cameras_changed()
    return {"text": f"{role} stopped"}


# ---------------------------------------------------------------------------- calibration
def _new_wizard(rt, w):
    if rt.wizard is not None and rt.wizard.state in ("collecting", "solved"):
        rt.wizard.cancel()
    rt.wizard = w
    rt.event("calib.started", w.status())
    return {"text": w.message, "wizard": w.status()}


def _wiz(rt):
    if rt.wizard is None:
        raise CommandError("refused", "no calibration running")
    return rt.wizard


@R.add(
    "cal.intrinsics",
    [Arg("cam", help="camera role")],
    "ChArUco intrinsics (fisheye for wrist cameras)",
    needs_token=True,
)
def _cal_intr(rt, ctx, cam):
    from mami_lab.calibration.wizards import IntrinsicsWizard, WizardError

    try:
        return _new_wizard(rt, IntrinsicsWizard(rt, cam))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.cube",
    [
        Arg("name", help="world | mami_left | mami_right | calib | base_<arm> ..."),
        Arg("anchor_id", "int", optional=True),
        Arg("anchor_face", "choice", ("+x", "-x", "+y", "-y", "+z", "-z"), optional=True, default="+x"),
    ],
    "cube mapping wizard: tag ids -> faces",
    needs_token=True,
)
def _cal_cube(rt, ctx, name, anchor_id=None, anchor_face="+x"):
    from mami_lab.calibration.wizards import CubeMapWizard, WizardError

    try:
        return _new_wizard(rt, CubeMapWizard(rt, name, anchor_id, anchor_face))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add("cal.forget", [Arg("name")], "remove a cube that was added (not the world or a MAMI's)", needs_token=True)
def _cal_forget(rt, ctx, name):
    try:
        rt.forget_cube(name)
    except ValueError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"cube {name} removed"}


@R.add("cal.top", [Arg("tag", "int")], "after solving a MAMI's cube: the tag that faces up", needs_token=True)
def _cal_top(rt, ctx, tag):
    from mami_lab.calibration.wizards import CubeMapWizard, WizardError

    w = _wiz(rt)
    if not isinstance(w, CubeMapWizard):
        raise CommandError("refused", "only while mapping the cube of a MAMI")
    try:
        w.set_top(tag)
    except WizardError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"tag {tag} faces up", "wizard": w.status()}


@R.add("cal.refine", [Arg("name")], "cube refinement (bundle adjustment, kept only if better)", needs_token=True)
def _cal_refine(rt, ctx, name):
    from mami_lab.calibration.wizards import RefineWizard, WizardError

    try:
        return _new_wizard(rt, RefineWizard(rt, name))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add("cal.world", [Arg("cube", optional=True, default="world")], "define W from the world cube", needs_token=True)
def _cal_world(rt, ctx, cube="world"):
    from mami_lab.calibration.wizards import WizardError, WorldWizard

    try:
        return _new_wizard(rt, WorldWizard(rt, cube))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.base",
    [ARM_ARG, Arg("cube", optional=True, default="calib")],
    "optional: measure where an arm stands (cube on the gripper, move by hand)",
    needs_token=True,
)
def _cal_base(rt, ctx, arm, cube="calib"):
    from mami_lab.calibration.wizards import BaseWizard, WizardError

    try:
        return _new_wizard(rt, BaseWizard(rt, arm, cube))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.jaw",
    [Arg("mami", "choice", ("left", "right")), Arg("open_mm", "float", optional=True)],
    "gripper opening: open and close the MAMI's gripper fully once (open_mm: how far it opens, default 74)",
    needs_token=True,
)
def _cal_jaw(rt, ctx, mami, open_mm=None):
    from mami_lab.calibration.wizards import JawWizard, WizardError

    try:
        return _new_wizard(rt, JawWizard(rt, mami, open_mm))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.mount",
    [Arg("mami", "choice", ("left", "right")), Arg("aperture_mm", "float", optional=True, default=0.0)],
    "wrist camera mount from views at a known opening (default closed); needs a calibrated lens",
    needs_token=True,
)
def _cal_mount(rt, ctx, mami, aperture_mm=0.0):
    from mami_lab.calibration.wizards import MountWizard, WizardError

    try:
        return _new_wizard(rt, MountWizard(rt, mami, aperture_mm))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.joints",
    [ARM_ARG],
    "motor calibration (lerobot-calibrate): torque off, move the arm by hand",
    needs_token=True,
)
def _cal_joints(rt, ctx, arm):
    from mami_lab.calibration.wizards import JointsWizard, WizardError

    if rt.recorder.state == "recording":
        raise CommandError("refused", "stop the recording first")
    if rt.wizard is not None and rt.wizard.state in ("collecting", "solved"):
        rt.wizard.cancel()  # it may hold the same serial port
    try:
        return _new_wizard(rt, JointsWizard(rt, arm))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "cal.gripper",
    [ARM_ARG],
    "the gripper's closed and open position, moved by its own motor while a button is held (the arm's motors are off)",
    needs_token=True,
)
def _cal_gripper(rt, ctx, arm):
    from mami_lab.calibration.wizards import GripperWizard, WizardError

    if rt.recorder.state == "recording":
        raise CommandError("refused", "stop the recording first")
    if rt.control.estop != "off":
        raise CommandError("refused", "reset the e-stop first")
    if rt.wizard is not None and rt.wizard.state in ("collecting", "solved"):
        rt.wizard.cancel()  # it may hold the same serial port
    ch = rt.control.arms.get(arm)
    if ch is not None and ch.arm.torque_on:
        raise CommandError("refused", "turn the motors off first (hold the arm: it drops)")
    try:
        return _new_wizard(rt, GripperWizard(rt, arm))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


def _jog(rt):
    jog = getattr(_wiz(rt), "jog", None)
    if jog is None:
        raise CommandError("refused", "no gripper is being calibrated")
    return jog


@R.add(
    "cal.mark",
    [Arg("end", "choice", ("closed", "open"))],
    "gripper calibration: here it is closed / open",
    needs_token=True,
)
def _cal_mark(rt, ctx, end):
    from mami_lab.robots.arm import ArmError

    try:
        _jog(rt).mark(end)
    except ArmError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"gripper {end}", "wizard": rt.wizard.status()}


@R.add("cal.swap", [], "gripper calibration: the buttons turn its motor the other way round", needs_token=True)
def _cal_swap(rt, ctx):
    _jog(rt).swap()
    return {"wizard": rt.wizard.status()}


@R.add(
    "cal.servos",
    [ARM_ARG],
    "which servo is which joint: move each joint by hand when asked (torque off, nothing moves)",
    needs_token=True,
)
def _cal_servos(rt, ctx, arm):
    from mami_lab.calibration.wizards import ServosWizard, WizardError

    if rt.recorder.state == "recording":
        raise CommandError("refused", "stop the recording first")
    if rt.wizard is not None and rt.wizard.state in ("collecting", "solved"):
        rt.wizard.cancel()  # it may hold the same serial port
    try:
        return _new_wizard(rt, ServosWizard(rt, arm))
    except WizardError as e:
        raise CommandError("refused", str(e)) from None


@R.add("cal.capture", [], "capture one sample (world, base) or the middle position (joints)", needs_token=True)
def _cal_capture(rt, ctx):
    from mami_lab.calibration.wizards import WizardError

    try:
        r = _wiz(rt).capture()
    except WizardError as e:
        raise CommandError("refused", str(e)) from None
    return {"result": r, "wizard": rt.wizard.status()}


@R.add("cal.solve", [], "solve the running calibration", needs_token=True)
def _cal_solve(rt, ctx):
    w = _wiz(rt)
    try:
        r = w.solve()
    except Exception as e:  # noqa: BLE001
        w.state = "failed"
        w.message = str(e)
        raise CommandError("failed", f"{w.kind}: {e}") from None
    rt.event("calib.solved", w.status())
    return {"text": w.message or json.dumps(r)[:400], "wizard": w.status()}


@R.add("cal.save", [], "save the solved calibration", needs_token=True)
def _cal_save(rt, ctx):
    from mami_lab.calibration.wizards import WizardError

    w = _wiz(rt)
    try:
        r = w.save()
    except WizardError as e:
        raise CommandError("refused", str(e)) from None
    rt.event("calib.saved", w.status())
    if r.get("path"):
        rt.log("info", "calib", f"{w.kind} {w.target} -> {r['path']}")
    return {"text": f"saved {w.kind} {w.target}", "result": r}


@R.add("cal.cancel", [], "cancel the running calibration", needs_token=True)
def _cal_cancel(rt, ctx):
    w = _wiz(rt)
    w.cancel()
    rt.event("calib.cancelled", w.status())
    return {"text": "cancelled"}


@R.add("cal.status", [], "show the running calibration")
def _cal_status(rt, ctx):
    w = _wiz(rt)
    return {"text": f"{w.kind} {w.target}: {w.state}, {w.samples}/{w.need} samples. {w.message}", "wizard": w.status()}


# ---------------------------------------------------------------------------- modes & motion
@R.add("mode", [Arg("mode", "choice", ("basic", "lead", "collect"))], "switch mode (arms hold)", needs_token=True)
def _mode(rt, ctx, mode):
    _wait(rt.control.submit(lambda loop: loop.set_mode(mode)))
    return {"text": f"mode {mode}"}


@R.add("engage", [], "engage lead mode (deadman: hold the key / button)", needs_token=True)
def _engage(rt, ctx):
    _wait(rt.control.submit(lambda loop: loop.engage()))
    return {"text": "engaged"}


@R.add("release", [], "release: arms hold", needs_token=True)
def _release(rt, ctx):
    _wait(rt.control.submit(lambda loop: loop.release()))
    return {"text": "released"}


@R.add(
    "estop",
    [Arg("action", "choice", ("press", "reset"), optional=True, default="press")],
    "e-stop: 1st press holds, 2nd press turns torque off (the arm drops!); estop reset",
)
def _estop(rt, ctx, action="press"):
    if action == "reset":
        if not ctx.has_token:
            raise CommandError("no_token", "estop reset needs the control token")
        _wait(rt.control.submit(lambda loop: loop.reset_estop()))
        return {"estop": "off"}  # the control.estop event logs the line, for every client
    state = rt.control.press_estop()  # thread-safe, never queued behind other operations
    return {"estop": state}


# ---------------------------------------------------------------------------- recording
def _rec(fn, *args):
    from mami_lab.recording.episode import RecError

    try:
        return fn(*args)
    except RecError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "rec.source",
    [Arg("source", "choice", ("mami", "arms"))],
    "what episodes are made of: the MAMIs (poses) or the arms (joint states), with their cameras",
    needs_token=True,
)
def _rec_source(rt, ctx, source):
    _rec(rt.recorder.set_source, source)
    rt.event("config.changed", {"dataset": rt.recorder.dataset.repo_id})
    return {"text": f"recording from the {'MAMIs' if source == 'mami' else 'arms'} into {rt.recorder.dataset.repo_id}"}


@R.add(
    "rec.arm",
    [Arg("task", "rest", help="task description")],
    'arm an episode: rec arm "pick the cube"',
    needs_token=True,
)
def _rec_arm(rt, ctx, task):
    _rec(rt.recorder.arm, task)
    return {"text": f'armed: "{rt.recorder.task}"'}


@R.add("rec.start", [], "start recording", needs_token=True)
def _rec_start(rt, ctx):
    _rec(rt.recorder.start)
    return {"text": f"recording {rt.recorder.session.root.name}"}


@R.add("rec.stop", [], "stop recording (then save or discard)", needs_token=True)
def _rec_stop(rt, ctx):
    s = _rec(rt.recorder.stop)
    return {"text": "stopped: " + ", ".join(f"{r} {c['frames']} frames" for r, c in s["cameras"].items())}


@R.add("rec.save", [], "QA now, then the LeRobot export in the background", needs_token=True)
def _rec_save(rt, ctx):
    _rec(rt.recorder.save)
    return {"text": "saving: QA, then export (you can record the next episode meanwhile)"}


@R.add("rec.discard", [], "discard the episode", needs_token=True)
def _rec_discard(rt, ctx):
    _rec(rt.recorder.discard)
    return {"text": "discarded"}


@R.add(
    "rec.export",
    [Arg("session", help="raw session id (see `episodes`)")],
    "export a raw session that is not in the dataset yet",
    needs_token=True,
)
def _rec_export(rt, ctx, session):
    _rec(rt.recorder.export_session, session)
    return {"text": f"export of {session} queued"}


@R.add("rec.status", [], "recording state")
def _rec_status(rt, ctx):
    return {"text": json.dumps(rt.recorder.status(), default=str)}


@R.add("episodes", [], "list raw sessions and their QA")
def _episodes(rt, ctx):
    return {
        "episodes": list_sessions(),
        "text": "\n".join(
            f"{s['id']}  {s['duration_s']:>5.1f}s  {s['task'][:40]:<40} {'QA ok' if (s.get('qa') or {}).get('ok') else ('QA flagged' if s.get('qa') else 'no QA')}"
            f"{'  exported' if s.get('exported') else ''}"
            for s in list_sessions()
        )
        or "no sessions",
    }


@R.add("replay", [Arg("episode", help="session id")], "load an episode for replay (UI timeline)")
def _replay(rt, ctx, episode):
    p = paths.sessions_dir() / episode
    if not (p / "meta.json").exists():
        raise CommandError("bad_arg", f"no session {episode}")
    return {"replay": episode, "url": f"/api/episodes/{episode}/replay"}


@R.add(
    "push",
    [Arg("repo", optional=True)],
    "push the dataset to the Hugging Face Hub (private by default)",
    needs_token=True,
)
def _push(rt, ctx, repo=None):
    from mami_lab.recording.episode import RecError, push_dataset

    if repo:
        rt.recorder.dataset.repo_id = repo
    try:
        r = push_dataset(rt.recorder.dataset)
    except RecError as e:
        raise CommandError("refused", str(e)) from None
    return {
        "text": f"pushed {r['repo_id']} (private={r['private']}); meta/rig.json "
        + (
            "included"
            if r["rig_json_in_push"]
            else ("uploaded separately" if r["rig_json_uploaded_separately"] else "MISSING")
        ),
        **r,
    }


# ---------------------------------------------------------------------------- settings
SETTABLE = {
    "lead.scale": ("lead", "scale", float),
    "lead.w_rot": ("lead", "w_rot", float),
    "lead.w_pos": ("lead", "w_pos", float),
    "lead.absolute": ("lead", "absolute", "bool"),
    "lead.gripper_follow": ("lead", "gripper_follow", "bool"),
    "safety.vmax_deg_s": ("safety", "vmax_deg_s", float),
    "safety.max_jump_deg": ("safety", "max_jump_deg", float),
    "motion.smooth_hz": ("motion", "smooth_hz", float),
    "motion.deadband_deg": ("motion", "deadband_deg", float),
    "motion.deadband_mm": ("motion", "deadband_mm", float),
    "motion.servo_accel": ("motion", "servo_accel", int),
    "motion.servo_correct": ("motion", "servo_correct", "bool"),
    "motion.servo_ki": ("motion", "servo_ki", float),
    "motion.servo_dynamic": ("motion", "servo_dynamic", "bool"),
    "motion.servo_p": ("motion", "servo_p", int),
    "motion.servo_d": ("motion", "servo_d", int),
    "motion.servo_i": ("motion", "servo_i", int),
    "tracking.stale_ms": ("tracking", "stale_ms", float),
    "tracking.lost_ms": ("tracking", "lost_ms", float),
    "tracking.pos_min_cutoff": ("tracking", "pos_min_cutoff", float),
    "tracking.pos_beta": ("tracking", "pos_beta", float),
    "tracking.rot_min_cutoff": ("tracking", "rot_min_cutoff", float),
    "tracking.rot_beta": ("tracking", "rot_beta", float),
    "tracking.pov_static": ("tracking", "pov_static", "bool"),
    "dataset.repo_id": ("dataset", "repo_id", str),
    "dataset.fps": ("dataset", "fps", int),
    "dataset.private": ("dataset", "private", "bool"),
    "dataset.image_width": ("dataset", "image_width", int),
    "lead.map_left": ("map", "left", str),
    "lead.map_right": ("map", "right", str),
}


@R.add(
    "hw.test",
    [ARM_ARG],
    "hardware test: the arm moves through a short fixed sequence and is measured (about a minute)",
    needs_token=True,
)
def _hw_test(rt, ctx, arm):
    try:
        T = rt.hw_test(arm)
    except (ValueError, RuntimeError) as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"hardware test on {arm}: about {T:.0f} s", "duration_s": T}


@R.add(
    "hw.animate",
    [ARM_ARG],
    "show what the arm can do: tip on one point while the arm swings, straight lines (6-axis), a snake wave",
    needs_token=True,
)
def _hw_animate(rt, ctx, arm):
    try:
        T = rt.hw_animate(arm)
    except (ValueError, RuntimeError) as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"show on {arm}: about {T:.0f} s", "duration_s": T}


@R.add("hw.stop", [], "stop the hardware test or the show (the arm holds where it is)", needs_token=True)
def _hw_stop(rt, ctx):
    _wait(rt.control.submit(lambda loop: loop.stop_test("stopped")))
    return {"text": "stopped"}


@R.add("hw.defaults", [], "servo settings back to their defaults", needs_token=True)
def _hw_defaults(rt, ctx):
    if rt.control.hwtest.get("state") == "running" or rt.play_active():
        raise CommandError("refused", "a hardware test or joint play measurement is running: stop it first")
    rt.hw_defaults()
    rt.event("config.changed", {"key": "hardware"})
    return {"text": "servo settings: defaults"}


@R.add(
    "hw.play",
    [
        ARM_ARG,
        Arg("cube", optional=True, help="the tag cube on the arm as its end effector (default: found by itself)"),
    ],
    "measure joint play: the torque goes off, nothing moves; move one joint at a time gently from stop to stop",
    needs_token=True,
)
def _hw_play(rt, ctx, arm, cube=None):
    try:
        st = rt.play_start(arm, cube or None)
    except (ValueError, RuntimeError, KeyError) as e:
        raise CommandError("refused", str(e).strip("'")) from None
    return {
        "text": f"joint play on {arm}: torque off, hands off"
        + (f", tracking cube {st['cube']}" if st.get("cube") else ""),
        "play": st,
    }


@R.add("hw.play.joint", [Arg("joint")], "joint play: measure this joint now (again)", needs_token=True)
def _hw_play_joint(rt, ctx, joint):
    try:
        rt.play_joint(joint)
    except (ValueError, RuntimeError) as e:
        raise CommandError("refused", str(e)) from None
    return {"text": f"joint play: {joint}"}


@R.add("hw.play.done", [], "joint play: finish and save", needs_token=True)
def _hw_play_done(rt, ctx):
    try:
        return {"text": "joint play: " + rt.play_finish(save=True)}
    except RuntimeError as e:
        raise CommandError("refused", str(e)) from None


@R.add(
    "hw.play.cancel",
    [],
    "joint play: stop without saving",
    needs_token=True,
)
def _hw_play_cancel(rt, ctx):
    try:
        return {"text": "joint play: " + rt.play_finish(save=False)}
    except RuntimeError as e:
        raise CommandError("refused", str(e)) from None


@R.add("hw.play.close", [], "joint play: close the finished measurement", needs_token=True)
def _hw_play_close(rt, ctx):
    try:
        rt.play_close()
    except RuntimeError as e:
        raise CommandError("refused", str(e)) from None
    return {"text": "joint play closed"}


def _to_bool(v: str) -> bool:
    return Arg("v", "bool").parse(v)


@R.add("set", [Arg("key", "choice", tuple(SETTABLE)), Arg("value")], "change a setting (see `get`)", needs_token=True)
def _set(rt, ctx, key, value):
    group, attr, typ = SETTABLE[key]
    v = _to_bool(value) if typ == "bool" else typ(value)
    if group == "lead":
        rt.control.submit(lambda loop: setattr(loop.lead, attr, v)).result(2)
    elif group == "map":

        def op(loop):
            m = dict(loop.lead.mapping or {"left": "left", "right": "right"})
            m[attr] = v
            loop.lead.mapping = m
            loop.release()

        rt.control.submit(op).result(2)
    elif group == "safety":
        rt.control.submit(lambda loop: setattr(loop.safety, attr, v)).result(2)
    elif group == "motion":
        if attr in HW_KEYS and rt.control.hwtest.get("state") == "running":
            raise CommandError("refused", "a hardware test is running: stop it first")
        if attr in HW_KEYS and rt.play_active():
            raise CommandError("refused", "the joint play is being measured: finish it first")
        if attr in ("servo_p", "servo_d", "servo_i"):
            lo, hi = HW_RANGES[attr]
            if not lo <= v <= hi:
                raise CommandError("bad_arg", f"{attr}: {lo}..{hi}")
            m = rt.control.motion
            g = {"servo_p": m.servo_p, "servo_d": m.servo_d, "servo_i": m.servo_i, attr: v}
            rt.control.submit(lambda loop: loop.set_servo_gains(g["servo_p"], g["servo_d"], g["servo_i"])).result(5)
        elif attr == "servo_accel":
            if not 1 <= v <= 254:
                raise CommandError("bad_arg", "servo_accel: 1..254")
            rt.control.submit(lambda loop: loop.set_servo_accel(v)).result(5)
        elif attr in ("servo_correct", "servo_dynamic"):
            rt.control.submit(lambda loop: setattr(loop.motion, attr, v)).result(2)
        else:
            if v < 0 or (attr == "smooth_hz" and v <= 0):
                raise CommandError("bad_arg", f"{attr}: more than 0")
            rt.control.submit(lambda loop: setattr(loop.motion, attr, v)).result(2)
        if attr in HW_KEYS:
            rt.save_hardware()
    elif group == "tracking":
        rt.tracker.set_params(**{attr: v})
    elif group == "dataset":
        if rt.recorder.state not in ("idle",):
            raise CommandError("refused", "dataset settings change only when idle")
        setattr(rt.recorder.dataset, attr, v)
    rt.event("config.changed", {"key": key})
    return {"text": f"{key} = {v}"}


@R.add("get", [Arg("key", optional=True)], "show settings")
def _get(rt, ctx, key=None):
    cfg = rt.config_summary()
    vals = {}
    for k, (group, attr, _) in SETTABLE.items():
        if group == "map":
            vals[k] = cfg["lead"]["mapping"].get(attr)
        else:
            vals[k] = cfg[group].get(attr)
    if key:
        if key not in vals:
            raise CommandError("bad_arg", f"unknown key {key}")
        return {"text": f"{key} = {vals[key]}"}
    return {"text": "\n".join(f"{k:<24} {v}" for k, v in vals.items()), "settings": vals}


# ---------------------------------------------------------------------------- helpers
def list_sessions() -> list[dict]:
    out = []
    root = paths.sessions_dir()
    if not root.exists():
        return out
    for p in sorted(root.iterdir(), reverse=True):
        mp = p / "meta.json"
        if not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text())
        except json.JSONDecodeError:
            continue
        qa = json.loads((p / "qa.json").read_text()) if (p / "qa.json").exists() else None
        out.append(
            {
                "id": p.name,
                "task": m.get("task", ""),
                "source": m.get("source", "mami"),
                "duration_s": m.get("duration_s", 0.0),
                "mock": m.get("mock", False),
                "cameras": sorted(m.get("cameras", {})),
                "qa": qa,
                "exported": (p / "export.json").exists(),
                "path": str(p),
            }
        )
    return out


def session_dir(sid: str) -> Path:
    p = (paths.sessions_dir() / sid).resolve()
    if paths.sessions_dir().resolve() not in p.parents:
        raise CommandError("bad_arg", "bad session id")
    return p
