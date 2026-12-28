"""The mock world: a world cube on the table, two MAMIs moving in figure-eights with opening/closing jaws,
two arm bases, a POV camera, two wrist cameras and a camera on each arm's gripper. Everything is rendered and goes
through the real detector, estimators and tracker. Geometry (cube, tags, T_cube_tcp, jaw tags) comes from
config/rig.yaml. Any simulated camera can take any role. A simulated hand does its part in the calibrations: it
moves the ChArUco board, turns the cube, closes the jaws, and holds a limp arm in new poses.

Ground truth is available (`truth(t)`) for tests and for the latency/accuracy benchmark.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from mami_lab.calibration.intrinsics import BoardSpec
from mami_lab.cameras.devices import CameraDevice
from mami_lab.cameras.source import FrameSource
from mami_lab.config.arms import FACINGS, assumed_base
from mami_lab.config.rig import CubeModel, Rig
from mami_lab.core.se3 import inv, look_at, make_T, pose7_to_T
from mami_lab.mock.render import Quad, TableView, add_sensor_noise, render, render_board, table_background
from mami_lab.perception.camera_model import Intrinsics
from mami_lab.robots.arm import ARM_JOINTS, ARM_JOINTS_6

# Tag IDs of the mock cubes: (face, quarter turns). +z of the MAMI back cube is its mount face (no tile).
MOCK_CUBES: dict[str, dict[int, tuple[str, int]]] = {
    "world": {0: ("+x", 0), 1: ("-x", 1), 2: ("+y", 2), 3: ("-y", 3), 4: ("+z", 0)},
    "mami_left": {10: ("+x", 0), 11: ("-x", 0), 12: ("+y", 1), 13: ("-y", 0), 14: ("-z", 2)},
    "calib": {30: ("+x", 0), 31: ("-x", 0), 32: ("+y", 1), 33: ("-y", 0), 34: ("+z", 0)},  # shown when calibrated
    "mami_right": {20: ("+x", 3), 21: ("-x", 0), 22: ("+y", 0), 23: ("-y", 2), 24: ("-z", 0)},
}
T_K_W_MOCK = make_T(t=[0.0, 0.0, -0.022])  # W origin on the table under the world cube, z up = K z
# The operator stands at -y with a MAMI in each hand, the POV camera looking over their shoulders.
ARM_BASES: dict[str, dict[str, np.ndarray]] = {
    facing: {arm: assumed_base(arm, facing) for arm in ("left", "right")} for facing in FACINGS
}
# Optional planned occlusions, (start, duration) in seconds, repeated every 30 s: show how stale and lost look.
OCCLUSIONS: dict[str, list[tuple[float, float]]] = {"left": [(20.0, 0.35), (24.0, 1.5)], "right": [(12.0, 2.0)]}
BOARD_PX_PER_M = 1500.0
T_TCP_CALIB = make_T(t=[0.0, 0.055, -0.05])  # the arm cube, fixed on top of the gripper
# The camera on an arm's gripper, in the TCP frame (x slide axis, z approach), and where it looks from until the arm
# has been read for the first time.
T_TCP_C_ROBOT = look_at(eye=[0.0, 0.06, -0.11], target=[0.0, 0.0, 0.015], up=[0.0, 1.0, 0.0])
T_W_TCP_PARKED = make_T(np.diag([1.0, -1.0, -1.0]), [0.0, 0.2, 0.15])


def mock_cube_models(rig: Rig, every: bool = False) -> dict[str, CubeModel]:
    """The cubes that are mapped from the start; every: also the arm cube, which has to be mapped first."""
    out = {}
    for name, placement in MOCK_CUBES.items():
        if name == "calib" and not every:
            continue
        T = {tid: rig.cube.T_K_tag(f, r) for tid, (f, r) in placement.items()}
        out[name] = CubeModel(name, rig.cube.tag_family, rig.cube.tag_edge, T, dict(placement), "cad")
    return out


def wrist_mount_T_C_M() -> np.ndarray:
    """A plausible wrist camera mount in M (camera above/behind the jaws, looking between them)."""
    T_M_C = look_at(eye=[0.0, 0.075, 0.012], target=[0.0, 0.0, 0.075], up=[0.0, 0.0, 1.0])
    return inv(T_M_C)


@dataclass
class MamiMotion:
    centre: np.ndarray
    phase: float
    period: float = 9.0
    amp: tuple[float, float, float] = (0.07, 0.04, 0.035)
    jaw_period: float = 4.5
    hidden: list[tuple[float, float]] = field(default_factory=list)  # see OCCLUSIONS

    def T_W_tcp(self, t: float) -> np.ndarray:
        w = 2 * np.pi * (t / self.period) + self.phase
        p = self.centre + np.array(
            [self.amp[0] * np.sin(w), self.amp[1] * np.sin(2 * w), self.amp[2] * np.sin(w + 0.7)]
        )
        # MAMI held pointing forward (+y_W) and down; M's y is up so the back cube faces the POV camera
        R0 = np.stack([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]], axis=1)  # columns: x_M, y_M, z_M in W
        tilt = Rotation.from_euler("x", -35 + 12 * np.sin(w * 0.7), degrees=True).as_matrix()
        yaw = Rotation.from_euler("z", 18 * np.sin(w + self.phase), degrees=True).as_matrix()
        roll = Rotation.from_euler("y", 10 * np.sin(1.3 * w), degrees=True).as_matrix()
        return make_T(yaw @ tilt @ roll @ R0, p)

    def aperture(self, t: float) -> float:
        return float(0.033 + 0.027 * np.sin(2 * np.pi * t / self.jaw_period + self.phase))

    def visible(self, t: float) -> bool:
        tt = t % 30.0
        return not any(s <= tt < s + d for s, d in self.hidden)


class MockWorld:
    def __init__(self, rig: Rig, t0: float | None = None, occlusions: bool = False):
        self.rig = rig
        self.t0 = time.monotonic() if t0 is None else t0
        self.cubes = mock_cube_models(rig, every=True)
        self.T_W_worldcube = inv(T_K_W_MOCK)
        self.mamis = {
            "left": MamiMotion(np.array([-0.15, -0.30, 0.16]), 0.0),
            "right": MamiMotion(np.array([0.15, -0.30, 0.16]), 1.9),
        }
        if occlusions:
            for n, m in self.mamis.items():
                m.hidden = list(OCCLUSIONS[n])
        # steep and close enough to read two tags of the world cube: from one small tag its pose can flip
        self.T_W_C_pov = look_at(eye=[0.0, -0.70, 0.64], target=[0.0, -0.22, 0.05])
        self.T_C_M_wrist = wrist_mount_T_C_M()
        self._quads_cache: dict[str, list[Quad]] = {}
        self.arm_state: Callable[[str], dict | None] = lambda arm: None  # control status of an arm
        self.calibrating: Callable[[], tuple[str, str] | None] = lambda: None  # (kind, target) while collecting
        self._hand_poses: dict[tuple, tuple[list[dict[str, float]], np.random.Generator]] = {}
        self._board = BoardSpec().image(BOARD_PX_PER_M, margin_px=12)
        self._board = np.repeat(self._board[..., None], 3, axis=2)

    def now(self) -> float:
        return time.monotonic() - self.t0

    # --- geometry
    def cube_quads(self, name: str) -> list[Quad]:
        if name in self._quads_cache:
            return self._quads_cache[name]
        g = self.rig.cube
        model = self.cubes[name]
        quads = []
        tagged = {f for f, _ in model.placement.values()}
        for face, T_K_face in g.T_K_face.items():
            # dark skeleton face slightly inside, so tiles draw over it
            quads.append(Quad(T_K_face @ make_T(t=[0, 0, -0.004]), g.edge / 2, g.edge / 2, (40, 40, 44)))
            if face not in tagged and name.startswith("mami") and face == self.rig.mami.mount_face:
                continue
        for tid in model.placement:
            quads.append(
                Quad(
                    model.T_K_tag[tid],
                    g.edge / 2 - 0.001,
                    g.edge / 2 - 0.001,
                    (236, 236, 232),
                    (g.tag_family, tid, g.tag_edge),
                )
            )
        self._quads_cache[name] = quads
        return quads

    def jaw_quads(self, aperture: float) -> list[Quad]:
        out = []
        for side, jt in self.rig.mami.jaw_tags.items():
            T = self.rig.mami.T_M_tag(side, aperture)
            out.append(Quad(T @ make_T(t=[0, 0, -0.001]), 0.008, 0.011, (40, 110, 245)))  # orange clamp pad (BGR)
            out.append(Quad(T, 0.0046, 0.0046, (240, 240, 240), (jt.family, jt.tag_id, jt.edge)))
        return out

    def truth(self, t: float) -> dict:
        out = {"mamis": {}, "T_W_C_pov": self.T_W_C_pov}
        for n, m in self.mamis.items():
            out["mamis"][n] = {"T_W_tcp": m.T_W_tcp(t), "aperture": m.aperture(t), "visible": m.visible(t)}
        return out

    # --- images
    def render_pov(self, t: float, intr: Intrinsics, bg: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        T_C_W = inv(self.T_W_C_pov)
        at = {"world": self.T_W_worldcube}
        for n, m in self.mamis.items():
            if m.visible(t):
                at[f"mami_{n}"] = m.T_W_tcp(t) @ inv(self.rig.mami.T_cube_tcp)
        kind, target = self.calibrating() or ("", "")
        if kind in ("cube", "refine"):
            if target not in self.cubes:
                self._new_cube(target)
            at = {target: self._turned_by_hand(target, t)}
        elif kind == "base":  # the arm cube on the gripper, nothing in front of it
            st = self.arm_state(target) or {}
            at = {"world": self.T_W_worldcube}
            if st.get("T_W_tcp"):
                at["calib"] = pose7_to_T(np.asarray(st["T_W_tcp"])) @ T_TCP_CALIB
        return add_sensor_noise(render(intr, [(T_C_W @ T, self.cube_quads(n)) for n, T in at.items()], bg), rng)

    def _new_cube(self, name: str) -> None:
        """A cube that was added in the app: it gets the next five tags."""
        first = 40 + 5 * (len(self.cubes) - len(MOCK_CUBES))
        placement = {first + i: (face, i % 4) for i, face in enumerate(("+x", "-x", "+y", "-y", "+z"))}
        c = self.rig.cube
        T = {tid: c.T_K_tag(f, r) for tid, (f, r) in placement.items()}
        self.cubes[name] = CubeModel(name, c.tag_family, c.tag_edge, T, placement, "cad")

    def _turned_by_hand(self, cube: str, t: float) -> np.ndarray:
        """A cube turned slowly in front of the POV camera, its untagged face away from it."""
        up = Rotation.from_euler("x", 180 if cube.startswith("mami") else 0, degrees=True)
        turn = Rotation.from_euler("zx", [40 * t, 18 * np.sin(0.9 * t)], degrees=True)
        return make_T((turn * up).as_matrix(), [0.0, -0.28, 0.2])

    def hand_pose(
        self, arm: str, T_W_B: np.ndarray, fk: Callable[[dict], np.ndarray], k: int, axes: int = 5
    ) -> dict[str, float]:
        """The k-th pose to hold a limp arm in for `cal base`: the POV camera sees two sides of the arm cube."""
        key = (arm, axes, *np.round(T_W_B[:2, 3], 3), round(float(T_W_B[0, 0]), 2), round(float(T_W_B[1, 0]), 2))
        names, lo, hi = ARM_JOINTS, [-70, -95, -80, -80, -90], [70, 60, 90, 80, 90]
        if axes == 6:
            names, lo, hi = ARM_JOINTS_6, [-70, -95, -80, -60, -80, -90], [70, 60, 90, 60, 80, 90]
        poses, rng = self._hand_poses.setdefault(key, ([], np.random.default_rng(3)))
        for _ in range(8):  # a few tries per control tick, so that the search never holds the loop up
            if len(poses) > k or len(poses) == 12:
                break
            q = dict(zip(names, rng.uniform(lo, hi).tolist(), strict=True))
            new = all(max(abs(q[j] - p[j]) for j in names) > 25 for p in poses)
            if new and self._shows_two_sides(T_W_B @ fk(q)):
                poses.append(q)
        return poses[k % len(poses) if len(poses) == 12 else min(k, len(poses) - 1)] if poses else {}

    def _shows_two_sides(self, T_W_tcp: np.ndarray) -> bool:
        intr = pov_intrinsics()
        T_C_K = inv(self.T_W_C_pov) @ T_W_tcp @ T_TCP_CALIB
        p = T_C_K[:3, 3]
        if p[2] < 0.1 or T_W_tcp[2, 3] < 0.04:
            return False
        x, y, _ = intr.K @ p / p[2]
        if not (110 < x < intr.size[0] - 110 and 90 < y < intr.size[1] - 90):
            return False
        to_camera = -p / np.linalg.norm(p)
        # at this distance the detector reads tags turned by up to about 50 degrees; stay clear of that
        return sum((T_C_K @ T)[:3, 2] @ to_camera > 0.66 for T in self.cubes["calib"].T_K_tag.values()) >= 2

    def render_wrist(
        self, name: str, t: float, intr: Intrinsics, bg: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        closed = self.calibrating() == ("mount", name)  # held closed for `cal mount`
        a = 0.0 if closed else self.mamis[name].aperture(t)
        return add_sensor_noise(render(intr, [(self.T_C_M_wrist, self.jaw_quads(a))], bg), rng)

    def render_robot(self, arm: str, intr: Intrinsics, table: TableView, last: dict) -> np.ndarray:
        """`last` keeps the pose and opening to show while the arm is not read."""
        st = self.arm_state(arm) or {}
        if st.get("T_W_tcp"):
            last["T"], last["pct"] = pose7_to_T(np.asarray(st["T_W_tcp"])), st["q_deg"]["gripper"]
        T_W_tcp, a = last.get("T", T_W_TCP_PARKED), 0.074 * last.get("pct", 50.0) / 100
        T_C_W = inv(T_W_tcp @ T_TCP_C_ROBOT)
        along = Rotation.from_euler("x", 90, degrees=True).as_matrix()  # the quad's y along the approach axis
        fingers = []
        for s in (-1, 1):
            x = s * (a / 2 + 0.008)
            fingers.append(Quad(make_T(along, [x, 0.010, -0.035]), 0.008, 0.035, (46, 44, 42), two_sided=True))
            fingers.append(Quad(make_T(along, [x, 0.011, -0.008]), 0.006, 0.006, (92, 90, 88), two_sided=True))
        objs = [(T_C_W @ self.T_W_worldcube, self.cube_quads("world")), (inv(T_TCP_C_ROBOT), fingers)]
        return render(intr, objs, table.render(inv(T_C_W)))

    def draw_board(self, t: float, intr: Intrinsics, img: np.ndarray) -> None:
        """The ChArUco board, moved by hand through the whole view at changing angles."""
        half = [intr.size[k] / 2 / intr.K[k, k] for k in (0, 1)]
        z = (0.30 + 0.05 * np.sin(0.9 * t)) / half[0] * 1.2
        p = [0.62 * half[0] * z * np.sin(1.1 * t), 0.5 * half[1] * z * np.sin(1.7 * t + 0.6), z]
        tilt = [28 * np.sin(0.83 * t), 28 * np.cos(1.31 * t), 12 * np.sin(0.5 * t)]
        T = make_T(Rotation.from_euler("xyz", tilt, degrees=True).as_matrix(), p)
        render_board(img, intr, T, self._board, BOARD_PX_PER_M)


def mock_devices() -> list[CameraDevice]:
    names = {
        "pov": "Simulated overhead",
        "wrist_left": "Simulated MAMI left",
        "wrist_right": "Simulated MAMI right",
        "robot_left": "Simulated gripper left",
        "robot_right": "Simulated gripper right",
    }
    return [CameraDevice(f"mock:{view}", name, i) for i, (view, name) in enumerate(names.items())]


def mock_source(role: str, uid: str, world: MockWorld) -> SyntheticSource:
    view = uid.removeprefix("mock:")
    if view.startswith("robot_"):
        return SyntheticSource(view, world, Intrinsics.guess(480, 270, 78.0), 10.0, role=role)
    if view == "pov":
        return SyntheticSource(view, world, pov_intrinsics(), 30.0, seed=1, role=role)
    # 15 fps: what the real MAMI camera delivers indoors (docs/phase0_report.md)
    return SyntheticSource(view, world, wrist_intrinsics(), 15.0, seed=2 if view.endswith("left") else 3, role=role)


def pov_intrinsics(w: int = 1280, h: int = 720) -> Intrinsics:
    intr = Intrinsics.guess(w, h, 72.0)
    intr.approximate = False
    return intr


def wrist_intrinsics(w: int = 1280, h: int = 720) -> Intrinsics:
    intr = Intrinsics.guess(w, h, 110.0)
    intr.approximate = False
    return intr


class SyntheticSource(FrameSource):
    """Renders one view of the mock world at a fixed rate (sleeping to keep real time). The camera keeps its view
    whatever role it plays."""

    kind = "mock"

    def __init__(
        self, view: str, world: MockWorld, intr: Intrinsics, fps: float = 30.0, seed: int = 0, role: str | None = None
    ):
        super().__init__(role or view, f"mock:{view}", intr.size[0], intr.size[1], fps)
        self.view = view
        self.world = world
        self.table = TableView(intr) if view.startswith("robot_") else None
        self._last: dict = {}
        self.intr = intr
        self.rng = np.random.default_rng(seed)
        self.bg = table_background(intr.size[0], intr.size[1], seed)
        self._next = 0.0

    def _open(self) -> None:
        self._next = time.monotonic()

    def _read_frame(self) -> np.ndarray | None:
        now = time.monotonic()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + 1.0 / self.fps, time.monotonic() - 0.5 / self.fps)
        t = self.world.now()
        if self.view == "pov":
            img = self.world.render_pov(t, self.intr, self.bg, self.rng)
        elif self.table is not None:
            img = self.world.render_robot(self.view.removeprefix("robot_"), self.intr, self.table, self._last)
        else:
            img = self.world.render_wrist(self.view.removeprefix("wrist_"), t, self.intr, self.bg, self.rng)
        if self.world.calibrating() == ("intrinsics", self.role):
            self.world.draw_board(t, self.intr, img)
        return img
