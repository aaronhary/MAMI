"""Cube mapping wizard core: which tag sits on which CAD face, and at which quarter turn.

Input: frames from the tracking camera, each with its tag detections.
1. Per frame, every tag's pose from its own 4 corners (IPPE). Tags whose corners do not form a square are left out.
2. A root tag is placed on a face at rotation 0. Every other tag, outward from the root over the best-observed pairs,
   goes to the (face, quarter turn) of the CAD model with which the two tags fit one common pose best.
3. A camera that was never calibrated gets its focal length from the same frames.
4. Joint check: per frame, one PnP over all tags. A frame with a finger on a tag or with motion blur does not fit and
   does not count, but every tag has to fit in a good share of its frames. Tags that are placed wrongly, or a tile that
   is not seated, fit in none.

Refinement (bundle adjustment) estimates each tag's pose on the cube from many views,
regularised toward CAD, and is accepted only if it lowers the error on held-out frames.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from mami_lab.config.rig import FACE_NAMES, CubeGeometry, CubeModel
from mami_lab.core.se3 import T_to_rotvec, apply, inv, pose_distance, rotvec_to_T
from mami_lab.perception.camera_model import Intrinsics
from mami_lab.perception.cube import CubePoseEstimator, max_rms, solve_pnp, tag_size_px
from mami_lab.perception.tags import TagDetection, tag_object_points

MIN_FIT = 0.25  # share of a tag's frames that have to fit
MIN_FRAMES = 3  # ... and their number
HFOV_RANGE = (35.0, 120.0)  # where the focal length of an uncalibrated camera is looked for


@dataclass
class Placement:
    tag_id: int
    face: str
    rot: int
    residual_mm: float  # typical offset of the tag from its place in the CAD, as seen from its neighbour
    residual_deg: float
    n_obs: int
    fit: float = 1.0  # share of its frames that fit


@dataclass
class MappingResult:
    placements: dict[int, Placement]
    root: int
    frame_rms_px: float
    ok: bool
    problems: list[str] = field(default_factory=list)
    intr: Intrinsics | None = None  # the camera the frames fit best, if its focal length was found from them

    def to_yaml(self) -> dict:
        return {str(k): {"face": p.face, "rot": p.rot} for k, p in sorted(self.placements.items())}


def turned(placements: dict[int, Placement], geom: CubeGeometry) -> list[dict[int, Placement]]:
    """The same cube described in each of its 24 orientations: the camera cannot tell which one is meant."""
    out = []
    for perm, signs in itertools.product(itertools.permutations(range(3)), itertools.product((1, -1), repeat=3)):
        G = np.eye(4)
        G[:3, :3] = np.eye(3)[list(perm)] * np.array(signs)[:, None]
        if np.linalg.det(G) < 0:
            continue
        new = {}
        for k, p in placements.items():
            T = G @ geom.T_K_tag(p.face, p.rot)
            face, rot = min(itertools.product(FACE_NAMES, range(4)), key=lambda fr: np.abs(geom.T_K_tag(*fr) - T).sum())
            new[k] = replace(p, face=face, rot=rot)
        out.append(new)
    return out


def _tag_poses(dets: list[TagDetection], intr: Intrinsics, edge: float) -> dict[int, np.ndarray]:
    """The pose of every tag whose corners form a square. One that is read twice is left out: which one is it?"""
    out = {}
    obj = tag_object_points(edge)
    ids = [d.tag_id for d in dets]
    for d in dets:
        T, rms, amb = solve_pnp(obj, d.corners, intr, None, n_planes=1)
        if rms < max_rms(d.corners, 2.0) and ids.count(d.tag_id) == 1:
            out[d.tag_id] = T
    return out


class CubeWatch:
    """Which of the tags in view belong to the cube being turned: other cubes may lie in the picture.

    Neighbouring tags of one cube are close together. Of the groups found this way the one with the most tags is the
    cube being turned; one lying on the table never shows more than three. A tag that was seen often but never next to
    another one is kept: it may belong to the cube, which is for the mapping to judge."""

    def __init__(self, intr: Intrinsics, geom: CubeGeometry):
        self.intr, self.geom = intr, geom
        self.reach = 1.6 * np.linalg.norm(geom.T_K_tag("+x", 0)[:3, 3] - geom.T_K_tag("+y", 0)[:3, 3])
        self.near: dict[int, set[int]] = defaultdict(set)  # seen close together at least once
        self.far: set[tuple[int, int]] = set()  # seen at the same time
        self.seen: dict[int, int] = defaultdict(int)
        self.beside: dict[int, int] = defaultdict(int)  # frames with another tag close to it
        self.n = 0

    def add(self, dets: list[TagDetection]) -> None:
        self.n += 1
        at = {k: T[:3, 3] for k, T in _tag_poses(dets, self.intr, self.geom.tag_edge).items()}
        for a, pa in at.items():
            self.seen[a] += 1
            close = {b for b, pb in at.items() if a != b and np.linalg.norm(pa - pb) < self.reach}
            self.far |= {(a, b) for b in at if a != b}
            self.near[a] |= close
            self.beside[a] += bool(close)

    def cube(self) -> set[int]:
        groups: list[set[int]] = []
        for k in self.seen:
            if any(k in g for g in groups):
                continue
            group, todo = {k}, [k]
            while todo:
                new = self.near[todo.pop()] - group
                group |= new
                todo += new
            groups.append(group)
        return max(groups, key=lambda g: (len(g), sum(self.seen[k] for k in g)), default=set())

    def sides(self) -> int:
        """Sides of the cube that were seen well enough to place them."""
        return sum(self.beside[k] >= max(MIN_FRAMES + 2, _rare(self.n)) for k in self.cube())

    def others(self) -> set[int]:
        cube = self.cube()
        others = {k for k in self.seen if k not in cube}
        alone = {k for k in others if not any((k, c) in self.far for c in cube)}
        return others - {k for k in alone if self.seen[k] >= 0.1 * self.n}


def _rare(n_frames: int) -> float:
    """A tag seen in fewer frames than this was misread."""
    return max(MIN_FRAMES, 0.03 * n_frames)


def on_one_cube(
    frames: list[list[TagDetection]], intr: Intrinsics, geom: CubeGeometry
) -> tuple[list[list[TagDetection]], list[int]]:
    """The frames with only the tags of the cube shown, and the tags left out."""
    watch = CubeWatch(intr, geom)
    for dets in frames:
        watch.add(dets)
    others = watch.others()
    return [[d for d in dets if d.tag_id not in others] for dets in frames], sorted(others)


def _model(geom: CubeGeometry, at: dict[int, tuple[str, int]], edge: float | None = None) -> CubeModel:
    return CubeModel(
        "mapping", geom.tag_family, edge or geom.tag_edge, {k: geom.T_K_tag(*v) for k, v in at.items()}, at
    )


def _share(model: CubeModel, dets: list[TagDetection], intr: Intrinsics) -> float:
    """Error of one pose for all these tags, as a share of a tag's edge."""
    r = CubePoseEstimator(model, max_rms_px=1e9)(dets, intr)
    return np.inf if r is None else r.rms_px / tag_size_px(np.vstack([d.corners for d in dets]))


def _spread(items: list, n: int) -> list:
    return items if len(items) <= n else [items[i] for i in np.linspace(0, len(items) - 1, n).astype(int)]


def _place(
    tag: int, beside: int, at: dict[int, tuple[str, int]], frames: list[list[TagDetection]], intr, geom
) -> tuple[str, int] | None:
    """Where on the cube `tag` sits, from frames that show it with `beside`, whose place is known."""
    used = {face for face, _ in at.values()}
    best = None
    for face in FACE_NAMES:
        if face in used:
            continue
        for rot in range(4):
            model = _model(geom, {beside: at[beside], tag: (face, rot)})
            err = np.quantile([min(_share(model, f, intr), 1.0) for f in frames], 0.35)  # some frames are bad
            if best is None or err < best[0]:
                best = (err, (face, rot))
    return None if best is None else best[1]


def _best_scale(cost, lo: float, hi: float) -> float | None:
    """The factor with the lowest cost, or None if the frames do not say."""
    grid = np.geomspace(lo, hi, 15)
    c = [cost(x) for x in grid]
    k = int(np.argmin(c))
    if k in (0, len(grid) - 1):
        return None
    r = minimize_scalar(cost, bounds=(grid[k - 1], grid[k + 1]), method="bounded", options={"xatol": 2e-3})
    return float(r.x) if min(cost(0.9 * r.x), cost(1.1 * r.x)) > 1.02 * r.fun else None  # then good to about 5 %


def _typical_error(frames: list[list[TagDetection]]):
    """cost(model, intr): the error in the better half of the frames, so that the bad ones have no say."""
    some = _spread(frames, 40)

    def cost(model: CubeModel, intr: Intrinsics) -> float:
        e = np.sort([min(_share(model, f, intr), 1.0) for f in some])
        return float(np.mean(e[: max(3, len(e) // 2)]))

    return cost


def fit_focal(frames: list[list[TagDetection]], model: CubeModel, intr: Intrinsics) -> Intrinsics | None:
    """The camera with the focal length that fits the views of a cube best; None if they do not tell."""
    cost = _typical_error(frames)
    f = [intr.size[0] / 2 / np.tan(np.radians(h) / 2) / intr.K[0, 0] for h in HFOV_RANGE]
    x = _best_scale(lambda x: cost(model, intr.zoomed(x)), f[1], f[0])
    return None if x is None else intr.zoomed(x)


def _fitting(model: CubeModel, dets: list[TagDetection], intr: Intrinsics) -> tuple[set[int], float]:
    """The tags of a frame that fit one pose, and its error: all of them, or all but one."""
    subsets = [dets, *([[d for d in dets if d is not out] for out in dets] if len(dets) > 2 else [])]
    found: tuple[set[int], float] = (set(), np.inf)
    for sub in subsets:
        r = CubePoseEstimator(model, max_rms_px=2.0)(sub, intr)
        if r is not None and r.rms_px < found[1]:
            found = (set(r.tag_ids), r.rms_px)
        if sub is dets and found[0]:
            break
    return found


def map_cube(
    frames: list[list[TagDetection]],
    intr: Intrinsics,
    geom: CubeGeometry,
    root_face: str = "+x",
    root: int | None = None,
) -> MappingResult:
    """`root`: the tag that sits on `root_face`; by default the one seen best."""
    poses = [_tag_poses([d for d in f if d.family == geom.tag_family], intr, geom.tag_edge) for f in frames]
    seen: dict[int, int] = defaultdict(int)
    for p in poses:
        for k in p:
            seen[k] += 1
    seen = {k: n for k, n in seen.items() if n >= _rare(len(frames)) or k == root}
    if not seen:
        return MappingResult({}, -1, float("inf"), False, ["no tags of the cube family seen"])
    if root is not None and root not in seen:
        return MappingResult({}, root, float("inf"), False, [f"tag {root} was not seen"])
    together: dict[tuple[int, int], list[int]] = defaultdict(list)  # two tags -> frames with both
    for i, p in enumerate(poses):
        for a, b in itertools.permutations([k for k in p if k in seen], 2):
            together[(a, b)].append(i)
    if root is None:
        root = max(seen, key=lambda k: (sum(len(v) for (a, _), v in together.items() if a == k), seen[k]))
    usable = [[d for d in f if d.tag_id in p and d.tag_id in seen] for f, p in zip(frames, poses, strict=True)]

    at: dict[int, tuple[str, int]] = {root: (root_face, 0)}
    via: dict[int, int] = {}
    problems: list[str] = []
    while True:
        frontier = [(len(v), a, b) for (a, b), v in together.items() if a in at and b not in at]
        if not frontier:
            break
        _, a, b = max(frontier)
        views = [[d for d in usable[i] if d.tag_id in (a, b)] for i in _spread(together[(a, b)], 15)]
        place = _place(b, a, at, views, intr, geom)
        if place is None:
            problems.append(f"tag {b}: no free face left (more than 6 tags?)")
            break
        at[b], via[b] = place, a
    if unseen := [k for k in seen if k not in at]:
        problems.append(f"tags {unseen} were never seen together with the others")

    model = _model(geom, at)
    views = [v for f in usable if len(v := [d for d in f if d.tag_id in at]) >= 2]
    fitted = fit_focal(views, model, intr) if intr.approximate and len(views) >= 10 else None
    intr = fitted or intr

    n, good = defaultdict(int), defaultdict(int)
    sq, n_sq = 0.0, 0
    for dets in views:
        ids, rms = _fitting(model, dets, intr)
        for d in dets:
            n[d.tag_id] += 1
            good[d.tag_id] += d.tag_id in ids
        if ids:
            sq, n_sq = sq + rms**2 * len(ids), n_sq + len(ids)
    placements = {}
    for k, (face, rot) in at.items():
        mm, deg = _offset(k, via[k], at, poses, geom) if k in via else (0.0, 0.0)
        fit = good[k] / n[k] if n[k] else 0.0
        placements[k] = Placement(k, face, rot, round(mm, 2), round(deg, 2), seen[k], round(fit, 2))
    if bad := sorted(k for k in at if good[k] < max(MIN_FRAMES, MIN_FIT * n[k])) if views else []:
        problems.insert(0, _why(bad, model, views, intr, geom))
    elif not views:
        problems.append("two neighbouring sides were never seen together")
    frame_rms = float(np.sqrt(sq / n_sq)) if n_sq else float("inf")
    return MappingResult(placements, root, frame_rms, not problems, problems, fitted)


def _offset(tag: int, beside: int, at, poses, geom: CubeGeometry) -> tuple[float, float]:
    T = inv(geom.T_K_tag(*at[tag])) @ geom.T_K_tag(*at[beside])
    e = [T_to_rotvec(T @ inv(p[beside]) @ p[tag]) for p in poses if tag in p and beside in p]
    rv, tv = (np.median([np.ravel(x[i]) for x in e], axis=0) for i in (0, 1))
    return float(np.linalg.norm(tv)) * 1000, float(np.degrees(np.linalg.norm(rv)))


def _why(bad: list[int], model: CubeModel, views, intr: Intrinsics, geom: CubeGeometry) -> str:
    """What is wrong with tags that do not fit the cube."""
    cost = _typical_error(views)
    edge = model.edge

    def resized(x: float) -> float:
        return cost(_model(geom, model.placement, x * edge), intr)

    now, x = resized(1.0), _best_scale(resized, 0.6, 1.4)
    if x is not None and abs(x - 1) > 0.04 and resized(x) < 0.5 * now:
        return f"the tags measure about {x * edge * 1000:.1f} mm instead of {edge * 1000:.1f} mm (tag_edge in rig.yaml)"
    names = f"tag {bad[0]} does" if len(bad) == 1 else f"tags {', '.join(map(str, bad))} do"
    return f"{names} not fit the cube: covered by a finger, blurred, or a loose tile"


# ----------------------------------------------------------------------------- refinement


@dataclass
class Refinement:
    T_K_tag: dict[int, np.ndarray]
    deviations: dict[int, tuple[float, float]]  # tag -> (mm, deg) from CAD
    heldout_rms_cad: float
    heldout_rms_refined: float
    accepted: bool


def _frame_pose(model: CubeModel, dets, intr):
    r = CubePoseEstimator(model, max_rms_px=1e9)(dets, intr)
    return None if r is None else r


def refine_cube(
    model: CubeModel,
    frames: list[list[TagDetection]],
    intr: Intrinsics,
    reg_mm: float = 1.0,
    reg_deg: float = 1.0,
    holdout: float = 0.2,
    seed: int = 0,
) -> Refinement:
    rng = np.random.default_rng(seed)
    usable = [f for f in frames if len([d for d in f if d.tag_id in model.T_K_tag]) >= 2]
    idx = rng.permutation(len(usable))
    n_hold = max(1, int(holdout * len(usable)))
    train = [usable[i] for i in idx[n_hold:]]
    held = [usable[i] for i in idx[:n_hold]]
    ids = sorted(model.T_K_tag)
    gauge = max(ids, key=lambda k: sum(any(d.tag_id == k for d in f) for f in train))  # fixed: removes the free gauge
    free = [k for k in ids if k != gauge]
    obj_tag = tag_object_points(model.edge)

    poses0 = []
    for f in train:
        r = _frame_pose(model, f, intr)
        poses0.append(r.T_C_obj if r is not None else None)
    keep = [i for i, p in enumerate(poses0) if p is not None]
    train = [train[i] for i in keep]
    poses0 = [poses0[i] for i in keep]

    x0 = []
    for T in poses0:
        rv, tv = T_to_rotvec(T)
        x0 += [*rv, *tv]
    x0 += [0.0] * (6 * len(free))
    x0 = np.array(x0)
    nF = len(train)

    def tag_T(x, k):
        if k == gauge:
            return model.T_K_tag[k]
        j = free.index(k)
        d = x[6 * nF + 6 * j : 6 * nF + 6 * j + 6]
        return model.T_K_tag[k] @ rotvec_to_T(d[:3], d[3:])

    def fun(x):
        res = []
        for i, dets in enumerate(train):
            T_C_K = rotvec_to_T(x[6 * i : 6 * i + 3], x[6 * i + 3 : 6 * i + 6])
            for d in dets:
                if d.tag_id in model.T_K_tag:
                    res.append((intr.project(apply(T_C_K @ tag_T(x, d.tag_id), obj_tag)) - d.corners).ravel())
        for j in range(len(free)):
            d = x[6 * nF + 6 * j : 6 * nF + 6 * j + 6]
            res.append(np.r_[np.degrees(d[:3]) / reg_deg, d[3:] * 1000 / reg_mm])
        return np.concatenate(res)

    sol = least_squares(fun, x0, method="trf", x_scale="jac", loss="soft_l1", f_scale=1.0)
    refined = {k: tag_T(sol.x, k) for k in ids}
    dev = {}
    for k in ids:
        dt, dr = pose_distance(model.T_K_tag[k], refined[k])
        dev[k] = (round(dt * 1000, 3), round(float(np.degrees(dr)), 3))

    def heldout(T_K_tag):
        m = CubeModel(model.name, model.family, model.edge, T_K_tag, model.placement)
        sq, n = 0.0, 0
        for f in held:
            r = _frame_pose(m, f, intr)
            if r is not None:
                sq += r.rms_px**2
                n += 1
        return float(np.sqrt(sq / n)) if n else float("inf")

    e_cad, e_ref = heldout(model.T_K_tag), heldout(refined)
    return Refinement(refined, dev, round(e_cad, 4), round(e_ref, 4), e_ref < e_cad)
