# Frames and conventions

Every coordinate frame in MAMI Lab: where it is defined, who produces it, and where it is used.
Numbers come from `config/rig.yaml`, which `tools/cad_import.py` generates from the STEP files; nothing here is hand-typed.

## Notation

- `T_A_B` is the 4×4 pose of frame **B** expressed in frame **A**, so `p_A = T_A_B · p_B`. Chains read left to right: `T_W_tcp = T_W_C · T_C_K · T_K_tcp`.
- Units are **metres** and **radians** inside the code. Degrees appear only for joint values in LeRobot's convention and in the UI.
- Quaternions are **x y z w** (scipy order). Pose7 = `x y z qx qy qz qw`. Exported quaternions are canonicalised to `qw ≥ 0` so they do not flip sign between frames.
- Time is `time.monotonic_ns()` everywhere in the process. Wall-clock time is used only in file names and dataset metadata.

## Frames

| Frame | Definition | Produced by | Used by |
|---|---|---|---|
| **W** world | Right-handed, **z up**, metres. Fixed to the world cube by `T_K_W` (`config/world.yaml`). | `cal world`: z up = opposite the one side of the world cube without a tag (it stands on that one); x = the cube axis closest to the camera's right. | Everything downstream: tracking, lead mode, datasets, 3D scene. |
| **K** cube | Cube centre; axes of the `cube-skeleton` STEP. Edge 44 mm (40 mm skeleton plus 2 mm tiles). | CAD (`rig.yaml: cube`) | Cube PnP; the world cube and each MAMI's back cube. |
| **F** face | One per face (`+x −x +y −y +z −z`): origin on the face centre, z out of the cube. `T_K_face` per face. | CAD | Tag placement. |
| **tag** | Tag centre; **z out of the printed face**, x to the tag's right, y to its top (OpenCV/aruco convention). pupil-apriltags' z-into-tag poses are converted in one place (`perception/tags.py`). | — | All tag geometry. |
| tile→tag | `T_tile_tag` (CAD), then a 0/90/180/270° seat rotation per tag about the face z. | CAD + `cal cube` (`config/cubes.yaml`) | `T_K_tag = T_K_face · R_z(k·90°) · T_tile_tag` |
| **C_role** camera | OpenCV: x right, y down, **z forward**. Principal point and distortion from `config/intrinsics/<uid>.yaml`. Wrist cameras use the fisheye model. | `cal intrinsics <cam>` | PnP, jaw fit, POV view. |
| **M** MAMI body | Origin and axes of the Onshape part studio `MAMI-parts`. Fingers point **+z**, the handle runs to **−y**, the jaws slide along **x**. | CAD | All MAMI geometry is expressed here first. |
| **cube_M** | The back cube on the MAMI: `T_M_cube` (mount face +z, tilted 30° about x). | CAD | `T_W_M = T_W_C · T_C_K · inv(T_M_cube)` |
| **TCP** | Midway between the finger-pad centres: `T_M_tcp` = translation (0, 0, 0.0663). x = slide axis toward the left jaw, z = approach. Same axes as the follower URDF's `gripper_frame_link`, so lead mode maps TCP to TCP with the identity. | CAD | Lead mode, datasets (`observation.state`), the ghost in the UI. |
| **jaw tags** | tag16h5 id 0 (left) and id 7 (right), 9 mm overall (6.76 mm detector edge), rotated ∓14°. `T_M_tag(side, a)` moves ±a/2 along the slide axis. | CAD feature parameters | Jaw opening from the wrist camera. |
| **C_wrist ← M** | `T_C_M`: the wrist camera mount. The camera optics are not in the CAD. | `cal jaw` (jaw zero) | 1-DoF jaw fit, mount-shift check. |
| **B_arm** robot base | URDF `base_link` of each follower. `T_W_B` in `config/arms.yaml`. | `cal base <arm>` | Lead targets: `T_B_target = inv(T_W_B) · T_W_target`. |
| **gripper_frame_link** | The follower's TCP in the URDF (between the fingertips). | `tools/build_follower_urdf.py` | IK target frame (`RobotKinematics`). |

### Chains

- **MAMI in the world.** `T_W_tcp = inv(T_C_world · T_K_W) · T_C_cube · T_cube_tcp`, with `T_cube_tcp = inv(T_M_cube) · T_M_tcp`.
  - The world cube must be visible in the **same POV frame**. Without it the pose is *lost*, never guessed.
  - `tracking.pov_static true` (a tripod) reuses the last `T_C_W`.
- **Lead mode (clutch).**
  - On engage, snapshot `T_W_tcp0` (MAMI) and `T_W_r0` (robot TCP).
  - While engaged, the target is `T_W_r0` composed with the MAMI motion since engage, expressed in world axes and scaled by `lead.scale`:
    - position: `p = p_r0 + s · (p_tcp − p_tcp0)`
    - rotation: `R = (R_tcp · R_tcp0ᵀ) · R_r0`
- **Gripper opening.** The jaws are symmetric (rack and pinion):
  - left pad at `mid + a/2`, right pad at `mid − a/2` along `slide_axis_M`;
  - pinion angle `θ = (a − a_closed) / (2 · 7.2 mm)` about +z_M;
  - in the follower URDF the jaws are prismatic joints that mimic the STS3215 gripper joint.

## Tracking states

| State | Meaning | UI | Lead mode |
|---|---|---|---|
| `tracked` | Pose updated within `tracking.stale_ms` (100 ms) | solid | follows |
| `stale` | Older, up to `tracking.lost_ms` (1500 ms). The last pose is shown, **never extrapolated**. | solid | keeps its last target until the next pose |
| `lost` | No pose for longer than `lost_ms`, or no world cube in the frame | faint + label | holds |

The jaw opening has the same states, plus `uncalibrated`: the wrist intrinsics are only guessed, so the value is shown but the follower gripper does not use it. Fits with rms > 3 px or a non-physical opening are rejected (`bad_fit`).

## 3D scene (three.js)

three.js is y-up. The scene puts every world-frame object inside a group rotated −90° about x, so `wToThree(x, y, z) = (x, z, −y)`. Config matrices travel **column-major**, as `Matrix4.fromArray` expects.

The POV view uses `T_W_C` with the OpenCV→OpenGL flip (`diag(1, −1, −1)`) and the vertical field of view from the intrinsics.

## Dataset (LeRobot v3)

From the MAMIs (`robot_type: mami`):

| Feature | Shape | Content |
|---|---|---|
| `observation.state` | 16 | per MAMI (`left`, `right`): TCP pose in **W** (x y z qx qy qz qw), then `aperture_m` |
| `action` | 16 | `state[t+1]` (the last frame repeats) |
| `observation.jaw_pos` | 4 | raw jaw positions `s_l, s_r` per MAMI, metres along the slide axis |
| `observation.tracking` | 2 | 1 = the pose is interpolated between measurements less than 0.1 s apart; 0 = lost (pose held at the last value) |
| `observation.images.<role>` | H×W×3 | video, resized to `dataset.image_width` |

From the arms (`robot_type: so_follower` for one arm, `bi_so_follower` for two), with LeRobot's own names, so its policies and tools read them as any SO-101 dataset:

| Feature | Shape | Content |
|---|---|---|
| `observation.state` | 6 per arm | measured joints: `shoulder_pan.pos` … `gripper.pos`, with two arms `left_shoulder_pan.pos` …; degrees, gripper 0–100 |
| `action` | 6 per arm | the joints commanded at that moment |
| `observation.images.<role>` | H×W×3 | `pov`, `robot_left`, `robot_right` |

Resampling puts everything on one clock at `dataset.fps`: the nearest frame for images, lerp/slerp for poses and joints. Gaps longer than 0.1 s are not interpolated; they count as lost.

`meta/rig.json` (format `mami-rig/1`) stores `T_M_tcp`, `T_M_cube`, the cube geometry, the camera intrinsics, `T_K_W`, the `source` (`mami` or `arms`) and the arm bases (`arm_bases_T_W_B`) used for the recording. That is enough to re-derive any frame above from the dataset alone.
