# MAMI Lab: architecture

MAMI = Most Accessible Machine Interface.

Status: **implemented** (Phases 0–4 in code, tested in mock mode; hardware runs pending). Your answers of 2026-12-14 are folded in (section 11). Measurements and open questions: `docs/phase0_report.md`. Every frame: `docs/frames.md`.

---

## 1. What the CAD and the installed software told us

Facts read from the sources, not assumed:

| Source | Finding | Consequence |
|---|---|---|
| Onshape `MAMI.STEP`, part studio `MAMI-parts` | The MAMI is a **parallel gripper**: `clamp-left` and `clamp-right` slide along X on a Ø6 mm `rod`, driven through a `linear-gear` rack by a `gear` (0.8 module, 18 teeth, so 7.2 mm pitch radius). Inner jaw faces sit at x = ±25 mm in the CAD pose. Fingers point to +Z, the handle runs to −Y, and the `cube-mount` is at the back. | The brief's model (a fixed jaw plus a moving jaw on a pivot, measured as a jaw angle) **does not apply**. See section 6 for the replacement: jaw positions along a slide axis. |
| Same, `AprilTag` features | Jaw tags are modelled in CAD with your FeatureScript: **tag16h5, ID 0 (left) and ID 7 (right), 9 mm overall, rotated −14° / +14°**, inlaid 0.2 mm. Cube tiles will use **tag36h11**. | The jaw tag family, IDs and poses come **from the CAD feature parameters**, not from a wizard. The detector edge is 9 mm × 6/8 = **6.75 mm**, which matches the 8.2 mm bounding box of the 14°-rotated black square. Still to be measured on a print. |
| `cube-skeleton`, `cube-side-face` | 40 mm skeleton; 44 × 44 × 7 mm tiles clip onto its sides to form a 44 mm cube. A skeleton (`Body1`) is now placed on `cube-mount` in `MAMI-parts`. **No tags on the tile yet** (tag36h11 planned). | The cube mapping wizard (brief §2a.5) is needed for the cubes, as planned. |
| `original-gripper-parts` | `RB9.01.062 Gripper` with an STS3215, a "Camera holder_follower" and a GC2093/IMX335 USB camera module. | **Confirmed:** the followers carry this parallel gripper (from the SO-102 project). The stock SO-101 URDF end effector is wrong for IK and the 3D mirror, so we build a follower URDF: the SO-101 arm up to the wrist roll, plus a gripper link and two prismatic jaw links derived from this assembly. |
| Installed env `lerobot` | lerobot **0.5.2**, Python 3.12. `placo` and `pupil-apriltags` are not installed. | A new env, `mami-lab`, is used instead (section 10). |
| LeLab `main` | Pins lerobot **v0.7.0**, where the motor bus became rustypot-backed `SerialMotorsBus`. | **Decided:** lerobot **0.7.1** (the patch release after LeLab's pin) in the new `mami-lab` env. |
| lerobot `RobotKinematics` | `inverse_kinematics(current_joint_pos_deg, desired_ee_pose_4x4, position_weight=1.0, orientation_weight=0.01)`, placo, `target_frame_name="gripper_frame_link"` | This is the brief's soft-orientation IK as-is. Wrap it; no custom solver. |
| lerobot datasets | `LeRobotDataset.create(...)`, `add_frame(dict)`, `save_episode()`, `finalize()`, `push_to_hub(...)`, `CODEBASE_VERSION = "v3.0"` | Export uses these directly. Per LeLab: call `finalize()` before reopening. |
| Microduck Space | Apache-2.0, React 19 + r3f 9 + three + zustand + MUI 9/emotion. | The style is reimplemented, not copied. Apache-2.0 would allow small verbatim snippets with attribution, but none are planned. |

---

## 2. Process model

```
┌──────────── MacBook ──────────────────────────────────────────────┐
│  mami-lab serve  (one Python process, plus one for perception)    │
│   ├─ hardware: cameras (UVC), SO-101 arms (USB serial)            │
│   ├─ child process: tag detection, pose estimates (shared memory) │
│   ├─ HTTP :8000  → built frontend (static), REST /api/*           │
│   ├─ WS   /ws          JSON state/log/event ⇄ cmd/ack/err         │
│   └─ WS   /video/{role} binary JPEG, per-client size/fps          │
└───────────────────────────────────────────────────────────────────┘
      ▲ localhost                    ▲ Wi-Fi (LAN, http://<mac>.local:8000)
   Chrome/Safari (Mac)            Safari (iPhone)
```

The browser never touches hardware. The Hub is used only by `push`. Everything works with no internet.

---

## 3. Repository layout

```
mami-lab/
  pyproject.toml            # package "mami_lab", CLI "mami-lab"; extras: [tools], [dev]
  mami_lab/
    cli.py                  # mami-lab serve [--mock [--occlusions]] [--port] [--host]
    config/                 # pydantic settings; loads config/*.yaml; paths
    core/                   # clock, Stamped[T], latest-value slots, SE(3)/quat math, One Euro
    cameras/                # capture threads, AVFoundation stable IDs, role map
    perception/             # tag detection adapter, cube PnP, jaw opening, world, tracking state
    robots/                 # LeRobot wrappers, kinematics wrapper (5 axes), closed-form IK (6 axes: kinematics6.py),
                            # safety/limits, base registration
    modes/                  # basic, lead, collect (state machines; no I/O of their own)
    recording/              # episode FSM, raw writer, LeRobot export, QA, hub push, replay reader
    commands/               # ONE command registry: schema, text grammar, handlers, help
    api/                    # FastAPI app, /ws, /video, REST, control token
    mock/                   # mock arms, mock cameras (raw-session playback), synthetic poses
  tools/
    cad_import.py           # offline: STEP → rig.yaml, GLBs, cad_report.md  (deps: build123d/OCP, trimesh)
    onshape_export.py       # offline: pull STEP/STL from Onshape by element (reads .env); --arm6: the 6-axis arm
    build_follower_urdf_6axis.py  # offline: the 6-axis follower URDF from that assembly and the 5-axis URDF
  config/                   # rig.yaml, cad_map.yaml, cubes.yaml, cameras.yaml, intrinsics/  (generated or wizard-written)
  assets/                   # urdf/, img/; cad/ (exports from Onshape, not in git)
  frontend/                 # Vite + React + TS + r3f + three + zustand
  docs/                     # guide.md, architecture.md, frames.md, cad_report.md, phase reports
```

`mami_lab.perception`, `mami_lab.recording` and `mami_lab.commands` have no FastAPI imports. That keeps them testable and upstreamable on their own.

---

## 4. Threads, timing and data flow

```
 camera thread ×N ──frame(t_cap)──► perception worker ×N ──► PoseStore (latest, stamped)
   (cv2 AVFoundation)    │              wrist: jaw tags → opening      │
                         │              pov:   cubes → T_C_cube        ▼
                         │                                     tracker/fuser (in perception worker)
                         │                                     W-frame MAMI poses + One Euro + state
                         ├──► video hub (latest frame per cam) ──► per-profile JPEG encoder ──► /video clients
                         └──► raw writer queue (only while recording) ──► MP4 + timestamps

 control loop (≈50 Hz) : PoseStore + mode → target → IK → limits → send_action → JointStore
 arm I/O               : inside control loop (one owner per serial port)
 broadcaster (30 Hz)   : asyncio task, snapshot of stores → /ws "state"
 command executor      : asyncio; slow work (calibration, export, push) → worker threads, progress as events
```

| Thread | Rate | Owns | Notes |
|---|---|---|---|
| `cam:<role>` | camera fps | its `cv2.VideoCapture` | Stamps `time.monotonic_ns()` right after `read()`. Keeps only the latest frame (no queue growth) plus the recorder tap. |
| `perc:<role>` | camera fps (drops frames if slow) | its role in the perception process | Sends the newest frame (grey, through shared memory) to the perception process and waits for its result; writes stamped results and calls the listeners (tracker, wizards). The detector and estimators live in the child, one thread per role. |
| `control` | 50 Hz fixed-rate | all `Robot` objects | Single writer to the serial bus: no other thread talks to an arm. Holds when inputs are stale. |
| `rec:writer` | as fed | open MP4/parquet files | Only while recording. |
| asyncio loop | — | WS clients, token, commands | Never blocks; hardware calls go through the control thread's command queue. |

**GIL.** OpenCV capture and JPEG encoding release the GIL; the Python around the AprilTag detector and the pose estimates does not. In one process the perception took turns with the control loop and the POV poses came at 6 to 9 Hz instead of 20. So detection and estimates run in a child process (`perception/process.py`): frames go there in grey through `shared_memory`, one per role in flight, and Observations come back through a pipe. `RemoteWorker` keeps `PerceptionWorker`'s interface. A child that dies is started again (after 1 s), and its roles opened with their current settings. `MAMI_PERCEPTION=thread` keeps everything in this process. The 6-axis IK is compiled with numba and releases the GIL while it runs ([kinematics_6axis.md](kinematics_6axis.md)).

Anything started as the main script must guard its top level with `if __name__ == "__main__":`. The child is started with `spawn`, which imports the main script again (the `mami-lab` command does that already).

**Latency accounting.** Every pose carries `t_cap`. The control loop logs `t_cap → t_detect → t_filter → t_ik → t_tx`. Telemetry shows p50/p95 per stage. That gives the brief's "< 100 ms p95 camera → servo" target a measured number.

---

## 5. Message protocol

All messages are JSON with a `type` field. Units are SI, angles are radians (joints use degrees, as LeRobot does, and are labelled so), and quaternions are `[x, y, z, w]`.

### Server → client
```jsonc
{"type":"hello","server":"mami-lab","version":"0.1.0","client_id":"c7","mock":false,
 "commands":[{"name":"arm torque","args":[...],"help":"..."}]}      // drives terminal autocomplete
{"type":"state","t":12.345,"seq":991,
 "mode":"lead","token":{"holder":"c3","you":false},
 "arms":{"left":{"connected":true,"torque":true,"q_deg":{...},"target_deg":{...},"ik":{"residual_rot":0.21,"reachable":true}}},
 "mamis":{"left":{"state":"tracked","age_ms":18,"T_W_tcp":[x,y,z,qx,qy,qz,qw],"aperture_m":0.041,"jaw":{"l":0.0205,"r":-0.0205}}},
 "cubes":{"world":{"state":"tracked","T_W":[...]}},
 "engage":{"left":false},"estop":"off|hold|torque_off",
 "rec":{"state":"idle|armed|recording|stopped|saving","source":"mami|arms","episode":4,"t_s":0.0,"task":"..."},
 "rates":{"control_hz":49.8,"cams":{"pov":{"fps":29.9,"drop":0}}},
 "lat_ms":{"p50":41,"p95":67}}
{"type":"log","t":...,"level":"info|warn|error","src":"robots","msg":"...","echo":"arm torque on"}
{"type":"event","name":"calib.progress|episode.saved|qa.flagged|token.request|...","data":{...}}
{"type":"ack","id":"42","result":{...}}      {"type":"err","id":"42","code":"no_token","msg":"..."}
```

### Client → server
```jsonc
{"type":"cmd","id":"42","cmd":"arm.torque","args":{"arm":"left","on":true}}
{"type":"cmd","id":"43","cmd":"exec","args":{"line":"arm torque on"}}     // terminal: bridge parses
{"type":"engage","arm":"left","hold":true}                                // deadman heartbeat, every 100 ms while held
```

**One command registry.** Each command defines a name, a typed argument schema, a text grammar, a handler, and whether it needs the control token. UI buttons send structured `cmd`; the terminal sends `exec`. Both run the same handler. The bridge then logs the canonical text form (`echo`), so every UI action appears in the terminal as a command, with no duplicate logic in the frontend.

**Control token.**
- Only the holder may send motion commands; others get `err: no_token`.
- Hand-over: the holder releases, or a requester asks and the holder approves.
- If the holder disconnects, the token is freed and all arms **hold**.
- **E-stop is accepted from any client.** Stopping must never need the token.

**Engage is a deadman switch.** It is active only while heartbeats arrive. If none arrive for 250 ms (key up missed, iPhone tab backgrounded, Wi-Fi drop), the bridge treats it as release, so the arm holds.

### Video `/video/{role}`
- The client sends `{"w":320,"fps":12,"q":70}` first. Each server message after that is binary: a 16-byte header (`u64 t_cap_ns`, `u32 seq`, `u16 w`, `u16 h`) followed by the JPEG.
- Encoding happens once per distinct profile, not per client. Slow clients get the newest frame (frames are dropped, never queued).
- The interface is `VideoTransport`, so WebRTC can be added later without touching producers.

### REST
`GET /api/config` (settings, rig summary, camera roles, versions), `GET/POST /api/calibration/*`, `GET /api/episodes`, `GET /api/episodes/{id}/…` (replay data), `GET /api/health` (feeds the boot overlay).

---

## 6. Frames and conventions (summary; full table in `docs/frames.md`)

- `T_A_B` is the 4×4 pose of frame B in frame A, so `p_A = T_A_B · p_B`. Composition reads left to right: `T_W_tcp = T_W_C · T_C_cube · T_cube_tcp`.
- **W (world).** Defined by the world cube: z up, metres, right-handed.
- **C_role (camera).** OpenCV convention: x right, y down, z forward.
- **Tag frame.** Origin at the tag centre, z out of the printed face, x toward the tag's right, y toward its top (the OpenCV aruco convention). The detector adapter converts pupil-apriltags' z-into-tag poses at one place.
- **K (cube).** Origin at the cube centre. Axes come from the CAD frame of `cube-skeleton`.
- **M (MAMI body).** The `MAMI-parts` part-studio origin, in metres. Everything on the MAMI is expressed here first.
- **TCP.** Between the fingertips, with axes matching the follower URDF's `gripper_frame_link`, so lead mode is the identity. Proposed in Phase 0 and confirmed by you.
- **B_arm (robot base).** The URDF `base_link`. `T_W_B` comes from base registration.
- **Time.** `time.monotonic_ns()` for everything in-process. Wall clock only for file names and dataset metadata.

### Gripper opening (replaces the "jaw angle" model)
- The jaws slide along a common axis **a** (the `rod` axis, from its cylindrical surface in CAD).
- In the wrist image, both jaw tags are detected. Their positions are projected onto **a**, in the frame of the camera mount.
- `s_L`, `s_R` are the jaw positions along **a**, and **aperture** `= s_L − s_R − c`. The constant `c` (finger thickness, from CAD) is zeroed with the jaws closed.
- **Mount-shift check.** The rack and pinion keeps the jaws symmetric, so the **midpoint** `(s_L + s_R)/2` must not move. If it drifts beyond a threshold, the camera mount has shifted, and a warning is shown. This replaces the brief's "fixed-jaw tag stays still" check, since neither jaw is fixed.
- Pinion angle: `θ = (aperture − aperture₀) / (2 · 7.2 mm)`. If the followers carry the same parallel gripper (Q1), `θ` maps to the STS3215 gripper joint by a calibrated zero only.
- Exported features: `observation.state[..aperture_m]` (robot-agnostic) and `observation.jaw_pos` (`float32[4]`: `s_L, s_R` per MAMI, raw, metres), replacing `observation.jaw_angle` (confirmed).
- On the follower, the gripper joint is the STS3215 pinion angle. In the follower URDF the two jaws are prismatic joints that mimic it (`±r·θ`), so the 3D mirror and the TCP between the fingertips stay correct.

---

## 7. Modes and safety

The UI has three screens. Each sets the mode it needs, and follows when another client or the terminal changes the mode:

| Screen | Mode | Purpose |
|---|---|---|
| SETUP | `basic` | demo or hardware, one arm or two, ports, camera roles, every calibration: arms, cameras, cubes |
| TELE-OP | `lead` | the arms follow the MAMIs |
| DATA | `collect` (from the MAMIs) or `lead` (from the arms) | episodes |

Changing the screen disengages first, and is locked while an episode is recorded.

- **Basic.** Connect, calibrate, torque, sliders, home, and leader→follower teleop (LeLab's loop, reimplemented on our control thread).
- **Lead.**
  - On engage: `T_target = T_W_robotTCP₀ · Δ`, where `Δ` is the MAMI's motion since engage, expressed in world axes and scaled. There is also an absolute toggle.
  - That offset between MAMI and target stays for the whole engagement. An interruption (MAMI tracking lost, a refused move, a late heartbeat) holds the arm but keeps it: up to 0.5 s, the arm then catches up with what the MAMI did meanwhile. After a longer one the offset starts again from the last target the arm followed, not from where the arm stands (it trails its target; with every interruption that gap used to move the target away from the MAMI). Only a deliberate release (DISENGAGE, e-stop, mode change) records the next offset from the arm.
  - The 6-axis IK solves a far target with whatever branch fits, at times the elbow the other way. While the arm catches up, its IK target is a pose on the way, at most 4 cm and 25° from the arm, within the IK's stepping range.
  - IK through `RobotKinematics` with weights 1.0 / 0.01–0.1, warm-started from the current joints. The 6-axis arm reaches the full pose with its own closed-form IK ([kinematics_6axis.md](kinematics_6axis.md)).
  - A new MAMI pose comes only with a camera frame (every 50 to 150 ms), the loop runs at 50 Hz. Between frames the IK result is reused (no new call once it is exact or settled), and `Ahead` continues the joints at the speed of the last two results, at most 1.25 frame gaps ahead and 15° per joint, so the arm keeps moving instead of stopping and starting with each frame.
  - Then limits are applied in order: joint limits, one smooth motion of all joints with a top speed
    (`robots/glide.py`, `JointSmoother`), workspace box. A joint far behind its command slows the motion down, then
    stops it (blocked).
  - The orientation residual is published for the arc.
- **Collect.** No robot dependency. Episode FSM: `idle → armed → recording → stopped → saving → idle`, or `discard → idle`. The same FSM records from the arms in `lead` or `basic` mode.
- **Hold** means sending the last measured joint positions as the target. Triggers:
  - tracking `lost` (> `tracking.lost_ms`, 1500 ms); a `stale` pose keeps the last target. The gripper follows a stale jaw reading too, never an uncalibrated one;
  - engage released or deadman timeout;
  - token holder disconnected;
  - IK rejected;
  - e-stop pressed once.
- **E-stop, second press:** torque off, after a warning in the UI (`TORQUE OFF?`). Presses closer than 0.6 s count as one, and a held Esc key never escalates, so a double-tap cannot drop the arms. Esc is reserved for the e-stop (it closes no panel).
- **First motion on hardware.** Every new motion behaviour first runs in mock mode, then on hardware only after you approve it (brief §0.4).

---

## 8. Recording and export

- **Two sources** (`rec source mami|arms`), each with its own dataset, because their features differ:
  - `mami`: MAMI poses, jaw openings, the tracking camera and the cameras on the MAMIs in use.
  - `arms`: measured and commanded joints of the arms in use at every control tick, the tracking camera and the cameras on the arms.
  - An episode that cannot join its dataset (other cameras, arms or fps) is refused at `rec start`, not at the export.
- **Raw session** in `~/mami-lab/sessions/<ts>/`:
  - `cam_<role>.mp4`: PyAV, `h264_videotoolbox` if available, otherwise libx264. Encoders open before the camera taps, so the first frames are not lost.
  - `cam_<role>.ts.parquet` (frame_index, seq, t_cap_ns): the true timing; the MP4 rate is nominal.
  - `poses.parquet`: tracker rows (POV frames, raw and filtered MAMI poses, cubes, jaws with a quality code) and arm rows (`q_<joint>`, `cmd_<joint>`).
  - `meta.json`, plus `qa.json`, `rig_bundle.json` and `export.json` after saving.
- **Save = QA now, export queued.**
  - QA runs on the resampled episode right away (~1 s): % tracked, static jitter, dropped frames, duration, and an uncalibrated jaw.
  - The recorder goes back to `idle`, so the next episode can be armed and recorded while earlier ones export.
  - The LeRobot v3 export runs **in a niced child process** (`python -m mami_lab.recording.export`), one episode at a time and in order. A child process cannot compete with capture, perception and control for the GIL.
  - The target dataset, settings and rig bundle are captured at save time.
  - `episode.saved` fires when an episode is in the dataset. `rec export <session>` re-exports a raw session after a failure, and refuses one that is already in the dataset.
- **Export details:**
  - one common clock at fixed fps;
  - nearest frame for images, lerp/slerp for poses (no interpolation across gaps > 0.1 s);
  - `action[t] = state[t+1]` for the MAMIs, the commanded joints for the arms;
  - video: AV1 (libsvtav1) through LeRobot's streaming encoder, with no PNG round trip.
- Writes go through `LeRobotDataset.create/resume/add_frame/save_episode/finalize`. `meta/rig.json` (format `mami-rig/1`) is written next to the dataset. After `push_to_hub`, we check it's there; if not, we upload it with `huggingface_hub`.
- **QA** flags weak episodes; you keep or discard them (`episodes`, replay in the UI).
- **Replay** reads the raw session: synced videos plus the 3D scene on one timeline.

---

## 9. Mock mode

- The demo, chosen in SETUP (`demo on|off`) or with `--mock`, runs the real runtime with:
  - five `SyntheticSource` cameras (tracking, MAMIs, arm grippers) that **render the actual tag geometry** (cube faces, tiles, jaw tags, with sensor noise) through known intrinsics;
  - two scripted MAMIs (`--occlusions` hides one now and then, so you see stale and lost);
  - `MockArm`s: a first-order lag toward the target, with the same interface as the LeRobot arm;
  - a simulated hand for the calibrations: it shows the ChArUco board, turns the cubes, works the grippers and moves the limp arms.
- The real detector, cube PnP, jaw fit, tracker, control loop, recorder and export all run on these. Mock mode therefore exercises the same code paths, except serial I/O and capture.
- Mock calibration and data live in `<data>/mock/`, so a mock run never touches the real calibration.
- `Runtime.switch` changes between demo and hardware in the running bridge: it stops every component, builds the others and starts them; clients stay connected. It refuses while arms are engaged or powered, an episode is open or a calibration runs.
- `--mock-arms` combines real cameras with mock arms.

---

## 10. Environment and tooling

- **New conda env `mami-lab`** (Python 3.12). Your existing `lerobot` env stays untouched.
  - Runtime: lerobot (version per Q2) with `placo`, `pupil-apriltags`, `opencv-python`, `fastapi`, `uvicorn`, `pyobjc-framework-AVFoundation`, `av`, `pyarrow`, `scipy`.
  - `[tools]` extra: `build123d`, `trimesh`.
  - `[dev]` extra: `pytest`, `ruff`, `mypy`.
- **Frontend:** Node 22, Vite, React 19, r3f 9, three, zustand, xterm.js and urdf-loader. Styling uses CSS modules with tokens as CSS variables. MUI is left out: nothing in the spec needs it, and the HUD components are custom anyway.
- **CAD source.** `tools/onshape_export.py` pulls STEP files from the `MAMI.STEP` Onshape document into `assets/cad/` (pinned by version or microversion, with the hash recorded in `rig.yaml`). It also reads the `aprilTag` feature parameters through the Features API into `config/cad_tags.yaml`.

---

## 11. Decisions (2026-12-14)

1. **Followers use the parallel gripper** (`original-gripper`, from the SO-102 project). I build the follower URDF's gripper from that Onshape assembly. Still needed from CAD analysis: how the gripper frame mounts to the SO-101 wrist-roll horn. I'll show you the result for confirmation.
2. **Env `mami-lab`**, Python 3.12, lerobot 0.7.1. Package `mami_lab`, CLI `mami-lab`.
3. **CAD files are not in git.** They are exported from Onshape into `assets/cad/`.
4. **Tags:** cube tiles use tag36h11; jaws use tag16h5 (the smallest standard family, as set in the CAD feature).
5. **`observation.jaw_pos`** replaces `observation.jaw_angle`.
6. **`MAMI-parts`** is the source of truth for the MAMI; `original-gripper` for the follower gripper.
7. **Back cube:** skeleton placed on `cube-mount`; the 44 mm cube is the skeleton plus 6 tiles.

## 12. Decisions (2026-12-18)

1. **A 6-axis follower**, the SO-101 with the rotating elbow (`elbow_roll` between elbow and wrist flex). SETUP asks for 5 or 6 axes after demo or hardware; `axes` in `layout.yaml`, one value for every follower of a setup, kept apart for the demo and the hardware. Leaders stay 5-axis.
2. **Motor IDs in chain order** (1 pan … 4 elbow roll … 7 gripper). LeRobot's `SO101Follower` is kept and given a 7-motor bus; the calibrations go to `so_follower_6axis/`. A 5-axis setup refuses an arm on which ID 7 answers.
3. **Own IK for 6 axes**, closed form (Paden-Kahan) with the 5 mm roll offset iterated out and Newton steps on the URDF; damped steps near a straight wrist and at most 12° per call near singular poses. No placo for it. Derivation: [kinematics_6axis.md](kinematics_6axis.md).
4. **Perception in a process of its own**, frames through shared memory: in the bridge's process it took turns with the control loop for the GIL (section 4).
5. **The 6-axis IK compiled with numba** (`kinematics6_jit.py`), the Python version kept as the reference and the fallback. Tests compare the two.
6. **Lead mode keeps the clutch's offset through interruptions** (section 7): re-recording it from the lagging arm at each one made the targets drift away from the MAMIs.
7. **A ready pose for 6-axis arms** (`READY_6`: lift −20°, elbow 5°, wrist 60°) as HOME and the demo start. The zero pose has a straight wrist, singular for this arm.
8. **The URDF from the Onshape assembly** registered onto the 5-axis URDF, which stays the reference up to the elbow and from the wrist flex on.
