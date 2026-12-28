# Phase 0 report: measurements, findings, open questions

Measured on the development MacBook Air (M4, macOS 26) on 2026-12-14/15, with two cameras: the built-in camera and the
"2k usb Camera" wrist camera on a MAMI. **No arms were connected**, so every robot figure comes from the mock arm or
the follower URDF. Re-run the scripts named in each section after hardware changes.

## 1. Cameras

**10-minute soak, both cameras at once**, 1920×1080, 30 fps requested, with tag detection running:

| Camera | Delivered fps | Frame interval p50 / p95 / max | Dropped | Detection p50 / p95 | Tag detection rate | Static corner jitter |
|---|---|---|---|---|---|---|
| MacBook camera (POV), tag36h11 | **30.0** | 33.2 / 37.9 / 49.1 ms | 0 of 18 022 | 4.6 / 5.9 ms | 100 % (tag 4, 127 px edge) | **0.12 px** |
| USB wrist camera, tag16h5 | **15.1** | 66.2 / 68.0 / 81.0 ms | see below | 14.8 / 16.9 ms | 99.97 % / 100 % (ids 0 / 7, ~70 px) | 0.74 / 0.49 px |

The wrist camera delivers **15 fps in every mode** (640×480 up to 2560×1440) in indoor light. This is auto-exposure priority inside the camera. The soak counts each 66 ms interval as a "drop" against the 30 fps request; no frame was lost against 15 fps.

**Exposure control**:

- OpenCV's `CAP_PROP_AUTO_EXPOSURE`, `EXPOSURE`, `GAIN` and `BRIGHTNESS` have **no effect** on either camera on macOS (every `set()` returns False).
- AVFoundation reports no custom exposure mode on the built-in camera. The UVC camera reports *locked / continuous* only.
- What works: `lock_frame_rate()` (`mami_lab/cameras/source.py`) sets AVFoundation's max frame duration to the min. That brings the built-in camera from ~17 fps to 30 fps in a dark room.
- **The UVC wrist camera needs more light for 30 fps.** No software setting changes it.

**Camera numbering.** OpenCV's AVFoundation backend numbers cameras by **sorted uniqueID**, not in AVFoundation's own order. On this Mac the USB camera is index 0 although AVFoundation lists the built-in camera first. `cam role` stores uids and maps them correctly.

**Static tag-pose jitter** (15 s, guessed pinhole so scale is ±10 %):

| Tags | Distance | Detection rate | Position std | Rotation std |
|---|---|---|---|---|
| Jaw tag 0 (left), wrist camera | ~9 cm | 83 % | 0.80 mm | 0.93° |
| Jaw tag 7 (right), wrist camera | ~12 cm | 96 % | 0.67 mm | 0.50° |

Cube pose jitter at 0.5–1.0 m is **still to be measured**: no cube was in the POV camera's view on the second run. Expect it to be well below 1 mm from the 0.12 px corner jitter above; the run takes one command once a cube is in view.

## 2. The jaw opening from the real wrist image (the main finding)

Both jaw tags are detected reliably in the real wrist image, but **with a guessed lens model the opening cannot be fitted**:

- Pinhole, hfov 70–120°: rms 35–69 px.
- Fisheye, hfov 100–180°: rms 22–45 px.
- The best permutation search reached rms 4.7 px, but at a physically impossible 119 mm opening.

The cause is an uncalibrated wide-angle lens plus an unknown camera mount, with the small tags seen at a steep angle.

What the code does about it:

- **Quality gate** (`perception/jaw.py`): fits with rms > 3 px or a non-physical opening are `bad_fit` and rejected by the tracker.
- With guessed intrinsics the value is `uncalibrated`: it is shown, it is flagged in QA, and **the follower gripper does not follow it**. The UI says why ("jaw uncalibrated: calibrate the wrist camera").
- **To fix:** run `cal intrinsics wrist_left` (fisheye, printed ChArUco board), then `cal jaw left` with the jaws closed.

The 1-DoF fit (mount known) is then a small, well-conditioned problem; in mock mode it measures the opening to < 1 mm.

## 3. Follower URDF (SO-101 + parallel gripper)

| Check | Result |
|---|---|
| Wrist registration of the gripper assembly onto the SO-101 wrist roll | **0.89 mm rms** |
| Roll axis: angle / line distance between the URDF and the CAD | 0.25° / 0.37 mm |
| Gripper aperture at the servo zero / at max | 0 mm / 74 mm |

## 4. IK trade-off (300 random poses per row, warm start 2° away)

The 5-DoF arm cannot follow every hand orientation. `w_rot` trades position for orientation:

| Target tilt beyond reach | w_rot | Position error p50 / p95 | Rotation residual p50 / p95 | Solve p95 |
|---:|---:|---:|---:|---:|
| 0° (reachable) | any | 0.0 / 0.0 mm | 0.0 / 0.0° | 0.25 ms |
| 15° | **0.01** (default) | 4.1 / 17.0 mm | 7.1 / 13.1° | 0.25 ms |
| 15° | 0.1 | 20.1 / 39.8 mm | 3.8 / 9.2° | 0.25 ms |
| 15° | 1.0 | 39.7 / 89.4 mm | 0.8 / 2.7° | 0.27 ms |
| 30° | **0.01** | 9.0 / 37.6 mm | 13.4 / 26.3° | 0.24 ms |
| 30° | 0.1 | 40.5 / 80.5 mm | 7.2 / 17.3° | 0.23 ms |
| 60° | **0.01** | 23.1 / 204 mm | 24.4 / 51.9° | 0.25 ms |

The default stays **0.01**: position first, and the unreachable rotation is shown as the orange residual arc. `set lead.w_rot` changes it live.

**Bug found and fixed (upstream candidate).** lerobot 0.7.1's `RobotKinematics.inverse_kinematics` sets the joints but does not call `update_kinematics()` before its first Newton step. The step then starts from whatever pose the previous FK/IK call left in the solver. Before the fix, 8 % of *reachable* targets diverged by 3–27 cm after an unrelated FK call (15 of 60 in the regression test). The wrapper now refreshes the state first (`robots/kinematics.py`).

## 5. Latency and load (mock runtime)

| | Value |
|---|---|
| Camera frame → servo command, lead mode | **p50 25 ms, p95 35 ms** (target: p95 < 100 ms) |
| Same, with the UI open in Chrome | p50 37 ms, p95 48 ms |
| Control loop | 49.9 Hz, tick p95 2.1 ms |
| Mock server CPU, idle | 450 % → **180 %** after precomputing the synthetic sensor noise (most of the rest is tag detection on 3 × 30 fps) |

On hardware the same figure is live in the UI telemetry (`LAT CAM→SERVO`) while Engage is held. The bus write adds a few ms; measure it on the arms.

## 6. Recording and export

- **Raw recording:** 0 dropped frames at 3 × 30 fps (mock). Before the fix, 4 frames were lost at the start: the encoders now open before the camera taps.
- **LeRobot v3 export:**
  - AV1 (libsvtav1) and streaming encoding, with no PNG round trip.
  - A 6 s episode exports in 4.9 s standalone.
  - In the live server it runs in a niced child process: a 2.6 s episode takes 9–12 s, mostly process start-up. The export is **queued in the background**, so the next episode can be recorded meanwhile.
- **Verified:** the dataset loads with `LeRobotDataset`, frames align exactly with the raw session, `action[t] = state[t+1]`, and `meta/rig.json` is present.

## 7. Not measured yet (needs hardware or a print)

- [ ] Read SO-101 joints at 50 Hz through LeRobot (no arms connected).
- [ ] ChArUco intrinsics for both cameras (print `/api/charuco.png` at 100 %).
- [ ] Cube pose jitter at 0.5–1.0 m, static and moving (`tag_jitter.py`; cube in view of the POV camera).
- [ ] Jaw opening vs callipers (needs the wrist intrinsics and `cal jaw` first).
- [ ] Three cameras at once (only two are available).
- [ ] **First motion on hardware:** every motion behaviour has only run on mock arms. Per the brief, I'll ask you before each first run on real arms.

## 8. Open questions for you

1. **Rig geometry.** Review `docs/cad_report.md` (TCP, cube mount, jaw tags), then run `mami-lab rig confirm`.
2. **Back cube anchor.** The skeleton has 2 symmetric orientations on `cube-mount`. `cal cube` asks which tag faces up when the MAMI is held level with its camera on top (`cal top <tag>`).
3. **World up.** `cal world` takes z up as the side opposite the one without a tag. Confirm that the world cube stands flat on the table, on that side.
4. **TCP height.** It is set 66.3 mm from the M origin, at the finger-pad centres. Do you want it at the fingertips instead?
5. **Wrist roll zero.** Is there an offset between LeRobot's calibrated zero and the URDF zero? It's `wrist_roll_offset_deg` in `arms.yaml`, and `cal base` will show it.
6. **Max aperture of the MAMI.** CAD says 50 mm at the modelled pose. What is the real full-open value? You left the gripper fully open, but the opening can't be measured until the wrist camera is calibrated.
7. **Wrist camera at 15 fps** in indoor light. Is more light acceptable, or should the jaw opening be read at 15 fps? (It is already accepted as "stale" for up to 500 ms.)
8. **Jaw tags at a steep angle.** The wrist camera sees them obliquely (part of why the uncalibrated fit fails). Would a few degrees of tilt on the tag faces be possible in the next print?
9. **IK weight.** Keep `w_rot = 0.01` (position first)? An alternative is projecting the target onto the reachable orientations.
10. **LAN exposure.** The bridge has no authentication on the LAN. Is that fine for your network, or should there be a PIN?
