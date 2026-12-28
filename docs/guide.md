# Guide

How to use MAMI Lab, connect real hardware, calibrate it and record. The short version is in the [README](../README.md).

[Install](#install) · [Demo](#the-demo) · [Using the app](#using-the-app) · [Hardware setup](#hardware-setup) · [Troubleshooting](#troubleshooting) · [Development](#development)

## Install

You need a Mac with Apple silicon, Python 3.12 and Node 20+.

```bash
git clone https://github.com/aaronhary/MAMI.git && cd MAMI
conda create -n mami-lab python=3.12 -y && conda activate mami-lab
pip install -e .
(cd frontend && npm ci && npm run build)

mami-lab serve
```

Open **http://localhost:8000** and choose **Demo**: simulated arms, MAMIs and cameras.

With real hardware, choose **Actual hardware** instead: the setup leads you through arms, cameras and cubes. Read [Hardware setup](#hardware-setup) first.

## The demo

- 5 synthetic cameras (POV, 2 on the MAMIs, 2 on the arms' grippers) rendering the real tag geometry. The real detector, pose estimation, tracking, jaw opening and recording code all run on them.
- Two MAMIs moving on a script. Add `--occlusions` to hide one for a moment now and then, to see *stale* and *lost*.
- Two mock SO-101 arms, so lead mode, IK, the deadman and e-stop work end to end.
- A simulated hand for the calibrations: it shows the board, turns the cubes, opens and closes the grippers and moves the limp arms, so every calibration can be tried from start to finish (the demo skips the setup: start them in the terminal, for example `cal cube world`).
- Data goes to `~/mami-lab/mock/`, so it never mixes with real recordings or calibration.

## Using the app

The app has three screens, chosen at the top, all in front of the same 3D scene:

1. **SETUP**: a card that first asks for demo or actual hardware, then for 5 or 6 axes (the SO-101 as it comes, or with the rotating elbow), then, for the hardware, for one arm or two, and then leads through three steps. Whatever is calibrated turns green. A step that is all green moves on to the next one; otherwise the next one lights up as soon as you can go on. The arrow beside the steps, or SETUP clicked again, leads back to the first question.
   1. *Arms*: each arm's USB port and its joints.
   2. *Cameras*: a camera for each role (main, MAMIs, arm grippers), and their calibrations. A code to scan makes your iPhone one of them.
   3. *Cubes*: turn each cube in front of the main camera, which tracks the MAMIs. Both hands are busy then, so saving and going on to the next cube happen by themselves. **+** adds a cube. After the last one, TELE-OP starts.
2. **TELE-OP**: the camera pictures and the 3D scene. Click **ENGAGE** and the arms follow the MAMIs.
3. **DATA**: record episodes, from the **MAMIs** (position in space, jaw opening, cameras) or from the **arms** (joint states, cameras), then keep, replay or discard them. Each source has its own dataset.

| | |
|---|---|
| Engage (arms follow the MAMIs) | click **ENGAGE** (bottom middle), click again to let go; or hold **Space** |
| E-stop | **Esc** or the E-STOP button beside it |
| Record | DATA: task → **● RECORD** → STOP → SAVE / DISCARD |
| Settings | the gear (top right) |
| Commands | terminal (bottom left): Tab completes, ↑↓ history |

- **Control token.** Exactly one client controls at a time. Others are view-only and can take control at the top right. **E-stop works from every client**, with or without the token. SETUP has no button for it: there it is Esc.
- **Modes** (each screen sets its own).
  - `basic` (SETUP): torque, sliders, home, leader→follower teleop.
  - `lead` (TELE-OP, and DATA from the arms): the arms follow the MAMIs while engaged. ENGAGE is a switch: it turns lead mode and torque on, and any stop (click, Space, e-stop, mode change, hidden or closed tab) switches it off again. Released, the arms hold.
  - `collect` (DATA from the MAMIs): no robot needed.
- **E-stop.**
  - First press: every arm holds.
  - Second press: **torque off, so the arms drop**. The button shows `TORQUE OFF?` in between.
  - Presses closer than 0.6 s count as one, and a held Esc key never escalates.
  - `estop reset` (or RESET) clears it.
- **Recording.** `rec save` runs QA (tracked %, dropped frames, duration) at once. The LeRobot export then runs in the background, in order. You can arm and record the next episode meanwhile; the episode shows that it is still exporting. Recording from the arms takes the joint states (and the commanded ones as the action) of the arms in use; ENGAGE sits beside RECORD, and you can engage before or during an episode. MAMI and arm episodes have different features, so they go to separate datasets (Settings → Dataset).
- **Arms** (SETUP).
  - *Single* or *Dual* (`arm layout dual|<arm>`). With a single arm the app just says arm and MAMI, without left and right; in the terminal they keep their name (`arm list`). In single mode the other arm holds and refuses motion commands; its torque is left as it is, and e-stop still covers it. Recordings then contain that arm, or the MAMI that drives it, and need a dataset of their own (RECORD tells you).
  - The arms reach *away from me* (default) or *toward me* (`arm facing away|user`). "Me" is where the main camera stands. An arm whose position was measured (`cal base`) doesn't need it.
- **Views.** Click a face, edge or corner of the view cube to look from there, or drag it to orbit. Below it: the default view, and the calibrated POV camera's own view. Click a camera tile to enlarge it, and drag tiles to reorder them. Tag detections are always drawn on the camera images.

All buttons are thin wrappers around terminal commands, so everything is scriptable:

```
help                      all commands (help rec, help cal, ...)
demo on|off               simulated or actual hardware
status                    one line: mode, arms, MAMIs, recording
mode basic|lead|collect
rec source mami|arms
rec arm "pick up the cube"; rec start; rec stop; rec save
episodes                  raw sessions with QA; replay <id> opens the replay timeline
get / set <key> <value>   settings (lead.scale, lead.w_rot, tracking.stale_ms, dataset.repo_id, ...)
push [<user>/<repo>]      push the dataset to the Hub (private by default)
```

`mami-lab exec "<command>"` runs one command without the UI, for example `mami-lab exec "cam list"`.

## Hardware setup

> **Safety first.** No arm ever moves without an explicit action of yours (Engage, HOME, a slider, teleop on). `arm connect` leaves torque **off**. Every new motion behaviour should be tried in `--mock` first.

### 1. Camera permission (macOS)
macOS only lets an app use cameras after you grant permission. Go to **System Settings → Privacy & Security → Camera** and enable the app that runs `mami-lab`: Terminal, iTerm or VS Code. Then **restart that app**. Without this, OpenCV gets no frames and the boot check `camera <role>` fails with a fix line.

### 2. Cameras → roles
In the second step of SETUP, choose a camera for each role and check its picture. The round arrow finds cameras plugged in later. The same in the terminal:
```
cam list                                  # cameras with stable ids (AVFoundation uniqueID), modes
cam role <cam> pov 1280 720 30            # main: the scene camera that tracks the MAMIs and sees the world cube
cam role <cam> wrist_left 1280 720 30     # the camera on each MAMI
cam role <cam> wrist_right 1280 720 30
cam role <cam> robot_left 1280 720 30     # the camera on each arm's gripper (recorded with the arms)
cam role <cam> robot_right 1280 720 30
```
Roles are saved by stable id, so they survive replugging and reordering. Low light lowers the frame rate of many UVC cameras (auto-exposure priority); add light if a wrist camera shows ~15 fps.

#### Phone as a camera
A phone works as any of these cameras, best as the main camera on a tripod. It shows its picture, the tags that were found and what is tracked, and you choose the lens on it. It controls nothing: the arms, recordings and the e-stop stay on the computer.

1. Scan the code in the second step of SETUP, or open `http://<your-mac>.local:8000` on the phone (same Wi-Fi), and tap **Open the camera**.
2. Browsers give a page the camera only over https, so the bridge makes its own certificate (kept in `~/mami-lab/tls`) and the browser warns about it. In Safari: **Show Details**, then the link that opens the website. Then allow the camera.
3. If there is no main camera yet, the phone becomes it. Otherwise choose **Phone (MAMI page)** in SETUP.

- Each lens is a camera of its own and **needs its own calibration**. Another lens can be chosen at any time, except while the arms follow, an episode is recorded or a camera is being calibrated. Lenses that iOS combines and switches by itself (Dual, Triple) are not offered: their picture can't be calibrated.
- Keep the page in front and the phone charging. Mount the phone sideways: that is how the tracking sees the picture.
- Pictures are 1280×720 at 30 fps. For more detail on a fast Wi-Fi: `cam role "phone" pov 1920 1080 30`.
- An iPhone can also appear as *Kamera von … · Continuity* (Apple's Continuity Camera). That works without the page, but then the phone can't show anything and the lens can't be chosen. Use one or the other.

### 3. Arms (serial ports)
On macOS the controller boards show up as **`/dev/cu.usbmodem<serial>`** or **`/dev/cu.wchusbserial<serial>`**, depending on their USB chip. To find one, run `ls /dev/cu.*` before and after plugging it in, or run `lerobot-find-port`. The serial number is stable per board, so the name survives reboots and other USB ports.

1. In the first step of SETUP, choose the port of each arm. If the arm was calibrated with LeRobot before, choose that calibration as well. In the terminal: `arm add left /dev/tty.usbmodemXXXX left_follower`. Ports and calibrations can be changed while the arm is disconnected, without a restart.
2. Not calibrated yet? **Joints** (`cal joints left`) does what `lerobot-calibrate` does and writes the same file: move each joint by hand to both of its end stops; it may start anywhere, only the joint without end stops (6 axes: the elbow twist, 5 axes: the wrist twist) has to stand straight at the start. The gripper can be moved with buttons that run its motor while they are held. The arm's other motors stay off, and a calibration file it replaces is kept as `<id>.json.bak`.
3. **Connect** (`arm connect left`) connects with torque off. `arm torque left on` holds the current pose. Use the sliders, HOME or `arm teleop on` from there.

Leader arms are optional and set up in the terminal. Calibrate them with `lerobot-calibrate`, register them, then restart `serve`:
```
arm add leader_left /dev/tty.usbmodemYYYY left_leader leader
arm add left /dev/tty.usbmodemXXXX left_follower follower leader_left
```

`arm list` shows the configured arms, the serial ports it sees, and LeRobot's calibration ids. `serve --mock-arms` runs real cameras with mock arms.

**6-axis arms** (the SO-101 with the rotating elbow): choose **6 axes** in SETUP (`arm axes 6`). It applies to every follower; leader arms stay 5-axis. The motor IDs go in chain order: 1 pan, 2 lift, 3 elbow flex, 4 elbow roll, 5 wrist flex, 6 wrist roll, 7 gripper. Their LeRobot calibrations are kept apart, in `calibration/robots/so_follower_6axis/`. A 5-axis setup refuses an arm on which a 7th motor answers. **Joints** also takes the forearm roll through its range; its 0° is the middle of that range, which has to be the pose in which the wrist bends the same way as the elbow. Model, IK and what to check on the real arm: [docs/kinematics_6axis.md](kinematics_6axis.md).

### 4. Rig geometry from CAD
`config/rig.yaml`, the GLB models and `docs/cad_report.md` are generated from the STEP files in `assets/cad/` (get them with `tools/onshape_export.py`) by `tools/cad_import.py build` (needs `pip install -e ".[tools]"`). Review the report, then mark the geometry as reviewed:
```bash
mami-lab rig confirm
```
Until then the boot screen shows `rig geometry: unconfirmed`. A rebuild keeps the confirmation only if the derived geometry did not change.

The 6-axis follower's URDF comes from the Onshape assembly `7DOF-SO101`: `python tools/onshape_export.py --arm6` (needs the Onshape keys in `.env`), then `python tools/build_follower_urdf_6axis.py`.

### 5. Calibration (in SETUP or in the terminal)
Run them in this order. SETUP says what to do for each one; in the terminal `cal capture` takes a sample, `cal solve` solves and `cal save` stores the result.

1. **Lens** of each camera, `cal intrinsics <role>`: ChArUco board, served at `/api/charuco.png`. Print it, or open it on a screen and move the camera instead; its size does not matter. Wrist cameras use the fisheye model. Not needed for tele-op: the main camera learns its focal length from the cubes, and the gripper opening has its own calibration (Gripper).
2. **Cubes**, `cal cube <name>`: maps tag ids to cube faces. Turn the cube slowly in front of the main camera until every side was seen, with your fingers off the tags. If that camera was never calibrated, its focal length is taken from the same views. A failed run keeps the tag corners it read (no pictures) in `~/mami-lab/calibration/`. For the cube on a MAMI you also pick the tag that faces up when the MAMI is held level with its camera on top (`cal top <tag>`), because the cube looks the same from every side. `cal refine <name>` (terminal only) then refines the cube by bundle adjustment, kept only if it lowers the error. `cal forget <name>` removes a cube you added.
3. **Place of the world cube**, `cal world [<cube>]`: defines the world frame W (z up) from the world cube on the table. Setting it again, as well as calibrating an arm's joints again, drops the measured arm positions: they would no longer be right.
   The sides of the world cube must be parallel to the arm's base: they give the directions the arm moves in.
4. *Optional:* **Position** of each arm, `cal base <arm>` (in SETUP once there is an arm cube, see **+**): measures where the arm stands. Without it, an arm is assumed to stand on the table and to reach the way chosen in SETUP. That is enough for TELE-OP, where an arm moves from where it is by what the MAMI moves; only the 3D view isn't to scale. It is needed for `lead.absolute`, and datasets contain an arm's position only if it was measured. Fix the arm cube (`calib`) to the gripper and move the arm by hand to 8 different poses. A pose counts only while the arm is still and the main camera reads two sides of the cube.
5. **Gripper** of each MAMI (in SETUP at its camera), `cal jaw left|right [<open_mm>]`: open and close the gripper fully once. The distance of its two tags in the picture then gives the opening; no lens calibration is needed. `open_mm` is how far it opens (default 74).

Calibration files live in `config/` (`cameras.yaml`, `cubes.yaml`, `world.yaml`, `arms.yaml`, `intrinsics/`, `jaw/`). Mock mode uses its own copy.

### 6. Datasets and the Hub
Episodes are written as LeRobot v3 into `~/mami-lab/datasets/<repo>`, with raw sessions (MP4 + parquet) in `~/mami-lab/sessions/`. Episodes from the MAMIs and from the arms go to two datasets. `set dataset.repo_id` and `push` act on the one of the chosen source. To push:
```bash
hf auth login                       # once
```
```
set dataset.repo_id <user>/<name>
push
```
Datasets are private by default (`set dataset.private false` to change). `meta/rig.json` is checked on the Hub after every push. `MAMI_DATA_DIR` moves the data directory.

### Network
`serve` listens on all interfaces (`--host 0.0.0.0`) so a phone can connect. **There is no authentication**, on port 8000 as well as on 8443 (`--https-port`, `0` turns it off): anyone on the network can open the app, and a phone that opens the camera page becomes the main camera if there is none. The control token stops two people from driving at once, but it is not security. On a network you don't trust, use `--host 127.0.0.1`. The static HF Space build can only reach a bridge on `localhost`; that is a browser rule (mixed content).

## Troubleshooting
- **`objc[...]: Class AVFFrameReceiver is implemented in both .../cv2/... and .../av/...`** at start-up: OpenCV and PyAV both bundle FFmpeg's device library. It's harmless here, because capture goes through OpenCV and PyAV only encodes.
- **`WARNING: Robot has the following self collisions in neutral position`**: placo reports touching meshes in the follower URDF. It's harmless; IK doesn't use collisions.
- **A camera shows NO FEED or low fps**: check the macOS camera permission (above), then the light. `cam list` shows the modes, and Settings → Cameras shows the negotiated size and fps.
- **The page loads but stays on "bridge unreachable"**: the bridge URL is set in Settings (stored per browser). From another device, use the Mac's `.local` address, not `localhost`.
- **An arm or a camera that is plugged in doesn't show up**: check that *Actual hardware* is chosen in SETUP, then press the round arrow beside the list.
- **`mami-lab serve` says the web UI is not built**: `cd frontend && npm ci && npm run build`.

## Development

```bash
ruff check . && ruff format --check .
cd frontend && npm run typecheck && npm run build
npm run dev                    # Vite dev server on :5173, proxied to a bridge on :8000 (MAMI_BRIDGE to change)
```

Tools:

| Tool | What it does |
|---|---|
| `tools/cad_import.py` | CAD → `rig.yaml`, GLBs, `docs/cad_report.md`. `tools/onshape_export.py` pulls the STEP files from Onshape into `assets/cad/` (not in git). It needs `ONSHAPE_ACCESS_KEY` and `ONSHAPE_SECRET_KEY` in a file `.env`, from <https://dev-portal.onshape.com/keys>; `--all` exports all of our own models. |

Optional: `brew install ffmpeg` lets torchcodec decode videos; otherwise LeRobot falls back to PyAV with a warning.
