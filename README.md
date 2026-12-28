<div align="center">

# MAMI Lab

MAMI is a handheld gripper that drives [SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arms<br>
and records demonstrations for robot learning. No VR headset, no leader arm: cameras and printed tags.

<a href="assets/img/demo.mp4"><img src="assets/img/demo.webp" alt="A hand moves the MAMI, the robot arm follows" width="100%"></a>

</div>

## What it does

| | |
|---|---|
| **Tele-operate** | One or two arms copy the MAMIs live, position, rotation and gripper. |
| **Record** | Episodes become [LeRobot](https://github.com/huggingface/lerobot) v3 datasets, with the arms or with the MAMIs alone. |
| **5 or 6 axes** | The SO-101 as it comes, or with our rotating elbow. |
| **Any camera** | USB cameras, or a phone in the browser. |

It runs on your Mac and in your network. No cloud needed.

## Installation

You need a Mac with Apple silicon.

**1. Get Python and Node** (with [Homebrew](https://brew.sh), skip what you have):

```bash
brew install --cask miniforge
brew install node
conda init zsh        # then open a new terminal
```

**2. Install MAMI Lab:**

```bash
git clone https://github.com/aaronhary/MAMI.git
cd MAMI
conda create -n mami-lab python=3.12 -y
conda activate mami-lab
tools/setup.sh
```

**3. Start it:**

```bash
mami-lab serve
```

Open **http://localhost:8000** and choose:

- **Demo** to try everything with simulated arms and cameras, or
- **Actual hardware** to be led through the setup of your arms, cameras and cubes.

**Next time**, `conda activate mami-lab` and `mami-lab serve` are enough.

> [!WARNING]
> With real arms, keep a hand near **Esc**: it stops them. A second Esc cuts the motors, and **the arms drop**.

No camera picture? Allow your terminal in **System Settings → Privacy & Security → Camera** and restart it. More help is in the [guide](docs/guide.md).

## Build a MAMI

<div align="center"><img src="assets/img/mami.webp" alt="The MAMI" width="420"></div>

All parts are in one Onshape document: the MAMI, the AprilTag cubes and the 6-axis SO-101.

**[Open the CAD in Onshape](https://cad.onshape.com/documents/8a256a88b3193e116b343ff9/w/831f2b45224fd7373cd0322f/e/fef267a1cb0bf5ae031576a3?renderMode=0&uiState=6b32a1284173ae35bec193e6)**

This repository has no CAD files, only the robot models the app shows. Export what you need from Onshape, always in its latest version: right-click a part or a tab, choose **Export**, then **STL** for printing or **STEP** for CAD.

### Parts for one MAMI

| Qty | Part | Link |
|:---:|---|---|
| 2 | LM6UU linear bearing | [Amazon](https://amzn.eu/d/05Y6PrBa) (pack of 4) |
| 1 | Ball bearing 5 × 10 × 4 mm | [Amazon](https://amzn.eu/d/02awbU1x) (pack of 5) |
| 2 | Carbon fibre rod 6 mm × 125 mm | [Amazon](https://amzn.eu/d/0etPwzDv) (4 × 300 mm, cut to length) |
| 2 | MF106ZZ flanged bearing | [Amazon](https://amzn.eu/d/0geKhI4m) (pack of 4) |
| 13 | M2 × 12 mm screw | |
| 6 | M2 nut | |
| 1 | USB camera module, 32 × 32 mm | [the one the SO-101 project recommends](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module#required-components) |

Plus the printed parts from Onshape.

## What's inside

| Folder | |
|---|---|
| [`assets/`](assets) | the robot models the app needs, pictures |
| [`mami_lab/`](mami_lab) | tracking, control, calibration, recording (Python) |
| [`frontend/`](frontend) | the app (React, three.js) |
| [`docs/`](docs) | [Guide: install, set up, use](docs/guide.md) · [Architecture](docs/architecture.md) · [6-axis kinematics](docs/kinematics_6axis.md) · [Coordinate frames](docs/frames.md) |

## Built on

This work is primarily based on three projects. Thank you!

- **[SO-101](https://github.com/TheRobotStudio/SO-ARM100)** by TheRobotStudio and Hugging Face's [LeRobot](https://github.com/huggingface/lerobot): the robot arm
- **[SO-ARM 102](https://github.com/roboninecom/SO-ARM-102)** by Robonine: the parallel gripper
- **[April Cube 3DP](https://github.com/aaronhary/april-cube-3DP)**: the 3D-printed AprilTag cubes

<div align="center"><sub><b>MAMI</b>: Most Accessible Machine Interface · <a href="LICENSE">Apache-2.0</a>, robot models of others under <a href="assets/urdf/so101_parallel/NOTICE.md">their own licences</a></sub></div>
