"""Where things live.

- Geometry from CAD (rig.yaml, cad_map.yaml) always comes from the repo's config/ (or MAMI_RIG_DIR).
- Calibration state written by wizards (cameras.yaml, cubes.yaml, world.yaml, arms.yaml, intrinsics/, jaw/)
  lives in the calibration dir: config/ by default, MAMI_CONFIG_DIR to override. Mock mode switches it to
  <data>/mock/config so that mock runs never touch the real calibration.
- Recordings live under the data dir (~/mami-lab, MAMI_DATA_DIR to override).
Functions, not constants, so that mock mode can switch directories at startup.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
URDF_DIR = REPO_ROOT / "assets" / "urdf"
MODELS_DIR = REPO_ROOT / "frontend" / "public" / "models"

_state = {
    "rig": Path(os.environ.get("MAMI_RIG_DIR", REPO_ROOT / "config")),
    "config": Path(os.environ.get("MAMI_CONFIG_DIR", REPO_ROOT / "config")),
    "data": Path(os.environ.get("MAMI_DATA_DIR", Path.home() / "mami-lab")),
}
_state["tls"] = _state["data"] / "tls"  # one certificate per Mac: mock mode must not make phones accept another one


def rig_dir() -> Path:
    return _state["rig"]


def config_dir() -> Path:
    return _state["config"]


def data_dir() -> Path:
    return _state["data"]


def sessions_dir() -> Path:
    return _state["data"] / "sessions"


def datasets_dir() -> Path:
    return _state["data"] / "datasets"


def intrinsics_dir() -> Path:
    return _state["config"] / "intrinsics"


def tls_dir() -> Path:
    return _state["tls"]


def set_dirs(config: Path | None = None, data: Path | None = None) -> None:
    if config is not None:
        _state["config"] = Path(config)
    if data is not None:
        _state["data"] = Path(data)


def use_mock_dirs() -> None:
    base = _state["data"] / "mock"
    set_dirs(config=base / "config", data=base)
