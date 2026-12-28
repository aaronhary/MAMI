"""Hardware settings (servo gains, acceleration, correction), the results of the hardware tests and of the joint play
measurements, and where a tag cube sits on an arm when it is the end effector: config/hardware.yaml, written by the app
(Settings > Hardware). Missing or unreadable: the defaults."""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from mami_lab.config import paths
from mami_lab.robots.safety import MotionParams

KEYS = ("servo_p", "servo_d", "servo_i", "servo_accel", "servo_correct", "servo_ki", "servo_dynamic")
MAX_TESTS = 30
MAX_PLAY = 30
RANGES = {"servo_p": (1, 254), "servo_d": (0, 254), "servo_i": (0, 254), "servo_accel": (1, 254)}


def defaults() -> dict:
    m = MotionParams()
    return {k: getattr(m, k) for k in KEYS}


def _path(path: Path | None) -> Path:
    return path or paths.config_dir() / "hardware.yaml"


def load(path: Path | None = None) -> tuple[dict, list[dict]]:
    """(settings, tests): settings complete (defaults for anything missing), tests oldest first."""
    d = defaults()
    try:
        raw = yaml.safe_load(_path(path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return d, []
    s = raw.get("settings") or {}
    for k in KEYS:
        if k in s:
            try:
                d[k] = type(d[k])(s[k])
            except (TypeError, ValueError):
                pass
    tests = [t for t in (raw.get("tests") or []) if isinstance(t, dict) and "result" in t]
    return d, tests[-MAX_TESTS:]


def load_play(path: Path | None = None) -> tuple[list[dict], dict[str, dict]]:
    """(joint play measurements oldest first, cube mounts by arm: {cube, T_tcp_cube (4x4), ...})."""
    try:
        raw = yaml.safe_load(_path(path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return [], {}
    play = [m for m in (raw.get("play") or []) if isinstance(m, dict) and "results" in m]
    mounts = {
        str(a): m
        for a, m in (raw.get("cube_mounts") or {}).items()
        if isinstance(m, dict) and m.get("cube") and len(m.get("T_tcp_cube") or []) == 4
    }
    return play[-MAX_PLAY:], mounts


def save(
    settings: dict,
    tests: list[dict],
    path: Path | None = None,
    play: list[dict] | None = None,
    mounts: dict[str, dict] | None = None,
) -> None:
    """play / mounts None: kept as they are in the file."""
    if play is None or mounts is None:
        old_play, old_mounts = load_play(path)
        play = old_play if play is None else play
        mounts = old_mounts if mounts is None else mounts
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"settings": {k: settings[k] for k in KEYS}, "tests": tests[-MAX_TESTS:], "play": play[-MAX_PLAY:]}
    if mounts:
        body["cube_mounts"] = mounts
    p.write_text(
        "# Written by MAMI Lab (Settings > Hardware): servo settings, hardware test and joint play results, cube mounts.\n"
        + yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=140)
    )


def test_entry(arm: str, settings: dict, result: dict, duration_s: float) -> dict:
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "arm": arm,
        "settings": {k: settings[k] for k in KEYS},
        "result": result,
        "duration_s": round(duration_s, 1),
    }
