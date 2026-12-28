#!/usr/bin/env python3
"""Pull the MAMI CAD sources from Onshape into assets/cad/.

Offline tool (not part of the bridge). Standard library only.

What it does:
  * Exports the configured part studios / assemblies as STEP (AP242) from a pinned
    document microversion, so a rerun without CAD changes gives identical inputs.
  * Reads the parameters of every `aprilTag` FeatureScript feature (family, ID, size,
    rotation, ...) and writes them to config/cad_tags.yaml.
  * Writes assets/cad/manifest.json: element ids, microversion, sha256 of every file.

Credentials come from .env (ONSHAPE_ACCESS_KEY / ONSHAPE_SECRET_KEY / ONSHAPE_BASE_URL).

Usage:
  python tools/onshape_export.py            # export everything listed in EXPORTS
  python tools/onshape_export.py --tags     # only refresh config/cad_tags.yaml
  python tools/onshape_export.py --arm6     # only the 6-axis arm (7DOF-SO101): assets/cad/so101_6axis/
  python tools/onshape_export.py --all      # our own models as they are now: assets/cad/onshape/ (nothing is built from it)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAD_DIR = ROOT / "assets" / "cad"
CONFIG_DIR = ROOT / "config"

DOCUMENT_ID = "8a256a88b3193e116b343ff9"  # "MAMI.STEP"
WORKSPACE_ID = "831f2b45224fd7373cd0322f"

# file name in assets/cad/  ->  (element type, element id, onshape name for reference)
EXPORTS: dict[str, tuple[str, str, str]] = {
    "mami_parts.step": ("partstudios", "33af43dc1939405209a97fad", "MAMI-parts"),
    "cube_skeleton.step": ("partstudios", "887acdcb5fc259afcc3e40d2", "cube-skeleton"),
    "cube_tile.step": ("partstudios", "d9837dcd296320bbbc7f687f", "cube-side-face"),
    "original_gripper.step": ("assemblies", "8fdd4ec69a06950d3e0c61da", "original-gripper"),
}
# The 6-axis follower (SO-101 with a rotating elbow): assembly with its mates, and one STL per part.
ARM6_ASSEMBLY = ("fef267a1cb0bf5ae031576a3", "7DOF-SO101")
ARM6_DIR = CAD_DIR / "so101_6axis"
ALL_DIR = CAD_DIR / "onshape"
# In the document, but other makers' designs and bought parts: --all leaves them out.
NOT_OURS = {
    "original-gripper",
    "original-gripper-parts",
    "original-SO101",
    "STS3215-servo",
    "USB-cam",
    "JST-connector",
}
# Part studios whose aprilTag features we read.
TAG_ELEMENTS = {
    "MAMI-parts": "33af43dc1939405209a97fad",
    "cube-side-face": "d9837dcd296320bbbc7f687f",
    "cube-skeleton": "887acdcb5fc259afcc3e40d2",
}

ACCEPT = "application/json;charset=UTF-8; qs=0.09"


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


class Onshape:
    def __init__(self) -> None:
        load_env(ROOT / ".env")
        access = os.environ.get("ONSHAPE_ACCESS_KEY", "")
        secret = os.environ.get("ONSHAPE_SECRET_KEY", "")
        if not access or not secret:
            sys.exit("ONSHAPE_ACCESS_KEY / ONSHAPE_SECRET_KEY missing (put them in .env)")
        self.base = os.environ.get("ONSHAPE_BASE_URL", "https://cad.onshape.com").rstrip("/") + "/api/v10"
        self.auth = "Basic " + base64.b64encode(f"{access}:{secret}".encode()).decode()

    def request(self, method: str, path: str, body: dict | None = None, accept: str = ACCEPT) -> bytes:
        url = path if path.startswith("http") else self.base + path
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": self.auth, "Accept": accept}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(8):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503) and attempt < 7:
                    wait = e.headers.get("Retry-After", "")
                    time.sleep(min(float(wait), 120.0) if wait.replace(".", "", 1).isdigit() else 2 ** min(attempt, 6))
                    continue
                raise SystemExit(f"{method} {url} -> HTTP {e.code}: {e.read()[:300]!r}") from e
        raise AssertionError("unreachable")

    def get_json(self, path: str):
        return json.loads(self.request("GET", path))


def current_microversion(api: Onshape) -> str:
    d = api.get_json(f"/documents/d/{DOCUMENT_ID}/w/{WORKSPACE_ID}/currentmicroversion")
    return d["microversion"]


def export_step(api: Onshape, kind: str, element_id: str, microversion: str) -> bytes:
    """Translate one element to STEP via the async translation API, then download it."""
    body = {
        "formatName": "STEP",
        "stepVersionString": "AP242",
        "storeInDocument": False,
        "flattenAssemblies": False,
        "includeExportIds": False,
        "yAxisIsUp": False,
    }
    # Translations only accept w/ or v/, so export from the workspace; main() verifies
    # the microversion did not move during the export.
    t = json.loads(api.request("POST", f"/{kind}/d/{DOCUMENT_ID}/w/{WORKSPACE_ID}/e/{element_id}/translations", body))
    tid = t["id"]
    for _ in range(240):
        status = api.get_json(f"/translations/{tid}")
        state = status["requestState"]
        if state == "DONE":
            file_id = status["resultExternalDataIds"][0]
            return api.request(
                "GET", f"/documents/d/{DOCUMENT_ID}/externaldata/{file_id}", accept="application/octet-stream"
            )
        if state == "FAILED":
            raise SystemExit(f"translation of {element_id} failed: {status.get('failureReason')}")
        time.sleep(1.0)
    raise SystemExit(f"translation of {element_id} timed out")


def _param_value(p: dict):
    if "expression" in p:
        return p["expression"]
    if "value" in p:
        return p["value"]
    if "queries" in p:
        return f"<{len(p['queries'])} queries>"
    return None


def read_tag_features(api: Onshape, microversion: str) -> list[dict]:
    tags: list[dict] = []
    for studio, eid in TAG_ELEMENTS.items():
        d = api.get_json(f"/partstudios/d/{DOCUMENT_ID}/m/{microversion}/e/{eid}/features")
        for f in d.get("features", []):
            if f.get("featureType") != "aprilTag":
                continue
            params = {p["parameterId"]: _param_value(p) for p in f.get("parameters", [])}
            tags.append(
                {
                    "part_studio": studio,
                    "feature_id": f.get("featureId"),
                    "suppressed": bool(f.get("suppressed")),
                    "family": str(params.get("family", "")).lower(),
                    "tag_id": params.get("tagId"),
                    "size_overall": params.get("size"),
                    "rotation": params.get("rotation"),
                    "inlay": params.get("inlay"),
                    "depth": params.get("depth"),
                    "outer_boundary": params.get("outerBoundary"),
                }
            )
    return tags


def write_tags_yaml(tags: list[dict], microversion: str) -> Path:
    out = CONFIG_DIR / "cad_tags.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# GENERATED by tools/onshape_export.py from the aprilTag FeatureScript parameters.",
        "# Do not edit: change the CAD and rerun.",
        "# size_overall = full tag incl. white border (8 cells for tag16h5, 10 for tag36h11);",
        "# the detector edge (black border) is size_overall * (n_cells - 2) / n_cells.",
        f"source: {{document: {DOCUMENT_ID}, microversion: {microversion}}}",
        "tags:",
    ]
    for t in tags:
        lines.append("  - " + json.dumps(t, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n")
    return out


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def part_file(name: str) -> str:
    """'Upper_arm_SO101 v9:1__Body1 <1>' -> 'upper_arm_so101.stl' (one file per part, not per instance)."""
    base = name.split(" <")[0].split(" v")[0].split("__")[0].split(":")[0]
    return "".join(c if c.isalnum() else "_" for c in base.lower()).strip("_") + ".stl"


def export_arm6(api: Onshape, mv: str) -> None:
    """assets/cad/so101_6axis/: assembly.json (instances, occurrence poses, mates) and the parts as STL, in millimetres,
    each in its own part studio's coordinates. tools/build_follower_urdf_6axis.py builds the URDF from them."""
    eid, label = ARM6_ASSEMBLY
    asm = api.get_json(
        f"/assemblies/d/{DOCUMENT_ID}/m/{mv}/e/{eid}?includeMateFeatures=true&includeMateConnectors=true"
        "&includeNonSolids=false"
    )
    ARM6_DIR.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for inst in asm["rootAssembly"]["instances"]:
        fn = part_file(inst["name"])
        inst["file"] = fn
        if fn in files:
            continue
        print(f"exporting {inst['name'][:40]:40s} -> assets/cad/so101_6axis/{fn} ...", flush=True)
        data = api.request(
            "GET",
            f"/partstudios/d/{DOCUMENT_ID}/m/{mv}/e/{inst['elementId']}/stl?partIds={inst['partId']}"
            "&mode=binary&grouping=true&units=millimeter&angleTolerance=0.15&chordTolerance=0.05",
            accept="application/octet-stream",
        )
        (ARM6_DIR / fn).write_bytes(data)
        files[fn] = {"element": inst["elementId"], "part": inst["partId"], "sha256": sha256(data), "bytes": len(data)}
    (ARM6_DIR / "assembly.json").write_text(json.dumps(asm, indent=1) + "\n")
    manifest = {
        "document": DOCUMENT_ID,
        "microversion": mv,
        "assembly": {"element": eid, "name": label},
        "files": files,
    }
    (ARM6_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(files)} parts and assembly.json to {ARM6_DIR.relative_to(ROOT)}")


def export_all(api: Onshape, mv: str) -> None:
    """assets/cad/onshape/: our own part studios and assemblies as STEP and every feature studio's source. NOT_OURS and
    imported files stay in the document."""
    ALL_DIR.mkdir(parents=True, exist_ok=True)
    where = f"d/{DOCUMENT_ID}/w/{WORKSPACE_ID}"

    def one(e: dict) -> tuple[str, dict] | None:
        kind, eid, label = e["elementType"], e["id"], e["name"]
        base = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        if label in NOT_OURS:
            return None
        if kind in ("PARTSTUDIO", "ASSEMBLY"):
            fn = base + ".step"
            data = export_step(api, "partstudios" if kind == "PARTSTUDIO" else "assemblies", eid, mv)
        elif kind == "FEATURESTUDIO":
            fn = base + ".fs"
            data = api.get_json(f"/featurestudios/{where}/e/{eid}")["contents"].encode()
        else:
            return None
        (ALL_DIR / fn).write_bytes(data)
        print(f"  {len(data) / 1e6:6.1f} MB  assets/cad/onshape/{fn}", flush=True)
        return fn, {
            "element": eid,
            "type": kind.lower(),
            "onshape_name": label,
            "sha256": sha256(data),
            "bytes": len(data),
        }

    with ThreadPoolExecutor(3) as pool:
        files = dict(sorted(f for f in pool.map(one, api.get_json(f"/documents/{where}/elements")) if f))
    if current_microversion(api) != mv:
        raise SystemExit("the Onshape document changed during the export; rerun")
    manifest = {"document": DOCUMENT_ID, "workspace": WORKSPACE_ID, "microversion": mv, "files": files}
    (ALL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(files)} files to {ALL_DIR.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", action="store_true", help="only refresh config/cad_tags.yaml")
    ap.add_argument("--arm6", action="store_true", help="only the 6-axis arm: assets/cad/so101_6axis/")
    ap.add_argument("--all", action="store_true", help="our own models as they are now: assets/cad/onshape/")
    args = ap.parse_args()

    api = Onshape()
    mv = current_microversion(api)
    print(f"document {DOCUMENT_ID} @ microversion {mv}")
    if args.all:
        export_all(api, mv)
        return
    if args.arm6:
        export_arm6(api, mv)
        if current_microversion(api) != mv:
            raise SystemExit("the Onshape document changed during the export; rerun")
        return

    tags = read_tag_features(api, mv)
    path = write_tags_yaml(tags, mv)
    print(f"wrote {path.relative_to(ROOT)} ({len(tags)} tag features)")
    if args.tags:
        return

    CAD_DIR.mkdir(exist_ok=True)
    manifest_path = CAD_DIR / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}
    manifest = {"document": DOCUMENT_ID, "workspace": WORKSPACE_ID, "microversion": mv, "files": {}}
    for name, (kind, eid, label) in EXPORTS.items():
        print(f"exporting {label:20s} -> assets/cad/{name} ...", flush=True)
        data = export_step(api, kind, eid, mv)
        (CAD_DIR / name).write_bytes(data)
        digest = sha256(data)
        prev = old.get("files", {}).get(name, {}).get("sha256")
        change = "new" if prev is None else ("unchanged" if prev == digest else "CHANGED")
        manifest["files"][name] = {
            "element": eid,
            "kind": kind,
            "onshape_name": label,
            "sha256": digest,
            "bytes": len(data),
        }
        print(f"   {len(data) / 1024:8.1f} KiB  sha256 {digest[:12]}  {change}")
    if current_microversion(api) != mv:
        raise SystemExit("the Onshape document changed during the export; rerun")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
