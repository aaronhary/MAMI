"""FastAPI app: /ws (JSON state, logs, events, commands), /video/{role} (binary JPEG), REST, static frontend.

Control token: exactly one client may command motion. Others are view-only; `estop` is accepted from anyone.
If the holder disconnects, the token is freed and every arm holds (engage released).
Video: each client asks for its own profile (width, fps, quality). Encoding happens once per (role, frame, profile)
and slow clients just get the newest frame (frames are dropped, never queued).
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from mami_lab import __version__
from mami_lab.cameras.phone import ID_RE, LENS_RE
from mami_lab.commands.builtin import Ctx, list_sessions, session_dir
from mami_lab.commands.builtin import R as REGISTRY
from mami_lab.commands.registry import CommandError
from mami_lab.config import paths
from mami_lab.core.sync import now_ns
from mami_lab.robots.arm import ALL_JOINTS
from mami_lab.runtime import Runtime

STATE_HZ = 30.0
MAX_PHONE_JPEG = 4_000_000  # bytes
_ids = itertools.count(1)


@dataclass
class Client:
    id: str
    ws: WebSocket
    ua: str = ""
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=400))
    latest_state: str | None = None
    state_event: asyncio.Event = field(default_factory=asyncio.Event)


class Hub:
    """Connected clients and the control token."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self.clients: dict[str, Client] = {}
        self.holder: str | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.requests: set[str] = set()

    def token_info(self, cid: str) -> dict:
        return {"holder": self.holder, "you": self.holder == cid, "requests": sorted(self.requests)}

    def has_token(self, cid: str) -> bool:
        return self.holder == cid

    def send(self, client: Client, msg: dict) -> None:
        try:
            client.queue.put_nowait(json.dumps(msg, default=_json_default))
        except asyncio.QueueFull:
            pass

    def broadcast(self, msg: dict) -> None:
        data = json.dumps(msg, default=_json_default)
        for c in list(self.clients.values()):
            try:
                c.queue.put_nowait(data)
            except asyncio.QueueFull:
                pass

    def from_thread(self, msg: dict) -> None:
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.broadcast, msg)

    def take(self, cid: str, force: bool = False) -> None:
        if self.holder in (None, cid) or self.holder not in self.clients or force:
            prev = self.holder
            self.holder = cid
            self.requests.discard(cid)
            self.rt.log(
                "info", "token", f"control token -> {cid}" + (f" (from {prev})" if prev and prev != cid else "")
            )
            self.broadcast({"type": "event", "name": "token.changed", "data": {"holder": cid}})
        else:
            self.requests.add(cid)
            self.broadcast({"type": "event", "name": "token.request", "data": {"from": cid, "holder": self.holder}})
            raise CommandError("token_busy", f"token held by {self.holder}; request sent")

    def release(self, cid: str) -> None:
        if self.holder == cid:
            self.holder = None
            self.rt.control.submit(lambda loop: loop.release())
            self.rt.log("info", "token", f"control token released by {cid}")
            self.broadcast({"type": "event", "name": "token.changed", "data": {"holder": None}})

    def grant(self, cid: str, to: str) -> None:
        if self.holder != cid:
            raise CommandError("no_token", "only the holder can hand over the token")
        if to not in self.clients:
            raise CommandError("bad_arg", f"no client {to}")
        self.rt.control.submit(lambda loop: loop.release())
        self.holder = to
        self.requests.discard(to)
        self.rt.log("info", "token", f"control token handed {cid} -> {to}")
        self.broadcast({"type": "event", "name": "token.changed", "data": {"holder": to}})

    def disconnected(self, cid: str) -> None:
        self.clients.pop(cid, None)
        self.requests.discard(cid)
        if self.holder == cid:
            self.holder = None
            self.rt.control.submit(lambda loop: loop.release())
            self.rt.log("warn", "token", f"token holder {cid} disconnected: token freed, arms hold")
            self.broadcast({"type": "event", "name": "token.changed", "data": {"holder": None}})


class VideoHub:
    """JPEG cache keyed by (role, frame, width, quality)."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self._cache: dict[tuple, bytes] = {}
        self._lock = threading.Lock()

    def jpeg(self, role: str, w: int, q: int) -> tuple[int, int, bytes, int, int] | None:
        src = self.rt.cameras.get(role)
        if src is None:
            return None
        item = src.latest.get()
        if item is None:
            return None
        fr = item.value
        key = (role, fr.seq, fr.t_cap_ns, w, q)  # the time too: after a change of camera the numbers start again
        with self._lock:
            hit = self._cache.get(key)
        img = fr.image
        h0, w0 = img.shape[:2]
        ww = min(w, w0)
        hh = int(round(h0 * ww / w0))
        if hit is None:
            small = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA) if ww != w0 else img
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
            if not ok:
                return None
            hit = buf.tobytes()
            with self._lock:
                self._cache[key] = hit
                if len(self._cache) > 64:
                    for k in list(self._cache)[:32]:
                        self._cache.pop(k, None)
        return fr.seq, fr.t_cap_ns, hit, ww, hh


def create_app(rt: Runtime, serve_frontend: bool = True) -> FastAPI:
    hub = Hub(rt)
    vhub = VideoHub(rt)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        rt.listeners.append(hub.from_thread)
        task = asyncio.create_task(_broadcaster())
        health_task = asyncio.create_task(asyncio.to_thread(rt.health))
        yield
        task.cancel()
        health_task.cancel()

    app = FastAPI(title="mami-lab bridge", version=__version__, lifespan=lifespan)
    app.state.rt, app.state.hub = rt, hub
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    async def _broadcaster():
        period = 1.0 / STATE_HZ
        seq = 0
        while True:
            t0 = time.perf_counter()
            if hub.clients and not rt.switching:
                try:
                    st = await asyncio.to_thread(rt.state)
                    seq += 1
                    st["seq"] = seq
                    for c in list(hub.clients.values()):
                        st["token"] = hub.token_info(c.id)
                        c.latest_state = json.dumps(st, default=_json_default)
                        c.state_event.set()
                except Exception as e:  # noqa: BLE001
                    rt.log("error", "api", f"state snapshot failed: {e}")
            await asyncio.sleep(max(0.0, period - (time.perf_counter() - t0)))

    async def run_cmd(client_id: str, cmd_name: str | None, args: dict | None, line: str | None) -> dict:
        if line is not None:
            stripped = line.strip()
            if stripped.startswith("token"):
                return token_cmd(client_id, stripped.split()[1:])
            cmd, bound = REGISTRY.parse(stripped)
        else:
            if cmd_name and cmd_name.startswith("token."):
                return token_cmd(client_id, [cmd_name.split(".", 1)[1], *((args or {}).values())])
            cmd = REGISTRY.get(cmd_name or "")
            bound = cmd.bind(args or {})
        if rt.switching:
            raise CommandError("busy", "one moment: switching between demo and hardware")
        if cmd.needs_token and not hub.has_token(client_id):
            raise CommandError("no_token", f"`{' '.join(cmd.words)}` needs the control token (token take)")
        echo = cmd.to_text(bound)
        rt.log("info", "cmd", echo, echo=echo, client=client_id)
        ctx = Ctx(client=client_id, has_token=hub.has_token(client_id))
        result = await asyncio.to_thread(cmd.handler, rt, ctx, **bound)
        if isinstance(result, dict) and result.get("text") and result["text"] != echo:
            rt.log("info", cmd.words[0], result["text"], client=client_id)
        return {"echo": echo, **(result or {})}

    def token_cmd(cid: str, args: list) -> dict:
        action = (args[0] if args else "status").lower()
        if action == "take":
            hub.take(cid, force=len(args) > 1 and args[1] == "force")
        elif action == "release":
            hub.release(cid)
        elif action == "grant":
            if len(args) < 2:
                raise CommandError("missing_arg", "usage: token grant <client>")
            hub.grant(cid, args[1])
        elif action != "status":
            raise CommandError("bad_arg", "usage: token take|release|grant <client>|status")
        info = hub.token_info(cid)
        return {
            "echo": f"token {action}",
            "text": f"token: {info['holder'] or 'free'}" + (" (you)" if info["you"] else ""),
            "token": info,
        }

    # ------------------------------------------------------------------ websocket: state + commands
    @app.websocket("/ws")
    async def ws_main(ws: WebSocket):
        await ws.accept()
        cid = f"c{next(_ids)}"
        client = Client(cid, ws, ws.headers.get("user-agent", ""))
        hub.clients[cid] = client
        hello = {
            "type": "hello",
            "server": "mami-lab",
            "version": __version__,
            "client_id": cid,
            "mock": rt.mock,
            "commands": REGISTRY.describe()
            + [
                {
                    "name": "token",
                    "usage": "token take|release|grant <client>|status",
                    "help": "control token",
                    "args": [],
                    "needs_token": False,
                }
            ],
            "token": hub.token_info(cid),
            "logs": list(rt.logs)[-80:],
        }
        await ws.send_text(json.dumps(hello, default=_json_default))
        # first client gets the token automatically when nobody holds it
        if hub.holder is None:
            with contextlib.suppress(CommandError):
                hub.take(cid)

        async def sender():
            while True:
                get_q = asyncio.create_task(client.queue.get())
                get_s = asyncio.create_task(client.state_event.wait())
                done, pending = await asyncio.wait({get_q, get_s}, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                if get_q in done:
                    await ws.send_text(get_q.result())
                if get_s in done:
                    client.state_event.clear()
                    if client.latest_state:
                        await ws.send_text(client.latest_state)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                typ = msg.get("type")
                if typ == "cmd":
                    mid = msg.get("id")
                    try:
                        if msg.get("cmd") == "exec":
                            res = await run_cmd(cid, None, None, (msg.get("args") or {}).get("line", ""))
                        else:
                            res = await run_cmd(cid, msg.get("cmd"), msg.get("args"), None)
                        hub.send(client, {"type": "ack", "id": mid, "result": res})
                    except CommandError as e:
                        hub.send(client, {"type": "err", "id": mid, "code": e.code, "msg": e.msg})
                        rt.log("warn", "cmd", e.msg, client=cid)
                    except Exception as e:  # noqa: BLE001
                        hub.send(client, {"type": "err", "id": mid, "code": "error", "msg": f"{type(e).__name__}: {e}"})
                        rt.log("error", "cmd", f"{type(e).__name__}: {e}", client=cid)
                elif typ == "engage":
                    if not hub.has_token(cid):
                        hub.send(
                            client,
                            {"type": "err", "id": None, "code": "no_token", "msg": "engage needs the control token"},
                        )
                        continue
                    if msg.get("hold", True):
                        fut = rt.control.submit(lambda loop: loop.engage())
                        fut.add_done_callback(lambda f, c=client: _engage_err(hub, c, f))
                    else:
                        rt.control.submit(lambda loop: loop.release())
                elif typ == "jog":  # a held button of the gripper calibration, repeated while it is held
                    jog = getattr(rt.wizard, "jog", None)
                    if jog is not None and hub.has_token(cid):
                        jog.press(int(msg.get("dir") or 0), bool(msg.get("fast")))
                elif typ == "complete":
                    hub.send(
                        client,
                        {"type": "complete", "id": msg.get("id"), "items": REGISTRY.complete(msg.get("prefix", ""))},
                    )
                elif typ == "ping":
                    hub.send(client, {"type": "pong", "t": msg.get("t")})
                elif typ == "ui_error":  # an error of the page: kept with the bridge's log
                    rt.log("error", "ui", str(msg.get("msg", ""))[:4000], client=cid)
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            hub.disconnected(cid)

    # ------------------------------------------------------------------ websocket: video
    @app.websocket("/video/{role}")
    async def ws_video(ws: WebSocket, role: str):
        await ws.accept()
        prof = {"w": 640, "fps": 30.0, "q": 70}
        try:
            first = await asyncio.wait_for(ws.receive_text(), timeout=5.0)
            prof.update({k: v for k, v in json.loads(first).items() if k in prof})
        except (TimeoutError, json.JSONDecodeError):
            pass
        w = int(np.clip(prof["w"], 64, 1920))
        fps = float(np.clip(prof["fps"], 1, 30))
        q = int(np.clip(prof["q"], 20, 95))

        async def reader():  # profile changes while streaming
            nonlocal w, fps, q
            while True:
                txt = await ws.receive_text()
                with contextlib.suppress(json.JSONDecodeError):
                    p = json.loads(txt)
                    w = int(np.clip(p.get("w", w), 64, 1920))
                    fps = float(np.clip(p.get("fps", fps), 1, 30))
                    q = int(np.clip(p.get("q", q), 20, 95))

        rtask = asyncio.create_task(reader())
        last = -1
        try:
            while True:
                t0 = time.perf_counter()
                out = await asyncio.to_thread(vhub.jpeg, role, w, q)
                if out is not None and out[0] != last:
                    seq, t_cap, jpg, ww, hh = out
                    last = seq
                    await ws.send_bytes(struct.pack("<QIHH", t_cap, seq & 0xFFFFFFFF, ww, hh) + jpg)
                if rtask.done():
                    break
                await asyncio.sleep(max(0.0, 1.0 / fps - (time.perf_counter() - t0)))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            rtask.cancel()

    # ------------------------------------------------------------------ a phone as a camera
    # Plain requests, no websocket: Safari on iOS may refuse a websocket to a server with a self-made certificate,
    # even after the user accepted it for the page.
    @app.get("/api/phone")
    async def api_phone():
        """Where the phone page has to be opened to get the camera, and this computer's clock (capture times)."""
        return {"https": rt.lan.get("https"), "t_ms": now_ns() / 1e6}

    @app.get("/api/phone/qr.png")
    async def api_phone_qr():
        """The address to open on a phone, to be scanned from the screen. 1 px per module: scale with nearest."""
        if "http" not in rt.lan:
            raise HTTPException(404, "this bridge cannot be reached from other devices")
        ok, buf = cv2.imencode(".png", cv2.QRCodeEncoder.create().encode(rt.lan["http"]))
        return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/phone/frame")
    async def api_phone_frame(
        req: Request, phone: str, lens: str, seq: int, label: str = "", t_ms: float | None = None
    ):
        """One JPEG; the answer is what the phone draws over its own view (Runtime.phone_frame)."""
        if not ID_RE.match(phone) or not LENS_RE.match(lens):
            raise HTTPException(400, "bad phone or lens id")
        jpeg = bytearray()
        async for chunk in req.stream():
            jpeg += chunk
            if len(jpeg) > MAX_PHONE_JPEG:
                raise HTTPException(413, "picture too large")
        if jpeg[:2] != b"\xff\xd8":
            raise HTTPException(400, "not a JPEG")
        t_ns = None if t_ms is None or not np.isfinite(t_ms) else int(t_ms * 1e6)
        label = "".join(c for c in label if c.isprintable())[:40] or lens
        return await asyncio.to_thread(rt.phone_frame, phone, lens, label, seq, bytes(jpeg), t_ns)

    # ------------------------------------------------------------------ REST
    @app.get("/api/health")
    async def api_health():
        checks = await asyncio.to_thread(rt.health)
        return {"version": __version__, "mock": rt.mock, "checks": checks}

    @app.get("/api/config")
    async def api_config():
        return JSONResponse(json.loads(json.dumps(rt.config_summary(), default=_json_default)))

    @app.get("/api/hardware")
    async def api_hardware(scan: bool = False):
        return await asyncio.to_thread(rt.hardware, scan)

    @app.get("/api/state")
    async def api_state():
        return JSONResponse(json.loads(json.dumps(await asyncio.to_thread(rt.state), default=_json_default)))

    @app.get("/api/commands")
    async def api_commands():
        return REGISTRY.describe()

    @app.get("/api/calibration")
    async def api_calibration():
        return {"wizard": None if rt.wizard is None else rt.wizard.status()}

    @app.get("/api/charuco.png")
    async def api_charuco():
        from mami_lab.calibration.intrinsics import BoardSpec

        img = BoardSpec().image(px_per_m=11811.0)  # 300 dpi
        ok, buf = cv2.imencode(".png", img)
        return Response(
            buf.tobytes(),
            media_type="image/png",
            headers={"Content-Disposition": 'inline; filename="charuco_9x6_30mm.png"'},
        )

    @app.get("/api/tags/{family}/{tag_id}.png")
    async def api_tag(family: str, tag_id: int):
        """The black-bordered tag square (no white margin), 1 px per cell: scale with nearest filtering."""
        from mami_lab.perception.tags import FAMILY_CELLS, render_tag

        if family not in FAMILY_CELLS or not 0 <= tag_id < 600:
            raise HTTPException(404, "unknown tag")
        try:
            img, corners = render_tag(family, tag_id, px_per_cell=1)
        except Exception:  # noqa: BLE001 - id out of range for the family
            raise HTTPException(404, "unknown tag") from None
        lo, hi = int(corners[0, 0] + 0.5), int(corners[2, 0] + 0.5)  # corners are pixel edges: hi is exclusive
        ok, buf = cv2.imencode(".png", img[lo:hi, lo:hi])
        return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/episodes")
    async def api_episodes():
        return list_sessions()

    @app.get("/api/episodes/{sid}/replay")
    async def api_replay(sid: str):
        try:
            p = session_dir(sid)
        except CommandError as e:
            raise HTTPException(400, e.msg) from None
        if not (p / "meta.json").exists():
            raise HTTPException(404, "no such session")
        return JSONResponse(await asyncio.to_thread(_replay_data, p, rt))

    @app.get("/api/episodes/{sid}/video/{role}")
    async def api_episode_video(sid: str, role: str):
        try:
            p = session_dir(sid) / f"cam_{role}.mp4"
        except CommandError as e:
            raise HTTPException(400, e.msg) from None
        if not p.exists():
            raise HTTPException(404, "no such video")
        return FileResponse(p, media_type="video/mp4")

    # static assets: URDF + meshes, CAD GLBs; then the built frontend
    app.mount("/assets/urdf", StaticFiles(directory=str(paths.URDF_DIR)), name="urdf")
    models = paths.REPO_ROOT / "frontend" / "public" / "models"
    if models.exists():
        app.mount("/models", StaticFiles(directory=str(models)), name="models")
    if serve_frontend and paths.FRONTEND_DIST.exists():
        app.mount("/", _SpaStatic(directory=str(paths.FRONTEND_DIST), html=True), name="frontend")
    else:

        @app.get("/")
        async def no_frontend():
            return JSONResponse(
                {
                    "server": "mami-lab",
                    "version": __version__,
                    "frontend": "not built: cd frontend && npm install && npm run build",
                }
            )

    return app


def _engage_err(hub: Hub, client: Client, fut) -> None:
    exc = fut.exception()
    if exc is not None and hub.loop is not None:
        hub.loop.call_soon_threadsafe(hub.send, client, {"type": "err", "id": None, "code": "refused", "msg": str(exc)})


class _SpaStatic(StaticFiles):
    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except Exception as e:  # noqa: BLE001 - SPA fallback for client routes
            from starlette.exceptions import HTTPException as SHTTP

            if isinstance(e, SHTTP) and e.status_code == 404:
                return await super().get_response("index.html", scope)
            raise


def _replay_data(p: Path, rt: Runtime) -> dict:
    """Poses, joints (as the URDF's) and frame timestamps of a raw session, times in seconds from the start."""
    import pyarrow.parquet as pq

    meta = json.loads((p / "meta.json").read_text())
    t0 = meta.get("t_start_ns", 0)
    out = {"id": p.name, "meta": meta, "videos": {}, "mamis": {}, "jaws": {}, "arms": {}}
    for ts in sorted(p.glob("cam_*.ts.parquet")):
        role = ts.name[len("cam_") : -len(".ts.parquet")]
        t = pq.read_table(ts).column("t_cap_ns").to_numpy()
        out["videos"][role] = {"url": f"/api/episodes/{p.name}/video/{role}", "t": np.round((t - t0) / 1e9, 4).tolist()}
    if (p / "poses.parquet").exists():
        df = pq.read_table(p / "poses.parquet").to_pandas()
        for name in ("left", "right"):
            m = df[(df["kind"] == "mami") & (df["name"] == name)]
            if len(m):
                cols = (
                    ["fx", "fy", "fz", "fqx", "fqy", "fqz", "fqw"]
                    if "fx" in m
                    else ["x", "y", "z", "qx", "qy", "qz", "qw"]
                )
                out["mamis"][name] = {
                    "t": np.round((m["t_ns"].to_numpy() - t0) / 1e9, 4).tolist(),
                    "pose": np.round(m[cols].to_numpy(float), 5).tolist(),
                }
            j = df[(df["kind"] == "jaw") & (df["name"] == name)]
            if len(j):
                out["jaws"][name] = {
                    "t": np.round((j["t_ns"].to_numpy() - t0) / 1e9, 4).tolist(),
                    "aperture": np.round(j["aperture_f"].to_numpy(float), 5).tolist(),
                }
        for name, ch in rt.control.arms.items():
            a = df[(df["kind"] == "arm") & (df["name"] == name)].iloc[::2]  # 25 Hz is plenty for a replay
            cols = [j for j in ALL_JOINTS if f"q_{j}" in a.columns and a[f"q_{j}"].notna().any()]
            if len(a) and ch.kin is not None and set(ch.kin.joints) <= set(cols):  # recorded with this arm type
                q = a[[f"q_{j}" for j in cols]].to_numpy(float)
                out["arms"][name] = {
                    "t": np.round((a["t_ns"].to_numpy() - t0) / 1e9, 4).tolist(),
                    "urdf_q": [ch.kin.urdf_joints(dict(zip(cols, row, strict=True))) for row in q],
                }
    qa = p / "qa.json"
    out["qa"] = json.loads(qa.read_text()) if qa.exists() else None
    return out


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)
