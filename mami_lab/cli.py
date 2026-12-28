"""mami-lab CLI.

mami-lab serve [--mock [--occlusions]] [--mock-arms] [--port 8000] [--https-port 8443] [--host 0.0.0.0]
mami-lab health [--mock]
mami-lab exec "<command>" [--mock]       run one command without the web UI (e.g. "cam list")
mami-lab rig confirm                     mark config/rig.yaml reviewed (after docs/cad_report.md)
"""

from __future__ import annotations

import argparse
import socket
import sys


def _lan_host() -> str:
    host = socket.gethostname()
    return host if host.endswith(".local") else host.split(".")[0] + ".local"


def _serve(app, rt, host: str, port: int, https_port: int) -> None:
    """The bridge on http, and the same app on https for phones (their browsers give the camera only to https)."""
    import asyncio
    import contextlib

    import uvicorn

    from mami_lab.api.tls import ensure_certificate

    common = {
        "log_level": "warning",
        "ws_ping_interval": 10,
        "ws_ping_timeout": 10,
        "ws_per_message_deflate": False,  # nearly all of the traffic is JPEG, which does not get smaller
    }
    web = uvicorn.Server(uvicorn.Config(app, host=host, port=port, **common))
    phone = sock = None
    lan = host not in ("127.0.0.1", "localhost", "::1")
    rt.lan = {"http": f"http://{_lan_host()}:{port}"} if lan else {}
    if https_port and lan:
        try:
            crt, key = ensure_certificate(_lan_host())
            sock = socket.create_server((host, https_port), reuse_port=False)
            cfg = uvicorn.Config(app, lifespan="off", ssl_certfile=str(crt), ssl_keyfile=str(key), **common)
            phone = uvicorn.Server(cfg)
            phone.capture_signals = contextlib.nullcontext  # ctrl-c is handled by the other one, which takes this along
            rt.lan["https"] = f"https://{_lan_host()}:{https_port}"
        except (OSError, RuntimeError) as e:
            rt.log("warn", "phone", f"a phone cannot be used as a camera: no https on port {https_port} ({e})")
            print(f"mami-lab: no https on port {https_port}, so no phone camera: {e}", file=sys.stderr, flush=True)
    print(f"mami-lab: http://localhost:{port}" + (f"  (LAN: {rt.lan['http']})" if lan else ""), flush=True)
    if phone:
        print(f"mami-lab: phone as a camera: open {rt.lan['http']} on it", flush=True)

    async def run() -> None:
        task = asyncio.create_task(phone.serve(sockets=[sock])) if phone else None
        try:
            await web.serve()
        finally:
            if task:
                phone.should_exit = True
                await task

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mami-lab", description="MAMI Lab bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the bridge and serve the web app")
    s.add_argument("--mock", action="store_true", help="start with the demo: synthetic cameras, MAMIs and arms")
    s.add_argument("--mock-arms", action="store_true", help="real cameras, mock arms")
    s.add_argument(
        "--occlusions", action="store_true", help="with --mock: hide a MAMI now and then, to see stale and lost"
    )
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--https-port", type=int, default=8443, help="for a phone as a camera; 0: off")
    s.add_argument(
        "--host", default="0.0.0.0", help="0.0.0.0 = reachable from the LAN (iPhone); 127.0.0.1 = this Mac only"
    )
    h = sub.add_parser("health", help="run the health checks and exit")
    h.add_argument("--mock", action="store_true")
    e = sub.add_parser("exec", help="run one command and exit")
    e.add_argument("line")
    e.add_argument("--mock", action="store_true")
    r = sub.add_parser("rig", help="rig geometry from CAD (config/rig.yaml)")
    r.add_argument("action", choices=["confirm"], help="confirm: mark rig.yaml reviewed (see docs/cad_report.md)")
    a = ap.parse_args(argv)

    if a.cmd == "rig":
        from mami_lab.config.rig import confirm_rig

        print(confirm_rig())
        return 0

    from mami_lab.runtime import Runtime

    if a.cmd == "serve":
        from mami_lab.api.app import create_app

        rt = Runtime(mock=a.mock, mock_arms=a.mock_arms, mock_occlusions=a.occlusions)
        rt.start()
        app = create_app(rt)
        from mami_lab.config import paths

        if not (paths.FRONTEND_DIST / "index.html").exists():
            print(
                "mami-lab: the web UI is not built yet (the API runs without it). Build it once with:\n"
                "  cd frontend && npm ci && npm run build",
                file=sys.stderr,
                flush=True,
            )
        try:
            _serve(app, rt, a.host, a.port, a.https_port)
        finally:
            rt.stop()
        return 0

    rt = Runtime(mock=a.mock)
    if a.cmd == "health":
        rt.start()
        import time

        time.sleep(2.5)
        from mami_lab.commands.builtin import Ctx, R

        print(R.get("health").handler(rt, Ctx())["text"])
        rt.stop()
        return 0
    if a.cmd == "exec":
        from mami_lab.commands.builtin import Ctx, R
        from mami_lab.commands.registry import CommandError

        rt.start()
        try:
            cmd, args = R.parse(a.line)
            res = cmd.handler(rt, Ctx(), **args)
            print(res.get("text") if isinstance(res, dict) and "text" in res else res)
        except CommandError as err:
            print(f"error: {err.msg}", file=sys.stderr)
            return 2
        finally:
            rt.stop()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
