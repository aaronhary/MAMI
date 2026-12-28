// WebSocket client for the bridge: state + logs + events in, commands out. Reconnects with backoff.
import { httpBase, useStore, wsBase } from "../store";
import type { Config, EventMsg, Hardware, Hello, LogLine, State } from "./proto";
import { followBridge } from "./screens";

export class CmdError extends Error {
  code: string;
  constructor(code: string, msg: string) {
    super(msg);
    this.code = code;
  }
}

type Pending = { resolve: (v: any) => void; reject: (e: any) => void; timer: number };

class Bridge {
  private ws: WebSocket | null = null;
  private nextId = 1;
  private lastTake = 0;
  private watching = false;
  private pending = new Map<string, Pending>();
  private backoff = 500;
  private engageTimer: number | null = null;
  private closedByUs = false;
  private url = "";

  connect(): void {
    if (!this.watching) {
      this.watching = true;
      document.addEventListener("visibilitychange", () => this.takeFree());
      window.addEventListener("error", (e) => this.reportError(`page: ${e.message} at ${e.filename}:${e.lineno}`));
      window.addEventListener("unhandledrejection", (e) => this.reportError(`page: ${String(e.reason?.stack ?? e.reason)}`));
    }
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;
    this.closedByUs = false;
    this.url = `${wsBase()}/ws`;
    useStore.setState({ conn: "connecting" });
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.url);
    } catch (e) {
      useStore.setState({ conn: "closed", connError: String(e) });
      this.retry();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.backoff = 500;
      useStore.setState({ conn: "open", connError: null });
      void this.fetchConfig();
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.stopEngage(false);
      for (const p of this.pending.values()) {
        clearTimeout(p.timer);
        p.reject(new CmdError("disconnected", "bridge connection lost"));
      }
      this.pending.clear();
      useStore.setState({ conn: "closed" });
      if (!this.closedByUs) this.retry();
    };
    ws.onerror = () => useStore.setState({ connError: `cannot reach ${this.url}` });
    ws.onmessage = (ev) => this.onMessage(ev.data);
  }

  reconnect(): void {
    this.closedByUs = true;
    this.ws?.close();
    this.ws = null;
    this.connect();
  }

  private retry(): void {
    const d = this.backoff;
    this.backoff = Math.min(5000, this.backoff * 1.7);
    setTimeout(() => {
      if (!this.ws && !this.closedByUs) this.connect();
    }, d);
  }

  private onMessage(data: string): void {
    let m: any;
    try {
      m = JSON.parse(data);
    } catch {
      return;
    }
    const st = useStore.getState();
    switch (m.type) {
      case "state": {
        const s = m as State;
        const before = { state: st.state, token: st.token };
        useStore.setState(s.token ? { state: s, token: s.token } : { state: s });
        followBridge(before.state, before.token.you);
        this.takeFree();
        break;
      }
      case "hello": {
        const h = m as Hello;
        useStore.setState({ hello: h, token: h.token, state: null }); // a new connection: the screen follows the bridge
        st.pushLog([
          ...h.logs,
          {
            type: "log",
            t: 0,
            level: "info",
            src: "ui",
            msg: `connected to ${h.server} ${h.version}${h.mock ? " (mock)" : ""} as ${h.client_id}`,
            local: true,
          },
        ]);
        break;
      }
      case "log":
        st.pushLog(m as LogLine);
        break;
      case "event":
        st.onEvent(m as EventMsg);
        // whatever stops the arms also switches ENGAGE off: only a new click starts them again. Not a late heartbeat
        // ("deadman"): the arms held for a moment and go on from where they are, as with a held button.
        if (m.name === "control.estop" || (m.name === "control.engage" && !m.data?.on && m.data?.why !== "deadman")) this.unlatch();
        if (m.name === "calib.saved" || m.name === "config.changed") void this.fetchConfig();
        // a new joint calibration; a phone that came as a camera
        if ((m.name === "calib.saved" || m.name === "config.changed") && useStore.getState().hardware) void this.fetchHardware();
        break;
      case "ack":
      case "err":
      case "complete": {
        if (m.id == null) {
          if (m.type === "err") {
            st.pushLog({ type: "log", t: 0, level: "warn", src: m.code, msg: m.msg, local: true });
            this.unlatch(); // a refused heartbeat
          }
          return;
        }
        const p = this.pending.get(String(m.id));
        if (!p) return;
        this.pending.delete(String(m.id));
        clearTimeout(p.timer);
        if (m.type === "err") p.reject(new CmdError(m.code, m.msg));
        else p.resolve(m.type === "complete" ? m.items : m.result);
        break;
      }
      default:
        break;
    }
  }

  /** An error of the page, into the bridge's log (it is also in the browser's console). */
  reportError(msg: string): void {
    console.error(msg);
    this.send({ type: "ui_error", msg: msg.slice(0, 4000) });
  }

  /** Control that nobody holds (the page that had it was closed or reloaded) goes to the page someone looks at.
   * Taking it moves nothing: the arms hold whenever control changes hands. */
  private takeFree(): void {
    const t = useStore.getState().token;
    if (t.holder != null || t.you || document.visibilityState !== "visible" || Date.now() - this.lastTake < 2000) return;
    this.lastTake = Date.now();
    void this.exec("token take").catch(() => undefined);
  }

  private send(obj: object): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(obj));
    return true;
  }

  private request(obj: Record<string, any>, timeoutMs = 60000): Promise<any> {
    const id = String(this.nextId++);
    return new Promise((resolve, reject) => {
      if (!this.send({ ...obj, id })) {
        reject(new CmdError("disconnected", "bridge not connected"));
        return;
      }
      const timer = window.setTimeout(() => {
        this.pending.delete(id);
        reject(new CmdError("timeout", "no answer from the bridge"));
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
    });
  }

  /** Run a terminal command line. The bridge echoes its canonical text to every client's terminal. */
  exec(line: string): Promise<any> {
    return this.request({ type: "cmd", cmd: "exec", args: { line } });
  }

  /** Same as exec, but failures become a warn line in the terminal instead of an exception. */
  async run(line: string): Promise<any> {
    try {
      return await this.exec(line);
    } catch (e) {
      const err = e as CmdError;
      useStore.getState().pushLog({ type: "log", t: 0, level: "warn", src: err.code ?? "error", msg: err.message, local: true });
      if (err.code === "no_token")
        useStore.getState().pushToast({
          title: "VIEW ONLY",
          body: "Another client holds the control token.",
          kind: "warn",
          action: { label: "REQUEST CONTROL", line: "token take" },
          ttl_ms: 6000,
        });
      return null;
    }
  }

  /** A command from a button: structured arguments (no quoting), and a refusal is shown as a toast. */
  async act(cmd: string, args: Record<string, unknown> = {}): Promise<any> {
    try {
      return await this.request({ type: "cmd", cmd, args });
    } catch (e) {
      const err = e as CmdError;
      useStore.getState().pushToast({ title: cmd.replace(".", " "), body: err.message, kind: "warn", ttl_ms: 8000 });
      return null;
    }
  }

  complete(prefix: string): Promise<string[]> {
    return this.request({ type: "complete", prefix }, 3000).catch(() => []);
  }

  // ------------------------------------------------------------------ engage (deadman heartbeat)
  private latched = false; // started by a click and stays on, instead of being held

  /**
   * The ENGAGE button: one click lets the arms follow the MAMIs, the next one lets go. Starting switches to lead
   * mode and turns torque on (which holds the current pose) where needed; a click meanwhile cancels. The page still
   * sends the deadman heartbeat, so a closed tab or a lost connection makes the arms hold.
   */
  async toggleEngage(): Promise<void> {
    const { engageHeld, engageArming, state } = useStore.getState();
    if (engageHeld || engageArming) return this.stopEngage();
    useStore.setState({ engageArming: true });
    const lines = state?.mode === "lead" ? [] : ["mode lead"];
    for (const [n, a] of Object.entries(state?.arms ?? {}))
      if (a.selected !== false && a.connected && !a.torque) lines.push(`arm torque ${n} on`);
    for (const line of lines) {
      const ok = await this.run(line);
      if (!useStore.getState().engageArming) return; // cancelled
      if (!ok) return useStore.setState({ engageArming: false });
    }
    useStore.setState({ engageArming: false });
    this.startEngage();
    this.latched = true;
  }

  /** Let go if the button was clicked on. A held key or button is left to its holder. */
  unlatch(): void {
    if (this.latched || useStore.getState().engageArming) this.stopEngage();
  }

  // ------------------------------------------------------------------ the gripper's motor, during its calibration
  private jogTimer: number | null = null;

  /** Moves as long as it is repeated: a closed tab or a lost connection stops the gripper. dir: -1 closes, 1 opens. */
  startJog(dir: -1 | 1, fast: boolean): void {
    this.stopJog();
    const beat = () => this.send({ type: "jog", dir, fast });
    beat();
    this.jogTimer = window.setInterval(beat, 80);
  }

  stopJog(): void {
    if (this.jogTimer == null) return;
    clearInterval(this.jogTimer);
    this.jogTimer = null;
    this.send({ type: "jog", dir: 0 });
  }

  startEngage(): void {
    if (this.engageTimer != null) return;
    let last = performance.now();
    const beat = () => {
      const now = performance.now();
      if (this.latched && now - last > 1000) return this.unlatch(); // the page was frozen or asleep
      last = now;
      this.send({ type: "engage", hold: true });
    };
    beat();
    this.engageTimer = window.setInterval(beat, 100);
    useStore.setState({ engageHeld: true });
    useStore.getState().pushLog({ type: "log", t: 0, level: "info", src: "cmd", msg: "engage", echo: "engage", local: true });
  }

  stopEngage(sendRelease = true): void {
    this.latched = false;
    if (useStore.getState().engageArming) useStore.setState({ engageArming: false });
    if (this.engageTimer == null) return;
    clearInterval(this.engageTimer);
    this.engageTimer = null;
    useStore.setState({ engageHeld: false });
    if (sendRelease) this.send({ type: "engage", hold: false });
    useStore.getState().pushLog({ type: "log", t: 0, level: "info", src: "cmd", msg: "release", echo: "release", local: true });
  }

  private lastEstop = 0;

  /**
   * E-stop never waits: it is sent even without the token and works from any client. Presses closer than
   * 600 ms count as one: the second stage (torque off, the arms drop) must follow a press whose warning was
   * visible, never a double-tap or a double-click.
   */
  estop(): void {
    const now = performance.now();
    if (now - this.lastEstop < 600) return;
    this.lastEstop = now;
    void this.run("estop");
    this.stopEngage();
  }

  async fetchConfig(): Promise<Config | null> {
    try {
      const r = await fetch(`${httpBase()}/api/config`);
      if (!r.ok) return null;
      const c = (await r.json()) as Config;
      useStore.setState({ config: c });
      return c;
    } catch {
      return null;
    }
  }

  /** Ports, calibrations and cameras to choose from. `scan` looks for cameras plugged in since (takes a moment). */
  async fetchHardware(scan = false): Promise<void> {
    if (scan) useStore.setState({ scanning: true });
    try {
      const r = await fetch(`${httpBase()}/api/hardware${scan ? "?scan=1" : ""}`);
      if (r.ok) useStore.setState({ hardware: (await r.json()) as Hardware });
    } catch {
      /* offline: the nav says so */
    } finally {
      if (scan) useStore.setState({ scanning: false });
    }
  }
}

export const bridge = new Bridge();
