import { useEffect, useRef, useState } from "react";
import { bridge } from "../lib/bridge";
import type { HealthCheck } from "../lib/proto";
import { httpBase, useStore } from "../store";

interface Line {
  cls: "hdr" | "ln" | "halt" | "fix";
  text: string;
}

const LEADER = 26;
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, reduced() ? 0 : ms));

function lead(label: string): string {
  const s = label.toUpperCase();
  return s.length >= LEADER ? s.slice(0, LEADER - 1) + " " : s + " " + ".".repeat(Math.max(1, LEADER - s.length - 1));
}

/** BIOS-style startup log that runs the bridge's real health checks (GET /api/health). */
export function Boot() {
  const booted = useStore((s) => s.booted);
  const [lines, setLines] = useState<Line[]>([]);
  const [waiting, setWaiting] = useState<"none" | "bridge" | "continue">("none");
  const [url, setUrl] = useState(useStore.getState().settings.bridgeUrl);
  const [hidden, setHidden] = useState(false);
  const run = useRef(0);

  const add = (l: Line) => setLines((xs) => [...xs, l]);

  const start = async () => {
    const my = ++run.current;
    setLines([{ cls: "hdr", text: `MAMI LAB · MOST ACCESSIBLE MACHINE INTERFACE · UI 0.1.0` }]);
    setWaiting("none");
    await sleep(120);
    add({ cls: "ln", text: `${lead("bridge")} ${httpBase().replace(/^https?:\/\//, "")}` });
    let checks: HealthCheck[] | null = null;
    let version = "";
    let mock = false;
    for (let attempt = 0; attempt < 2 && !checks; attempt++) {
      try {
        const ctl = new AbortController();
        const to = setTimeout(() => ctl.abort(), 8000);
        const r = await fetch(`${httpBase()}/api/health`, { signal: ctl.signal });
        clearTimeout(to);
        const j = await r.json();
        checks = j.checks;
        version = j.version;
        mock = j.mock;
      } catch {
        await sleep(600);
      }
    }
    if (my !== run.current) return;
    if (!checks) {
      add({ cls: "halt", text: `${lead("bridge reachable")} HALT` });
      add({ cls: "fix", text: `  start it on the Mac:  mami-lab serve   (or: mami-lab serve --mock)\n  or set the bridge URL below. Retrying…` });
      setWaiting("bridge");
      return;
    }
    const n = checks.length;
    let halts = 0;
    for (let i = 0; i < n; i++) {
      const c = checks[i];
      await sleep(70);
      if (my !== run.current) return;
      const counter = `[${i + 1}/${n}]`;
      const status = c.ok ? "OK" : c.warn ? "WARN" : "HALT";
      const detail = c.name === "bridge" ? `mami-lab ${version}${mock ? " (mock)" : ""}` : c.detail;
      if (c.ok || c.warn) add({ cls: "ln", text: `${counter.padEnd(8)}${lead(c.name)} ${status}  ${detail}` });
      else {
        halts++;
        add({ cls: "halt", text: `${counter.padEnd(8)}${lead(c.name)} ${status}  ${detail}` });
      }
      if (!c.ok && c.fix) add({ cls: "fix", text: `        → ${c.fix}` });
    }
    await sleep(160);
    if (my !== run.current) return;
    if (halts) {
      add({ cls: "ln", text: `${halts} CHECK${halts > 1 ? "S" : ""} FAILED · PRESS ANY KEY TO CONTINUE` });
      setWaiting("continue");
      return;
    }
    add({ cls: "ln", text: "READY" });
    await sleep(380);
    finish();
  };

  const finish = () => {
    useStore.setState({ booted: true });
    setTimeout(() => setHidden(true), 500);
  };

  useEffect(() => {
    void start();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // retry while the bridge is down
  useEffect(() => {
    if (waiting !== "bridge") return;
    const t = setInterval(() => {
      if (useStore.getState().conn === "open") void start();
    }, 1500);
    const t2 = setTimeout(() => void start(), 5000);
    return () => {
      clearInterval(t);
      clearTimeout(t2);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [waiting]);

  useEffect(() => {
    if (waiting !== "continue") return;
    const go = () => finish();
    window.addEventListener("keydown", go, { once: true });
    window.addEventListener("pointerdown", go, { once: true });
    return () => {
      window.removeEventListener("keydown", go);
      window.removeEventListener("pointerdown", go);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [waiting]);

  if (hidden) return null;
  return (
    <div className={`layer z-boot boot${booted ? " done" : ""}`}>
      <div className="log">
        {lines.map((l, i) => (
          <div key={i} className={`${l.cls}${i === lines.length - 1 && waiting === "none" ? " cursor-block" : ""}`}>
            {l.text}
          </div>
        ))}
        {waiting === "continue" && <div className="ln cursor-block"> </div>}
        {waiting === "bridge" && (
          <div className="actions" onPointerDown={(e) => e.stopPropagation()}>
            <input className="field wide" style={{ width: 320 }} value={url} placeholder="http://<mac>.local:8000" onChange={(e) => setUrl(e.target.value)} />
            <button
              className="comic small primary"
              onClick={() => {
                useStore.getState().setSettings({ bridgeUrl: url.trim() });
                bridge.reconnect();
                void start();
              }}
            >
              CONNECT
            </button>
            <button className="comic small outline" onClick={finish}>
              SKIP
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
