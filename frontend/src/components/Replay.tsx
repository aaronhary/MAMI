import { useEffect, useRef, useState } from "react";
import { bridge } from "../lib/bridge";
import type { ReplayData } from "../lib/proto";
import { httpBase, roleLabel, useStore } from "../store";
import { EstopButton } from "./Dock";

/** Shows a recorded episode in place of the live view; so nothing may follow the MAMIs meanwhile. */
export async function openReplay(id: string): Promise<void> {
  try {
    const r = await fetch(`${httpBase()}/api/episodes/${encodeURIComponent(id)}/replay`);
    if (!r.ok) throw new Error(await r.text());
    const data = (await r.json()) as ReplayData;
    bridge.stopEngage();
    useStore.setState({ replay: data, replayT: 0 });
  } catch (e) {
    useStore.getState().pushToast({ title: "REPLAY", body: String(e), kind: "halt", ttl_ms: 6000 });
  }
}

/** Session time (s from the start) of the frame a <video> currently shows. The raw MP4s carry the
 * nominal rate; the true capture times come from the session's timestamp table. */
function sessionTime(v: HTMLVideoElement, t: number[], fps: number): number {
  if (!t.length) return 0;
  const k = Math.min(t.length - 1, Math.max(0, Math.round(v.currentTime * Math.round(fps))));
  return t[k];
}

export function ReplayPanel() {
  const replay = useStore((s) => s.replay);
  const t = useStore((s) => s.replayT);
  const live = useStore((s) => s.state?.estop !== "off" || Object.values(s.state?.arms ?? {}).some((a) => a.torque));
  const [playing, setPlaying] = useState(false);
  const vids = useRef<Record<string, HTMLVideoElement | null>>({});
  const raf = useRef<number | null>(null);

  const roles = replay ? Object.keys(replay.videos) : [];
  const master = roles.includes("pov") ? "pov" : roles[0];
  const fpsOf = (role: string) => replay?.meta?.cameras?.[role]?.fps ?? 30;
  const dur = replay && master ? replay.videos[master].t[replay.videos[master].t.length - 1] ?? 0 : 0;

  useEffect(() => {
    if (!replay || !master) return;
    const tick = () => {
      const v = vids.current[master];
      if (v) {
        const ts = sessionTime(v, replay.videos[master].t, fpsOf(master));
        useStore.setState({ replayT: ts });
        // keep the other cameras on the same session time
        for (const r of roles) {
          if (r === master) continue;
          const o = vids.current[r];
          const tt = replay.videos[r].t;
          if (!o || !tt.length) continue;
          let k = tt.findIndex((x) => x >= ts);
          if (k < 0) k = tt.length - 1;
          const want = k / Math.round(fpsOf(r));
          if (Math.abs(o.currentTime - want) > 0.12) o.currentTime = want;
        }
      }
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [replay, master]);

  if (!replay) return null;
  const qa = replay.qa;
  const quality = qa ? (qa.ok ? "quality ok" : (qa.flags ?? []).join("; ")) : "not checked";
  const seek = (ts: number) => {
    for (const r of roles) {
      const v = vids.current[r];
      const tt = replay.videos[r].t;
      if (!v || !tt.length) continue;
      let k = tt.findIndex((x) => x >= ts);
      if (k < 0) k = tt.length - 1;
      v.currentTime = k / Math.round(fpsOf(r));
    }
  };
  const playPause = () => {
    const next = !playing;
    setPlaying(next);
    for (const r of roles) {
      const v = vids.current[r];
      if (!v) continue;
      if (next) void v.play();
      else v.pause();
    }
  };
  const close = () => {
    for (const r of roles) vids.current[r]?.pause();
    useStore.setState({ replay: null, replayT: 0 });
    setPlaying(false);
  };
  return (
    <div className="replay">
      <header>
        <h2>Replay</h2>
        <span className="what" title={`${replay.id}: ${quality}`}>
          {replay.meta?.task || "no task"} <small>{quality}</small>
        </span>
        {live && <EstopButton small />}
        <button className="comic small primary" onClick={playPause}>
          {playing ? "Pause" : "Play"}
        </button>
        <button className="comic small outline" onClick={close}>
          Close
        </button>
      </header>
      <div className="row" style={{ gap: 12, alignItems: "flex-start" }}>
        {roles.map((r) => (
          <div key={r} style={{ position: "relative", paddingTop: 9 }}>
            <span className="cartouche" style={{ left: -6, top: 0 }}>
              {roleLabel(r)}
            </span>
            <video
              ref={(el) => {
                vids.current[r] = el;
              }}
              src={`${httpBase()}${replay.videos[r].url}`}
              muted
              playsInline
              preload="auto"
              onEnded={() => setPlaying(false)}
            />
          </div>
        ))}
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <span className="tele" style={{ minWidth: 90 }}>
          {t.toFixed(1)} / {dur.toFixed(1)} s
        </span>
        <input
          type="range"
          min={0}
          max={dur || 1}
          step={0.01}
          value={t}
          onChange={(e) => seek(parseFloat(e.target.value))}
          style={{ flex: 1 }}
        />
      </div>
    </div>
  );
}

/** Pose of a MAMI at replay time t (linear position, nearest rotation: display only). */
export function replayPose(r: ReplayData, name: string, t: number): number[] | null {
  const m = r.mamis[name];
  if (!m || !m.t.length) return null;
  let k = m.t.findIndex((x) => x >= t);
  if (k < 0) return t - m.t[m.t.length - 1] < 0.3 ? m.pose[m.pose.length - 1] : null;
  if (k === 0) return m.t[0] - t < 0.3 ? m.pose[0] : null;
  if (m.t[k] - m.t[k - 1] > 0.3) return null;
  const u = (t - m.t[k - 1]) / (m.t[k] - m.t[k - 1]);
  const a = m.pose[k - 1];
  const b = m.pose[k];
  return [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), ...(u < 0.5 ? a : b).slice(3)];
}

/** Joints of an arm at replay time t, as the URDF's. */
export function replayJoints(r: ReplayData, name: string, t: number): Record<string, number> | null {
  const a = r.arms?.[name];
  if (!a || !a.t.length) return null;
  const k = a.t.findIndex((x) => x >= t);
  return a.urdf_q[k < 0 ? a.t.length - 1 : k];
}

export function replayAperture(r: ReplayData, name: string, t: number): number | null {
  const j = r.jaws[name];
  if (!j || !j.t.length) return null;
  let k = j.t.findIndex((x) => x >= t);
  if (k < 0) k = j.t.length - 1;
  return j.aperture[k];
}
