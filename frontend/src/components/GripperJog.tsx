import { useEffect, useState } from "react";
import { bridge } from "../lib/bridge";
import type { GripState } from "../lib/proto";
import { Pip } from "./Hud";

type Dir = -1 | 1;
const BUTTONS: { dir: Dir; fast: boolean; label: string; speed: string; arrows: string }[] = [
  { dir: -1, fast: true, label: "Close", speed: "fast", arrows: "\u25b6\u25b6\u25c0\u25c0" },
  { dir: -1, fast: false, label: "Close", speed: "slow", arrows: "\u25b6\u25c0" },
  { dir: 1, fast: false, label: "Open", speed: "slow", arrows: "\u25c0\u25b6" },
  { dir: 1, fast: true, label: "Open", speed: "fast", arrows: "\u25c0\u25c0\u25b6\u25b6" },
];

/** Buttons that move the gripper with its own motor while they are held, and mark where it is closed and open. */
export function GripperJog({ grip }: { grip: GripState }) {
  const [held, setHeld] = useState<string | null>(null);
  const stop = () => {
    bridge.stopJog();
    setHeld(null);
  };
  useEffect(() => {
    window.addEventListener("blur", stop);
    document.addEventListener("visibilitychange", stop);
    return () => {
      window.removeEventListener("blur", stop);
      document.removeEventListener("visibilitychange", stop);
      bridge.stopJog();
    };
  }, []);
  const start = (dir: Dir, fast: boolean) => {
    setHeld(`${dir}${fast}`);
    bridge.startJog(dir, fast);
  };
  // closed on the left, open on the right; at least a third of a turn wide, so that the first moves are not blown up
  const mid = (grip.lo + grip.hi) / 2;
  const half = Math.max(700, ((grip.hi - grip.lo) / 2) * 1.08);
  const pct = (v: number) => {
    const u = 50 + (50 * (v - mid)) / half;
    return `${grip.swapped ? 100 - u : u}%`;
  };
  const both = grip.closed != null && grip.open != null;
  const [a, b] = both ? [pct(grip.closed!), pct(grip.open!)].map(parseFloat).sort((x, y) => x - y) : [0, 0];
  const mark = (end: "closed" | "open", label: string) => (
    <button className={`cal${grip[end] != null ? " done" : ""}`} disabled={grip.moving !== 0 || grip.now == null} title={`The gripper is ${end} where it is now`} onClick={() => void bridge.act("cal.mark", { end })}>
      <Pip kind={grip[end] != null ? "ok" : "off"} /> {label}
    </button>
  );
  return (
    <div className="gripjog">
      <div className="jogrow">
        {BUTTONS.map(({ dir, fast, label, speed, arrows }) => (
          <button
            key={arrows}
            className={`comic${fast ? "" : " outline"}${held === `${dir}${fast}` ? " pressed" : ""}`}
            title="Moves while you hold it"
            aria-label={`${label} ${speed}, hold`}
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.currentTarget.setPointerCapture(e.pointerId);
              start(dir, fast);
            }}
            onPointerUp={stop}
            onPointerCancel={stop}
            onLostPointerCapture={stop}
            onContextMenu={(e) => e.preventDefault()}
            onKeyDown={(e) => {
              if ((e.key === " " || e.key === "Enter") && !e.repeat) start(dir, fast);
              if (e.key === " " || e.key === "Enter") e.preventDefault();
            }}
            onKeyUp={stop}
            onBlur={() => held === `${dir}${fast}` && stop()} // not when the next button takes the focus over
          >
            <i aria-hidden>{arrows}</i>
            {label}
            <small>{speed}</small>
          </button>
        ))}
      </div>
      <div className={`jb${grip.done ? " done" : ""}`}>
        <span>{grip.stopped ? "At its stop" : "Gripper"}</span>
        <div className="track">
          {both && <i style={{ left: `${a}%`, width: `${b - a}%` }} />}
          {grip.closed != null && !both && <i style={{ left: pct(grip.closed), width: 3 }} />}
          {grip.open != null && !both && <i style={{ left: pct(grip.open), width: 3 }} />}
          {grip.now != null && <b style={{ left: pct(grip.now) }} />}
        </div>
        <em>{grip.travel_deg != null ? `${grip.travel_deg}°` : ""}</em>
        <Pip kind={grip.done ? "ok" : "off"} />
      </div>
      <div className="jogrow marks">
        {mark("closed", "Closed here")}
        {mark("open", "Open here")}
        <button className="cal" title="It opens when you press Close? This turns the buttons round." onClick={() => void bridge.act("cal.swap")}>
          Swap direction
        </button>
      </div>
    </div>
  );
}
