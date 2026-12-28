import { useEffect, useMemo, useRef, useState } from "react";
import { VideoStream } from "../lib/video";
import { roleLabel, shownRoles, useStore, type Screen } from "../store";

const ROLE_ORDER = ["pov", "wrist_left", "wrist_right", "robot_left", "robot_right"];

export function sortRoles(roles: string[], order: string[]): string[] {
  const rank = (r: string) => {
    const i = order.indexOf(r);
    if (i >= 0) return i;
    const j = ROLE_ORDER.indexOf(r);
    if (j < 0 && r.startsWith("pov_")) return 100.5; // the other overview cameras right after the main one
    return 100 + (j >= 0 ? j : 50);
  };
  return [...roles].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

/** One live camera: canvas + tag overlay. Each tile opens its own video WS at its own size/fps. */
export function CameraTile(props: {
  role: string;
  big?: boolean;
  bare?: boolean; // only the picture: no name, not clickable
  width: number;
  fps: number;
  quality?: number;
  className?: string;
  onClick?: () => void;
  draggable?: boolean;
  onDragStart?: () => void;
  onDragEnd?: () => void;
  onDropOn?: () => void;
}) {
  const { role, width, fps } = props;
  const canvas = useRef<HTMLCanvasElement>(null);
  const [alive, setAlive] = useState(false);
  const [dropOver, setDropOver] = useState(false);
  const [dragging, setDragging] = useState(false);
  const stream = useRef<VideoStream | null>(null);
  const cam = useStore((s) => s.state?.cams?.[role]);
  const recording = useStore((s) => s.state?.rec?.state === "recording");
  const fpsRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    let lastDraw = 0;
    const s = new VideoStream(role, { w: width, fps, q: props.quality ?? (width > 400 ? 80 : 65) }, (f) => {
      const c = canvas.current;
      if (!c) {
        f.bitmap.close();
        return;
      }
      if (c.width !== f.w || c.height !== f.h) {
        c.width = f.w;
        c.height = f.h;
      }
      const ctx = c.getContext("2d");
      if (ctx) {
        ctx.drawImage(f.bitmap, 0, 0);
        drawOverlay(ctx, role, f.w, f.h);
      }
      f.bitmap.close();
      const now = performance.now();
      if (now - lastDraw > 500) {
        lastDraw = now;
        if (fpsRef.current) fpsRef.current.textContent = `${s.fps.toFixed(0)}`;
      }
      setAlive(true);
    });
    stream.current = s;
    const watchdog = window.setInterval(() => setAlive(performance.now() - s.lastFrameAt < 2000), 1000);
    return () => {
      clearInterval(watchdog);
      s.close();
    };
  }, [role, width, fps, props.quality]);

  const lat = cam?.perc?.lat_ms_p50;
  return (
    <div
      className={`tile ${props.bare ? "bare " : ""}${props.className ?? ""}${dropOver ? " dropover" : ""}${dragging ? " dragging" : ""}`}
      onClick={props.onClick}
      draggable={props.draggable}
      onDragStart={(e) => {
        e.dataTransfer.setData("text/plain", role);
        setDragging(true);
        props.onDragStart?.();
      }}
      onDragEnd={() => {
        setDragging(false);
        props.onDragEnd?.();
      }}
      onDragOver={(e) => {
        if (props.onDropOn) {
          e.preventDefault();
          setDropOver(true);
        }
      }}
      onDragLeave={() => setDropOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDropOver(false);
        props.onDropOn?.();
      }}
      title={props.bare ? undefined : props.big ? "click to shrink" : "click to enlarge, drag to reorder"}
    >
      {!props.bare && <span className="cartouche">{roleLabel(role)}</span>}
      <canvas ref={canvas} width={16} height={9} />
      {!alive && <div className="nofeed">{cam?.error ? cam.error : "no feed"}</div>}
      {recording && <span className="rec" title="recording" />}
      <div className="meta">
        <span ref={fpsRef}>–</span>/{cam?.fps != null ? cam.fps.toFixed(0) : "–"} FPS
        {lat != null && !props.bare ? ` · ${lat.toFixed(0)} MS` : ""}
        {cam?.calibrated === false && !props.bare ? " · UNCAL" : ""}
      </div>
    </div>
  );
}

function drawOverlay(ctx: CanvasRenderingContext2D, role: string, w: number, h: number): void {
  const st = useStore.getState();
  const d = st.state?.dets?.[role];
  if (!d) return;
  const lw = Math.max(1.5, w / 320);
  ctx.lineWidth = lw;
  ctx.strokeStyle = "#ff7a2f";
  ctx.fillStyle = "#ff7a2f";
  ctx.font = `${Math.max(10, Math.round(w / 40))}px ui-monospace, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const t of d.tags) {
    const [id, ...c] = t;
    ctx.beginPath();
    for (let k = 0; k < 4; k++) {
      const x = c[2 * k] * w;
      const y = c[2 * k + 1] * h;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
    const cx = ((c[0] + c[2] + c[4] + c[6]) / 4) * w;
    const cy = ((c[1] + c[3] + c[5] + c[7]) / 4) * h;
    // first corner marked: shows the tag's orientation
    ctx.fillRect(c[0] * w - lw * 1.5, c[1] * h - lw * 1.5, lw * 3, lw * 3);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(8,8,12,0.85)";
    ctx.strokeText(String(id), cx, cy);
    ctx.fillText(String(id), cx, cy);
    ctx.lineWidth = lw;
    ctx.strokeStyle = "#ff7a2f";
  }
}

export function CameraStrip({ screen }: { screen: Screen }) {
  const camRoles = useStore((s) => shownRoles(s.state, screen).join(","));
  const order = useStore((s) => s.settings.camOrder);
  const enlarged = useStore((s) => s.enlarged);
  const setSettings = useStore((s) => s.setSettings);
  const [dragRole, setDragRole] = useState<string | null>(null);
  const roles = useMemo(() => sortRoles(camRoles ? camRoles.split(",") : [], order), [camRoles, order]);

  if (!roles.length) return null;
  const move = (from: string, to: string) => {
    if (from === to) return;
    const cur = roles.filter((r) => r !== from);
    cur.splice(cur.indexOf(to), 0, from);
    setSettings({ camOrder: cur });
  };
  return (
    <>
      <div className="camstrip">
        {roles.map((r) => (
          <CameraTile
            key={r}
            role={r}
            width={400}
            fps={30}
            draggable
            onDragStart={() => setDragRole(r)}
            onDragEnd={() => setDragRole(null)}
            onDropOn={() => dragRole && move(dragRole, r)}
            onClick={() => useStore.setState({ enlarged: enlarged === r ? null : r })}
          />
        ))}
      </div>
      {enlarged && roles.includes(enlarged) && (
        <CameraTile
          key={`big-${enlarged}`}
          role={enlarged}
          big
          width={1280}
          fps={30}
          quality={82}
          className="tile-big"
          onClick={() => useStore.setState({ enlarged: null })}
        />
      )}
    </>
  );
}
