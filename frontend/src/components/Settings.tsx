import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { bridge } from "../lib/bridge";
import type { HwResult, HwSettings } from "../lib/proto";
import { runHardware } from "../lib/screens";
import { ARM_BLACK, armColor, armLabel, capital, httpBase, isSingle, mamiLabel, roleLabel, shownRoles, useInUse, useStore } from "../store";
import { Tip } from "./Tip";

/** A setting changed through the command `set <key> <value>` (echoed in the terminal like any UI action). */
export function SetField({ k, value, kind = "number", disabled, wide }: { k: string; value: any; kind?: "number" | "text" | "bool"; disabled?: boolean; wide?: boolean }) {
  const [v, setV] = useState(String(value ?? ""));
  useEffect(() => setV(String(value ?? "")), [value]);
  const set = async (x: string) => {
    if (!(await bridge.act("set", { key: k, value: x }))) setV(String(value ?? ""));
  };
  if (kind === "bool") return <Toggle label={k} on={!!value} disabled={disabled} onChange={(x) => void set(x ? "on" : "off")} />;
  const commit = () => {
    if (v.trim() && v !== String(value ?? "")) void set(v.trim());
    else setV(String(value ?? ""));
  };
  return (
    <input
      className={`field${wide ? " wide" : ""}`}
      value={v}
      disabled={disabled}
      onChange={(e) => setV(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      aria-label={k}
      inputMode={kind === "number" ? "decimal" : undefined}
    />
  );
}

function Toggle({ label, on, disabled, onChange }: { label: string; on: boolean; disabled?: boolean; onChange: (v: boolean) => void }) {
  return (
    <button className={`toggle${on ? " on" : ""}`} role="switch" aria-checked={on} aria-label={label} disabled={disabled} onClick={() => onChange(!on)}>
      <i />
    </button>
  );
}

function Row({ label, tip, children }: { label: string; tip?: string; children: ReactNode }) {
  return (
    <div className="srow">
      <span className="k">
        {label}
        {tip && <Tip>{tip}</Tip>}
      </span>
      <div className="v">{children}</div>
    </div>
  );
}

const ARM_COLORS: [string, string][] = [
  ["black", ARM_BLACK],
  ["grey", "#5b5b64"],
  ["white", "#e6e1d5"],
  ["orange", "#ff7a2f"],
  ["red", "#c22a24"],
  ["yellow", "#e6b022"],
  ["green", "#2c8a56"],
  ["blue", "#2a66c8"],
];

/** One arm's colour in the 3D view (the servos stay black): a few ready ones, or any from the picker. */
function ArmColor({ arm }: { arm: string }) {
  const color = useStore((s) => armColor(s.settings, arm));
  const setSettings = useStore((s) => s.setSettings);
  const set = (c: string) => setSettings({ armColors: { ...useStore.getState().settings.armColors, [arm]: c } });
  const custom = !ARM_COLORS.some(([, c]) => c === color);
  return (
    <div className="swatches" role="radiogroup" aria-label={`${arm} arm colour`}>
      {ARM_COLORS.map(([name, c]) => (
        <button key={c} className={`swatch${c === color ? " on" : ""}`} style={{ background: c }} role="radio" aria-checked={c === color} aria-label={`${arm} arm ${name}`} title={name} onClick={() => set(c)} />
      ))}
      <label className={`swatch any${custom ? " on" : ""}`} style={custom ? { background: color } : undefined} title="any colour">
        <input type="color" value={color} aria-label={`${arm} arm: any colour`} onChange={(e) => set(e.target.value)} />
      </label>
    </div>
  );
}

function Appearance() {
  const { arms } = useInUse();
  const settings = useStore((s) => s.settings);
  const set = useStore((s) => s.setSettings);
  return (
    <>
      {arms.map((n) => (
        <Row key={n} label={armLabel(n)}>
          <ArmColor arm={n} />
        </Row>
      ))}
      <Row label="Screen effects" tip="Dot pattern and scan lines over the 3D view. Off is easier on slow computers.">
        <Toggle label="Screen effects" on={settings.effects} onChange={(v) => set({ effects: v })} />
      </Row>
      <Row label="Motion trails" tip="The path each MAMI took in the last two seconds.">
        <Toggle label="Motion trails" on={settings.showTrails} onChange={(v) => set({ showTrails: v })} />
      </Row>
      <Row label="Working space" tip="The see-through space around the arm: where it can go and still turn the gripper every way. It stops at its edge.">
        <Toggle label="Working space" on={settings.showReach} onChange={(v) => set({ showReach: v })} />
      </Row>
    </>
  );
}

/** What the arm is attached to: which MAMI leads which arm, the cameras, the calibration board, the CAD geometry. */
function RigSettings() {
  const config = useStore((s) => s.config);
  const cams = useStore((s) => s.state?.cams);
  const single = useStore((s) => isSingle(s.state));
  const roles = useStore((s) => shownRoles(s.state, "teleop").join(","));
  const arms = useStore((s) => Object.keys(s.state?.arms ?? {}).join(","));
  const you = useStore((s) => s.token.you);
  const rig = config?.rig;
  return (
    <>
      {(single ? [] : ["left", "right"]).map((m) => (
        <Row key={m} label={`${mamiLabel(m)} controls`} tip={m === "left" ? "Swap the two if your left hand should move the right arm." : undefined}>
          <select className="select" value={config?.lead.mapping?.[m] ?? m} disabled={!you} aria-label={`${m} MAMI controls`} onChange={(e) => void bridge.act("set", { key: `lead.map_${m}`, value: e.target.value })}>
            {arms.split(",").filter(Boolean).map((a) => (
              <option key={a} value={a}>
                {armLabel(a)}
              </option>
            ))}
          </select>
        </Row>
      ))}
      {roles.split(",").filter(Boolean).map((role) => {
        const c = cams?.[role];
        return (
          <Row key={role} label={`${roleLabel(role)} camera`}>
            {c?.size && c.fps != null ? `${c.size[0]} × ${c.size[1]} · ${c.fps.toFixed(0)} fps` : (c?.error ?? "not running")}
          </Row>
        );
      })}
      <Row label="Calibration board" tip="For calibrating the cameras. Print it at 100 % (300 dpi) and glue it to something flat.">
        <a href={`${httpBase()}/api/charuco.png`} target="_blank" rel="noreferrer">
          Open to print
        </a>
      </Row>
      <Row label="MAMI and cube geometry" tip="Read from the CAD files. Review docs/cad_report.md, then confirm it once with: mami-lab rig confirm">
        {rig?.status ?? "–"}
      </Row>
      <Row label="Cube" tip="Edge length and tag family of the tracking cubes.">
        {rig ? `${(rig.cube_edge_m * 1000).toFixed(1)} mm · ${rig.tag_family}` : "–"}
      </Row>
    </>
  );
}

// ------------------------------------------------------------------ Hardware: servo settings, the test, what to expect

/** key, label, tip, kind. Tips say what was measured on the bench (2026-12-19). */
const HW_ROWS: [string, string, string, "number" | "bool"][] = [
  ["servo_correct", "Servo correction", "On: every joint is driven until its encoder reads the goal, with gravity feed-forward. Off: the servos alone, which stop up to 2.5° short (more under load).", "bool"],
  ["servo_ki", "Hold on target", "How fast the correction pulls a stopped joint onto its goal (per second). 4: stops within about 0.3°, with a small settling twitch. 0: no pull, the calmest at rest, but about 1.5° short. Values in between trade one for the other.", "number"],
  ["servo_dynamic", "Speed feed-forward", "Pushes each joint ahead in proportion to its speed and against friction: in fast moves the arm trails about half as far.", "bool"],
  ["servo_accel", "Servo acceleration", "1–254. How hard the servos speed up to each new goal. 60 and 254 measured the same for accuracy and jitter.", "number"],
  ["servo_p", "Servo stiffness (P)", "The servo's own position gain, 1–254 (LeRobot: 16, the servo's factory value: 32). Higher holds better against load but can buzz or judder at slow speed. Not measured on the bench: run the test.", "number"],
  ["servo_d", "Servo damping (D)", "0–254 (LeRobot: 32). More damps wobble after a move; too much makes the motion rough. Not measured on the bench: run the test.", "number"],
  ["servo_i", "Servo integral (I)", "0–254 (LeRobot: 0). The servo's own integral creeps onto the goal and can overshoot; the correction above already does that job. Not measured on the bench: run the test.", "number"],
];
const HW_LABEL: Record<string, string> = Object.fromEntries(HW_ROWS.map(([k, l]) => [k, l]));

/** 1–5 from an error in mm: 5 at or below the first bound, then one less per bound passed. */
function score(v: number | null, bounds: number[]): number | null {
  if (v == null) return null;
  const i = bounds.findIndex((b) => v <= b);
  return i < 0 ? 1 : 5 - i;
}

/** Accuracy: where the tip stops and how far it trails in slow and fast moves (fast counted half), mm. */
function accuracyMm(r: HwResult | undefined): number | null {
  if (!r || r.hold_mm == null || r.track_slow_mm == null || r.track_fast_mm == null) return null;
  return (r.hold_mm + r.track_slow_mm + r.track_fast_mm / 2) / 3;
}

/** Steadiness: the shake moving slowly, or twice the shake holding still (it shows more), whichever is larger, mm. */
function shakeMm(r: HwResult | undefined): number | null {
  if (!r || r.jitter_move_mm == null || r.jitter_hold_mm == null) return null;
  return Math.max(r.jitter_move_mm, 2 * r.jitter_hold_mm);
}

// bounds from the bench (2026-12-19): the defaults score 4 for accuracy (1.3 mm) and 3 for steadiness (0.7 mm),
// the correction off 1 for accuracy; the user's arm with the correction off held steadier (0.4 mm: 4)
const ACC_BOUNDS = [1.0, 1.6, 2.5, 4.5];
const STEADY_BOUNDS = [0.3, 0.5, 0.75, 1.1];

function Score({ n, mm }: { n: number | null; mm: number | null }) {
  return (
    <>
      {mm != null && <span className="dflt">{mm < 1 ? mm.toFixed(2) : mm.toFixed(1)} mm</span>}
      <span className="score" role="img" aria-label={n == null ? "not known" : `${n} of 5`}>
        {[1, 2, 3, 4, 5].map((i) => (
          <i key={i} className={n != null && i <= n ? "on" : undefined} />
        ))}
      </span>
    </>
  );
}

function sameSettings(a: HwSettings | undefined, b: HwSettings | undefined): boolean {
  return !!a && !!b && Object.keys(b).every((k) => Number(a[k]) === Number(b[k]));
}

function Hardware() {
  const hw = useStore((s) => s.config?.hardware);
  const you = useStore((s) => s.token.you);
  const { arms: inUse } = useInUse();
  const armStates = useStore((s) => s.state?.arms);
  const recording = useStore((s) => s.state?.rec.state === "recording");
  const estop = useStore((s) => s.state?.estop);
  const test = useStore((s) => s.state?.control?.hwtest);
  const play = useStore((s) => s.state?.hwplay);
  const [pick, setPick] = useState<string | null>(null);
  const arms = inUse.filter((a) => hw?.arms[a]);
  const arm = pick && arms.includes(pick) ? pick : arms[0];
  if (!hw) return <Row label="Hardware">not loaded yet</Row>;
  const s = hw.settings;
  const d = hw.defaults;
  const running = test?.state === "running";
  const off = !you || running;
  const isDefault = sameSettings(s, d);
  const a = arm ? armStates?.[arm] : undefined;
  const why = !you
    ? "This window does not hold control."
    : !arm
      ? "No arm in use."
      : !a?.connected
        ? `${armLabel(arm)} is not connected.`
        : estop !== "off"
          ? "The e-stop is on."
          : recording
            ? "Stop the recording first."
            : null;
  const info = arm ? hw.arms[arm] : undefined;
  const est = info?.estimate;
  const acc = accuracyMm(est?.values);
  const shake = shakeMm(est?.values);
  const from = est?.source === "test" && info?.last ? `your last test (${info.last.time}), scaled by the bench's effect of what you changed since` : "the bench tests (2026-12-19), until you run a test";
  return (
    <div className="hwpage">
      {arms.length > 1 && (
        <Row label="Arm">
          <select className="select" value={arm} aria-label="arm to test" disabled={running} onChange={(e) => setPick(e.target.value)}>
            {arms.map((n) => (
              <option key={n} value={n}>
                {armLabel(n)}
              </option>
            ))}
          </select>
        </Row>
      )}
      {HW_ROWS.map(([k, label, tip, kind]) => (
        <Row key={k} label={label} tip={tip}>
          {String(s[k]) !== String(d[k]) && <span className="dflt">default {kind === "bool" ? (d[k] ? "on" : "off") : String(d[k])}</span>}
          <SetField k={`motion.${k}`} value={s[k]} kind={kind} disabled={off || ((k === "servo_ki" || k === "servo_dynamic") && !s.servo_correct)} />
        </Row>
      ))}
      <Row label="Defaults" tip="The values measured best on the bench: correction on with hold on target 4, speed feed-forward on, acceleration 60, servo gains as LeRobot sets them (P 16, D 32, I 0).">
        <button className="comic small outline" disabled={off || isDefault} onClick={() => void bridge.act("hw.defaults")}>
          Restore defaults
        </button>
      </Row>
      <Row label="Accuracy" tip={`How close the tool tip gets to where it is sent with these settings: where it stops, and how far it trails in slow and fast moves (the number: their average, fast moves counted half). 5 is best. From ${from}.`}>
        <Score n={score(acc, ACC_BOUNDS)} mm={acc} />
      </Row>
      <Row label="Steadiness" tip={`How calmly the arm moves and holds with these settings, the opposite of jitter: the shake in slow moves, or twice the shake while holding, whichever is larger. 5 is calmest. From ${from}.`}>
        <Score n={score(shake, STEADY_BOUNDS)} mm={shake} />
      </Row>
      {est && est.unsure.length > 0 && <p className="note">Not measured: {est.unsure.map((k) => HW_LABEL[k] ?? k).join(", ")}. Test the settings to see.</p>}
      <Row
        label="Joint play"
        tip="How far each joint moves freely before its gears catch. The torque goes off and nothing moves by itself: you move one joint at a time gently back and forth, from stop to stop. With a tag cube on the arm and a stationary camera that sees it, also the play the encoders cannot see (servo horns, screws, printed parts)."
      >
        {info?.play?.length ? <span className="dflt">last {info.play[info.play.length - 1].time}</span> : null}
        {!why && a?.torque && <span className="dflt">the torque goes off: steady the arm</span>}
        <button className="comic small" disabled={!!why || running || !!play} onClick={() => arm && void bridge.act("hw.play", { arm })}>
          Measure
        </button>
      </Row>
      <div className="hwfoot">
        {running ? (
          <>
            <span className="hwprog">
              {test?.label} · {Math.round((test?.progress ?? 0) * 100)} %
            </span>
            <div className="progress" aria-label={test?.what === "show" ? "animation progress" : "test progress"}>
              <div style={{ width: `${Math.round((test?.progress ?? 0) * 100)}%` }} />
            </div>
            <button className="comic small outline" onClick={() => void bridge.act("hw.stop")}>
              Stop
            </button>
          </>
        ) : (
          <>
            {why && <span className="dflt">{why}</span>}
            {!why && test?.state === "aborted" && test.arm === arm && <span className="dflt">stopped: {test.why}</span>}
            <button
              className="comic small outline"
              disabled={!!why || !!play}
              title="The arm shows what it can do, fast, for about 35 s: it swings round its still tip, runs along straight lines with the gripper always pointing the same way (6 axes only) and moves like a snake, then goes back to where it started. Keep half a metre around it clear; Esc stops it."
              onClick={() => arm && void runHardware("hw.animate", arm)}
            >
              Animate
            </button>
            <button
              className="comic small primary"
              disabled={!!why || !!play}
              title="The arm moves for about 25 s: to a compact pose in front of its base, a few fast moves with holds, one slow move, then back to where it started. A limp arm is powered for the test and goes limp again at the end. Keep the space around it clear; Esc stops it."
              onClick={() => arm && void runHardware("hw.test", arm)}
            >
              Test current settings
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function Tracking() {
  const t = useStore((s) => s.config?.tracking) ?? {};
  const off = !useStore((s) => s.token.you);
  return (
    <>
      <Row label="Late after (ms)" tip="Without a new position for this long, a MAMI counts as late and the arm holds.">
        <SetField k="tracking.stale_ms" value={t.stale_ms} disabled={off} />
      </Row>
      <Row label="Lost after (ms)" tip="Without a new position for this long, a MAMI counts as lost.">
        <SetField k="tracking.lost_ms" value={t.lost_ms} disabled={off} />
      </Row>
      <Row label="Position smoothing (Hz)" tip="Lower: calmer, but with more delay.">
        <SetField k="tracking.pos_min_cutoff" value={t.pos_min_cutoff} disabled={off} />
      </Row>
      <Row label="Position responsiveness" tip="Higher: less delay in fast movements.">
        <SetField k="tracking.pos_beta" value={t.pos_beta} disabled={off} />
      </Row>
      <Row label="Rotation smoothing (Hz)" tip="Lower: calmer, but with more delay.">
        <SetField k="tracking.rot_min_cutoff" value={t.rot_min_cutoff} disabled={off} />
      </Row>
      <Row label="Rotation responsiveness" tip="Higher: less delay in fast movements.">
        <SetField k="tracking.rot_beta" value={t.rot_beta} disabled={off} />
      </Row>
      <Row label="Camera stands still" tip="On: the main camera is fixed, so the world cube may be covered for a while. Turn it off if the camera moves.">
        <SetField k="tracking.pov_static" value={t.pov_static} kind="bool" disabled={off} />
      </Row>
    </>
  );
}

function Control() {
  const l = useStore((s) => s.config?.lead) ?? {};
  const sf = useStore((s) => s.config?.safety) ?? {};
  const mo = useStore((s) => s.config?.motion) ?? {};
  const off = !useStore((s) => s.token.you);
  return (
    <>
      <Row label="Smoothness (Hz)" tip="How quickly the joints follow new targets. Lower: calmer, a little more delay (2 Hz ≈ 160 ms). Higher: quicker, passes on more of the tracking noise.">
        <SetField k="motion.smooth_hz" value={mo.smooth_hz} disabled={off} />
      </Row>
      <Row label="Dead band (mm)" tip="The arm's target ignores moves of the MAMI smaller than this, so a still hand gives a still arm. Raise it if the arm hums or twitches at rest.">
        <SetField k="motion.deadband_mm" value={mo.deadband_mm} disabled={off} />
      </Row>
      <Row label="Dead band (°)" tip="The same for turns of the MAMI (and for the joints when an arm follows a leader arm).">
        <SetField k="motion.deadband_deg" value={mo.deadband_deg} disabled={off} />
      </Row>
      <Row label="Top speed (°/s)" tip="No joint moves faster than this.">
        <SetField k="safety.vmax_deg_s" value={sf.vmax_deg_s} disabled={off} />
      </Row>
      <Row label="Blocked at (°)" tip="A joint this far behind where it should be is blocked: the arm stops. From half of that on it slows down.">
        <SetField k="safety.max_jump_deg" value={sf.max_jump_deg} disabled={off} />
      </Row>
      <Row label="Motion scale" tip="1: the arm moves as far as your hand. 0.5: half as far, for fine work.">
        <SetField k="lead.scale" value={l.scale} disabled={off} />
      </Row>
      <Row label="Gripper follows" tip="The arm's gripper opens and closes with the MAMI's.">
        <SetField k="lead.gripper_follow" value={l.gripper_follow} kind="bool" disabled={off} />
      </Row>
      <Row label="Absolute position" tip="Off: the arm copies your movement from where it is when you engage. On: it goes to where the MAMI is.">
        <SetField k="lead.absolute" value={l.absolute} kind="bool" disabled={off} />
      </Row>
      <Row label="Position weight" tip="How strongly the arm keeps the position when it cannot reach position and rotation together.">
        <SetField k="lead.w_pos" value={l.w_pos} disabled={off} />
      </Row>
      <Row label="Rotation weight" tip="How strongly the arm keeps the rotation. At 0.01 an unreachable turn of 40° pulls the tip about 11 mm away, at 0.05 about 48 mm.">
        <SetField k="lead.w_rot" value={l.w_rot} disabled={off} />
      </Row>
    </>
  );
}

function Dataset() {
  const ds = useStore((s) => s.config?.dataset) ?? {};
  const source = useStore((s) => s.state?.rec.source);
  const off = !useStore((s) => s.token.you);
  const local = String(ds.repo_id ?? "").startsWith("local/");
  return (
    <>
      <Row label={source === "arms" ? "Arms dataset" : "MAMI dataset"} tip={'Where new episodes go. MAMIs and arms each have their own (choose which under DATA). "local/…" stays on this computer, "<user>/<name>" can be uploaded to Hugging Face.'}>
        <SetField k="dataset.repo_id" value={ds.repo_id} kind="text" wide disabled={off} />
      </Row>
      <Row label="Frames per second">
        <SetField k="dataset.fps" value={ds.fps} disabled={off} />
      </Row>
      <Row label="Image width (px)" tip="Camera images are scaled down to this width.">
        <SetField k="dataset.image_width" value={ds.image_width} disabled={off} />
      </Row>
      <Row label="Private upload" tip="Only you can see the uploaded dataset.">
        <SetField k="dataset.private" value={ds.private} kind="bool" disabled={off} />
      </Row>
      <Row label="Hugging Face" tip={local ? "Give the dataset a name like <user>/<name> first." : "Uploads the dataset above."}>
        <button className="comic small outline" disabled={off || local} onClick={() => void bridge.act("push")}>
          Upload
        </button>
      </Row>
    </>
  );
}

function Connection() {
  const url = useStore((s) => s.settings.bridgeUrl);
  const set = useStore((s) => s.setSettings);
  const conn = useStore((s) => s.conn);
  const mock = useStore((s) => s.state?.mock);
  const token = useStore((s) => s.token);
  const versions = useStore((s) => s.config?.versions);
  const [v, setV] = useState(url);
  return (
    <>
      <Row label="Status">{conn === "open" ? `connected${mock ? " · demo" : ""}` : "offline"}</Row>
      <Row label="Address" tip="The computer that runs MAMI Lab, for example http://lab-mac.local:8000. Empty: the one this page came from.">
        <input className="field wide" value={v} placeholder={location.origin} aria-label="bridge address" onChange={(e) => setV(e.target.value)} />
        <button
          className="comic small outline"
          onClick={() => {
            set({ bridgeUrl: v.trim() });
            bridge.reconnect();
          }}
        >
          Connect
        </button>
      </Row>
      <Row label="Control" tip="Only one window can move the arms. The others watch; their e-stop works too.">
        {token.you ? "this window" : (token.holder ?? "nobody")}
        <button className="comic small outline" disabled={conn !== "open"} onClick={() => void bridge.run(token.you ? "token release" : "token take")}>
          {token.you ? "Release" : token.holder ? "Request" : "Take"}
        </button>
      </Row>
      {Object.entries(versions ?? {}).map(([k, x]) => (
        <Row key={k} label={capital(k.replace("_", "-"))}>
          {x ?? "not installed"}
        </Row>
      ))}
    </>
  );
}

const PAGES: [string, () => ReactNode][] = [
  ["Appearance", Appearance],
  ["Rig", RigSettings],
  ["Hardware", Hardware],
  ["Tracking", Tracking],
  ["Control", Control],
  ["Dataset", Dataset],
  ["Connection", Connection],
];

/** Drag a window by its title: its offset from the middle. The title always stays within reach. */
function useDrag() {
  const ref = useRef<HTMLDivElement>(null);
  const from = useRef<{ x: number; y: number } | null>(null); // pointer minus offset
  const [at, setAt] = useState({ x: 0, y: 0 });
  const keep = (x: number, y: number) => {
    const w = ref.current?.offsetWidth ?? 0;
    const h = ref.current?.offsetHeight ?? 0;
    const mx = Math.max(0, (innerWidth + w) / 2 - 140);
    const top = Math.max(0, (innerHeight - h) / 2);
    return { x: Math.min(mx, Math.max(-mx, x)), y: Math.min(top + h - 60, Math.max(-top, y)) };
  };
  useEffect(() => {
    const fit = () => ref.current && setAt((a) => keep(a.x, a.y));
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, []);
  const end = () => (from.current = null);
  const handle = {
    className: "drag",
    onPointerDown: (e: PointerEvent<HTMLElement>) => {
      if (e.button !== 0 || (e.target as HTMLElement).closest("button")) return;
      from.current = { x: e.clientX - at.x, y: e.clientY - at.y };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    onPointerMove: (e: PointerEvent<HTMLElement>) => from.current && setAt(keep(e.clientX - from.current.x, e.clientY - from.current.y)),
    onPointerUp: end,
    onPointerCancel: end,
  };
  return { ref, handle, style: { left: at.x, top: at.y } };
}

/** Starts centred, dragged by its title. Closes with × or a click beside it; not with Esc, which is the e-stop and nothing else. */
export function SettingsWindow() {
  const open = useStore((s) => s.settingsOpen);
  const [page, setPage] = useState(PAGES[0][0]);
  const drag = useDrag();
  useEffect(() => {
    if (open) void bridge.fetchConfig();
  }, [open]);
  if (!open) return null;
  const close = () => useStore.setState({ settingsOpen: false });
  const Page = PAGES.find(([n]) => n === page)![1];
  return (
    <div className="modal" onPointerDown={(e) => e.target === e.currentTarget && close()}>
      <div ref={drag.ref} style={drag.style} className="window settings" role="dialog" aria-modal="true" aria-label="Settings">
        <nav>
          <h2 {...drag.handle}>Settings</h2>
          {PAGES.map(([n]) => (
            <button key={n} className={`cat${n === page ? " on" : ""}`} aria-current={n === page} onClick={() => setPage(n)}>
              {n}
            </button>
          ))}
        </nav>
        <main>
          <header {...drag.handle}>
            <h3>{page}</h3>
            <button className="iconbtn" onClick={close} aria-label="Close settings" title="Close">
              <svg viewBox="0 0 24 24">
                <path d="M5 5l14 14M19 5L5 19" />
              </svg>
            </button>
          </header>
          <div className="rows">
            <Page />
          </div>
        </main>
      </div>
    </div>
  );
}
