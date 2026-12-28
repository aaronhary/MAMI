import type { ReactNode } from "react";
import { bridge } from "../lib/bridge";
import { stageOf } from "../lib/setup";
import type { WizardState } from "../lib/proto";
import { calibLabel, capital, httpBase, useStore } from "../store";
import { CameraTile } from "./CameraStrip";
import { GripperJog } from "./GripperJog";
import { Pip } from "./Hud";

export const JOINTS: Record<string, string> = {
  shoulder_pan: "Base",
  shoulder_lift: "Shoulder",
  elbow_flex: "Elbow",
  elbow_roll: "Elbow twist",
  wrist_flex: "Wrist flex",
  wrist_roll: "Wrist twist",
  gripper: "Gripper",
};

interface Guide {
  text: ReactNode;
  camera?: string; // the role to watch while calibrating
}

function guide(w: WizardState): Guide {
  switch (w.kind) {
    case "joints": {
      const free = Object.entries(w.joints ?? {}).find(([, r]) => r.free)?.[0];
      const note = free ? ` The ${(JOINTS[free] ?? free).toLowerCase()} has no end stops: it counts from the middle you confirmed, half a turn each way.` : "";
      return {
        text: w.phase === "middle" ? "Turn the joint without end stops straight." : `Move every joint slowly by hand to both of its end stops, until each one turns green. The wrist twist goes almost all the way round.${w.grip ? " The gripper: hold a button to move it, and mark it closed and open." : ""} Then save.${note}`,
      };
    }
    case "gripper":
      return { text: "Hold a button to move the gripper: fast to get there, slowly for the last bit. Mark it closed, then open." };
    case "servos":
      return { text: w.current ? `Move the ${(JOINTS[w.current] ?? w.current).toLowerCase()} back and forth by hand, the other joints still.` : "Every servo found." };
    case "base":
      return { camera: "pov", text: `Fix the arm cube to the gripper. Move the arm by hand to ${w.need} different poses, two sides of the cube toward the camera, and capture each one.` };
    case "intrinsics":
      return {
        camera: w.target,
        text: (
          <>
            Move the{" "}
            <a href={`${httpBase()}/api/charuco.png`} target="_blank" rel="noreferrer" title="Print at 100 %, 300 dpi">
              board
            </a>{" "}
            through the whole picture: near, far and tilted. Printed, or open on a screen while you move the camera.
          </>
        ),
      };
    case "cube":
      return {
        camera: "pov",
        text: w.fast ? "Slower: the picture blurs." : "Turn the cube slowly in front of the main camera until it has seen every side, two or three at a time. Keep your fingers off the tags.",
      };
    case "refine":
      return { camera: "pov", text: "Move the cube through many views." };
    case "world":
      return { camera: "pov", text: "Put the world cube on the table, where the main camera sees it. It has to stay there." };
    default:
      return { camera: `wrist_${w.target}`, text: w.kind === "jaw" ? "Close the gripper fully, open it fully, and close it again. Then press Finish." : "Hold the jaws closed and still." };
  }
}

function verdict(w: WizardState): string | null {
  const r = w.result ?? {};
  if (w.state === "failed") return capital(w.message.replace(/^refused: /, ""));
  if (w.state !== "solved") return null;
  if (r.rms_px != null) return `Error ${Number(r.rms_px).toFixed(2)} px: ${r.ok ? "good" : "too high, better redo it"}`;
  if (r.rms_mm != null) return `Error ${Number(r.rms_mm).toFixed(1)} mm: ${r.ok ? "good" : "too high, better redo it"}`;
  if (w.kind === "jaw") return "Done. Save it, then check it: the gripper in the 3D view opens and closes with yours.";
  if (w.kind === "cube") return r.sides ? "All sides found. Hold the MAMI level, its camera on top: which tag faces up?" : `${Object.keys(r.placements ?? {}).length} sides found`;
  return w.message;
}

/** Every servo of the arm, in chain order: the range it went through, where it is now. */
function JointBars({ w }: { w: WizardState }) {
  const steps = w.steps ?? 4096;
  const pct = (v: number) => `${(100 * v) / steps}%`;
  return (
    <div className="jointbars">
      {Object.entries(w.joints ?? {}).filter(([j]) => !(w.grip && j === "gripper")).map(([j, r]) => (
        <div key={j} className={`jb${r.done || r.free ? " done" : ""}${r.free ? " free" : ""}`} title={r.free ? "No end stops: it counts from the middle you confirmed, half a turn each way" : undefined}>
          <span>{JOINTS[j] ?? j}</span>
          <div className="track">
            {!r.free && <i style={{ left: pct(r.lo), width: pct(r.hi - r.lo) }} />}
            <b style={{ left: pct(r.now) }} />
          </div>
          <em title={r.need ? `Both stops reached from ${r.need}°` : undefined}>{r.free ? "" : `${r.deg ?? 0}°`}</em>
          <Pip kind={r.done || r.free ? "ok" : "off"} />
        </div>
      ))}
    </div>
  );
}

/** Which servo drives which joint, found one joint after the other. */
function ServoList({ w }: { w: WizardState }) {
  return (
    <div className="servolist">
      {(w.order ?? []).map((j, k) => {
        const id = w.ids?.[j];
        const now = w.current === j;
        return (
          <div key={j} className={`sv${id != null ? " done" : ""}${now ? " now" : ""}`}>
            <span>{JOINTS[j] ?? j}</span>
            <b>{id != null ? `servo ${id}${id !== k + 1 ? " ⇄" : ""}` : now ? "move it…" : "–"}</b>
            <Pip kind={id != null ? "ok" : now ? "on" : "off"} />
          </div>
        );
      })}
    </div>
  );
}

/** The first step of a joint calibration, filling the window: where to put the arm before its limits are measured. */
function MiddleNote({ six }: { six: boolean }) {
  const joint = six ? "elbow twist" : "wrist twist"; // the one without end stops: it counts from here
  return (
    <div className="calnote">
      <p>Turn this joint straight by hand:</p>
      <p className="joints">{joint}</p>
      <p>All the others may stand anywhere. The motors are off: nothing moves by itself.</p>
    </div>
  );
}

/** A MAMI's cube looks the same from all sides; the tag on top tells which way round it is mounted. */
export function TopTag({ w }: { w: WizardState }) {
  const family = useStore((s) => s.config?.rig.tag_family);
  const sides: number[] = w.result.sides;
  return (
    <div className="toptag" role="radiogroup" aria-label="Tag that faces up">
      {sides.map((id) => (
        <button key={id} role="radio" aria-checked={w.result.top === id} aria-label={`Tag ${id}`} onClick={() => void bridge.act("cal.top", { tag: id })}>
          <img src={`${httpBase()}/api/tags/${family}/${id}.png?v=2`} alt="" />
          {id}
        </button>
      ))}
    </div>
  );
}

/** The running calibration, in the middle of the window, until it is saved or cancelled. */
export function CalibrationWindow() {
  const w = useStore((s) => s.state?.wizard);
  const you = useStore((s) => s.token.you);
  const six = useStore((s) => s.config?.axes === 6);
  // in the setup's last step a cube is calibrated right there, in the picture of the main camera
  const inline = useStore((s) => s.screen === "setup" && stageOf(s) === "steps" && s.setupStep === 2 && ["cube", "world"].includes(s.state?.wizard?.kind ?? ""));
  const powered = useStore((s) => {
    const k = s.state?.wizard;
    return k?.kind === "base" && !!s.state?.arms[k.target]?.torque;
  });
  if (!w || !you || inline || !["collecting", "solved", "failed"].includes(w.state)) return null;
  const g = guide(w);
  const title = calibLabel(w.kind, w.target);
  const result = verdict(w);
  const sides = w.state === "collecting" ? w.sides : undefined;
  const full = w.samples >= w.need && (!sides || sides.seen >= sides.need);
  const part = Math.min(w.samples / Math.max(1, w.need), sides ? sides.seen / sides.need : 1);
  const count = sides ? `${sides.seen}${sides.need > 2 ? ` / ${sides.need}` : ""} sides` : `${Math.min(w.samples, w.need)} / ${w.need}`;
  const finish = async () => {
    const r = await bridge.act("cal.solve");
    if (r && ["joints", "gripper"].includes(w.kind)) await bridge.act("cal.save"); // nothing to judge: save at once
  };
  const redo = () =>
    void bridge.act(`cal.${w.kind}`, ["joints", "base", "servos", "gripper"].includes(w.kind) ? { arm: w.target } : w.kind === "intrinsics" ? { cam: w.target } : w.kind === "jaw" ? { mami: w.target } : w.kind === "world" ? { cube: w.target } : { name: w.target });
  const originNow = async () => (await bridge.act("cal.capture")) && bridge.act("cal.save");
  return (
    <div className="modal">
      <div className="window calwin" role="dialog" aria-modal="true" aria-label={title}>
        <header>
          <h2>{title}</h2>
          <span className="count">{w.state === "collecting" && w.kind !== "world" && w.phase !== "middle" && w.kind !== "jaw" ? count : ""}</span>
        </header>
        {g.camera && <CameraTile key={g.camera} role={g.camera} width={720} fps={20} quality={75} bare />}
        {w.kind === "servos" && <ServoList w={w} />}
        {w.kind === "joints" && (w.phase === "middle" && w.state === "collecting" ? <MiddleNote six={six} /> : <JointBars w={w} />)}
        {w.grip && w.state === "collecting" && <GripperJog grip={w.grip} />}
        {w.state === "collecting" && w.kind !== "world" && w.kind !== "joints" && w.kind !== "gripper" && (
          <div className="progress">
            <div style={{ width: `${100 * Math.min(1, part)}%` }} />
          </div>
        )}
        {!(w.kind === "joints" && w.phase === "middle" && w.state === "collecting") && <p className={w.state === "failed" ? "bad" : undefined}>{powered ? "The motors are on. Hold the arm and relax it, then move it by hand." : (result ?? g.text)}</p>}
        {w.state === "solved" && w.result?.sides && <TopTag w={w} />}
        <footer>
          <button className="comic outline" onClick={() => void bridge.act("cal.cancel")}>
            Cancel
          </button>
          <span className="gap" />
          {w.state !== "collecting" && (
            <button className={`comic ${w.state === "failed" || w.result?.ok === false ? "primary" : "outline"}`} onClick={redo}>
              Redo
            </button>
          )}
          {w.state === "solved" && (
            <button className={`comic ${w.result?.ok === false ? "outline" : "primary"}`} disabled={(!!w.result?.sides && w.result.top == null)} onClick={() => void bridge.act("cal.save")}>
              Save
            </button>
          )}
          {w.state === "collecting" && powered && (
            <button className="comic primary" onClick={() => void bridge.act("arm.torque", { arm: w.target, on: "off" })}>
              Relax arm
            </button>
          )}
          {w.state === "collecting" && !powered && w.kind === "world" && (
            <button className="comic primary" onClick={() => void originNow()}>
              Set origin
            </button>
          )}
          {w.state === "collecting" && !powered && w.kind === "base" && (
            <button className={`comic ${full ? "outline" : "primary"}`} onClick={() => void bridge.act("cal.capture")}>
              Capture
            </button>
          )}
          {w.state === "collecting" && w.phase === "middle" && (
            <button className="comic primary" onClick={() => void bridge.act("cal.capture")}>
              Confirm
            </button>
          )}
          {w.state === "collecting" && !powered && w.kind !== "world" && w.kind !== "servos" && w.phase !== "middle" && (w.kind !== "base" || full) && (
            <button className="comic primary" disabled={!full} onClick={() => void finish()}>
              {w.kind === "joints" || w.kind === "gripper" ? "Save" : "Finish"}
            </button>
          )}
        </footer>
      </div>
    </div>
  );
}
