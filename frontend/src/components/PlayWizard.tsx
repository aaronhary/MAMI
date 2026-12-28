import { bridge } from "../lib/bridge";
import type { HwPlay, HwPlayJoint, HwPlayState } from "../lib/proto";
import { armLabel, useStore } from "../store";
import { JOINTS } from "./Calibrate";

/** How to move each joint, torque off, so that it and not its neighbours moves. */
const MOVE: Record<string, string> = {
  shoulder_pan: "Turn the whole arm gently left and right at its base.",
  shoulder_lift: "Move the upper arm gently forwards and back at the shoulder.",
  elbow_flex: "Lift the forearm gently at the elbow and let it back down.",
  elbow_roll: "Twist the forearm gently both ways around its length.",
  wrist_flex: "Tip the gripper or cube gently up and down at the wrist.",
  wrist_roll: "Twist the gripper or cube gently both ways around its axis.",
};

const f = (v: number | null | undefined, d = 2) => (v == null ? "–" : v.toFixed(d));
const jointName = (j: string) => JOINTS[j] ?? j;

function phaseText(p: HwPlayState): string {
  switch (p.state) {
    case "rest":
      return `Torque off. Keep the arm still for a moment, resting or steadied by hand (${f(p.rest_left_s, 0)} s).`;
    case "joint": {
      const r = p.joint ? p.results[p.joint] : undefined;
      const hint = r?.last === "far" ? " That stroke went further: the gears turned. Turn back where it stops." : r?.last === "short" ? " Go all the way to where it stops." : "";
      return `${MOVE[p.joint ?? ""] ?? "Move this joint gently back and forth."} It moves freely until the gears catch: turn back there, don't push on.${hint}`;
    }
    case "done":
      return p.saved ? "Saved. Tighten or change something and measure again to compare." : "Finished: nothing measured to save.";
    case "aborted":
      return `Stopped: ${p.why ?? "?"}.`;
  }
}

function Row({ j, r, prev, on, cube, click }: { j: string; r?: HwPlayJoint; prev?: HwPlayJoint; on: boolean; cube: boolean; click?: () => void }) {
  const has = r?.play_deg != null;
  const cam = r?.not_on_arm ? "not on arm" : null;
  return (
    <tr className={on ? "on" : undefined} onClick={click} title={click ? "measure this joint (again)" : undefined}>
      <td>{jointName(j)}</td>
      <td>{has ? `${f(r.play_deg)}° · ${f(r.play_steps, 0)}` : on ? "move it…" : "–"}</td>
      <td>{has ? `${f(r.tip_mm, 1)} mm` : "–"}</td>
      <td className={(r?.too_far ?? 0) > 0 ? "prev" : undefined}>{r?.strokes ? `${r.counted ?? 0} of ${r.strokes}` : "–"}</td>
      {cube && <td>{cam ?? (r?.cam_mm != null ? `${f(r.cam_mm, 1)} mm` : "–")}</td>}
      {cube && <td className={(r?.hidden_mm ?? 0) > 1 ? "warn" : undefined}>{cam ? "" : r?.hidden_mm != null ? `${f(r.hidden_mm, 1)} mm` : "–"}</td>}
      <td className="prev">{prev?.play_deg != null ? `${f(prev.play_deg)}°` : ""}</td>
    </tr>
  );
}

/** The measurement, all joints on one screen (state.hwplay). Started from Settings > Hardware > Joint play. */
export function PlayWindow() {
  const p = useStore((s) => s.state?.hwplay);
  const plays = useStore((s) => (p ? s.config?.hardware?.arms[p.arm]?.play : undefined));
  if (!p) return null;
  const prev: HwPlay | undefined = plays?.length ? (p.saved ? plays[plays.length - 2] : plays[plays.length - 1]) : undefined;
  const cube = !!p.cam && p.cam.n > 0 && !p.rest.not_on_arm; // the camera part shows once the camera has seen the cube
  const i = p.joint ? p.joints.indexOf(p.joint) : -1;
  const next = i >= 0 && i < p.joints.length - 1 ? p.joints[i + 1] : null;
  const measured = Object.values(p.results).some((r) => r.play_deg != null);
  const live = p.state === "rest" || p.state === "joint";
  const rest = p.rest;
  return (
    <div className="modal">
      <div className="window calwin playwin" role="dialog" aria-modal="true" aria-label="Joint play">
        <header>
          <h2>Joint play · {armLabel(p.arm)}</h2>
          <span className="count">{p.cam && p.cam.n > 0 ? (p.cam.seen ? `camera ${p.cam.role ?? ""} sees ${p.cube}` : `camera does not see ${p.cube}`) : ""}</span>
        </header>
        <p className={p.state === "aborted" ? "bad" : undefined}>{phaseText(p)}</p>
        <table className="hwtable playtable">
          <thead>
            <tr>
              <th />
              <th title="how far the joint moves freely, stop to stop: degrees · encoder steps">Play</th>
              <th title="that play at the tool tip, at this pose">At the tip</th>
              <th title="strokes of the play's length, of all strokes; the others went past the stop (the gears turned) or not all the way">Strokes</th>
              {cube && <th title="how far the camera saw the cube move">Cube moved</th>}
              {cube && <th title="what the camera saw that the encoders did not: play or flex after the servos (horns, screws, printed parts)">Unseen</th>}
              <th title={prev ? `measured ${prev.time}` : "no earlier measurement"}>Before</th>
            </tr>
          </thead>
          <tbody>
            {p.joints.map((j) => (
              <Row
                key={j}
                j={j}
                r={p.results[j]}
                prev={prev?.results[j]}
                on={p.state === "joint" && j === p.joint}
                cube={cube}
                click={p.state === "joint" && j !== p.joint ? () => void bridge.act("hw.play.joint", { joint: j }) : undefined}
              />
            ))}
          </tbody>
        </table>
        <p className="note">
          The torque is off: steady the arm with your other hand where it would sink. The play is the stroke length most strokes share, from one stop to the other; strokes pushed on past a stop turn the gears and are left out, so pushing harder or softer
          gives the same number.{" "}
          {rest.enc_noise_steps != null && `Still arm: encoders within ${f(rest.enc_noise_steps, 0)} steps. `}
          {cube && rest.cam_noise_mm != null && `Camera noise ${f(rest.cam_noise_mm, 1)} mm: smaller "unseen" values are noise. `}
          {cube && rest.offset_mm != null && rest.offset_B_mm && `At rest the cube is ${f(rest.offset_mm, 1)} mm from where the model puts it (${f(rest.offset_B_mm[0], 1)} forward, ${f(rest.offset_B_mm[1], 1)} left, ${f(rest.offset_B_mm[2], 1)} up). `}
          {rest.not_on_arm && `The camera's ${p.cube} is ${f(rest.offset_mm, 0)} mm from where the arm's cube would be: not on this arm, so no camera numbers. `}
          {cube && !p.mount && "The cube's place on the arm is not measured: no offset from the model. "}
          {cube && p.mount && p.base === "from the cube" && "The arm's base is not measured: taken from the cube, so no offset from the model. "}
        </p>
        <footer>
          {live ? (
            <button className="comic outline" onClick={() => void bridge.act("hw.play.cancel")}>
              Cancel
            </button>
          ) : (
            <button className="comic outline" onClick={() => void bridge.act("hw.play.close")}>
              Close
            </button>
          )}
          <span className="gap" />
          {p.state === "joint" && (
            <>
              <button className="comic outline" onClick={() => void bridge.act("hw.play.joint", { joint: p.joint })}>
                Redo
              </button>
              {next && measured && (
                <button className="comic outline" onClick={() => void bridge.act("hw.play.done")}>
                  Finish
                </button>
              )}
              <button className="comic primary" onClick={() => void bridge.act(next ? "hw.play.joint" : "hw.play.done", next ? { joint: next } : {})}>
                {next ? `Next: ${jointName(next)}` : "Finish & save"}
              </button>
            </>
          )}
        </footer>
      </div>
    </div>
  );
}
