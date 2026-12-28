// The three screens and the bridge mode behind each: setup = basic, tele-op = lead, data = collect (MAMIs) or lead
// (arms: they follow the MAMIs while their joints are recorded).
import { useStore, type Screen } from "../store";
import { bridge } from "./bridge";
import type { RecSource, State } from "./proto";

export const SCREENS: { id: Screen; label: string; hint: string }[] = [
  { id: "setup", label: "Setup", hint: "Connect and calibrate arms and cameras" },
  { id: "teleop", label: "Tele-op", hint: "Control the arms with the MAMIs" },
  { id: "data", label: "Data", hint: "Record episodes" },
];

type Mode = State["mode"];
const modeFor = (screen: Screen, source: RecSource): Mode => (screen === "setup" ? "basic" : screen === "teleop" || source === "arms" ? "lead" : "collect");

let asked: { mode: Mode; until: number } | null = null; // a switch on its way to the bridge

function applyMode(screen: Screen, source: RecSource): void {
  const { state, token } = useStore.getState();
  const mode = modeFor(screen, source);
  if (!token.you || !state || state.mode === mode) return;
  asked = { mode, until: performance.now() + 3000 };
  void bridge.run(`mode ${mode}`);
}

// A hardware test or show, started from any screen, runs in basic mode. The screen stays, and gets its mode back after.
let borrowed: { basic: boolean; ran: boolean; until: number } | null = null;

export async function runHardware(cmd: "hw.test" | "hw.animate", arm: string): Promise<void> {
  const { state } = useStore.getState();
  if (state && state.mode !== "basic") {
    bridge.stopEngage();
    borrowed = { basic: false, ran: false, until: Infinity };
    if (!(await bridge.act("mode", { mode: "basic" }))) return giveBack();
  }
  const ok = await bridge.act(cmd, { arm });
  if (!borrowed) return;
  if (ok) borrowed.until = performance.now() + 3000; // over before a state showed it running
  else giveBack();
}

function giveBack(): void {
  borrowed = null;
  const { state, screen } = useStore.getState();
  applyMode(screen, state?.rec.source ?? "mami");
}

/** Switch the screen. The arms hold first: nothing follows over into another task. */
export function goTo(screen: Screen): void {
  const { state, screen: now } = useStore.getState();
  if (screen === now || state?.rec.state === "recording") return;
  bridge.stopEngage();
  borrowed = null;
  useStore.setState({ screen, enlarged: null });
  applyMode(screen, state?.rec.source ?? "mami");
}

export async function setSource(source: RecSource): Promise<void> {
  bridge.stopEngage();
  if (await bridge.act("rec.source", { source })) applyMode("data", source);
}

/** Keep the screen in step with the bridge: its mode may be changed in the terminal or by another client. */
export function followBridge(prev: State | null, hadToken: boolean): void {
  const { state: s, screen, token } = useStore.getState();
  if (!s) return;
  if (asked && (s.mode === asked.mode || performance.now() > asked.until)) asked = null;
  if (asked) return;
  if (borrowed && s.rec.state === "idle" && (s.mode === "basic" || !borrowed.basic)) {
    if (s.mode === "basic") borrowed.basic = true;
    if (s.control.hwtest?.state === "running") borrowed.ran = true;
    else if (borrowed.ran || performance.now() > borrowed.until) giveBack();
    return;
  }
  borrowed = null; // someone changed the mode meanwhile
  if (prev && prev.mode === s.mode && prev.rec.state === s.rec.state) {
    if (token.you && !hadToken && s.rec.state === "idle") applyMode(screen, s.rec.source); // took control: the bridge follows
    return;
  }
  let next: Screen = s.mode === "basic" ? "setup" : s.mode === "collect" || (screen === "data" && s.rec.source === "arms") ? "data" : "teleop";
  if (s.rec.state !== "idle") next = prev && prev.rec.state !== "idle" ? screen : "data";
  if (next !== screen) useStore.setState({ screen: next, enlarged: null });
}
