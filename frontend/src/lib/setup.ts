// What the setup is about: which parts are needed, and what is still missing before the arms can follow.
import { armLabel, cubeLabel, inUse, mamiCube, STAGE_KEY, useStore, type Stage, type Store } from "../store";

export const STEPS = ["Arms", "Cameras", "Cubes"] as const;

export interface Missing {
  step: number; // where in the setup it is done
  text: string;
}

export function setStage(setupStage: Stage): void {
  try {
    sessionStorage.setItem(STAGE_KEY, setupStage);
  } catch {
    /* ignore */
  }
  if (setupStage === "steps") useStore.setState({ setupStage, setupStep: Math.max(0, nextStep(useStore.getState())) });
  else useStore.setState({ setupStage });
}

/** The demo has nothing to set up but its axes, and nothing goes on before one arm or two was decided. */
export function stageOf(s: Store): Stage {
  if (!s.state) return "kind";
  if (s.state.mock) return s.setupStage === "axes" ? "axes" : "kind";
  return s.setupStage === "steps" && s.state.layout?.chosen === false ? "layout" : s.setupStage;
}

/** A cube is ready when its tags are known; the world cube also has to stand in its place. */
export function cubeReady(s: Store, cube: string): boolean {
  const world = s.config?.world.cube ?? "world";
  return !!s.config?.cubes[cube] && (cube !== world || !!s.config.world.confirmed);
}

/** The cubes tele-op cannot do without: one on each MAMI in use, and the world cube. */
export function neededCubes(s: Store): string[] {
  return [...inUse(s.state).mamis.map((m) => mamiCube(s.config, m)), s.config?.world.cube ?? "world"];
}

/** What tele-op still needs, in the order of the setup. */
export function missing(s: Store): Missing[] {
  if (!s.state || !s.config) return [];
  const out: Missing[] = [];
  const { arms } = inUse(s.state);
  for (const a of arms) {
    const arm = armLabel(a).toLowerCase();
    const cfg = s.config.arms[a];
    const st = s.state.arms[a];
    if (!cfg?.port) out.push({ step: 0, text: `choose the USB port of the ${arm}` });
    else if (!cfg.calibrated) out.push({ step: 0, text: `${cfg.motor_ids ? "" : "assign the servos and "}calibrate the joints of the ${arm}` });
    else if (!st.connected) out.push({ step: 0, text: st.error ? `${arm}: ${st.error}` : `the ${arm} is connecting` });
  }
  if (!s.state.cams.pov) out.push({ step: 1, text: "choose the main camera" });
  for (const c of neededCubes(s)) if (!cubeReady(s, c)) out.push({ step: 2, text: s.config.cubes[c] ? "set the place of the world cube" : `calibrate the cube: ${cubeLabel(c)}` });
  return out;
}

/** A camera's card is green: a MAMI's camera reads its gripper, the others know their lens. */
export function cameraDone(s: Store, role: string): boolean {
  const cam = s.state?.cams[role];
  return !!cam && (role.startsWith("wrist_") || !!cam.calibrated); // a MAMI's gripper calibrates itself as it is used
}

/** Is everything there that a step has to provide? */
export function stepDone(s: Store, step: number): boolean {
  if (!s.state || !s.config || s.state.layout?.chosen === false) return false;
  const { arms, mamis } = inUse(s.state);
  if (step === 0) return arms.length > 0 && arms.every((a) => s.state!.arms[a].connected && s.config!.arms[a]?.calibrated);
  if (step === 1) return !!s.state.cams.pov && mamis.every((m) => cameraDone(s, `wrist_${m}`));
  return neededCubes(s).every((c) => cubeReady(s, c));
}

/** Everything in a step is green, also what it could do without. */
export function stepFull(s: Store, step: number): boolean {
  return stepDone(s, step) && (step !== 1 || ["pov", ...inUse(s.state).arms.map((a) => `robot_${a}`)].every((r) => cameraDone(s, r)));
}

/** The first step with something left to do, -1 when there is none. */
export const nextStep = (s: Store) => STEPS.findIndex((_, i) => !stepDone(s, i));
