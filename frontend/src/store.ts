import { create } from "zustand";
import { capital, roleLabel as labelOf } from "./labels";
import type { ArmState, Config, EventMsg, Hardware, Hello, LogLine, ReplayData, State, TokenInfo } from "./lib/proto";

export interface Settings {
  bridgeUrl: string; // "" = same origin as the page
  effects: boolean;
  camOrder: string[];
  task: string;
  showTrails: boolean;
  showReach: boolean; // the arms' working space
  armColors: Record<string, string>; // arm name -> #rrggbb; arms not listed are black
}

const SETTINGS_KEY = "mami-lab.settings";

function defaultBridge(): string {
  if (typeof location === "undefined") return "";
  // A static HF Space (https) can only reach the bridge on the Mac itself (mixed content rules).
  if (location.protocol === "file:" || location.hostname.endsWith(".hf.space")) return "http://localhost:8000";
  return "";
}

function loadSettings(): Settings {
  const base: Settings = {
    bridgeUrl: defaultBridge(),
    effects: true,
    camOrder: [],
    task: "pick up the cube",
    showTrails: true,
    showReach: true,
    armColors: {},
  };
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw) return { ...base, ...JSON.parse(raw) };
  } catch {
    /* private mode */
  }
  return base;
}

export const ARM_BLACK = "#0d0d10";
export const armColor = (s: Settings, arm: string) => s.armColors[arm] ?? ARM_BLACK;

export interface Toast {
  id: number;
  title: string;
  body: string;
  kind: "info" | "warn" | "halt";
  action?: { label: string; line: string };
  ttl_ms: number;
}

/** An arm left out of a single-arm layout is hidden, unless it still has torque: never hide a live arm. */
export const armShown = (a: ArmState) => a.selected !== false || a.torque;

/** A MAMI is in use when it leads a controlled arm: the single-arm layout uses one. */
export function mamiShown(s: State | null, name: string): boolean {
  if (!s) return true;
  const arm = s.arms[s.control.lead.mapping?.[name] ?? name];
  return !arm || arm.selected !== false;
}

export interface InUse {
  arms: string[];
  mamis: string[];
}

/** The arms and MAMIs of the layout: all, or the single arm and the MAMI that leads it. */
export function inUse(s: State | null): InUse {
  const arms = Object.entries(s?.arms ?? {});
  return { arms: arms.filter(([, a]) => a.selected !== false).map(([n]) => n), mamis: Object.keys(s?.mamis ?? {}).filter((m) => mamiShown(s, m)) };
}

export function useInUse(): InUse {
  const key = useStore((s) => {
    const u = inUse(s.state);
    return `${u.arms.join(",")}|${u.mamis.join(",")}`;
  });
  const [arms, mamis] = key.split("|").map((x) => (x ? x.split(",") : []));
  return { arms, mamis };
}

/** The cameras that matter on a screen. While collecting data: exactly those that are recorded. */
export function shownRoles(s: State | null, screen: Screen): string[] {
  if (!s) return [];
  const { mamis } = inUse(s);
  return Object.keys(s.cams).filter((r) => {
    if (r === "pov" || r.startsWith("pov_")) return true; // every overview camera
    const [kind, side] = [r.slice(0, r.indexOf("_")), r.slice(r.indexOf("_") + 1)];
    if (kind === "wrist") return mamis.includes(side) && !(screen === "data" && s.rec.source === "arms");
    return s.arms[side]?.selected !== false && !(screen === "data" && s.rec.source === "mami");
  });
}

export { capital };

/** One arm and one MAMI: they are called just that, not left or right. */
export const isSingle = (s: State | null) => (s?.layout?.arms ?? "dual") !== "dual";
export const roleLabel = (role: string) => labelOf(role, isSingle(useStore.getState().state));
export const armLabel = (arm: string) => roleLabel(`robot_${arm}`);
export const mamiLabel = (mami: string) => roleLabel(`wrist_${mami}`);

/** The cube on a MAMI. */
export const mamiCube = (c: Config | null, mami: string) => Object.entries(c?.mami.cubes ?? {}).find(([, m]) => m === mami)?.[0] ?? `mami_${mami}`;

export function cubeLabel(cube: string): string {
  const c = useStore.getState().config;
  const mami = c?.mami.cubes[cube] ?? (cube.startsWith("mami_") ? cube.slice(5) : null);
  if (mami) return mamiLabel(mami);
  return cube === (c?.world.cube ?? "world") ? "World cube" : cube === "calib" ? "Arm cube" : capital(cube.replaceAll("_", " "));
}

/** What a calibration is called on the screen. */
export function calibLabel(kind: string, target: string): string {
  switch (kind) {
    case "joints":
      return `Joints · ${armLabel(target)}`;
    case "gripper":
      return `Gripper · ${armLabel(target)}`;
    case "servos":
      return `Servos · ${armLabel(target)}`;
    case "base":
      return `Position · ${armLabel(target)}`;
    case "intrinsics":
      return `Lens · ${roleLabel(target)} camera`;
    case "cube":
      return `Cube · ${cubeLabel(target)}`;
    case "refine":
      return `Cube fine-tuning · ${cubeLabel(target)}`;
    case "world":
      return "Place of the world cube";
    default:
      return `Gripper · ${mamiLabel(target)}`;
  }
}

export type ViewPreset = "orbit" | "pov";
export type Screen = "setup" | "teleop" | "data";

export interface Store {
  conn: "connecting" | "open" | "closed";
  connError: string | null;
  hello: Hello | null;
  state: State | null;
  config: Config | null;
  token: TokenInfo;
  logs: LogLine[];
  logSeq: number;
  settings: Settings;
  settingsOpen: boolean;
  enlarged: string | null;
  toasts: Toast[];
  view: ViewPreset;
  viewSeq: number;
  replay: ReplayData | null;
  replayT: number;
  engageHeld: boolean; // this client is sending the engage heartbeat
  engageArming: boolean; // ENGAGE was clicked: switching to lead mode and turning torque on
  engageAsk: boolean; // ENGAGE was clicked: showing where to lay the MAMI before the arms follow
  booted: boolean;
  screen: Screen;
  setupStage: Stage;
  setupStep: number; // 0 arms, 1 cameras, 2 cubes
  hardware: Hardware | null;
  scanning: boolean; // looking for ports and cameras
  setSettings: (p: Partial<Settings>) => void;
  pushLog: (l: LogLine | LogLine[]) => void;
  pushToast: (t: Omit<Toast, "id">) => void;
  dropToast: (id: number) => void;
  setView: (v: ViewPreset) => void;
  onEvent: (e: EventMsg) => void;
}

/** The setup: demo or hardware, then 5 axes or 6, then (the hardware only) one arm or two, then its three steps. */
export type Stage = "kind" | "axes" | "layout" | "steps";
export const STAGE_KEY = "mami-lab.setup";

/** Where the setup was left in this window: loading the page again does not start over. */
function savedStage(): Stage {
  try {
    const s = sessionStorage.getItem(STAGE_KEY);
    return s === "axes" || s === "layout" || s === "steps" ? s : "kind";
  } catch {
    return "kind";
  }
}

let toastId = 1;
const MAX_LOGS = 800;

export const useStore = create<Store>((set, get) => ({
  conn: "connecting",
  connError: null,
  hello: null,
  state: null,
  config: null,
  token: { holder: null, you: false },
  logs: [],
  logSeq: 0,
  settings: loadSettings(),
  settingsOpen: false,
  enlarged: null,
  toasts: [],
  view: "orbit",
  viewSeq: 0,
  replay: null,
  replayT: 0,
  engageHeld: false,
  engageArming: false,
  engageAsk: false,
  booted: false,
  screen: "setup",
  setupStage: savedStage(),
  setupStep: 0,
  hardware: null,
  scanning: false,
  setSettings: (p) => {
    const s = { ...get().settings, ...p };
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
    } catch {
      /* ignore */
    }
    set({ settings: s });
  },
  pushLog: (l) => {
    const add = Array.isArray(l) ? l : [l];
    const logs = get().logs.concat(add);
    set({ logs: logs.length > MAX_LOGS ? logs.slice(logs.length - MAX_LOGS) : logs, logSeq: get().logSeq + add.length });
  },
  pushToast: (t) => {
    const id = toastId++;
    set({ toasts: [...get().toasts.slice(-3), { ...t, id }] });
    if (t.ttl_ms > 0) setTimeout(() => get().dropToast(id), t.ttl_ms);
  },
  dropToast: (id) => set({ toasts: get().toasts.filter((t) => t.id !== id) }),
  setView: (v) => set({ view: v, viewSeq: get().viewSeq + 1 }),
  onEvent: (e) => {
    const { pushToast, hello } = get();
    switch (e.name) {
      case "token.changed": {
        const me = hello?.client_id;
        set({ token: { ...get().token, holder: e.data.holder, you: e.data.holder === me } });
        break;
      }
      case "token.request":
        if (get().token.you)
          pushToast({
            title: "CONTROL REQUEST",
            body: `${e.data.from} asks for the control token.`,
            kind: "warn",
            action: { label: "HAND OVER", line: `token grant ${e.data.from}` },
            ttl_ms: 15000,
          });
        break;
      case "episode.saved": {
        const qa = e.data?.qa;
        pushToast({
          title: qa?.ok ? "EPISODE SAVED" : "EPISODE SAVED · QA FLAGS",
          body: qa?.ok ? `${e.data.session}: QA ok` : `${e.data.session}: ${(qa?.flags ?? []).join("; ")}`,
          kind: qa?.ok ? "info" : "warn",
          ttl_ms: qa?.ok ? 5000 : 12000,
        });
        break;
      }
      case "calib.saved":
        if (get().screen === "setup") break; // it turns green there
        pushToast({ title: "CALIBRATION SAVED", body: calibLabel(String(e.data?.kind ?? ""), String(e.data?.target ?? "")), kind: "info", ttl_ms: 3000 });
        break;
      case "episode.error":
        pushToast({ title: "EXPORT FAILED", body: String(e.data?.error ?? ""), kind: "halt", ttl_ms: 15000 });
        break;
      case "control.estop":
        if (e.data?.state === "off") {
          pushToast({ title: "E-STOP RESET", body: "Motion commands accepted again.", kind: "info", ttl_ms: 3000 });
          break;
        }
        pushToast({
          title: e.data?.state === "torque_off" ? "E-STOP · TORQUE OFF" : "E-STOP · HOLD",
          body: e.data?.state === "torque_off" ? "Torque disabled on all arms." : "All arms hold position. Press again to cut torque.",
          kind: "halt",
          ttl_ms: 6000,
        });
        break;
      case "control.control.error":
        pushToast({ title: "CONTROL ERROR", body: String(e.data?.msg ?? ""), kind: "halt", ttl_ms: 10000 });
        break;
      case "control.deadman":
        if (get().engageHeld) break; // a late heartbeat: the arms held for a moment and go on
        pushToast({ title: "DEADMAN", body: "Engage released (no heartbeat). Arms hold.", kind: "warn", ttl_ms: 4000 });
        break;
      default:
        break;
    }
  },
}));

// --------------------------------------------------------------------------- URL helpers
export function httpBase(): string {
  const b = useStore.getState().settings.bridgeUrl.trim().replace(/\/$/, "");
  return b || location.origin;
}
export function wsBase(): string {
  return httpBase().replace(/^http/, "ws");
}
