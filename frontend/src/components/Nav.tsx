import { bridge } from "../lib/bridge";
import { goTo, SCREENS } from "../lib/screens";
import { nextStep, setStage, stageOf } from "../lib/setup";
import { inUse, shownRoles, useStore, type Screen } from "../store";
import { Pip } from "./Hud";

/** What still needs attention in the setup, for the mark on its tab. */
function useSetupIssue(): string | null {
  return useStore((s) => {
    const st = s.state;
    if (!st) return null;
    const { arms } = inUse(st);
    const off = arms.filter((a) => !st.arms[a]?.connected).length;
    const roles = shownRoles(st, "teleop");
    const dark = roles.filter((r) => !st.cams[r]?.opened).length;
    const out = [];
    if (off) out.push(`${arms.length - off} of ${arms.length} arms connected`);
    if (!roles.includes("pov")) out.push("no main camera");
    else if (dark) out.push(`${roles.length - dark} of ${roles.length} cameras running`);
    return out.join(", ") || null;
  });
}

/** The tab of the setup again: back to its first question. */
const open = (id: Screen) => (id === "setup" && useStore.getState().screen === id ? setStage("kind") : goTo(id));

/** Top middle: the three screens, and a note only when this window cannot control anything. */
export function TopNav() {
  const screen = useStore((s) => s.screen);
  const recording = useStore((s) => s.state?.rec.state === "recording");
  const issue = useSetupIssue();
  const ready = useStore((s) => s.screen === "setup" && stageOf(s) === "steps" && nextStep(s) < 0); // the setup is done: tele-op comes next
  return (
    <nav className="topnav" aria-label="Screen">
      <div className="tabs" role="tablist">
        {SCREENS.map(({ id, label, hint }) => (
          <button
            key={id}
            role="tab"
            aria-selected={screen === id}
            className={`tab${screen === id ? " on" : ""}${id === "teleop" && ready ? " next" : ""}`}
            disabled={recording && screen !== id}
            title={recording && screen !== id ? "Stop the recording first" : id === "setup" && issue ? issue : hint}
            onClick={() => open(id)}
          >
            {label}
            {id === "setup" && issue && screen !== "setup" && <Pip kind="warn" />}
            {id === "data" && recording && <span className="recdot" />}
          </button>
        ))}
      </div>
      <ControlNote />
    </nav>
  );
}

function ControlNote() {
  const conn = useStore((s) => s.conn);
  const token = useStore((s) => s.token);
  if (conn !== "open")
    return (
      <div className="navnote">
        <Pip kind="bad" /> Offline
      </div>
    );
  if (token.you) return null;
  return (
    <div className="navnote">
      View only
      <button className="comic small primary" onClick={() => void bridge.run("token take")} title={token.holder ? `${token.holder} has control` : "nobody has control"}>
        {token.holder ? "Request control" : "Take control"}
      </button>
    </div>
  );
}
