import { useState, type ReactNode } from "react";
import { bridge } from "../lib/bridge";
import { goTo } from "../lib/screens";
import { setStage } from "../lib/setup";
import { isSingle, mamiCube, useStore, type Store } from "../store";
import { useLocked } from "./SetupParts";

/** Rendered pictures of the arms: one or two followers, with 5 or 6 axes. */
const picture = (axes: number, dual = false) => <img src={`./setup/arm${dual ? "s" : ""}${axes === 6 ? 6 : 5}.webp`} alt="" draggable={false} />;

function Choice({ title, sub, busy, off, why, onClick, children }: { title: string; sub: string; busy?: boolean; off: boolean; why?: string; onClick: () => void; children: ReactNode }) {
  return (
    <button className={`choice${busy ? " busy" : ""}`} aria-label={title} disabled={off} title={why} onClick={onClick}>
      {children}
      <b>{title}</b>
      <small>{busy ? "One moment…" : sub}</small>
    </button>
  );
}

/** The first question. Then come the axes; the hardware has one more question after that. */
export function KindQuestion() {
  const mock = useStore((s) => s.state?.mock ?? false);
  const locked = useLocked();
  const [busy, setBusy] = useState<"demo" | "hardware" | null>(null);
  const choose = async (demo: boolean) => {
    if (demo !== mock) {
      setBusy(demo ? "demo" : "hardware");
      const ok = await bridge.act("demo", { on: demo });
      setBusy(null);
      if (!ok) return; // a note says why
    }
    setStage("axes");
  };
  const props = (demo: boolean) => {
    const why = demo !== mock ? (locked ?? undefined) : undefined; // what runs already can always be entered
    return { off: busy != null || why != null, why, onClick: () => void choose(demo) };
  };
  return (
    <div className="question">
      <Choice title="Demo" sub="Everything is simulated. Have a look around." busy={busy === "demo"} {...props(true)}>
        <svg viewBox="0 0 24 24">
          <path d="M3 4h18v13H3zM8 21h8M12 17v4M10 7.8v5.4l4.6-2.7z" />
        </svg>
      </Choice>
      <Choice title="Actual hardware" sub="Your own arms, cameras and MAMIs." busy={busy === "hardware"} {...props(false)}>
        <svg viewBox="0 0 24 24">
          <path d="M9 2v6M15 2v6M6 8h12v3a6 6 0 0 1-12 0zM12 17v5" />
        </svg>
      </Choice>
    </div>
  );
}

/** The second question: which follower is built, the SO-101 as it comes or with the rotating elbow (a roll joint in the forearm). */
export function AxesQuestion() {
  const now = useStore((s) => s.state?.layout?.axes ?? 5);
  const mock = useStore((s) => s.state?.mock ?? false);
  const locked = useLocked();
  const [busy, setBusy] = useState<number | null>(null);
  const choose = async (axes: 5 | 6) => {
    if (axes !== now) {
      setBusy(axes);
      const ok = await bridge.act("arm.axes", { axes: String(axes) });
      if (ok) await settled((s) => s.state?.layout?.axes === axes && s.config?.axes === axes);
      setBusy(null);
      if (!ok) return; // a note says why
    }
    if (!mock) return setStage("layout");
    goTo("teleop");
    setStage("kind"); // back in SETUP, the demo starts with the first question again
  };
  const props = (axes: 5 | 6) => {
    const why = axes !== now ? (locked ?? undefined) : undefined; // what runs already can always be entered
    return { busy: busy === axes, off: busy != null || why != null, why, onClick: () => void choose(axes) };
  };
  return (
    <div className="question">
      <Choice title="5 axes" sub="The SO-101 as it comes." {...props(5)}>
        {picture(5)}
      </Choice>
      <Choice title="6 axes" sub="With the rotating elbow." {...props(6)}>
        {picture(6)}
      </Choice>
    </div>
  );
}

/** The one arm of a single setup: the one something is already set up for, else the first. */
function bestSingle(s: Store): string {
  if (isSingle(s.state)) return s.state!.layout!.arms;
  const score = (arm: string) => {
    const mami = Object.entries(s.state?.control.lead.mapping ?? {}).find(([, a]) => a === arm)?.[0] ?? arm;
    return (s.config?.arms[arm]?.port ? 4 : 0) + (s.config?.cubes[mamiCube(s.config, mami)] ? 2 : 0) + (s.state?.cams[`wrist_${mami}`] ? 1 : 0);
  };
  return Object.keys(s.state?.arms ?? {}).sort((a, b) => score(b) - score(a) || a.localeCompare(b))[0];
}

/** The state follows a command a moment later. */
async function settled(is: (s: Store) => boolean): Promise<void> {
  for (let i = 0; i < 40 && !is(useStore.getState()); i++) await new Promise((r) => setTimeout(r, 50));
}

/** The third question, for the hardware only. */
export function LayoutQuestion() {
  const now = useStore((s) => (s.state?.layout?.chosen === false ? "" : (s.state?.layout?.arms ?? "")));
  const axes = useStore((s) => s.state?.layout?.axes ?? 5);
  const several = useStore((s) => Object.keys(s.state?.arms ?? {}).length > 1);
  const locked = useLocked();
  const [busy, setBusy] = useState(false);
  const choose = async (arms: string) => {
    if (arms !== now) {
      setBusy(true);
      const ok = await bridge.act("arm.layout", { arms });
      if (ok) await settled((s) => s.state?.layout?.arms === arms && s.state.layout.chosen !== false);
      setBusy(false);
      if (!ok) return;
    }
    setStage("steps");
  };
  const props = (same: boolean) => ({ off: busy || (!same && locked != null), why: same ? undefined : (locked ?? undefined) });
  return (
    <div className="question">
      <Choice title="Single" sub="One arm and one MAMI." {...props(now !== "" && now !== "dual")} onClick={() => void choose(bestSingle(useStore.getState()))}>
        {picture(axes)}
      </Choice>
      <Choice title="Dual" sub="Two arms, a MAMI in each hand." {...props(now === "dual")} off={props(now === "dual").off || !several} onClick={() => void choose("dual")}>
        {picture(axes, true)}
      </Choice>
    </div>
  );
}
