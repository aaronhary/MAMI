import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { bridge } from "../lib/bridge";
import { goTo } from "../lib/screens";
import { missing, setStage, stageOf, stepDone, STEPS } from "../lib/setup";
import { capital, useStore } from "../store";
import { ArmsStep } from "./SetupArms";
import { CamerasStep } from "./SetupCameras";
import { CubesStep } from "./SetupCubes";
import { Check } from "./SetupParts";
import { AxesQuestion, KindQuestion, LayoutQuestion } from "./SetupStart";

/** The three steps. Any of them can be opened. The X starts the setup from scratch, after a confirmation: layout, arm
 * ports, camera roles and the world cube's place are put aside (config/backup/); calibration files with their servos,
 * lenses, cubes and grippers stay. */
function StepsBar() {
  const step = useStore((s) => s.setupStep);
  const done = useStore((s) => STEPS.map((_, i) => (stepDone(s, i) ? 1 : 0)).join(""));
  const [sure, setSure] = useState(false);
  const [busy, setBusy] = useState(false);
  const reset = async () => {
    setBusy(true);
    const ok = await bridge.act("setup.reset");
    setBusy(false);
    setSure(false);
    if (!ok) return; // a note says why
    useStore.setState({ setupStep: 0 });
    setStage("kind");
  };
  return (
    <div className="stepsbar">
      <button className="iconbtn" title="Cancel: start the setup from scratch" aria-label="Cancel the setup" disabled={busy} onClick={() => setSure(!sure)}>
        <svg viewBox="0 0 24 24">
          <path d="M6 6l12 12M18 6 6 18" />
        </svg>
      </button>
      {sure ? (
        <div className="sure">
          <span>Start the setup from scratch? Calibration files and servo assignments stay.</span>
          <button className="comic small outline" onClick={() => setSure(false)}>
            No
          </button>
          <button className="comic small primary" disabled={busy} onClick={() => void reset()}>
            {busy ? "One moment…" : "Start over"}
          </button>
        </div>
      ) : (
        <ol className="steps">
          {STEPS.map((name, i) => {
            const ok = done[i] === "1";
            return (
              <li key={name} className={`${i === step ? "on" : ""}${ok ? " done" : ""}`}>
                <button aria-current={i === step ? "step" : undefined} onClick={() => useStore.setState({ setupStep: i })}>
                  <span className="no">{ok ? <Check /> : i + 1}</span>
                  {name}
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

/** Back on the left; Next, or GO! on the last step, on the right. Greyed out, it says what is still missing. */
function StepsNav() {
  const step = useStore((s) => s.setupStep);
  const armsLeft = useStore((s) => missing(s).filter((m) => m.step === 0).map((m) => m.text).join("; "));
  const left = useStore((s) => missing(s).map((m) => m.text).join("; "));
  const why = step === 0 ? armsLeft : step === 2 ? left : "";
  const last = step === STEPS.length - 1;
  return (
    <footer className="setupfoot">
      {step > 0 && (
        <button className="comic outline" onClick={() => useStore.setState({ setupStep: step - 1 })}>
          Back
        </button>
      )}
      <span className="gap" />
      <button
        className="comic primary"
        disabled={!!why}
        title={why ? capital(why) : undefined}
        onClick={() => (last ? goTo("teleop") : useStore.setState({ setupStep: step + 1 }))}
      >
        {last ? "GO!" : "Next"}
      </button>
    </footer>
  );
}

function Steps() {
  const step = useStore((s) => s.setupStep);
  const [arrived, setArrived] = useState(false); // cameras and 3D pictures start when the card stands still
  useEffect(() => {
    const t = setTimeout(() => setArrived(true), 620);
    return () => clearTimeout(t);
  }, []);
  return (
    <>
      <StepsBar />
      <div className="setupbody" key={step}>
        {step === 0 ? <ArmsStep /> : !arrived ? null : step === 1 ? <CamerasStep /> : <CubesStep />}
      </div>
      <StepsNav />
    </>
  );
}

/** A card floating over the left two thirds of the 3D scene, which makes room for it (scene/Scene.tsx). */
export function SetupScreen({ leaving }: { leaving: boolean }) {
  const ready = useStore((s) => s.state != null && s.config != null);
  const conn = useStore((s) => s.conn);
  const live = useStore(stageOf);
  const [stage, setShown] = useState(live); // it keeps its question while it slides out
  if (!leaving && stage !== live) setShown(live);
  const card = useRef<HTMLElement>(null);
  const [here, setHere] = useState(false); // it starts out of view and slides in
  useLayoutEffect(() => {
    void card.current?.offsetWidth; // the browser has to have seen it there
    setHere(true);
  }, []);
  const size = useStore((s) => (stageOf(s) === "steps" ? STEPS[s.setupStep].toLowerCase() : "question")); // the card grows with what is in it
  useEffect(() => {
    if (conn === "open") void bridge.fetchHardware(useStore.getState().hardware == null);
  }, [conn]);
  if (!ready) return null;
  return (
    <section ref={card} className={`setup at-${size}${leaving || !here ? " away" : ""}`} aria-label="Setup" inert={leaving}>
      {stage === "kind" ? <KindQuestion /> : stage === "axes" ? <AxesQuestion /> : stage === "layout" ? <LayoutQuestion /> : <Steps />}
    </section>
  );
}
