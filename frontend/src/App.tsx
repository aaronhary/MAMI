import { Guard } from "./components/Guard";
import { useEffect, useState } from "react";
import { Boot } from "./components/Boot";
import { CalibrationWindow } from "./components/Calibrate";
import { PlayWindow } from "./components/PlayWizard";
import { EngagePrompt } from "./components/EngagePrompt";
import { CameraStrip } from "./components/CameraStrip";
import { DataScreen } from "./components/Data";
import { Dock, useKeyboardControls } from "./components/Dock";
import { Effects } from "./components/Effects";
import { TopNav } from "./components/Nav";
import { ReplayPanel } from "./components/Replay";
import { SettingsWindow } from "./components/Settings";
import { SetupScreen } from "./components/Setup";
import { Toasts, TopRight } from "./components/Status";
import { Terminal } from "./components/Terminal";
import { bridge } from "./lib/bridge";
import { Scene } from "./scene/Scene";
import { useStore, type Screen } from "./store";

const MOVE_MS = 900; // the 3D scene has reached its place by then

/** On the page while `on`, from `wait` ms after it came until the scene has moved on: time enough to fade in and out. */
function useStay(on: boolean, wait = 0): boolean {
  const [late, setLate] = useState(on);
  useEffect(() => {
    const t = setTimeout(() => setLate(on), on ? wait : MOVE_MS);
    return () => clearTimeout(t);
  }, [on, wait]);
  return late || (on && !wait);
}

/** The 3D scene is behind all three screens. Changing the screen moves it into its place, the rest fades over it. */
function Desktop() {
  const screen = useStore((s) => s.screen);
  const setup = screen === "setup";
  const [hud, setHud] = useState<Screen>(setup ? "teleop" : screen); // tele-op or data: keeps its look while it fades out
  if (!setup && hud !== screen) setHud(screen);
  const card = useStay(setup);
  const controls = useStay(!setup);
  const strip = useStay(!setup, MOVE_MS); // the pictures take the browser a moment: not while the scene moves
  const data = useStay(screen === "data" || (setup && hud === "data"));
  return (
    <div className={`layer z-hud screen-${screen}`}>
      <div className="hud" inert={setup}>
        {strip && <CameraStrip screen={hud} />}
        <Terminal />
        {controls && <Dock screen={hud} />}
        {data && (
          <div className={`fader${hud === "data" ? "" : " out"}`} inert={hud !== "data"}>
            <DataScreen />
          </div>
        )}
      </div>
      {card && <SetupScreen leaving={!setup} />}
      <TopRight />
      <TopNav />
      <Toasts />
    </div>
  );
}

export function App() {
  useKeyboardControls();
  useEffect(() => {
    bridge.connect();
  }, []);
  return (
    <>
      <Guard name="3D view" quiet>
        <Scene />
      </Guard>
      <Effects />
      <Guard name="app">
        <Desktop />
      </Guard>
      <Guard name="replay">
        <ReplayPanel />
      </Guard>
      <Guard name="calibration">
        <CalibrationWindow />
      </Guard>
      <Guard name="settings">
        <SettingsWindow />
      </Guard>
      <Guard name="joint play">
        <PlayWindow />
      </Guard>
      <Guard name="engage">
        <EngagePrompt />
      </Guard>
      <Boot />
    </>
  );
}
