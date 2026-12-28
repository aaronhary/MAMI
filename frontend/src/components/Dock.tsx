import { useEffect, useState } from "react";
import { bridge } from "../lib/bridge";
import { missing } from "../lib/setup";
import { armLabel, inUse, isSingle, useStore, type Screen } from "../store";

function isEditable(el: Element | null): boolean {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (el as HTMLElement).isContentEditable;
}

/**
 * Space = hold to engage (lead mode, deadman) and losing focus releases it; with ENGAGE clicked on, Space lets go.
 * Esc = e-stop from anywhere (and only that). A hidden page always lets go: its heartbeat timer is throttled.
 */
export function useKeyboardControls(): void {
  useEffect(() => {
    let spaceDown = false;
    const down = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (e.repeat) return; // holding Esc must never escalate to torque off
        bridge.estop();
        return;
      }
      if (e.code === "Space" && !isEditable(document.activeElement)) {
        e.preventDefault();
        if (e.repeat || spaceDown) return;
        const st = useStore.getState();
        if (st.engageHeld || st.engageArming) return bridge.stopEngage();
        if (st.state?.mode !== "lead" || !st.token.you) return;
        spaceDown = true;
        bridge.startEngage();
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space" && !isEditable(document.activeElement)) e.preventDefault(); // not also a click on the focused button
      if (e.code === "Space" && spaceDown) {
        spaceDown = false;
        bridge.stopEngage();
      }
    };
    const lost = () => {
      if (spaceDown) {
        spaceDown = false;
        bridge.stopEngage();
      }
    };
    const vis = () => {
      if (document.visibilityState === "visible") return;
      lost();
      bridge.unlatch();
    };
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up, true);
    window.addEventListener("blur", lost);
    document.addEventListener("visibilitychange", vis);
    return () => {
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up, true);
      window.removeEventListener("blur", lost);
      document.removeEventListener("visibilitychange", vis);
    };
  }, []);
}

/** Why the arms are not moving although engaged (tracking lost, out of reach, ...). */
function useHoldReason(): string | null {
  return useStore((s) => {
    for (const a of Object.values(s.state?.arms ?? {}))
      if (a.selected !== false && a.torque && a.hold_reason && !["idle", "released"].includes(a.hold_reason))
        return isSingle(s.state) ? a.hold_reason.replace(/MAMI (left|right)/, "MAMI") : a.hold_reason;
    return null;
  });
}

/** What the setup still has to provide before the arms can follow. With two arms, one of them is enough. */
function useMissing(): string | null {
  return useStore((s) => {
    const some = inUse(s.state).arms.some((a) => s.state!.arms[a].connected);
    return missing(s).find((m) => m.step > 0 || !some)?.text ?? null;
  });
}

/** One click and the arms follow the MAMIs, the next click and they hold. */
export function FollowButton({ side }: { side?: boolean }) {
  const mode = useStore((s) => s.state?.mode);
  const engaged = useStore((s) => s.state?.engaged ?? false);
  const held = useStore((s) => s.engageHeld);
  const arming = useStore((s) => s.engageArming);
  const you = useStore((s) => s.token.you);
  const estop = useStore((s) => s.state?.estop ?? "off");
  const missing = useMissing();
  const rec = useStore((s) => s.state?.rec.state === "recording");
  const holdReason = useHoldReason();
  const on = held || arming;
  const blocked = !you
    ? engaged
      ? "engaged by another client"
      : "view only"
    : estop !== "off"
      ? "e-stop: reset it first"
      : missing
        ? missing
        : rec && mode !== "lead"
          ? "stop the recording first"
          : null;
  const note = held && engaged ? (holdReason ?? "arms follow the MAMIs") : on ? "connecting…" : (blocked ?? "leader–follower off");
  return (
    <button
      className={`comic dockbtn follow${side ? " side" : ""}${on ? " on" : ""}`}
      disabled={!on && blocked != null}
      aria-pressed={on}
      title={on ? "click (or press Space): the arms stop following and hold" : "click: the arms follow the MAMIs until you click again (turns torque on)"}
      onClick={() => {
        // relative following starts from where the MAMI lies: first show the start pose (EngagePrompt)
        if (!on && !useStore.getState().state?.control.lead.absolute) useStore.setState({ engageAsk: true });
        else void bridge.toggleEngage();
      }}
    >
      {on ? "Disengage" : "Engage"}
      <span className="note">{note}</span>
    </button>
  );
}

export function EstopButton({ small }: { small?: boolean }) {
  const estop = useStore((s) => s.state?.estop ?? "off");
  const you = useStore((s) => s.token.you);
  return (
    <>
      <button
        className={`comic halt ${small ? "small" : "estopbtn"}`}
        onClick={() => bridge.estop()}
        title={estop === "off" ? "E-STOP (Esc): arms hold. Press again: torque off, the arms drop!" : "press again: torque OFF (the arms drop)"}
      >
        {estop === "off" ? "E-Stop" : estop === "hold" ? "Torque off?" : "Torque off"}
      </button>
      {estop !== "off" && (
        <button className={`comic outline${small ? " small" : " estopbtn"}`} disabled={!you} onClick={() => void bridge.act("estop", { action: "reset" })}>
          Reset
        </button>
      )}
    </>
  );
}

export function fmtTime(s: number): string {
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}

/** Record, then stop, then save or discard: always the button(s) that come next. */
export function RecordButton() {
  const rec = useStore((s) => s.state?.rec);
  const you = useStore((s) => s.token.you);
  const task = useStore((s) => s.settings.task);
  const unready = useStore((s) => {
    if (s.state?.rec.source !== "arms") return null;
    const off = inUse(s.state).arms.filter((a) => !s.state!.arms[a]?.connected);
    return off.length ? `${off.map(armLabel).join(" and ")} not connected` : null;
  });
  const [stopping, setStopping] = useState(false);
  if (!rec) return null;
  const cls = "comic dockbtn";
  const stop = async () => {
    setStopping(true); // takes a moment: the last frames are still being written
    await bridge.act("rec.stop");
    setStopping(false);
  };
  const start = async () => {
    if (rec.state === "idle" && !(await bridge.act("rec.arm", { task: task.trim() || "demo" }))) return;
    await bridge.act("rec.start");
  };
  if (rec.state === "recording")
    return (
      <button className={`${cls} on`} disabled={!you || stopping} onClick={() => void stop()}>
        {stopping ? "Stopping" : "■ Stop"}
        <span className="note time">{stopping ? "writing the video…" : fmtTime(rec.t_s)}</span>
      </button>
    );
  if (rec.state === "stopped")
    return (
      <div className="pair">
        <button className={`${cls} on`} disabled={!you} onClick={() => void bridge.act("rec.save")}>
          Save
        </button>
        <button className={cls} disabled={!you} onClick={() => void bridge.act("rec.discard")}>
          Discard
        </button>
      </div>
    );
  if (rec.state === "saving")
    return (
      <button className={cls} disabled>
        Saving
        <span className="note">checking the episode…</span>
      </button>
    );
  const blocked = !you ? "view only" : unready;
  return (
    <button className={cls} disabled={blocked != null} onClick={() => void start()}>
      <span className="dot">●</span> Record
      <span className="note">{blocked ?? (task.trim() || "demo")}</span>
    </button>
  );
}

/** Bottom middle of TELE-OP and DATA: what the screen does, with the e-stop beside it. */
export function Dock({ screen }: { screen: Screen }) {
  const arms = useStore((s) => s.state?.rec.source === "arms");
  const loaded = useStore((s) => s.state != null);
  if (!loaded) return null;
  return (
    <div className="dock">
      <div className="wing left">{screen === "data" && arms && <FollowButton side />}</div>
      <div className="main" key={screen}>
        {screen === "teleop" ? <FollowButton /> : <RecordButton />}
      </div>
      <div className="wing">
        <EstopButton />
      </div>
    </div>
  );
}
