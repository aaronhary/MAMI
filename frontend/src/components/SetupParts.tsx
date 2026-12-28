import type { ReactNode } from "react";
import { bridge } from "../lib/bridge";
import { useStore } from "../store";
import { Tip } from "./Tip";

/** Nothing in the setup may change while the arms follow or an episode records. */
export function useLocked(): string | null {
  return useStore((s) => (!s.token.you ? "view only" : s.state?.engaged ? "release the arms first" : s.state?.rec.state === "recording" ? "stop the recording first" : null));
}

/** Calibrated, done: the one green thing. */
export function Check({ small }: { small?: boolean }) {
  return (
    <svg className={`check${small ? " small" : ""}`} viewBox="0 0 24 24" role="img" aria-label="done">
      <path d="M5 12.5 10 17.5 19.5 7" />
    </svg>
  );
}

export function Field({ label, tip, children }: { label: string; tip?: string; children: ReactNode }) {
  return (
    <>
      <span className="k">
        {label}
        {tip && <Tip>{tip}</Tip>}
      </span>
      <div className="v">{children}</div>
    </>
  );
}

/** Starts a calibration. Green with a check mark once it is done; `next` marks the one to do now. */
export function CalButton(props: { label: string; done: boolean; next?: boolean; hint: string; cmd: string; args: Record<string, string>; needs?: string | null }) {
  const { label, done, next, hint, cmd, args, needs } = props;
  const locked = useLocked() ?? needs ?? null;
  return (
    <button
      className={`cal${done ? " done" : next ? " next" : ""}`}
      disabled={locked != null}
      title={locked ?? `${hint}${done ? " Done. Click to do it again." : ""}`}
      onClick={() => void bridge.act(cmd, args)}
    >
      {done && <Check small />}
      {label}
    </button>
  );
}

export function Rescan() {
  const scanning = useStore((s) => s.scanning);
  return (
    <button
      className={`iconbtn rescan${scanning ? " busy" : ""}`}
      disabled={scanning}
      title="Look for newly plugged in devices"
      aria-label="Rescan"
      onClick={() => void bridge.fetchHardware(true)}
    >
      <svg viewBox="0 0 24 24">
        <path d="M20 11a8 8 0 1 0-.6 4M20 4v7h-7" />
      </svg>
    </button>
  );
}
