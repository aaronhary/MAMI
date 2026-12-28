import { bridge } from "../lib/bridge";
import { useStore } from "../store";
import { Plate } from "./Hud";
import { ViewCube } from "./ViewCube";

export function TopRight() {
  return (
    <div className="topright">
      <button className="iconbtn gear" onClick={() => useStore.setState({ settingsOpen: true })} title="Settings" aria-label="Settings">
        <svg viewBox="0 0 24 24">
          <circle cx="12" cy="12" r="3" />
          <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z" />
        </svg>
      </button>
      <ViewCube />
    </div>
  );
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const drop = useStore((s) => s.dropToast);
  return (
    <div className="toast-stack">
      {toasts.map((t) => (
        <Plate key={t.id} caption={t.title} primary={t.kind === "warn"} halt={t.kind === "halt"} className="toast">
          {t.body && <div>{t.body}</div>}
          <div className="row" style={{ justifyContent: "flex-end" }}>
            {t.action && (
              <button
                className="comic small primary"
                onClick={() => {
                  void bridge.run(t.action!.line);
                  drop(t.id);
                }}
              >
                {t.action.label}
              </button>
            )}
            <button className="hbtn" onClick={() => drop(t.id)}>
              DISMISS
            </button>
          </div>
        </Plate>
      ))}
    </div>
  );
}
