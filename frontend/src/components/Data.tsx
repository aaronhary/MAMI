import { useEffect, useState } from "react";
import type { RecSource, SessionInfo } from "../lib/proto";
import { setSource } from "../lib/screens";
import { httpBase, useStore } from "../store";
import { Pip, Plate, Segmented } from "./Hud";
import { openReplay } from "./Replay";
import { SetField } from "./Settings";
import { Tip } from "./Tip";

export function SourceSwitch() {
  const source = useStore((s) => s.state?.rec.source ?? "mami");
  const free = useStore((s) => s.token.you && ["idle", "armed"].includes(s.state?.rec.state ?? ""));
  return (
    <Segmented<RecSource>
      className="source"
      value={source}
      onChange={(v) => v !== source && void setSource(v)}
      options={[
        { value: "mami", label: "MAMIs", disabled: !free, title: "Position in space, gripper opening and cameras of the MAMIs" },
        { value: "arms", label: "Arms", disabled: !free, title: "Joint states and cameras of the arms" },
      ]}
    />
  );
}

function RecordingPlate() {
  const you = useStore((s) => s.token.you);
  const idle = useStore((s) => s.state?.rec.state === "idle");
  const repo = useStore((s) => s.state?.rec.dataset.repo_id ?? "");
  const task = useStore((s) => s.settings.task);
  const setSettings = useStore((s) => s.setSettings);
  return (
    <Plate caption="Recording" primary className="rec-plate">
      <label>
        <span className="k">
          Record from
          <Tip>MAMIs: their position in space, gripper opening and cameras; no arm is needed. Arms: the arms' joint states and cameras, while they follow the MAMIs or are moved by hand.</Tip>
        </span>
      </label>
      <SourceSwitch />
      <label>
        <span className="k">
          Task
          <Tip>Describe the movement in a few words. It is saved with every episode and is what a policy is trained to follow.</Tip>
        </span>
        <input className="field wide" value={task} placeholder="pick up the cube" onChange={(e) => setSettings({ task: e.target.value })} />
      </label>
      <label>
        <span className="k">
          Dataset
          <Tip>Episodes are added to this LeRobot dataset. MAMIs and arms each have their own. "local/…" stays on this computer.</Tip>
        </span>
        <SetField k="dataset.repo_id" value={repo} kind="text" wide disabled={!you || !idle} />
      </label>
    </Plate>
  );
}

const day = (id: string) => `${id.slice(6, 8)}.${id.slice(4, 6)}. ${id.slice(9, 11)}:${id.slice(11, 13)}`; // 20261215_143000

function Episodes() {
  const [list, setList] = useState<SessionInfo[]>([]);
  const exporting = useStore((s) => s.state?.rec.exporting ?? 0);
  const state = useStore((s) => s.state?.rec.state);
  useEffect(() => {
    if (state === "recording" || state === "saving") return;
    fetch(`${httpBase()}/api/episodes`)
      .then((r) => r.json())
      .then((l: SessionInfo[]) => setList(l))
      .catch(() => {});
  }, [state, exporting]);
  return (
    <Plate caption="Episodes" className="eps-plate">
      {exporting > 0 && <div className="exporting">adding {exporting} to the dataset…</div>}
      {!list.length && <div className="empty">none yet</div>}
      <ul>
        {list.map((e) => {
          const flags = e.qa && !e.qa.ok ? e.qa.flags.join("; ") : null;
          return (
            <li key={e.id}>
              <Pip kind={!e.qa ? "off" : flags ? "warn" : "ok"} title={flags ?? (e.qa ? "quality ok" : "not checked: never saved")} />
              <div className="what" title={flags ?? e.task}>
                <b>{e.task || "no task"}</b>
                <small>
                  {day(e.id)} · {Number(e.duration_s).toFixed(0)} s · {e.source === "arms" ? "arms" : "MAMIs"}
                </small>
              </div>
              <button className="iconbtn" title="Replay" aria-label={`replay ${e.id}`} onClick={() => void openReplay(e.id)}>
                <svg viewBox="0 0 24 24">
                  <path d="M7 4.5v15l12-7.5z" />
                </svg>
              </button>
            </li>
          );
        })}
      </ul>
    </Plate>
  );
}

export function DataScreen() {
  const ready = useStore((s) => s.state != null);
  if (!ready) return null;
  return (
    <div className="datacol">
      <RecordingPlate />
      <Episodes />
    </div>
  );
}
