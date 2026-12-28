import { useState } from "react";
import { bridge } from "../lib/bridge";
import { cameraDone } from "../lib/setup";
import { httpBase, roleLabel, useInUse, useStore } from "../store";
import { CameraTile } from "./CameraStrip";
import { Pip } from "./Hud";
import { CalButton, Check, useLocked } from "./SetupParts";
import { Tip } from "./Tip";

const TIPS: Record<string, string> = {
  pov: "Looks down on the table from behind you and tracks the MAMIs, so it has to see them and the world cube. Best on a tripod. Your iPhone can do this.",
  wrist: "The camera on the MAMI. It also reads how far the gripper is open: open and close the gripper fully once, and it knows.",
  robot: "The camera on the arm's gripper. Only needed to record episodes with the arms.",
  extra: "Another view of the table, on a tripod. It tracks the cubes too: when a hand hides a cube from one camera, another one goes on. It has to see the world cube once to know where it stands.",
};

/** One camera: which device it is, its picture, and what can be calibrated with it. Green when that is done.
 * An added overview camera can be taken away again. */
function CameraCard({ role, onRemove }: { role: string; onRemove?: () => void }) {
  const cam = useStore((s) => s.state?.cams[role]);
  const cameras = useStore((s) => s.hardware?.cameras);
  const assigned = useStore((s) => s.config?.camera_roles);
  const locked = useLocked();
  const uid = cam?.uid ?? "";
  const usedBy = (u: string) => Object.entries(assigned ?? {}).find(([r, c]) => c.uid === u && r !== role)?.[0];
  const kind = role === "pov" ? "pov" : role.split("_")[0];
  const name = `${roleLabel(role)} camera`;
  const lens = !!cam?.calibrated;
  const done = useStore((s) => cameraDone(s, role));
  const view = useStore((s) => s.state?.views?.[role]);
  const extra = role.startsWith("pov_");
  return (
    <section className={`camcard ${kind}${done ? " done" : ""}`} aria-label={name}>
      <header>
        <b>{name}</b>
        <Tip>{extra ? TIPS.extra : TIPS[kind]}</Tip>
        {done && <Check />}
        {extra && cam && (
          <span className="st" title={view?.placed ? "It knows where it stands: it tracks the cubes" : "Let it see the world cube once: then it knows where it stands"}>
            <Pip kind={view?.placed ? "ok" : "warn"} /> {view?.placed ? "placed" : "sees no world cube yet"}
          </span>
        )}
        {onRemove && (
          <button className="iconbtn" title="Remove this camera" aria-label={`Remove ${name}`} disabled={locked != null} onClick={onRemove}>
            <svg viewBox="0 0 24 24">
              <path d="M6 6l12 12M18 6 6 18" />
            </svg>
          </button>
        )}
      </header>
      {cam ? <CameraTile role={role} width={role === "pov" ? 640 : 400} fps={15} bare /> : <div className="tile empty">{kind === "robot" || extra ? "optional" : "no camera"}</div>}
      <div className="camtools">
        <select
          className={`select${!cam && kind !== "robot" && !locked ? " next" : ""}`}
          value={uid}
          disabled={locked != null}
          title={locked ?? undefined}
          aria-label={name}
          onFocus={() => void bridge.fetchHardware(true)} // a camera plugged in since shows up when the list opens
          onChange={(e) => void (e.target.value ? bridge.act("cam.role", { cam: e.target.value, role }) : bridge.act("cam.unassign", { role }))}
        >
          <option value="">{uid ? "none" : cameras && !cameras.length ? "no camera found" : "choose…"}</option>
          {uid && !cameras?.some((c) => c.uid === uid) && <option value={uid}>{uid}</option>}
          {cameras?.map((c) => {
            const other = usedBy(c.uid);
            return (
              <option key={c.uid} value={c.uid}>
                {c.name}
                {other ? ` (now: ${roleLabel(other)})` : ""}
              </option>
            );
          })}
        </select>
        <CalButton
          label="Lens calibration"
          done={lens}
          hint="Measures the lens with a printed board. Optional for TELE-OP."
          cmd="cal.intrinsics"
          args={{ cam: role }}
          needs={cam ? null : "Choose the camera first"}
        />
      </div>
    </section>
  );
}

/** An iPhone needs no app: its browser is the camera. */
function PhoneHint() {
  const lan = useStore((s) => s.config?.lan);
  const url = lan?.https ? lan.http : undefined;
  return (
    <section className="phonehint" aria-label="iPhone as a camera">
      {url ? (
        <img src={`${httpBase()}/api/phone/qr.png`} alt={`Code for ${url}`} />
      ) : (
        <svg viewBox="0 0 24 24">
          <path d="M7 2h10v20H7zM10.5 4.5h3" />
          <circle cx="12" cy="12.5" r="2.8" />
        </svg>
      )}
      <div>
        <b>Use your iPhone as a camera</b>
        <ol>
          <li>{url ? "Scan the code with it, in the same Wi-Fi." : "Open the address that mami-lab serve prints, in the same Wi-Fi."}</li>
          <li>
            Tap <i>Open the camera</i>. Safari warns once: tap <i>Show Details</i>, then <i>visit this website</i>.
          </li>
          <li>Allow the camera, then choose the phone in a list here.</li>
        </ol>
        {url && <code>{url.replace("http://", "")}</code>}
      </div>
    </section>
  );
}

/** The overview cameras besides the main one: those with a camera, and those just added (pov_2 .. pov_9). */
function useOverviews(): [string[], () => void, (role: string) => void] {
  const running = useStore((s) => Object.keys(s.config?.camera_roles ?? {}).filter((r) => r.startsWith("pov_")).sort().join(","));
  const [added, setAdded] = useState<string[]>([]);
  const roles = [...new Set([...running.split(",").filter(Boolean), ...added])].sort();
  const add = () => {
    for (let n = 2; n <= 9; n++) if (!roles.includes(`pov_${n}`)) return setAdded([...added, `pov_${n}`]);
  };
  const remove = (role: string) => {
    setAdded(added.filter((r) => r !== role));
    if (running.split(",").includes(role)) void bridge.act("cam.unassign", { role });
  };
  return [roles, add, remove];
}

export function CamerasStep() {
  const { arms, mamis } = useInUse();
  const [overviews, add, remove] = useOverviews();
  const locked = useLocked();
  return (
    <div className={`camsstep${arms.length > 1 ? "" : " one"}`}>
      <div className="maincol">
        <CameraCard role="pov" />
        <PhoneHint />
      </div>
      <div className="othercams">
        {overviews.map((r) => (
          <CameraCard key={r} role={r} onRemove={() => remove(r)} />
        ))}
        {overviews.length < 8 && (
          <button className="comic small outline addcam" disabled={locked != null} title={locked ?? "Another camera on the table: it tracks the cubes too, so one hidden from a camera stays tracked"} onClick={add}>
            + Add overview camera
          </button>
        )}
        {mamis.map((m) => (
          <CameraCard key={m} role={`wrist_${m}`} />
        ))}
        {arms.map((a) => (
          <CameraCard key={a} role={`robot_${a}`} />
        ))}
      </div>
    </div>
  );
}
