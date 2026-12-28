import { useEffect, useRef } from "react";
import { bridge } from "../lib/bridge";
import { armLabel, useInUse, useStore } from "../store";
import { Pip, Segmented, type PipKind } from "./Hud";
import { CalButton, Check, Field, Rescan, useLocked } from "./SetupParts";
import { Tip } from "./Tip";

const NEW = "\u0000new"; // the select's entry for a new calibration file

/** A name for a new calibration file that is not taken yet. */
function freeName(base: string, taken: string[]): string {
  if (!taken.includes(base)) return base;
  for (let i = 2; ; i++) if (!taken.includes(`${base}_${i}`)) return `${base}_${i}`;
}

/** One arm: its USB port and its calibration file. A new calibration also needs its servos assigned and its joints
 * calibrated. It connects by itself once it has both (the motors stay off: nothing moves). */
function ArmCard({ name }: { name: string }) {
  const a = useStore((s) => s.state?.arms[name]);
  const cfg = useStore((s) => s.config?.arms[name]);
  const hw = useStore((s) => s.hardware);
  const hasArmCube = useStore((s) => !!s.config?.cubes.calib);
  const hasOrigin = useStore((s) => !!s.config?.world.confirmed);
  const wizard = useStore((s) => (s.state?.wizard?.target === name && ["collecting", "solved"].includes(s.state.wizard.state) ? s.state.wizard.kind : null));
  const locked = useLocked();
  const port = cfg?.port ?? "";
  const id = cfg?.id || name;
  const calibrated = !!cfg?.calibrated;
  const tried = useRef("");
  // connects by itself once it has a port and a calibration file; once for each of them, an error stays shown
  useEffect(() => {
    const key = `${port}|${id}`;
    if (!a || a.connected || !port || !calibrated || wizard || locked || tried.current === key) return;
    tried.current = key;
    void bridge.act("arm.connect", { arm: name });
  }, [a, port, id, calibrated, wizard, locked, name]);
  if (!a) return null;
  const ready = calibrated && a.connected;
  const ports = (hw?.ports ?? []).map((p) => p.port);
  const known = hw?.calibrations.followers ?? [];
  const fresh = !known.includes(id); // a new calibration file: servos and joints still to do
  const short = (p: string) => p.replace("/dev/cu.", "");
  const why = locked ?? (a.torque ? "Turn the motors off first (hold the arm: it drops)" : wizard ? "Finish or cancel the calibration first" : undefined);
  const fitted = cfg?.gripper_motor !== false;
  const assigned = !!cfg?.motor_ids;
  const set = async (p: string, i: string) => {
    if (a.connected && !(await bridge.act("arm.disconnect", { arm: name }))) return; // the motors are off: nothing drops
    tried.current = "";
    await bridge.act("arm.add", { name, port: p, id: i });
  };
  const choose = async (i: string) => {
    if (i !== NEW) return set(port, i);
    const typed = window.prompt("Name of the new calibration file (letters, digits, . _ -)", freeName(name, known))?.trim();
    if (typed && /^[\w.-]+$/.test(typed)) await set(port, typed);
  };
  const status: [PipKind, string] = wizard
    ? ["on", "calibrating"]
    : a.error
      ? ["bad", a.error]
      : a.connected
        ? ["ok", a.torque ? "motors on" : "connected"]
        : ["warn", !port ? "choose its USB port" : fresh ? "calibrate it" : "not connected"];
  return (
    <section className={`armcard${ready ? " done" : ""}`} aria-label={armLabel(name)}>
      <header>
        <b>{armLabel(name)}</b>
        {ready && <Check />}
        <span className="st" title={status[1]}>
          <Pip kind={status[0]} /> {status[1]}
        </span>
      </header>
      <div className="fields">
        <Field label="USB port" tip="The arm's controller board. Not sure which one it is? Unplug the arm, look again, and see which port is gone.">
          <select
            className={`select${!port && !locked ? " next" : ""}`}
            value={port}
            disabled={why != null}
            title={why ?? port}
            onChange={(e) => void set(e.target.value, id)}
            aria-label={`${armLabel(name)}: USB port`}
          >
            <option value="">{ports.length || port ? "choose…" : "no arm found"}</option>
            {port && !ports.includes(port) && <option value={port}>{short(port)} (not found)</option>}
            {ports.map((p) => (
              <option key={p} value={p}>
                {short(p)}
              </option>
            ))}
          </select>
          <Rescan />
        </Field>
        <Field label="Calibration file" tip="An arm calibrated before: choose its file, with its servos and joint limits. A new arm: choose New calibration, then assign its servos and calibrate its joints.">
          <select className="select" value={id} disabled={why != null} title={why} onChange={(e) => void choose(e.target.value)} aria-label={`${armLabel(name)}: calibration file`}>
            {[...new Set([...known, id])].sort().map((i) => (
              <option key={i} value={i}>
                {i}
                {known.includes(i) ? "" : " (new)"}
              </option>
            ))}
            <option value={NEW}>New calibration…</option>
          </select>
        </Field>
        {fresh && (
          <>
            <Field label="Gripper servo" tip="Not fitted yet? Then the arm runs on its other servos, the joint calibration leaves the gripper out, and the gripper is only simulated in the 3D view. Once the servo is in: a new calibration.">
              <Segmented<"on" | "off">
                value={fitted ? "on" : "off"}
                onChange={(v) => void bridge.act("arm.gripper", { arm: name, fitted: v })}
                options={[
                  { value: "on", label: "Fitted", disabled: why != null, title: why },
                  { value: "off", label: "Not yet", disabled: why != null, title: why },
                ]}
              />
            </Field>
            <Field label="Servos" tip="Which servo drives which joint. You move each joint by hand when asked; the app sees which servo turns. Nothing moves by itself.">
              <CalButton
                label={assigned ? "Assigned" : "Assign"}
                done={assigned}
                next={!!port && !assigned}
                hint="Move each joint by hand when asked."
                cmd="cal.servos"
                args={{ arm: name }}
                needs={!port ? "Choose the USB port first" : a.torque ? "Turn the motors off first" : null}
              />
            </Field>
            <Field label="Joints" tip="The middle and both ends of every joint. You move the arm by hand, it never moves by itself. The gripper has buttons: its motor moves it while you hold one.">
              <CalButton
                label="Calibrate"
                done={false}
                next={!!port && assigned}
                hint="The middle and both ends of every joint."
                cmd="cal.joints"
                args={{ arm: name }}
                needs={!port ? "Choose the USB port first" : !assigned ? "Assign the servos first" : null}
              />
            </Field>
          </>
        )}
        {!fresh && fitted && (
          <Field label="Gripper" tip="Where the gripper is closed and open. You move it with buttons, by its own motor; it moves only while you hold one. The arm's other motors are off.">
            <CalButton
              label="Calibrate"
              done={false}
              hint="Move the gripper with buttons and mark it closed and open."
              cmd="cal.gripper"
              args={{ arm: name }}
              needs={!port ? "Choose the USB port first" : a.torque ? "Turn the motors off first (hold the arm: it drops)" : null}
            />
          </Field>
        )}
        {hasArmCube && !fresh && (
          <Field label="Position" tip="Optional: measures where the arm stands on the table, so that the 3D view is true to scale. Fix the arm cube to the gripper for it.">
            <CalButton
              label={a.registered ? "Measured" : "Measure"}
              done={a.registered}
              hint="Where the arm stands on the table."
              cmd="cal.base"
              args={{ arm: name }}
              needs={!hasOrigin ? "Set the place of the world cube first" : !a.connected ? "The arm is not connected" : null}
            />
          </Field>
        )}
      </div>
      {a.torque && (
        <footer>
          <button className="comic small outline" disabled={locked != null} title="Turns the motors off. Hold the arm: it drops!" onClick={() => void bridge.act("arm.torque", { arm: name, on: "off" })}>
            Motors off
          </button>
        </footer>
      )}
    </section>
  );
}

function Facing() {
  const facing = useStore((s) => s.state?.layout?.facing ?? null);
  const fixed = useStore((s) => s.state?.layout?.facing_fixed ?? true);
  const locked = useLocked();
  const { arms } = useInUse();
  if (fixed) return null; // it was measured
  return (
    <div className="facing">
      <span>{arms.length > 1 ? "The arms reach" : "The arm reaches"}</span>
      <Segmented<"away" | "user" | "none">
        value={facing ?? "none"}
        onChange={(v) => void bridge.act("arm.facing", { facing: v })}
        options={[
          { value: "away", label: "Away from me", disabled: locked != null, title: locked ?? undefined },
          { value: "user", label: "Toward me", disabled: locked != null, title: locked ?? undefined },
        ]}
      />
      <Tip>You are where the main camera stands. The sides of the world cube have to be parallel to the arm's base.</Tip>
    </div>
  );
}

/** Which way the arms stand, then each arm's port and joints. */
export function ArmsStep() {
  const { arms } = useInUse();
  return (
    <div className="armsstep">
      <Facing />
      <div className={`armcards${arms.length > 1 ? "" : " one"}`}>
        {arms.map((n) => (
          <ArmCard key={n} name={n} />
        ))}
      </div>
    </div>
  );
}
