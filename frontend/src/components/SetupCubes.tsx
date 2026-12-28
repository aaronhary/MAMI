import { useEffect, useRef, useState, type ReactNode } from "react";
import { bridge } from "../lib/bridge";
import { goTo } from "../lib/screens";
import { cubeReady, missing, neededCubes } from "../lib/setup";
import { CubeShelf } from "../scene/CubeShelf";
import { capital, cubeLabel, useStore, type Store } from "../store";
import { TopTag } from "./Calibrate";
import { CameraTile } from "./CameraStrip";
import { Check, useLocked } from "./SetupParts";

const list = (s: string) => s.split(",").filter(Boolean);

/** The cube in a sentence: "the left MAMI", "the world cube". */
function theCube(s: Store, cube: string): string {
  if (s.config?.mami.cubes[cube]) return `the ${cubeLabel(cube).replace(/^(Left|Right)/, (x) => x.toLowerCase())}`;
  if (cube === (s.config?.world.cube ?? "world")) return "the world cube";
  return cube === "calib" ? "the arm cube" : `the cube “${cubeLabel(cube)}”`;
}

/** The last card: another cube, either the one for an arm's gripper or any with a name. */
function AddCube({ has, onAdd }: { has: string[]; onAdd: (name: string) => void }) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const name = text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  const add = (n: string) => {
    if (!n || has.includes(n)) return;
    onAdd(n);
    setText("");
    setOpen(false);
  };
  if (!open)
    return (
      <button className="cubecard add" onClick={() => setOpen(true)} title="Add a cube" aria-label="Add a cube">
        +
      </button>
    );
  return (
    <form
      className="cubecard add open"
      onSubmit={(e) => {
        e.preventDefault();
        add(name);
      }}
    >
      {!has.includes("calib") && (
        <button type="button" className="cal" title="A cube on the arm's gripper. With it you can measure where the arm stands: Arms, Position" onClick={() => add("calib")}>
          Arm cube
        </button>
      )}
      <input className="field wide" autoFocus value={text} placeholder="or a name…" aria-label="Name of the cube" maxLength={20} onChange={(e) => setText(e.target.value)} />
      <div>
        <button type="button" className="hbtn" onClick={() => setOpen(false)}>
          Cancel
        </button>
        <button className="hbtn" disabled={!name || has.includes(name)}>
          Add
        </button>
      </div>
    </form>
  );
}

/** Below the picture of the main camera: one sentence, and the button that comes next. */
function Bar({ text, kind = "", children }: { text: ReactNode; kind?: "" | "good" | "bad"; children?: ReactNode }) {
  return (
    <div className={`stagebar ${kind}`}>
      <p>{text}</p>
      {children}
    </div>
  );
}

function Sides({ seen, need, part }: { seen: number; need: number; part: number }) {
  return (
    <div className="sides" role="img" aria-label={`${Math.min(seen, need)} of ${need} sides seen`}>
      {Array.from({ length: need }, (_, i) => (
        <i key={i} className={i < seen ? "on" : ""} />
      ))}
      <span>{seen < need ? "" : `${Math.min(99, Math.round(100 * part))} %`}</span>
    </div>
  );
}

/**
 * The cubes on top, the main camera below. The chosen cube is turned in front of the camera until every side was
 * seen. Both hands are busy then, so checking and saving go by themselves, and the next cube follows.
 */
export function CubesStep() {
  const world = useStore((s) => s.config?.world.cube ?? "world");
  const needed = list(useStore((s) => neededCubes(s).join(",")));
  const mapped = list(useStore((s) => Object.keys(s.config?.cubes ?? {}).join(",")));
  const onMami = list(useStore((s) => Object.keys(s.config?.mami.cubes ?? {}).join(",")));
  const ready = list(
    useStore((s) =>
      Object.keys(s.config?.cubes ?? {})
        .filter((c) => cubeReady(s, c))
        .join(","),
    ),
  );
  const wizard = useStore((s) => s.state?.wizard ?? null);
  const hasCamera = useStore((s) => !!s.state?.cams.pov);
  const open = useStore((s) => missing(s).length);
  const here = useStore((s) => s.screen === "setup");
  const you = useStore((s) => s.token.you);
  const locked = useLocked();
  const [added, setAdded] = useState<string[]>([]); // not calibrated yet
  const [picked, setPicked] = useState<string | null>(null);
  const [worked, setWorked] = useState(false);
  const incomplete = useRef(false); // something was missing when this step began
  if (open) incomplete.current = true;

  const waiting = added.filter((c) => !mapped.includes(c));
  // the cube of a MAMI that is not in use is left out, also when it is calibrated
  const cubes = [...needed, ...mapped.filter((c) => !needed.includes(c) && !onMami.includes(c)), ...waiting];
  const cube = picked && cubes.includes(picked) ? picked : (needed.find((c) => !ready.includes(c)) ?? needed[0]);
  const busy = wizard?.kind === "cube" && ["collecting", "solved", "failed"].includes(wizard.state) ? wizard : null;
  const w = busy?.target === cube ? busy : null;

  const start = (c: string) => void bridge.act("cal.cube", { name: c });
  const cancel = () => void bridge.act("cal.cancel");
  const pick = (c: string) => {
    if (c === cube) return;
    if (busy) cancel();
    setPicked(c);
  };

  useEffect(() => {
    if (!here) return;
    return () => {
      const now = useStore.getState().state?.wizard;
      if (now?.kind === "cube" && ["collecting", "solved", "failed"].includes(now.state)) void bridge.act("cal.cancel");
    };
  }, [here]);

  const save = async () => {
    if (!(await bridge.act("cal.save"))) return;
    await bridge.fetchConfig();
    setWorked(true);
    const s = useStore.getState();
    if (cube === world && !cubeReady(s, world)) return; // its place comes next
    const next = neededCubes(s).find((c) => !s.config?.cubes[c]);
    setPicked(next ?? null);
    if (next) start(next);
  };
  const full = w?.state === "collecting" && w.samples >= w.need && (!w.sides || w.sides.seen >= w.sides.need);
  const askTop = w?.state === "solved" && !!w.result?.sides && w.result.top == null;
  const auto = !you ? "" : full ? "solve" : w?.state === "solved" && !askTop ? "save" : "";
  useEffect(() => {
    if (auto === "solve") void bridge.act("cal.solve");
    if (auto === "save") void save();
  }, [auto]);

  const place = async () => {
    if (!(await bridge.act("cal.world", { cube: world }))) return;
    if (!((await bridge.act("cal.capture")) && (await bridge.act("cal.save")))) return cancel();
    await bridge.fetchConfig();
    setWorked(true);
    setPicked(null);
  };

  const finished = worked && incomplete.current && open === 0 && !busy && !waiting.length;
  useEffect(() => {
    if (!finished || !here) return;
    const t = setTimeout(() => goTo("teleop"), 1800);
    return () => clearTimeout(t);
  }, [finished, here]);

  const thing = theCube(useStore.getState(), cube);
  const tags = useStore((s) => (s.config?.cubes[cube]?.tags ?? []).join(", "));
  const again = (
    <button className="comic small outline" {...{ disabled: locked != null, title: locked ?? "Its tags changed, or it is not found: map its tags again" }} onClick={() => start(cube)}>
      Calibrate again
    </button>
  );
  const off = { disabled: locked != null, title: locked ?? undefined };
  let bar: ReactNode;
  if (finished)
    bar = (
      <Bar
        kind="good"
        text={
          <>
            <Check /> All done. TELE-OP starts…
          </>
        }
      />
    );
  else if (w?.state === "failed")
    bar = (
      <Bar kind="bad" text={capital(w.message.replace(/^refused: /, ""))}>
        <button className="comic small outline" onClick={cancel}>
          Cancel
        </button>
        <button className="comic small primary" onClick={() => start(cube)}>
          Try again
        </button>
      </Bar>
    );
  else if (w && askTop)
    bar = (
      <Bar text="Hold the MAMI level, its camera on top. Which tag faces up?">
        <TopTag w={w} />
      </Bar>
    );
  else if (w)
    bar = (
      <Bar text={auto ? "Every side was seen. One moment…" : w.fast ? "Slower: the picture blurs." : `Turn ${thing} slowly until every side was seen. Keep your fingers off the tags.`}>
        <Sides seen={w.sides?.seen ?? 0} need={w.sides?.need ?? 2} part={w.samples / Math.max(1, w.need)} />
        <button className="comic small outline" onClick={cancel}>
          Cancel
        </button>
      </Bar>
    );
  else if (!mapped.includes(cube))
    bar = (
      <Bar text={`Hold ${thing} in front of the main camera, then turn it slowly.`}>
        {waiting.includes(cube) && (
          <button className="comic small outline" onClick={() => setAdded(added.filter((c) => c !== cube))}>
            Remove
          </button>
        )}
        <button className="comic primary" {...off} onClick={() => start(cube)}>
          Calibrate
        </button>
      </Bar>
    );
  else if (!ready.includes(cube))
    bar = (
      <Bar text={`Now put the world cube on the table, its sides parallel to the arm's base. It stays there. (It is found by its tags ${tags}: other tags on it? Calibrate it again.)`}>
        {again}
        <button className="comic primary" {...off} onClick={() => void place()}>
          Set its place
        </button>
      </Bar>
    );
  else
    bar = (
      <Bar
        kind="good"
        text={
          <>
            <Check /> Calibrated · tags {tags}
          </>
        }
      >
        {!needed.includes(cube) && (
          <button className="comic small outline" {...off} onClick={() => (setAdded(added.filter((c) => c !== cube)), void bridge.act("cal.forget", { name: cube }))}>
            Remove
          </button>
        )}
        {cube === world && (
          <button className="comic small outline" {...off} title={locked ?? "When the world cube was moved"} onClick={() => void place()}>
            Set its place again
          </button>
        )}
        {again}
      </Bar>
    );

  return (
    <div className="cubesstep">
      <div className="cubecards" role="radiogroup" aria-label="Cubes">
        <CubeShelf items={cubes.map((c) => ({ name: c, mami: onMami.includes(c) }))} turning={w?.state === "collecting" ? cube : null} />
        {cubes.map((c) => (
          <button
            key={c}
            className={`cubecard${c === cube ? " on" : ""}${ready.includes(c) ? " done" : ""}`}
            role="radio"
            aria-checked={c === cube}
            aria-label={cubeLabel(c)}
            onClick={() => pick(c)}
          >
            {ready.includes(c) && <Check />}
            <b>{cubeLabel(c)}</b>
          </button>
        ))}
        <AddCube
          has={cubes}
          onAdd={(n) => {
            if (busy) cancel();
            setAdded([...added, n]);
            setPicked(n);
          }}
        />
      </div>
      <div className="stage">
        {hasCamera ? (
          <>
            <CameraTile role="pov" width={1280} fps={20} quality={75} bare />
            {bar}
          </>
        ) : (
          <div className="tile empty">
            <button className="comic primary" onClick={() => useStore.setState({ setupStep: 1 })}>
              Choose the main camera
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
