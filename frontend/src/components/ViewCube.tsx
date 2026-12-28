import { useEffect, useRef } from "react";
import * as THREE from "three";
import { viewBus } from "../lib/viewBus";
import { useStore } from "../store";

const SIZE = 78;

type V3 = [number, number, number];
/** normal, right and up of each face, in the scene frame (x right, y up, z toward the user) */
const FACES: { name: string; css: string; n: V3; u: V3; v: V3 }[] = [
  { name: "front", css: "", n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
  { name: "back", css: "rotateY(180deg)", n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0] },
  { name: "right", css: "rotateY(90deg)", n: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0] },
  { name: "left", css: "rotateY(-90deg)", n: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
  { name: "top", css: "rotateX(90deg)", n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1] },
];

/** CSS transform that shows the cube as the camera sees the world (CSS y points down, hence the sign flips). */
function cubeTransform(q: THREE.Quaternion, m: THREE.Matrix4): string {
  const e = m.makeRotationFromQuaternion(q).transpose().elements; // world -> camera, column-major
  const n = (x: number) => x.toFixed(5);
  return `matrix3d(${n(e[0])},${n(-e[1])},${n(e[2])},0,${n(-e[4])},${n(e[5])},${n(-e[6])},0,${n(e[8])},${n(-e[9])},${n(e[10])},0,0,0,0,1)`;
}

/** Click a face, edge or corner to look from there; drag to orbit. */
export function ViewCube() {
  const cube = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const view = useStore((s) => s.view);
  const hasPov = useStore((s) => !!s.state?.world?.T_W_C);

  useEffect(() => {
    const m = new THREE.Matrix4();
    let raf = 0;
    let last = "";
    const tick = () => {
      const t = cubeTransform(viewBus.camera, m);
      if (t !== last && cube.current) cube.current.style.transform = last = t;
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, []);

  return (
    <div className="viewcube-wrap">
      <div
        className="viewcube"
        onPointerDown={(e) => (drag.current = { x: e.clientX, y: e.clientY, moved: false })}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d) return;
          const dx = e.clientX - d.x;
          const dy = e.clientY - d.y;
          if (!d.moved && Math.hypot(dx, dy) < 4) return;
          if (!d.moved) e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, moved: true };
          viewBus.orbit(-dx * 0.012, -dy * 0.012);
        }}
        onPointerUp={() => {
          // a captured drag ends in a click on this element, not on a zone: nothing to cancel
          drag.current = null;
        }}
        onPointerCancel={() => (drag.current = null)}
      >
        <div className="cube3d" ref={cube}>
          {FACES.map((f) => (
            <div key={f.name} className="vface" style={{ transform: `${f.css} translateZ(${SIZE / 2}px)` }}>
              <span className="vlabel">{f.name}</span>
              {[-1, 0, 1].flatMap((row) =>
                [-1, 0, 1].map((col) => {
                  // below the horizon there is only the table: the lower zones of the sides look from level
                  const up = f.name !== "top" && row === 1 ? 0 : -row;
                  const dir = f.n.map((k, i) => k + col * f.u[i] + up * f.v[i]) as V3;
                  const centre = row === 0 && col === 0;
                  return (
                    <button
                      key={`${row}${col}`}
                      className="vzone"
                      tabIndex={centre ? 0 : -1}
                      aria-hidden={!centre}
                      aria-label={centre ? `view ${f.name}` : undefined}
                      onClick={() => viewBus.look(new THREE.Vector3(...dir))}
                    />
                  );
                }),
              )}
            </div>
          ))}
        </div>
      </div>
      <div className="viewtools">
        <button className="iconbtn" onClick={() => viewBus.home()} title="default view" aria-label="default view">
          <svg viewBox="0 0 24 24">
            <path d="M3 11.5 12 4l9 7.5M6 9.5V20h12V9.5" />
          </svg>
        </button>
        <button
          className={`iconbtn${view === "pov" ? " on" : ""}`}
          disabled={!hasPov}
          onClick={() => (view === "pov" ? viewBus.home() : viewBus.pov())}
          title={hasPov ? "see through the POV camera" : "POV camera pose unknown (world cube not visible)"}
          aria-label="POV camera view"
        >
          <svg viewBox="0 0 24 24">
            <path d="M3 7h12v10H3zM15 11l6-3.5v9L15 13" />
          </svg>
        </button>
      </div>
    </div>
  );
}
