import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitImpl } from "three-stdlib";
import { useStore } from "../store";
import { viewBus } from "../lib/viewBus";
import { Arm } from "./Arm";
import { Cube } from "./Cube";
import { Label } from "./Label";
import { LeadGhost } from "./Lead";
import { Mami, Trail } from "./Mami";
import { COLORS, W_TO_THREE, wToThree } from "./math";
import { Orb } from "./Orb";

function useKeys(sel: (s: ReturnType<typeof useStore.getState>) => Record<string, unknown> | undefined): string[] {
  const joined = useStore((s) => Object.keys(sel(s) ?? {}).join(","));
  return useMemo(() => (joined ? joined.split(",") : []), [joined]);
}

function Ground() {
  const grid = useMemo(() => {
    const g = new THREE.GridHelper(6, 120, COLORS.cream, COLORS.cream);
    const m = g.material as THREE.LineBasicMaterial;
    m.transparent = true;
    m.opacity = 0.07;
    m.depthWrite = false;
    g.position.y = 0.0005;
    return g;
  }, []);
  return (
    <>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.0005, 0]}>
        <planeGeometry args={[12, 12]} />
        <meshStandardMaterial color={COLORS.ground} roughness={1} />
      </mesh>
      <primitive object={grid} />
    </>
  );
}

/** Small world axes without green/blue: x orange, y cream, z cream dashed. Drawn in W. */
function WorldAxes() {
  const L = 0.08;
  const lines = useMemo(() => {
    const mk = (to: [number, number, number], mat: THREE.LineBasicMaterial | THREE.LineDashedMaterial) => {
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(...to)]), mat);
      l.computeLineDistances();
      return l;
    };
    return [
      mk([L, 0, 0], new THREE.LineBasicMaterial({ color: COLORS.orange })),
      mk([0, L, 0], new THREE.LineBasicMaterial({ color: COLORS.cream })),
      mk([0, 0, L], new THREE.LineDashedMaterial({ color: COLORS.cream, dashSize: 0.008, gapSize: 0.006 })),
    ];
  }, []);
  const lbl = { fontFamily: "ui-monospace, Menlo, monospace", fontSize: "10px", letterSpacing: "0.1em" };
  return (
    <group>
      {lines.map((l, i) => (
        <primitive key={i} object={l} />
      ))}
      <Label position={[L + 0.012, 0, 0]} text="X" css={{ ...lbl, color: "#ff7a2f" }} />
      <Label position={[0, L + 0.012, 0]} text="Y" css={{ ...lbl, color: "#faf8f2" }} />
      <Label position={[0, 0, L + 0.012]} text="Z" css={{ ...lbl, color: "#faf8f2" }} />
    </group>
  );
}

const DEFAULT_CAM = { pos: wToThree(0.0, -1.44, 1.14), target: wToThree(0, 0.04, 0.02), fov: 42 }; // MAMIs in front, arms behind

/**
 * Moves the camera for the view cube (any direction, home), and to the POV camera's own pose and field of view.
 * Direction changes swing around the current target at the current distance, so nothing jumps out of frame.
 */
function ViewController() {
  const { camera, gl } = useThree();
  const controls = useThree((s) => s.controls) as unknown as OrbitImpl | null;
  type Anim = {
    t: number;
    from: THREE.Spherical;
    to: THREE.Spherical;
    tFrom: THREE.Vector3;
    tTo: THREE.Vector3;
    fFrom: number;
    fTo: number;
    quat?: THREE.Quaternion;
  };
  const anim = useRef<Anim | null>(null);
  const tmp = useMemo(() => ({ v: new THREE.Vector3(), s: new THREE.Spherical() }), []);

  useEffect(() => {
    if (!controls) return;
    const cam = camera as THREE.PerspectiveCamera;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const clampPhi = (phi: number) => THREE.MathUtils.clamp(phi, 0.001, controls.maxPolarAngle);
    const now = () => new THREE.Spherical().setFromVector3(tmp.v.copy(cam.position).sub(controls.target));
    const go = (to: THREE.Spherical, tTo: THREE.Vector3, fTo: number, quat?: THREE.Quaternion) => {
      const from = now();
      // the short way round
      to.theta = from.theta + (THREE.MathUtils.euclideanModulo(to.theta - from.theta + Math.PI, 2 * Math.PI) - Math.PI);
      anim.current = { t: reduced ? 1 : 0, from, to, tFrom: controls.target.clone(), tTo, fFrom: cam.fov, fTo, quat };
      controls.enabled = !quat;
      useStore.setState({ view: quat ? "pov" : "orbit" });
    };
    const offset = (pos: THREE.Vector3, target: THREE.Vector3) => new THREE.Spherical().setFromVector3(pos.clone().sub(target));

    viewBus.look = (dir) => {
      const s = new THREE.Spherical().setFromVector3(dir);
      s.phi = clampPhi(s.phi);
      // straight down has no heading of its own: keep the user's side at the bottom
      if (s.phi < 0.01) s.theta = 0;
      s.radius = now().radius;
      const leavingPov = useStore.getState().view === "pov";
      if (leavingPov) s.radius = offset(DEFAULT_CAM.pos, DEFAULT_CAM.target).radius;
      go(s, (leavingPov ? DEFAULT_CAM.target : controls.target).clone(), DEFAULT_CAM.fov);
    };
    viewBus.home = () => go(offset(DEFAULT_CAM.pos, DEFAULT_CAM.target), DEFAULT_CAM.target.clone(), DEFAULT_CAM.fov);
    viewBus.pov = () => {
      const st = useStore.getState().state;
      const p = st?.world?.T_W_C;
      if (!p) return;
      const pos = wToThree(p[0], p[1], p[2]);
      // OpenCV camera (x right, y down, z forward) -> three camera (looks down -z, y up)
      const qWC = new THREE.Quaternion(p[3], p[4], p[5], p[6]).normalize();
      const flip = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
      const quat = W_TO_THREE.clone().multiply(qWC).multiply(flip);
      const target = pos.clone().addScaledVector(new THREE.Vector3(0, 0, -1).applyQuaternion(quat), 0.6);
      go(offset(pos, target), target, st?.dets?.pov?.vfov_deg ?? 45, quat);
    };
    viewBus.orbit = (dTheta, dPhi) => {
      wake();
      const s = now();
      s.theta += dTheta;
      s.phi = clampPhi(s.phi + dPhi);
      cam.position.setFromSpherical(s).add(controls.target);
      controls.update();
    };
    // grabbing the scene (or the cube) takes over from a running move and leaves POV
    const wake = () => {
      anim.current = null;
      if (useStore.getState().view === "pov") {
        controls.enabled = true;
        useStore.setState({ view: "orbit" });
      }
    };
    const el = gl.domElement;
    el.addEventListener("pointerdown", wake);
    return () => {
      el.removeEventListener("pointerdown", wake);
      viewBus.look = viewBus.orbit = viewBus.home = viewBus.pov = () => {};
    };
  }, [controls, camera, gl, tmp]);

  useFrame((_, dt) => {
    const a = anim.current;
    const cam = camera as THREE.PerspectiveCamera;
    if (a && controls) {
      a.t = Math.min(1, a.t + dt / 0.35);
      const e = 1 - Math.pow(1 - a.t, 3);
      const mix = THREE.MathUtils.lerp;
      tmp.s.set(mix(a.from.radius, a.to.radius, e), mix(a.from.phi, a.to.phi, e), mix(a.from.theta, a.to.theta, e));
      controls.target.lerpVectors(a.tFrom, a.tTo, e);
      cam.position.setFromSpherical(tmp.s).add(controls.target);
      cam.fov = mix(a.fFrom, a.fTo, e);
      cam.updateProjectionMatrix();
      if (a.quat && a.t >= 1) cam.quaternion.copy(a.quat);
      else controls.update();
      if (a.t >= 1) anim.current = null;
    }
    viewBus.camera.copy(cam.quaternion);
  });
  return null;
}

const SHIFT_S = 0.6; // as the card in the setup (.setup in app.css)

/**
 * The scene is behind every screen, in the middle of the window. In the setup a card floats over the left two thirds:
 * the scene glides into the middle of the rest, and back when another screen comes. It only ever shifts.
 */
function Stage() {
  const { camera, size } = useThree();
  const at = useRef({ p: -1, from: 0, to: 0, t: 1, key: "" });
  useFrame((_, dt) => {
    const a = at.current;
    const want = useStore.getState().screen === "setup" ? 1 : 0;
    if (a.p < 0) Object.assign(a, { p: want, to: want, t: 1 });
    else if (a.to !== want) Object.assign(a, { from: a.p, to: want, t: 0 });
    if (a.t < 1) {
      a.t = Math.min(1, a.t + Math.min(dt, 0.1) / SHIFT_S);
      a.p = THREE.MathUtils.lerp(a.from, a.to, a.t * a.t * (3 - 2 * a.t));
    }
    const { width: w, height: h } = size;
    const key = `${a.p}/${w}/${h}`;
    if (key === a.key) return;
    a.key = key;
    const cam = camera as THREE.PerspectiveCamera;
    if (a.p === 0) return cam.clearViewOffset();
    cam.setViewOffset(w, h, (-a.p / 3) * w, 0, w, h); // from 1/2 to 5/6 of the window
  });
  return null;
}

/**
 * Compile every shader the scene can need as soon as its material appears, also for hidden objects and for the other
 * state of models that fade (solid <-> transparent). Left to the first use, the compile freezes the page at the first
 * engage for long enough to miss the engage heartbeat.
 */
function Warmup() {
  const { gl, scene, camera } = useThree();
  const seen = useMemo(() => new WeakSet<THREE.Material>(), []);
  const frame = useRef(0);
  useFrame(() => {
    if (frame.current++ % 30) return;
    const fresh = new Set<THREE.Material>();
    scene.traverse((o) => {
      const m = (o as THREE.Mesh).material;
      for (const x of Array.isArray(m) ? m : m ? [m] : []) if (!seen.has(x)) fresh.add(x);
    });
    if (!fresh.size) return;
    const flip = () =>
      fresh.forEach((m) => {
        m.transparent = !m.transparent;
        m.needsUpdate = true;
      });
    gl.compile(scene, camera);
    flip();
    gl.compile(scene, camera);
    flip();
    fresh.forEach((m) => seen.add(m));
  });
  return null;
}

function SceneContent() {
  const arms = useKeys((s) => s.state?.arms);
  const mamis = useKeys((s) => s.state?.mamis);
  const cubes = useKeys((s) => s.state?.cubes);
  // nothing of the demo stays when the hardware comes; empty until the bridge has told which it is
  const world = useStore((s) => {
    const from = s.state ?? s.config;
    return from ? (from.mock ? "demo" : "real") : "";
  });
  return (
    <>
      <color attach="background" args={["#08080c"]} />
      <fog attach="fog" args={["#08080c", 2.2, 5]} />
      <ambientLight intensity={0.55} />
      <hemisphereLight args={["#faf8f2", "#08080c", 0.5]} />
      <directionalLight position={[1.2, 2.2, 1.4]} intensity={1.15} />
      <directionalLight position={[-1.5, 1.0, -1.0]} intensity={0.35} />
      <Ground />
      {/* everything in the bridge's world frame W (z up); the arms stay, also when demo and hardware change places */}
      <group key={world} quaternion={W_TO_THREE}>
        {world && <WorldAxes />}
        <Suspense fallback={null}>
          {mamis.map((m) => (
            <Mami key={m} name={m} />
          ))}
          {cubes.map((c) => (
            <Cube key={c} name={c} />
          ))}
        </Suspense>
        {mamis.map((m) => (
          <Trail key={m} name={m} />
        ))}
        {arms.map((a) => (
          <LeadGhost key={a} arm={a} />
        ))}
      </group>
      <group quaternion={W_TO_THREE}>
        {arms.map((a) => (
          <Arm key={a} name={a} />
        ))}
        {arms.map((a) => (
          <Orb key={a} arm={a} />
        ))}
      </group>
      <OrbitControls makeDefault target={DEFAULT_CAM.target} enableDamping dampingFactor={0.12} minDistance={0.15} maxDistance={4} maxPolarAngle={Math.PI * 0.495} />
      <ViewController />
      <Stage />
      <Warmup />
    </>
  );
}

export function Scene() {
  return (
    <div className="layer z-scene">
      <Canvas
        camera={{ position: DEFAULT_CAM.pos.toArray(), fov: DEFAULT_CAM.fov, near: 0.01, far: 30 }}
        dpr={[1, 2]}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        onCreated={({ gl }) => {
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = 1.05;
        }}
      >
        <SceneContent />
      </Canvas>
    </div>
  );
}
