import { useGLTF } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useMemo } from "react";
import * as THREE from "three";
import { bridge } from "../lib/bridge";
import type { Pose7 } from "../lib/proto";
import { Arm } from "../scene/Arm";
import { MAMI_GLB, styleMami } from "../scene/Mami";
import { COLORS, W_TO_THREE, wToThree } from "../scene/math";
import { armOf, restOffset, restPose, REST_CONTACTS_M } from "../scene/rest";
import { inUse, isSingle, mamiLabel, useStore } from "../store";

const IN_PLACE = { tilt: 15, turn: 10 }; // degrees: lies like the picture (tilt: as modes/start_pose.py FLAT_DEG)

interface Pair {
  mami: string;
  arm: string;
  base: Pose7;
}

/** The MAMIs in use whose arm has a base, as a stable string (the state comes ~30 times a second). */
function usePairs(): Pair[] {
  const key = useStore((s) =>
    JSON.stringify(
      inUse(s.state)
        .mamis.map((m) => ({ mami: m, arm: armOf(s.state, m), base: s.state?.arms?.[armOf(s.state, m)]?.T_W_B ?? null }))
        .filter((p) => p.base),
    ),
  );
  return useMemo(() => JSON.parse(key) as Pair[], [key]);
}

/** A MAMI in its start pose with dots where it touches the table, and one line along it and its arm's base. */
function RestMami({ base, facing }: { base: Pose7; facing: string | null | undefined }) {
  const gltf = useGLTF(MAMI_GLB);
  const obj = useMemo(() => {
    const T = restPose(base, facing);
    const root = new THREE.Group();
    const mami = gltf.scene.clone(true);
    styleMami(mami);
    mami.matrixAutoUpdate = false;
    mami.matrix.copy(T);
    root.add(mami);
    const z = base[2] + 0.0008; // on the table
    const orange = new THREE.MeshBasicMaterial({ color: COLORS.orange });
    for (const c of REST_CONTACTS_M) {
      const p = new THREE.Vector3(...c).applyMatrix4(T);
      const dot = new THREE.Mesh(new THREE.CircleGeometry(0.0075, 24), orange);
      dot.position.set(p.x, p.y, z);
      root.add(dot);
    }
    // the MAMI points the way the arm faces: a dashed line from behind the MAMI to ahead of the base, arrow at its end
    const f = new THREE.Vector3(1, 0, 0).applyQuaternion(new THREE.Quaternion(base[3], base[4], base[5], base[6]).normalize());
    f.z = 0;
    f.normalize();
    const m = new THREE.Vector3().setFromMatrixPosition(T).setZ(z);
    const b = new THREE.Vector3(base[0], base[1], z);
    const along = [m.clone().addScaledVector(f, -0.13), m.clone().addScaledVector(f, 0.13), b.clone().addScaledVector(f, -0.16), b.clone().addScaledVector(f, 0.16)];
    along.sort((u, v) => u.dot(f) - v.dot(f));
    const ends = [along[0], along[3]];
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(ends),
      new THREE.LineDashedMaterial({ color: COLORS.orange, dashSize: 0.012, gapSize: 0.008, transparent: true, opacity: 0.8 }),
    );
    line.computeLineDistances();
    root.add(line);
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.008, 0.022, 16), orange);
    head.position.copy(ends[1]);
    head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), f);
    root.add(head);
    return root;
  }, [gltf, base, facing]);
  useEffect(
    () => () =>
      obj.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh) return;
        (mesh.material as THREE.Material).dispose(); // styleMami gives the clone its own materials
        if (mesh.geometry.type !== "BufferGeometry") mesh.geometry.dispose(); // the GLB's own geometry is shared
      }),
    [obj],
  );
  return <primitive object={obj} />;
}

/** Looks from the operator's side, a little from the right and above, at the arms and their MAMIs. */
function Framing({ pairs, facing }: { pairs: Pair[]; facing: string | null | undefined }) {
  const camera = useThree((s) => s.camera);
  useEffect(() => {
    if (!pairs.length) return;
    const pts: THREE.Vector3[] = [];
    let toOp = new THREE.Vector3();
    let right = new THREE.Vector3();
    for (const p of pairs) {
      const b = new THREE.Vector3(p.base[0], p.base[1], p.base[2]);
      const m = new THREE.Vector3().setFromMatrixPosition(restPose(p.base, facing)).setZ(p.base[2]);
      pts.push(b, m);
      toOp = new THREE.Vector3().subVectors(m, b).setZ(0).normalize();
      right = new THREE.Vector3().crossVectors(toOp, new THREE.Vector3(0, 0, 1)).negate(); // the operator's right
    }
    const box = new THREE.Box3().setFromPoints(pts);
    const target = box.getCenter(new THREE.Vector3()).add(new THREE.Vector3(0, 0, 0.07));
    const d = 0.5 + box.getSize(new THREE.Vector3()).length() * 0.9;
    const eye = target.clone().addScaledVector(right, 0.78 * d).addScaledVector(toOp, 0.34 * d).add(new THREE.Vector3(0, 0, 0.5 * d));
    camera.position.copy(wToThree(eye.x, eye.y, eye.z));
    camera.lookAt(wToThree(target.x, target.y, target.z));
    camera.updateProjectionMatrix();
  }, [camera, pairs, facing]);
  return null;
}

function Picture({ pairs }: { pairs: Pair[] }) {
  const facing = useStore((s) => s.state?.layout?.facing);
  const ground = useMemo(() => {
    const g = new THREE.GridHelper(4, 100, COLORS.cream, COLORS.cream);
    const m = g.material as THREE.LineBasicMaterial;
    m.transparent = true;
    m.opacity = 0.08;
    m.depthWrite = false;
    g.position.y = 0.0004;
    return g;
  }, []);
  return (
    <Canvas
      camera={{ fov: 32, near: 0.01, far: 10 }}
      dpr={[1, 2]}
      gl={{ antialias: true }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.ACESFilmicToneMapping;
        gl.toneMappingExposure = 1.05;
      }}
    >
      <color attach="background" args={["#0d0d12"]} />
      <ambientLight intensity={0.55} />
      <hemisphereLight args={["#faf8f2", "#08080c", 0.5]} />
      <directionalLight position={[1.2, 2.2, 1.4]} intensity={1.15} />
      <directionalLight position={[-1.5, 1.0, -1.0]} intensity={0.35} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.0005, 0]}>
        <planeGeometry args={[8, 8]} />
        <meshStandardMaterial color={COLORS.ground} roughness={1} />
      </mesh>
      <primitive object={ground} />
      <group quaternion={W_TO_THREE}>
        {pairs.map((p) => (
          <Arm key={p.arm} name={p.arm} />
        ))}
        <Suspense fallback={null}>
          {pairs.map((p) => (
            <RestMami key={p.mami} base={p.base} facing={facing} />
          ))}
        </Suspense>
      </group>
      <Framing pairs={pairs} facing={facing} />
    </Canvas>
  );
}

/** How a MAMI lies now, against the picture. */
function Where({ mami, label }: { mami: string; label: boolean }) {
  const text = useStore((s) => {
    const off = restOffset(s.state, mami);
    if (!off) return s.state?.world?.visible === false ? "world cube not seen" : "not seen"; // no world cube: no MAMI pose
    if (off.tilt <= IN_PLACE.tilt && (off.turn == null || off.turn <= IN_PLACE.turn)) return "✓";
    return [`tilt ${off.tilt.toFixed(0)}°`, off.turn != null && off.turn > IN_PLACE.turn ? `turn ${off.turn.toFixed(0)}°` : ""].filter(Boolean).join(" · ");
  });
  return (
    <span className={`where${text === "✓" ? " ok" : ""}`}>
      {label && <b>{mamiLabel(mami)}</b>}
      {text}
    </span>
  );
}

function engageNow(): void {
  useStore.setState({ engageAsk: false });
  void bridge.toggleEngage();
}

/**
 * After ENGAGE (relative following): shows the start pose before the arms follow, so the clutch starts from the MAMI
 * lying parallel to its arm's base, and the arm moves the way the MAMI is moved. Esc stays the e-stop.
 */
export function EngagePrompt() {
  const ask = useStore((s) => s.engageAsk);
  const held = useStore((s) => s.engageHeld || s.engageArming);
  const single = useStore((s) => isSingle(s.state));
  const pairs = usePairs();
  useEffect(() => {
    if (ask && held) useStore.setState({ engageAsk: false }); // engaged meanwhile (Space)
  }, [ask, held]);
  useEffect(() => {
    if (!ask) return;
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      engageNow();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [ask]);
  if (!ask) return null;
  const cancel = () => useStore.setState({ engageAsk: false });
  return (
    <div className="modal">
      <div className="window calwin engwin" role="dialog" aria-modal="true" aria-label="Start pose">
        <header>
          <h2>Start pose</h2>
          <span className="count">
            {pairs.map((p) => (
              <Where key={p.mami} mami={p.mami} label={!single} />
            ))}
          </span>
        </header>
        <div className="engpic">{pairs.length ? <Picture pairs={pairs} /> : null}</div>
        <footer>
          <button className="comic outline" onClick={cancel}>
            Cancel
          </button>
          <span className="gap" />
          <button className="comic primary" onClick={engageNow} title="Enter">
            Engage
          </button>
        </footer>
      </div>
    </div>
  );
}
