import { useGLTF } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { Pose7 } from "../lib/proto";
import { replayAperture, replayPose } from "../components/Replay";
import { mamiLabel, mamiShown, useStore } from "../store";
import { Ghost } from "./ghost";
import { Label } from "./Label";
import { alignPoint, alignPose, applyMatrix, colMajor, COLORS, poseToMatrix } from "./math";
import { armOf, restPose } from "./rest";
import { SmoothPose, SmoothValue } from "./smooth";
import { hideCadTiles, useCubeTiles } from "./Tags";

export const MAMI_GLB = `${import.meta.env.BASE_URL}models/mami.glb`;
export const CUBE_GLB = `${import.meta.env.BASE_URL}models/cube.glb`;

export function styleMami(root: THREE.Object3D): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    const n = (m.name + " " + (m.parent?.name ?? "")).toLowerCase();
    let color = COLORS.printed;
    let rough = 0.7;
    if (n.includes("apriltag") && n.includes("black")) color = new THREE.Color("#0a0a0e");
    else if (n.includes("april-tag")) color = new THREE.Color("#f4f1e8");
    else if (n.includes("skeleton")) color = new THREE.Color("#2b2b34");
    else if (n.includes("rod") || n.includes("bearing") || n.includes("gear")) {
      color = new THREE.Color("#8d8c92");
      rough = 0.4;
    } else if (n.includes("handle")) color = new THREE.Color("#cfc9bb");
    m.material = new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0.05 });
  });
}

export function Mami({ name }: { name: string }) {
  const gltf = useGLTF(MAMI_GLB);
  const config = useStore((s) => s.config);
  const group = useRef<THREE.Group>(null);
  const label = useRef<HTMLDivElement>(null);
  const lastPose = useRef<Pose7 | null>(null);
  const smooth = useMemo(() => ({ pose: new SmoothPose(), jaw: new SmoothValue(0.07) }), []);

  const cubeName = useMemo(() => {
    const map = config?.mami?.cubes ?? {};
    return Object.keys(map).find((k) => map[k] === name) ?? `mami_${name}`;
  }, [config, name]);
  const tiles = useCubeTiles(config?.cubes?.[cubeName], "+z"); // +z is the mount face

  const { scene, ghost, nodes } = useMemo(() => {
    const scene = gltf.scene.clone(true);
    hideCadTiles(scene);
    styleMami(scene);
    const ghost = new Ghost();
    ghost.addAll(scene);
    ghost.addAll(tiles);
    const nodes = {
      jawL: scene.getObjectByName("jaw_left"),
      jawR: scene.getObjectByName("jaw_right"),
      pinion: scene.getObjectByName("pinion"),
    };
    return { scene, ghost, nodes };
  }, [gltf, tiles]);

  // T_tcp_M: the GLB is in the MAMI frame M; the bridge reports T_W_tcp
  const T_tcp_M = useMemo(() => {
    const m = colMajor(config?.mami?.T_M_tcp);
    return m ? m.clone().invert() : new THREE.Matrix4().makeTranslation(0, 0, -0.066271);
  }, [config]);
  const T_M_cube = useMemo(() => colMajor(config?.mami?.T_M_cube), [config]);

  useEffect(() => () => scene.traverse((o) => (o as THREE.Mesh).isMesh && ((o as THREE.Mesh).material as THREE.Material).dispose()), [scene]);

  const tmp = useMemo(() => ({ m: new THREE.Matrix4(), tcp: new THREE.Object3D(), pose: new Array(7) as number[] }), []);
  useFrame((_, dt) => {
    const g = group.current;
    if (!g) return;
    const st = useStore.getState();
    const replay = st.replay;
    let pose: Pose7 | null = null;
    let state: "tracked" | "stale" | "lost" = "lost";
    let aperture: number | null = null;
    if (replay) {
      const p = replayPose(replay, name, st.replayT);
      pose = p as Pose7 | null;
      state = p ? "tracked" : "lost";
      aperture = replayAperture(replay, name, st.replayT);
    } else {
      const m = st.state?.mamis?.[name];
      if (m) {
        state = m.state;
        pose = m.T_W_tcp;
        aperture = m.jaw.aperture_m;
      }
    }
    if (pose) lastPose.current = pose;
    const show = pose ?? lastPose.current;
    const base = st.state?.arms?.[armOf(st.state, name)]?.T_W_B;
    const start = !show && !replay && base; // never seen yet: drawn in its start pose beside its arm
    if ((!show && !start) || (!replay && !mamiShown(st.state, name))) {
      g.visible = false;
      if (label.current) label.current.style.display = "none"; // HTML: does not follow the group
      return;
    }
    g.visible = true;
    const aCad = config?.mami?.aperture_cad ?? 0.05;
    let a: number;
    if (!show) {
      restPose(base!, st.state?.layout?.facing, tmp.m).multiply(T_tcp_M.clone().invert()); // T_W_M, as T_W_tcp below
      a = aCad;
    } else if (replay) {
      poseToMatrix(show, tmp.m); // scrubbing shows exactly what was recorded
      a = aperture ?? aCad;
    } else {
      // as lead mode sees it: after ENGAGE from the start pose, it jumps there beside its arm
      smooth.pose.apply(tmp.tcp, alignPose(st.state?.mamis?.[name]?.align, show, tmp.pose), dt);
      tmp.m.compose(tmp.tcp.position, tmp.tcp.quaternion, tmp.tcp.scale);
      a = smooth.jaw.step(aperture, aCad, dt);
    }
    applyMatrix(g, tmp.m.multiply(T_tcp_M));
    if (nodes.jawL) nodes.jawL.position.x = a / 2;
    if (nodes.jawR) nodes.jawR.position.x = -a / 2;
    if (nodes.pinion) {
      const r = config?.mami?.pinion_radius ?? 0.0072;
      nodes.pinion.rotation.z = (a - aCad) / (2 * r);
    }
    // "stale" is normal with a slow camera (poses arrive about 200 ms old) and the arm follows it: only "lost" shows
    const lost = state === "lost";
    ghost.fade(lost ? 0.25 : 1, dt);
    if (label.current) {
      label.current.textContent = lost ? `${mamiLabel(name)} lost`.toUpperCase() : "";
      label.current.style.display = lost ? "block" : "none";
    }
  });

  return (
    <group ref={group}>
      <primitive object={scene} />
      {T_M_cube && (
        <group matrixAutoUpdate={false} matrix={T_M_cube}>
          <primitive object={tiles} />
        </group>
      )}
      <Label position={[0, 0.06, 0.12]} className="tele" css={{ color: "var(--orange)", display: "none" }} el={label} />
    </group>
  );
}

/** Fading orange trail of the last ~2 s of a MAMI's TCP. */
export function Trail({ name }: { name: string }) {
  const N = 60;
  const line = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(N * 4), 4));
    const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false });
    return new THREE.Line(geo, mat);
  }, []);
  const v = useMemo(() => new THREE.Vector3(), []);
  useFrame(() => {
    const st = useStore.getState();
    const m = st.state?.mamis?.[name];
    const pts = st.replay || !st.settings.showTrails || !mamiShown(st.state, name) ? [] : (m?.trail ?? []);
    const n = Math.min(N, pts.length);
    const pos = line.geometry.getAttribute("position") as THREE.BufferAttribute;
    const col = line.geometry.getAttribute("color") as THREE.BufferAttribute;
    const lost = !m || m.state === "lost";
    for (let i = 0; i < n; i++) {
      const p = alignPoint(m?.align, pts[pts.length - n + i], v);
      pos.setXYZ(i, p.x, p.y, p.z);
      const u = (i + 1) / n;
      col.setXYZW(i, 1.0, 0.478, 0.184, (lost ? 0.35 : 0.9) * u * u);
    }
    line.geometry.setDrawRange(0, n);
    pos.needsUpdate = true;
    col.needsUpdate = true;
    line.visible = n > 1;
  });
  return <primitive object={line} />;
}

useGLTF.preload(MAMI_GLB);
