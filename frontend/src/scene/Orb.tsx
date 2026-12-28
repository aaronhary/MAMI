import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { ArmReach } from "../lib/proto";
import { armShown, useStore } from "../store";
import { applyPose, COLORS } from "./math";

const IDLE = { face: 0.035, rim: 0.3 };
const AT_LIMIT = { face: 0.1, rim: 0.75 };

const STEPS = 72; // around the base

/** The profile swept around the pan axis, z up, in the arm's base frame, closed at both ends. */
function spaceGeometry({ axis, profile, half_deg }: ArmReach): THREE.BufferGeometry {
  const pos: number[] = [];
  const nor: number[] = [];
  const half = (half_deg * Math.PI) / 180;
  const at = (a: number, [r, z]: [number, number]) => pos.push(axis[0] + r * Math.cos(a), axis[1] + r * Math.sin(a), z);
  const floor = Math.min(...profile.map((p) => p[1]));
  profile.forEach((p, i) => {
    const q = profile[(i + 1) % profile.length];
    if (p[1] <= floor + 1e-6 && q[1] <= floor + 1e-6) return; // the bottom, on the table: only its outline
    const l = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const [nr, nz] = [(q[1] - p[1]) / l, -(q[0] - p[0]) / l];
    for (let k = 0; k < STEPS; k++) {
      const [a, b] = [k, k + 1].map((j) => half * ((2 * j) / STEPS - 1));
      for (const [c, s] of [[a, p], [b, p], [b, q], [a, p], [b, q], [a, q]] as [number, [number, number]][]) {
        at(c, s);
        nor.push(nr * Math.cos(c), nr * Math.sin(c), nz);
      }
    }
  });
  for (const e of [-1, 1])
    for (let i = 1; i + 1 < profile.length; i++)
      for (const p of [profile[0], profile[i], profile[i + 1]]) {
        at(e * half, p);
        nor.push(-e * Math.sin(e * half), e * Math.cos(e * half), 0);
      }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  return g;
}

/** Its edges: every corner of the profile around the base, and the profile itself at both ends. */
function edgeLines({ axis, profile, half_deg }: ArmReach): THREE.BufferGeometry {
  const pts: THREE.Vector3[] = [];
  const half = (half_deg * Math.PI) / 180;
  const at = (a: number, [r, z]: [number, number]) => new THREE.Vector3(axis[0] + r * Math.cos(a), axis[1] + r * Math.sin(a), z);
  profile.forEach((p, i) => {
    for (let k = 0; k < STEPS; k++) pts.push(at(half * ((2 * k) / STEPS - 1), p), at(half * ((2 * (k + 1)) / STEPS - 1), p));
    for (const e of [-half, half]) pts.push(at(e, p), at(e, profile[(i + 1) % profile.length]));
  });
  return new THREE.BufferGeometry().setFromPoints(pts);
}

/** The arm's working space: a see-through horseshoe around the base. Orange while the arm waits at its limit. */
export function Orb({ arm }: { arm: string }) {
  const key = useStore((s) => JSON.stringify(s.config?.arms?.[arm]?.reach ?? null));
  const group = useRef<THREE.Group>(null);
  const objs = useMemo(() => {
    const reach = JSON.parse(key) as ArmReach | null;
    if (!reach?.profile) return null; // none, or a bridge from before the space had this shape
    const mat = new THREE.ShaderMaterial({
      uniforms: { color: { value: COLORS.cream.clone() }, face: { value: IDLE.face }, rim: { value: IDLE.rim } },
      vertexShader: `
        varying vec3 vN; varying vec3 vV;
        void main() {
          vec4 p = modelViewMatrix * vec4(position, 1.0);
          vN = normalMatrix * normal; vV = -p.xyz;
          gl_Position = projectionMatrix * p;
        }`,
      fragmentShader: `
        uniform vec3 color; uniform float face; uniform float rim;
        varying vec3 vN; varying vec3 vV;
        void main() {
          float edge = 1.0 - abs(dot(normalize(vN), normalize(vV)));
          gl_FragColor = vec4(color, face + rim * edge * edge * edge);
          #include <colorspace_fragment>
        }`,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const orb = new THREE.Mesh(spaceGeometry(reach), mat);
    orb.renderOrder = 3; // over the arm and the MAMIs, which may be faded
    const line = new THREE.LineSegments(edgeLines(reach), new THREE.LineBasicMaterial({ color: COLORS.cream, transparent: true, opacity: 0.25, depthWrite: false }));
    return { orb, line, mat };
  }, [key]);

  useEffect(
    () => () => {
      if (!objs) return;
      objs.orb.geometry.dispose();
      objs.line.geometry.dispose();
      objs.mat.dispose();
      (objs.line.material as THREE.Material).dispose();
    },
    [objs],
  );

  useFrame((_, dt) => {
    const g = group.current;
    if (!g || !objs) return;
    const { state, screen, settings } = useStore.getState();
    const a = state?.arms?.[arm];
    g.visible = !!a?.T_W_B && armShown(a) && settings.showReach && screen !== "setup";
    if (!g.visible || !a?.T_W_B) return;
    applyPose(g, a.T_W_B);
    const at = state?.mode === "lead" && !!a.limited;
    const k = 1 - Math.exp(-dt / 0.1);
    const to = at ? AT_LIMIT : IDLE;
    const u = objs.mat.uniforms;
    u.face.value += (to.face - u.face.value) * k;
    u.rim.value += (to.rim - u.rim.value) * k;
    (u.color.value as THREE.Color).lerp(at ? COLORS.orange : COLORS.cream, k);
    const lm = objs.line.material as THREE.LineBasicMaterial;
    lm.color.copy(u.color.value as THREE.Color);
    lm.opacity = at ? 0.6 : 0.25;
  });

  return (
    <group ref={group} visible={false}>
      {objs && <primitive object={objs.orb} />}
      {objs && <primitive object={objs.line} />}
    </group>
  );
}
