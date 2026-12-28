import * as THREE from "three";
import type { Pose7, State } from "../lib/proto";

/**
 * The MAMI's start pose: it stands on the table on the front of its handle's bottom and on the bottoms of both
 * clamps, its fingers pointing the way its arm faces (parallel to the arm's base). The 3D scene draws a MAMI there
 * until it is first seen, and ENGAGE asks for it.
 *
 * Measured on mami.glb (frame M: fingers +z, handle -y, jaws along x): tilted 42.5° about x, the handle's bottom
 * front edge and both clamp bottoms share one plane, 58.3 mm from the M origin.
 */
const TILT = (42.5 * Math.PI) / 180;
const LIFT = 0.0583;
const BESIDE = { away: 0.26, user: 0.45 }; // from the base toward the operator: behind an arm facing away, in front of one facing you
export const REST_CONTACTS_M: [number, number, number][] = [
  [0, -0.0949, -0.0172], // front of the handle's bottom
  [0.0275, -0.0076, 0.078], // left clamp
  [-0.0275, -0.0076, 0.078], // right clamp
];
const UP_M = new THREE.Vector3(0, Math.cos(TILT), -Math.sin(TILT));
const FWD_M = new THREE.Vector3(0, Math.sin(TILT), Math.cos(TILT));
const Z = new THREE.Vector3(0, 0, 1);

/** The arm a MAMI leads. */
export function armOf(s: State | null, mami: string): string {
  return s?.control.lead.mapping?.[mami] ?? mami;
}

/** An arm base's forward (its x axis, level) and position in W. */
function baseAxes(T_W_B: Pose7 | number[]): { f: THREE.Vector3; p: THREE.Vector3 } {
  const q = new THREE.Quaternion(T_W_B[3], T_W_B[4], T_W_B[5], T_W_B[6]).normalize();
  const f = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
  f.z = 0;
  if (f.lengthSq() < 1e-9) f.set(1, 0, 0);
  return { f: f.normalize(), p: new THREE.Vector3(T_W_B[0], T_W_B[1], T_W_B[2]) };
}

/** T_W_M of the start pose beside the arm with base T_W_B (the table at the base's height). */
export function restPose(T_W_B: Pose7 | number[], facing: string | null | undefined, out = new THREE.Matrix4()): THREE.Matrix4 {
  const { f, p } = baseAxes(T_W_B);
  const left = new THREE.Vector3().crossVectors(Z, f);
  const s = Math.sin(TILT);
  const c = Math.cos(TILT);
  // M's x stays level (to the left), its y and z turn about it: fingers forward and a little down, handle down
  out.makeBasis(left, f.clone().multiplyScalar(s).addScaledVector(Z, c), f.clone().multiplyScalar(c).addScaledVector(Z, -s));
  const side = facing === "user" ? BESIDE.user : -BESIDE.away;
  out.setPosition(p.addScaledVector(f, side).addScaledVector(Z, LIFT));
  return out;
}

/**
 * How far a tracked MAMI is from lying in the start pose: tilt (degrees off level) and turn (degrees off parallel).
 * No turn for an arm whose base was not measured: W's axes say nothing about which way it faces, the MAMI tells it.
 */
export function restOffset(s: State | null, mami: string): { tilt: number; turn: number | null } | null {
  const m = s?.mamis?.[mami];
  const arm = s?.arms?.[armOf(s, mami)];
  const base = arm?.T_W_B;
  if (!m?.T_W_tcp || m.state !== "tracked" || !base) return null;
  const q = new THREE.Quaternion(m.T_W_tcp[3], m.T_W_tcp[4], m.T_W_tcp[5], m.T_W_tcp[6]).normalize(); // TCP axes = M axes
  const up = UP_M.clone().applyQuaternion(q);
  const fwd = FWD_M.clone().applyQuaternion(q);
  fwd.z = 0;
  const deg = (r: number) => (r * 180) / Math.PI;
  const turn = !arm.registered ? null : fwd.lengthSq() < 1e-6 ? 180 : deg(fwd.normalize().angleTo(baseAxes(base).f));
  return { tilt: deg(up.angleTo(Z)), turn };
}
