import * as THREE from "three";
import type { Pose7 } from "../lib/proto";

/** Bridge world frame W is z-up; the scene puts everything W-framed under a group rotated -90° about x. */
export const W_TO_THREE = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);

export function wToThree(x: number, y: number, z: number, out = new THREE.Vector3()): THREE.Vector3 {
  return out.set(x, z, -y);
}

export function poseToMatrix(p: Pose7 | number[], out = new THREE.Matrix4()): THREE.Matrix4 {
  const q = new THREE.Quaternion(p[3], p[4], p[5], p[6]);
  if (q.lengthSq() < 1e-9) q.set(0, 0, 0, 1);
  q.normalize();
  return out.compose(new THREE.Vector3(p[0], p[1], p[2]), q, new THREE.Vector3(1, 1, 1));
}

export function applyPose(obj: THREE.Object3D, p: Pose7 | number[]): void {
  obj.position.set(p[0], p[1], p[2]);
  obj.quaternion.set(p[3], p[4], p[5], p[6]);
  if (obj.quaternion.lengthSq() < 1e-9) obj.quaternion.set(0, 0, 0, 1);
  obj.quaternion.normalize();
}

export function applyMatrix(obj: THREE.Object3D, m: THREE.Matrix4): void {
  m.decompose(obj.position, obj.quaternion, obj.scale);
}

export function colMajor(arr: number[] | undefined | null): THREE.Matrix4 | null {
  if (!arr || arr.length !== 16) return null;
  return new THREE.Matrix4().fromArray(arr);
}

export const COLORS = {
  ink: new THREE.Color("#08080c"),
  ground: new THREE.Color("#0b0b11"),
  cream: new THREE.Color("#faf8f2"),
  printed: new THREE.Color("#e6e1d5"),
  orange: new THREE.Color("#ff7a2f"),
  orangeDeep: new THREE.Color("#b8501c"),
  halt: new THREE.Color("#ff522f"),
};

const _A = new THREE.Matrix4();
const _P = new THREE.Matrix4();
const _v = new THREE.Vector3();
const _q = new THREE.Quaternion();
const _s = new THREE.Vector3();

/** The pose `p` in the frame `align` turns W into (Pose7 both), or `p` itself without one. */
export function alignPose(align: Pose7 | null | undefined, p: Pose7, out: number[] = new Array(7)): Pose7 {
  if (!align) return p;
  poseToMatrix(align, _A).multiply(poseToMatrix(p, _P)).decompose(_v, _q, _s);
  out[0] = _v.x;
  out[1] = _v.y;
  out[2] = _v.z;
  out[3] = _q.x;
  out[4] = _q.y;
  out[5] = _q.z;
  out[6] = _q.w;
  return out as Pose7;
}

/** A point in that frame. */
export function alignPoint(align: Pose7 | null | undefined, p: ArrayLike<number>, out = new THREE.Vector3()): THREE.Vector3 {
  out.set(p[0], p[1], p[2]);
  return align ? out.applyMatrix4(poseToMatrix(align, _A)) : out;
}
