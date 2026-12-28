import * as THREE from "three";

/** Share of the remaining distance to cover in `dt` seconds with time constant `tau`. */
const ease = (dt: number, tau: number) => 1 - Math.exp(-dt / tau);

const SNAP_M = 0.25; // a larger step is a re-appearance somewhere else, not motion

/**
 * Display smoothing only. The bridge sends ~30 states/s and tracked poses arrive in uneven steps; these
 * followers glide to the newest value every rendered frame. Recording and robot control never see them.
 */
export class SmoothPose {
  private p = new THREE.Vector3();
  private q = new THREE.Quaternion();
  private live = false;
  private tp = new THREE.Vector3();
  private tq = new THREE.Quaternion();
  constructor(private tau = 0.05) {}

  /** Move `obj` toward pose [x y z qx qy qz qw]. */
  apply(obj: THREE.Object3D, pose: ArrayLike<number>, dt: number): void {
    this.tp.set(pose[0], pose[1], pose[2]);
    this.tq.set(pose[3], pose[4], pose[5], pose[6]);
    if (this.tq.lengthSq() < 1e-9) this.tq.identity();
    this.tq.normalize();
    if (!this.live || this.p.distanceTo(this.tp) > SNAP_M) {
      this.p.copy(this.tp);
      this.q.copy(this.tq);
      this.live = true;
    } else {
      const a = ease(dt, this.tau);
      this.p.lerp(this.tp, a);
      this.q.slerp(this.tq, a);
    }
    obj.position.copy(this.p);
    obj.quaternion.copy(this.q);
  }
}

/**
 * A scalar that follows its measurement as a critically damped spring: no overshoot, no visible steps.
 * While there is no measurement (null: tag hidden, frame dropped) it settles at the last one instead of
 * jumping to a default, so an opening that was 12 mm stays 12 mm until it is seen again.
 */
export class SmoothValue {
  private x: number | null = null;
  private v = 0;
  private goal: number | null = null;
  constructor(private tau = 0.06) {}

  step(measured: number | null | undefined, fallback: number, dt: number): number {
    if (measured != null) this.goal = measured;
    if (this.goal == null) return fallback; // never measured yet
    if (this.x == null) {
      this.x = this.goal;
      return this.x;
    }
    const w = 1 / this.tau;
    const h = Math.min(dt, 0.1);
    const e = Math.exp(-w * h);
    const d = this.x - this.goal;
    const c = this.v + w * d;
    this.x = this.goal + (d + c * h) * e;
    this.v = (this.v - w * c * h) * e;
    return this.x;
  }
}
