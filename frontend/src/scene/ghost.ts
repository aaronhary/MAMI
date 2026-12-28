import * as THREE from "three";

/**
 * Fades a model as one solid. Plain transparency shows every hidden inner face of a CAD model; here a
 * depth-only copy of each mesh is drawn first, so a faded model still shows only its front surfaces.
 * At full opacity the materials are opaque and the copies are off.
 */
export class Ghost {
  private depth: THREE.Mesh[] = [];
  private mats = new Set<THREE.Material>();
  private op = 1;
  private target = 1;
  private static depthMat = new THREE.MeshBasicMaterial({ colorWrite: false });

  add(mesh: THREE.Mesh): void {
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      this.mats.add(m);
      this.apply(m);
    }
    mesh.renderOrder = 1;
    const d = new THREE.Mesh(mesh.geometry, Ghost.depthMat);
    d.name = "ghost-depth";
    d.renderOrder = 0;
    d.visible = this.op < 1;
    d.raycast = () => {};
    mesh.add(d);
    this.depth.push(d);
  }

  addAll(root: THREE.Object3D): void {
    const found: THREE.Mesh[] = [];
    root.traverse((o) => (o as THREE.Mesh).isMesh && o.visible && found.push(o as THREE.Mesh));
    found.forEach((m) => this.add(m));
  }

  /** Ease toward an opacity (states flip quickly when tracking is marginal; the model should not flash). */
  fade(target: number, dt: number): void {
    this.target = target;
    if (this.op === this.target) return;
    const next = this.op + (this.target - this.op) * (1 - Math.exp(-dt / 0.12));
    this.op = Math.abs(next - this.target) < 0.01 ? this.target : next;
    for (const m of this.mats) this.apply(m);
    for (const d of this.depth) d.visible = this.op < 1;
  }

  private apply(m: THREE.Material): void {
    const t = this.op < 1;
    if (m.transparent !== t) {
      m.transparent = t;
      m.needsUpdate = true;
    }
    m.opacity = this.op;
  }
}
