import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { ARM_BLACK } from "../store";

/** Soft studio reflections, for the arms only: without them black parts vanish into the black scene. */
let envMap: THREE.Texture | null = null;
function studio(gl: THREE.WebGLRenderer): THREE.Texture {
  if (!envMap) {
    const pm = new THREE.PMREMGenerator(gl);
    envMap = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    pm.dispose();
  }
  return envMap;
}

/** Black parts are matte, or flat faces mirror the lights and look grey; soft reflections still show their shape. */
const BLACK_ROUGHNESS = 0.78;
const BLACK_SHINE = 0.55;

/** Bounding sizes (mm, sorted) of the STS3215 bodies modelled inside the gripper carriage: case and horns. */
const SERVO_BODIES = [
  [25.4, 35.7, 45.6],
  [4.6, 19.2, 19.2],
  [6.9, 19.2, 19.2],
];

/**
 * The gripper carriage is one STL that also contains the gripper's servo. Split it: triangles of the connected
 * bodies that have a servo's size go to material group 1, the rest to group 0.
 */
function splitServo(geo: THREE.BufferGeometry): void {
  const pos = geo.getAttribute("position");
  const n = pos.count;
  const ids = new Map<string, number>();
  const vert = new Int32Array(n);
  const parent: number[] = [];
  const find = (i: number) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let i = 0; i < n; i++) {
    const k = `${pos.getX(i).toFixed(3)},${pos.getY(i).toFixed(3)},${pos.getZ(i).toFixed(3)}`;
    let id = ids.get(k);
    if (id === undefined) {
      id = parent.length;
      parent.push(id);
      ids.set(k, id);
    }
    vert[i] = id;
  }
  for (let t = 0; t < n; t += 3) {
    const a = find(vert[t]);
    parent[find(vert[t + 1])] = a;
    parent[find(vert[t + 2])] = a;
  }
  const boxes = new Map<number, THREE.Box3>();
  const p = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const r = find(vert[i]);
    let b = boxes.get(r);
    if (!b) boxes.set(r, (b = new THREE.Box3()));
    b.expandByPoint(p.fromBufferAttribute(pos, i));
  }
  const servo = new Set<number>();
  for (const [r, b] of boxes) {
    const s = b.getSize(p).toArray().sort((x, y) => x - y);
    if (SERVO_BODIES.some((d) => d.every((v, i) => Math.abs(v - s[i]) < 0.3))) servo.add(r);
  }
  const groups: [number[], number[]] = [[], []];
  for (let t = 0; t < n; t += 3) groups[servo.has(find(vert[t])) ? 1 : 0].push(t, t + 1, t + 2);
  geo.setIndex(groups[0].concat(groups[1]));
  geo.clearGroups();
  geo.addGroup(0, groups[0].length, 0);
  geo.addGroup(groups[0].length, groups[1].length, 1);
}

/**
 * How an SO-101 follower looks: everything in the arm's colour, the servos always black. The setup's pictures of the
 * arms were rendered with it too.
 */
export class ArmLook {
  readonly body: THREE.MeshStandardMaterial;
  readonly servo: THREE.MeshStandardMaterial;
  private readonly dressed = new WeakSet<THREE.Object3D>();
  private color = "";

  constructor(gl: THREE.WebGLRenderer) {
    const env = studio(gl);
    this.body = new THREE.MeshStandardMaterial({ envMap: env });
    this.servo = new THREE.MeshStandardMaterial({ color: ARM_BLACK, roughness: BLACK_ROUGHNESS, envMap: env, envMapIntensity: BLACK_SHINE });
    this.paint(ARM_BLACK);
  }

  /**
   * Gives the meshes it has not seen yet their materials and returns them. Meshes arrive asynchronously, so this runs
   * before every frame; `skip` leaves out meshes that are not the arm's own.
   */
  dress(root: THREE.Object3D, skip?: (m: THREE.Mesh) => boolean): THREE.Mesh[] {
    const fresh: THREE.Mesh[] = [];
    root.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && !this.dressed.has(m) && !skip?.(m)) fresh.push(m);
    });
    for (const m of fresh) {
      this.dressed.add(m);
      // the URDF's material names: "sts3215" for servos, "link5_1.stl" for the gripper carriage
      const src = (m.material as THREE.Material).name;
      if (src === "sts3215") m.material = this.servo;
      else if (src === "link5_1.stl") {
        splitServo(m.geometry);
        m.material = [this.body, this.servo];
      } else m.material = this.body;
    }
    return fresh;
  }

  /** The arm's colour, #rrggbb. */
  paint(color: string): void {
    if (color === this.color) return;
    // black needs the reflections to show its shape; in colours they, and the bright lights, wash the hue out
    this.color = color;
    const black = color === ARM_BLACK;
    this.body.color.set(color).multiplyScalar(black ? 1 : 0.65);
    this.body.roughness = black ? BLACK_ROUGHNESS : 0.5;
    this.body.envMapIntensity = black ? BLACK_SHINE : 0.12;
  }
}
