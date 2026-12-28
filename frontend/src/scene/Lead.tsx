import { useFrame } from "@react-three/fiber";
import { useMemo, useRef } from "react";
import * as THREE from "three";
import { useStore } from "../store";
import { alignPose, applyPose, COLORS } from "./math";
import { armOf } from "./rest";

/** Ghost of the lead target (where the TCP is asked to go), a dashed tether from the arm's TCP,
 * and the residual arc: the rotation the 5-DoF arm could not follow, about its axis, at the TCP. */
export function LeadGhost({ arm }: { arm: string }) {
  const ghost = useRef<THREE.Group>(null);
  const objs = useMemo(() => {
    const mat = new THREE.MeshBasicMaterial({ color: COLORS.orange, transparent: true, opacity: 0.35, depthWrite: false });
    const edge = new THREE.LineBasicMaterial({ color: COLORS.orange, transparent: true, opacity: 0.95 });
    // gripper glyph in the TCP frame: x = slide axis, z = approach (pads at the origin)
    const glyph = new THREE.Group();
    const parts: [number, number, number, number, number, number][] = [
      [0.026, 0, -0.025, 0.006, 0.014, 0.05], // left jaw
      [-0.026, 0, -0.025, 0.006, 0.014, 0.05], // right jaw
      [0, 0, -0.053, 0.058, 0.014, 0.006], // bridge
    ];
    for (const [x, y, z, sx, sy, sz] of parts) {
      const g = new THREE.BoxGeometry(sx, sy, sz);
      const mesh = new THREE.Mesh(g, mat);
      mesh.position.set(x, y, z);
      const l = new THREE.LineSegments(new THREE.EdgesGeometry(g), edge);
      l.position.copy(mesh.position);
      glyph.add(mesh, l);
    }
    const tetherGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]);
    const tether = new THREE.Line(tetherGeo, new THREE.LineDashedMaterial({ color: COLORS.orange, dashSize: 0.01, gapSize: 0.008, transparent: true, opacity: 0.5, depthWrite: false }));
    // from the MAMI to the gripper while the arm waits at the edge of its working space (Orb.tsx)
    const pull = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineDashedMaterial({ color: COLORS.orange, dashSize: 0.016, gapSize: 0.012, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false }),
    );
    pull.frustumCulled = tether.frustumCulled = false; // their ends move, the bounds are not computed again
    pull.renderOrder = 4; // over the orb, and seen through the arm
    const arcGeo = new THREE.BufferGeometry();
    arcGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(65 * 3), 3));
    const arc = new THREE.Line(arcGeo, new THREE.LineBasicMaterial({ color: COLORS.orange, linewidth: 2 }));
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.006, 0.016, 12), new THREE.MeshBasicMaterial({ color: COLORS.orange }));
    return { glyph, tether, pull, arc, head };
  }, []);

  const v = useMemo(
    () => ({ n: new THREE.Vector3(), u: new THREE.Vector3(), w: new THREE.Vector3(), p: new THREE.Vector3(), c: new THREE.Vector3(), z: new THREE.Vector3(), q: new THREE.Quaternion() }),
    [],
  );

  useFrame(() => {
    const st = useStore.getState().state;
    const a = st?.arms?.[arm];
    const active = !!st && st.mode === "lead" && !!a?.lead_target_W;
    const g = ghost.current;
    if (g) g.visible = active;
    objs.tether.visible = active && !!a?.T_W_tcp;
    objs.pull.visible = false;
    objs.arc.visible = false;
    objs.head.visible = false;
    if (!active || !a || !a.lead_target_W) return;
    if (g) applyPose(g, a.lead_target_W);
    if (a.T_W_tcp) {
      const pos = objs.tether.geometry.getAttribute("position") as THREE.BufferAttribute;
      pos.setXYZ(0, a.T_W_tcp[0], a.T_W_tcp[1], a.T_W_tcp[2]);
      pos.setXYZ(1, a.lead_target_W[0], a.lead_target_W[1], a.lead_target_W[2]);
      pos.needsUpdate = true;
      objs.tether.computeLineDistances();
    }
    const mami = a.limited ? Object.keys(st.mamis ?? {}).find((m) => armOf(st, m) === arm) : undefined;
    const m = mami ? st.mamis[mami] : undefined;
    if (a.T_W_tcp && m?.T_W_tcp) {
      const from = alignPose(m.align, m.T_W_tcp); // where the MAMI is drawn
      const pos = objs.pull.geometry.getAttribute("position") as THREE.BufferAttribute;
      pos.setXYZ(0, from[0], from[1], from[2]);
      pos.setXYZ(1, a.T_W_tcp[0], a.T_W_tcp[1], a.T_W_tcp[2]);
      pos.needsUpdate = true;
      objs.pull.computeLineDistances();
      objs.pull.visible = true;
    }
    // residual arc
    const rv = a.ik?.residual_axis_W;
    const ang = rv ? Math.hypot(rv[0], rv[1], rv[2]) : 0;
    if (!rv || !a.T_W_tcp || ang < (2 * Math.PI) / 180) return;
    v.n.set(rv[0], rv[1], rv[2]).divideScalar(ang);
    v.c.set(a.T_W_tcp[0], a.T_W_tcp[1], a.T_W_tcp[2]);
    // start the arc from the TCP approach axis projected into the plane normal to the residual axis
    v.q.set(a.T_W_tcp[3], a.T_W_tcp[4], a.T_W_tcp[5], a.T_W_tcp[6]).normalize();
    v.z.set(0, 0, 1).applyQuaternion(v.q);
    v.u.copy(v.z).addScaledVector(v.n, -v.z.dot(v.n));
    if (v.u.lengthSq() < 1e-6) v.u.set(1, 0, 0).addScaledVector(v.n, -v.n.x);
    v.u.normalize();
    v.w.crossVectors(v.n, v.u);
    const R = 0.055;
    const pos = objs.arc.geometry.getAttribute("position") as THREE.BufferAttribute;
    const N = 64;
    for (let i = 0; i <= N; i++) {
      const t = (ang * i) / N;
      v.p.copy(v.c).addScaledVector(v.u, R * Math.cos(t)).addScaledVector(v.w, R * Math.sin(t));
      pos.setXYZ(i, v.p.x, v.p.y, v.p.z);
    }
    pos.needsUpdate = true;
    objs.arc.geometry.setDrawRange(0, N + 1);
    objs.arc.visible = true;
    // arrow head tangent to the arc at its end
    v.p.copy(v.c).addScaledVector(v.u, R * Math.cos(ang)).addScaledVector(v.w, R * Math.sin(ang));
    objs.head.position.copy(v.p);
    v.z.copy(v.u).multiplyScalar(-Math.sin(ang)).addScaledVector(v.w, Math.cos(ang)).normalize();
    objs.head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.z);
    objs.head.visible = true;
  });

  return (
    <>
      <group ref={ghost}>
        <primitive object={objs.glyph} />
      </group>
      <primitive object={objs.tether} />
      <primitive object={objs.pull} />
      <primitive object={objs.arc} />
      <primitive object={objs.head} />
    </>
  );
}
