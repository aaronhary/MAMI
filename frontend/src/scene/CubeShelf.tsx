import { useGLTF } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { CubeConfig } from "../lib/proto";
import { useStore } from "../store";
import { colMajor, W_TO_THREE } from "./math";
import { CUBE_GLB, MAMI_GLB, styleMami } from "./Mami";
import { hideCadTiles, useCubeTiles } from "./Tags";

/** The cards this is drawn on, in pixels (.cubecard in app.css). They get narrower when many have to fit. */
export const CARD = { w: 148, gap: 14, y: 62 };

export interface ShelfItem {
  name: string; // of the cube
  mami: boolean; // it sits on a MAMI, which is shown with it
}

/** The cube with its own tags, or blank tiles while they are not known. */
function useTiles(name: string, bare: string): THREE.Group {
  const cfg = useStore((s) => s.config?.cubes?.[name]);
  const family = useStore((s) => s.config?.rig.tag_family ?? "tag36h11");
  const blank = useMemo<CubeConfig>(() => ({ source: "", family, tag_edge_m: 0.03, tags: [], T_K_tag: {} }), [family]);
  return useCubeTiles(cfg ?? blank, bare);
}

function Plain({ name }: { name: string }) {
  const gltf = useGLTF(CUBE_GLB);
  const tiles = useTiles(name, "");
  const body = useMemo(() => {
    const o = gltf.scene.clone(true);
    hideCadTiles(o);
    o.traverse((x) => {
      if ((x as THREE.Mesh).isMesh) (x as THREE.Mesh).material = new THREE.MeshStandardMaterial({ color: "#2b2b34", roughness: 0.8 });
    });
    return o;
  }, [gltf]);
  return (
    <group quaternion={W_TO_THREE} scale={1500}>
      <primitive object={body} />
      <primitive object={tiles} />
    </group>
  );
}

function OnMami({ name }: { name: string }) {
  const gltf = useGLTF(MAMI_GLB);
  const tiles = useTiles(name, "+z"); // +z is the mount face
  const T_M_cube = useStore((s) => s.config?.mami.T_M_cube);
  const T = useMemo(() => colMajor(T_M_cube), [T_M_cube]);
  const { body, centre, scale } = useMemo(() => {
    const body = gltf.scene.clone(true);
    hideCadTiles(body);
    styleMami(body);
    const bb = new THREE.Box3().setFromObject(body);
    return { body, centre: bb.getCenter(new THREE.Vector3()).negate(), scale: 146 / bb.getSize(new THREE.Vector3()).length() };
  }, [gltf]);
  return (
    <group scale={scale}>
      <group position={centre}>
        <primitive object={body} />
        {T && (
          <group matrixAutoUpdate={false} matrix={T}>
            <primitive object={tiles} />
          </group>
        )}
      </group>
    </group>
  );
}

/** One piece on its card. It turns while it is the one to be turned in front of the camera. */
function Piece({ item, index, of, turning }: { item: ShelfItem; index: number; of: number; turning: boolean }) {
  const size = useThree((s) => s.size);
  const w = Math.min(CARD.w, (size.width - of * CARD.gap) / (of + 1)); // the last card is the "+"
  const spin = useRef<THREE.Group>(null);
  const rest = item.mami ? 2.5 : 0.62;
  useFrame((_, dt) => {
    const g = spin.current;
    if (!g) return;
    if (turning) g.rotation.y += dt * 1.1;
    else {
      const off = THREE.MathUtils.euclideanModulo(rest - g.rotation.y + Math.PI, 2 * Math.PI) - Math.PI; // the short way back
      g.rotation.y += off * (1 - Math.exp(-dt / 0.15));
    }
  });
  return (
    <group position={[-size.width / 2 + index * (w + CARD.gap) + w / 2, size.height / 2 - CARD.y, 0]} rotation={[item.mami ? 0.25 : 0.5, 0, 0]} scale={w / CARD.w}>
      <group ref={spin} rotation={[0, rest, 0]}>
        {item.mami ? <OnMami name={item.name} /> : <Plain name={item.name} />}
      </group>
    </group>
  );
}

/** Draws again only when something changes, or while a piece turns. */
function OnDemand({ busy }: { busy: boolean }) {
  const invalidate = useThree((s) => s.invalidate);
  const config = useStore((s) => s.config);
  useEffect(() => {
    // the tag pictures and a turn back to rest take a moment
    const t = window.setInterval(invalidate, busy ? 33 : 60);
    const stop = busy ? 0 : window.setTimeout(() => clearInterval(t), 2500);
    return () => {
      clearInterval(t);
      clearTimeout(stop);
    };
  }, [invalidate, busy, config]);
  return null;
}

export function CubeShelf({ items, turning }: { items: ShelfItem[]; turning: string | null }) {
  return (
    <div className="shelf" aria-hidden="true">
      {/* the cards below it take the clicks */}
      <Canvas style={{ pointerEvents: "none" }} orthographic frameloop="demand" camera={{ position: [0, 0, 500], near: 1, far: 1000, zoom: 1 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
        <ambientLight intensity={0.8} />
        <directionalLight position={[1, 2, 3]} intensity={2} />
        <directionalLight position={[-3, 1, 1]} intensity={0.6} />
        <Suspense fallback={null}>
          {items.map((it, i) => (
            <Piece key={it.name} item={it} index={i} of={items.length} turning={turning === it.name} />
          ))}
        </Suspense>
        <OnDemand busy={turning != null} />
      </Canvas>
    </div>
  );
}
