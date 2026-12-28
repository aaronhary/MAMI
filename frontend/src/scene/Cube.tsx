import { useGLTF } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useStore } from "../store";
import { Ghost } from "./ghost";
import { CUBE_GLB } from "./Mami";
import { SmoothPose } from "./smooth";
import { hideCadTiles, useCubeTiles } from "./Tags";

/** A tracked or registered tag cube (world cube, calibration cube) at its pose in W. */
export function Cube({ name }: { name: string }) {
  const gltf = useGLTF(CUBE_GLB);
  const cfg = useStore((s) => s.config?.cubes?.[name]);
  const group = useRef<THREE.Group>(null);
  const tiles = useCubeTiles(cfg, "");
  const smooth = useMemo(() => new SmoothPose(), []);
  const { scene, ghost } = useMemo(() => {
    const scene = gltf.scene.clone(true);
    hideCadTiles(scene);
    scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) m.material = new THREE.MeshStandardMaterial({ color: "#2b2b34", roughness: 0.8 });
    });
    const ghost = new Ghost();
    ghost.addAll(scene);
    ghost.addAll(tiles);
    return { scene, ghost };
  }, [gltf, tiles]);
  useEffect(() => () => scene.traverse((o) => (o as THREE.Mesh).isMesh && ((o as THREE.Mesh).material as THREE.Material).dispose()), [scene]);

  useFrame((_, dt) => {
    const g = group.current;
    if (!g) return;
    const c = useStore.getState().state?.cubes?.[name];
    if (!c?.T_W) {
      g.visible = false;
      return;
    }
    g.visible = true;
    smooth.apply(g, c.T_W, dt);
    ghost.fade(c.state === "tracked" ? 1 : c.state === "stale" ? 0.6 : 0.25, dt);
  });

  return (
    <group ref={group}>
      <primitive object={scene} />
      <primitive object={tiles} />
    </group>
  );
}

useGLTF.preload(CUBE_GLB);
