import { useEffect, useMemo } from "react";
import * as THREE from "three";
import type { CubeConfig } from "../lib/proto";
import { httpBase, useStore } from "../store";
import { colMajor } from "./math";

/*
 * Cube tiles. The CAD tile carries the relief of one example tag (id 10), and simplifying that mesh for the
 * GLB tears it into spikes that stick out around the real tag. So the tiles are built here instead: a clean
 * plate whose face is one texture, the cube's own tag with its white margin. The GLB's tiles stay hidden.
 */
const PX_TAG = 512; // 64 px per cell of an 8-cell tag
const PLATE_M = 0.002;
const GAP_M = 0.0003; // hairline between neighbouring plates
const PAPER = "#f4f1e8";

const textures = new Map<string, THREE.CanvasTexture>();

function tileTexture(family: string, id: number | null, tagEdge: number, edge: number): THREE.CanvasTexture {
  const base = httpBase();
  const key = `${base}/${family}/${id}/${tagEdge}/${edge}`;
  const hit = textures.get(key);
  if (hit) return hit;
  const size = Math.round((PX_TAG * edge) / tagEdge);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8; // with mipmaps: the cells stay clean at a distance and at grazing angles
  textures.set(key, tex);
  if (id != null) {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const o = Math.round((size - PX_TAG) / 2);
      ctx.imageSmoothingEnabled = false;
      ctx.globalCompositeOperation = "multiply"; // the tag's white cells take the plate's colour
      ctx.drawImage(img, o, o, PX_TAG, PX_TAG);
      tex.needsUpdate = true;
    };
    img.onerror = () => textures.delete(key);
    img.src = `${base}/api/tags/${family}/${id}.png?v=2`; // v: browsers keep these for a day
  }
  return tex;
}

/** A plate with mitred sides: outer face in the z = 0 plane (x right, y up, z out), so six close a cube. */
function plateGeometry(edge: number): THREE.BufferGeometry {
  const a = edge / 2 - GAP_M;
  const b = a - PLATE_M;
  const o = [[-a, -a], [a, -a], [a, a], [-a, a]];
  const i = [[-b, -b], [b, -b], [b, b], [-b, b]];
  const uvO = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const pos: number[] = [];
  const uv: number[] = [];
  const quad = (c: number[][], t: number[][]) => {
    for (const k of [0, 1, 2, 0, 2, 3]) {
      pos.push(...c[k]);
      uv.push(...t[k]);
    }
  };
  quad(o.map(([x, y]) => [x, y, 0]), uvO);
  const margin = [0.01, 0.01]; // sides: plain plate colour
  for (let k = 0; k < 4; k++) {
    const n = (k + 1) % 4;
    quad([[...i[k], -PLATE_M], [...i[n], -PLATE_M], [...o[n], 0], [...o[k], 0]], [margin, margin, margin, margin]);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  return g;
}

const FACES = { "+x": [1, 0, 0], "-x": [-1, 0, 0], "+y": [0, 1, 0], "-y": [0, -1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1] } as const;

/**
 * The tiles of a cube in the cube frame K: one per configured tag, plain ones on the faces without a tag.
 * `bare` lists faces that carry no tile at all (a MAMI's mount face).
 */
export function useCubeTiles(cube: CubeConfig | undefined, bare: string): THREE.Group {
  const edge = useStore((s) => s.config?.rig.cube_edge_m ?? 0.044);
  const group = useMemo(() => {
    const g = new THREE.Group();
    if (!cube) return g;
    const geo = plateGeometry(edge);
    const open = new Set(Object.keys(FACES).filter((f) => !bare.split(",").includes(f)));
    const z = new THREE.Vector3();
    const add = (id: number | null, m: THREE.Matrix4) => {
      const map = tileTexture(cube.family, id, cube.tag_edge_m, edge);
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map, roughness: 0.85 }));
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(m);
      mesh.name = `tile ${id ?? "blank"}`;
      g.add(mesh);
    };
    for (const [id, arr] of Object.entries(cube.T_K_tag)) {
      const m = colMajor(arr)!;
      z.setFromMatrixColumn(m, 2);
      for (const [f, n] of Object.entries(FACES)) if (z.dot(new THREE.Vector3(...n)) > 0.9) open.delete(f);
      add(Number(id), m);
    }
    for (const f of open) {
      const n = new THREE.Vector3(...FACES[f as keyof typeof FACES]);
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
      add(null, new THREE.Matrix4().compose(n.multiplyScalar(edge / 2), q, new THREE.Vector3(1, 1, 1)));
    }
    return g;
  }, [cube, bare, edge]);
  useEffect(
    () => () =>
      group.children.forEach((o) => {
        const m = o as THREE.Mesh;
        m.geometry.dispose();
        (m.material as THREE.Material).dispose(); // textures stay cached
      }),
    [group],
  );
  return group;
}

/** Hide the GLB's own (torn) tile meshes. */
export function hideCadTiles(root: THREE.Object3D): void {
  root.traverse((o) => {
    if ((o as THREE.Mesh).isMesh && /tile_/i.test(o.name)) o.visible = false;
  });
}
