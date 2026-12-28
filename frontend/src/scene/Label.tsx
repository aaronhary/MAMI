import { useFrame, useThree } from "@react-three/fiber";
import { useLayoutEffect, useMemo, useRef, type CSSProperties, type RefObject } from "react";
import * as THREE from "three";

const BASE: CSSProperties = { position: "absolute", top: "0", left: "0", zIndex: 1, pointerEvents: "none", whiteSpace: "nowrap" };

/**
 * A line of text at a point of the scene. `el` gives access to it, for a text that changes every frame.
 * Not drei's <Html>: that keeps a React root of its own per label, which can throw when the label goes away.
 */
export function Label({ position, text = "", className = "", css, el }: { position: [number, number, number]; text?: string; className?: string; css?: CSSProperties; el?: RefObject<HTMLDivElement | null> }) {
  const at = useRef<THREE.Group>(null);
  const gl = useThree((s) => s.gl);
  const div = useMemo(() => Object.assign(document.createElement("div"), { className, textContent: text }), [className, text]);
  const v = useMemo(() => new THREE.Vector3(), []);
  useLayoutEffect(() => {
    Object.assign(div.style, BASE, css);
    gl.domElement.parentElement?.appendChild(div);
    if (el) el.current = div;
    return () => {
      div.remove();
      if (el) el.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [div, gl]);
  useFrame(({ camera, size }) => {
    if (!at.current) return;
    camera.updateMatrixWorld();
    at.current.updateWorldMatrix(true, false);
    v.setFromMatrixPosition(at.current.matrixWorld).project(camera);
    div.style.visibility = v.z > 1 ? "hidden" : ""; // behind the camera
    div.style.transform = `translate(${((v.x + 1) / 2) * size.width}px, ${((1 - v.y) / 2) * size.height}px) translate(-50%, -50%)`;
  });
  return <group ref={at} position={position} />;
}
