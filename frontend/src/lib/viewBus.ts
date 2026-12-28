import * as THREE from "three";

/**
 * The link between the 3D scene's camera and the view cube in the HUD. Not in the store: the camera moves every
 * frame, and re-rendering React for that would be wasteful. Directions are in the scene's frame
 * (x right, y up, z toward the user). The scene's ViewController fills in the functions.
 */
export const viewBus = {
  camera: new THREE.Quaternion(),
  /** Look at the scene from this direction. */
  look: (_from: THREE.Vector3): void => {},
  /** Turn the camera around its target, radians. */
  orbit: (_dTheta: number, _dPhi: number): void => {},
  home: (): void => {},
  /** The POV camera's own view. */
  pov: (): void => {},
};
