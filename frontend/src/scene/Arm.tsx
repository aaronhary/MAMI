import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import URDFLoader, { type URDFRobot } from "urdf-loader";
import { replayJoints } from "../components/Replay";
import { armColor, armShown, httpBase, useStore } from "../store";
import { ArmLook } from "./armLook";
import { Ghost } from "./ghost";
import { applyPose } from "./math";
import { SmoothValue } from "./smooth";

THREE.Cache.enabled = true; // the two arms share the same STL files

/** One SO-101 follower from the parallel-gripper URDF, at its registered base, driven by measured joints. */
export function Arm({ name }: { name: string }) {
  const gl = useThree((s) => s.gl);
  const group = useRef<THREE.Group>(null);
  const [robot, setRobot] = useState<URDFRobot | null>(null);
  const urdfPath = useStore((s) => s.config?.urdf ?? "/assets/urdf/so101_parallel/so101_parallel.urdf");
  const look = useMemo(
    () => ({
      skin: new ArmLook(gl),
      ghost: new Ghost(),
      joints: {} as Record<string, SmoothValue>,
      mock: undefined as boolean | undefined,
      unknown: true, // no joint was measured yet
    }),
    [gl],
  );

  useEffect(() => {
    let cancelled = false;
    const loader = new URDFLoader();
    loader.parseCollision = false;
    loader.load(`${httpBase()}${urdfPath}`, (r) => {
      if (!cancelled) setRobot(r);
    });
    return () => {
      cancelled = true;
    };
  }, [urdfPath]);

  // Meshes arrive asynchronously (and a duplicate in-flight request is invisible to a LoadingManager), so whatever
  // has arrived is dressed before it is first drawn.
  const restyle = (r: URDFRobot) => {
    for (const m of look.skin.dress(r, (o) => o.name === "ghost-depth")) look.ghost.add(m);
  };

  useFrame((_, dt) => {
    const g = group.current;
    if (!g) return;
    const s = useStore.getState().state;
    const a = s?.arms?.[name];
    if (!a || !a.T_W_B || !armShown(a)) {
      g.visible = false;
      return;
    }
    g.visible = true;
    if (robot) restyle(robot);
    applyPose(g, a.T_W_B);
    const { replay, replayT } = useStore.getState();
    const now = replay ? replayJoints(replay, name, replayT) : a.urdf_q;
    // from the demo to the hardware or back: the pose of the one says nothing about the other
    if (look.mock !== s.mock) Object.assign(look, { mock: s.mock, unknown: true });
    if (now) look.unknown = false;
    if (robot && (now || look.unknown)) {
      const q: Record<string, number> = {};
      if (!now) for (const [j, v] of Object.entries(look.joints)) q[j] = v.step(0, 0, dt / 5); // gently to its zero pose
      for (const [j, v] of Object.entries(now ?? {})) q[j] = (look.joints[j] ??= new SmoothValue(0.04)).step(v, v, dt);
      robot.setJointValues(q);
    }
    // torque off: the arm is limp (drawn faded)
    look.ghost.fade(a.connected && a.selected !== false ? (a.torque ? 1 : 0.7) : 0.3, dt);
    look.skin.paint(armColor(useStore.getState().settings, name));
  });

  return <group ref={group}>{robot && <primitive object={robot} />}</group>;
}
