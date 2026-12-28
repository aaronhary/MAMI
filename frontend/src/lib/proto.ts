// Messages and state of the mami-lab bridge (mami_lab/api/app.py, mami_lab/runtime.py).

export type Pose7 = [number, number, number, number, number, number, number]; // x y z qx qy qz qw
export type TrackState = "tracked" | "stale" | "lost";

export interface ArgInfo {
  name: string;
  type: string;
  choices?: string[] | null;
  optional?: boolean;
  help?: string;
}
export interface CommandInfo {
  name: string;
  usage: string;
  help: string;
  args: ArgInfo[];
  needs_token: boolean;
}

export interface TokenInfo {
  holder: string | null;
  you: boolean;
  requests?: string[];
}

export interface LogLine {
  type: "log";
  t: number;
  level: "debug" | "info" | "warn" | "error";
  src: string;
  msg: string;
  echo?: string;
  client?: string;
  local?: boolean;
}

export interface EventMsg {
  type: "event";
  name: string;
  data: any;
  t?: number;
}

export interface Hello {
  type: "hello";
  server: string;
  version: string;
  client_id: string;
  mock: boolean;
  commands: CommandInfo[];
  token: TokenInfo;
  logs: LogLine[];
}

export interface IkInfo {
  pos_err_mm?: number;
  residual_rot_deg?: number;
  residual_axis_W?: [number, number, number];
  reachable: boolean;
  reason?: string;
}

export interface ArmState {
  connected: boolean;
  selected?: boolean; // false: single-arm layout, another arm is controlled (this one holds)
  torque: boolean;
  q_deg: Record<string, number> | null;
  cmd_deg: Record<string, number> | null;
  urdf_q: Record<string, number> | null;
  holding: boolean;
  hold_reason: string | null;
  gripper_note: string | null;
  error: string | null;
  registered: boolean; // its position was measured; else T_W_B is assumed from the chosen facing
  T_W_B: Pose7 | null;
  T_W_tcp: Pose7 | null;
  lead_target_W: Pose7 | null; // where the MAMI asks the TCP to be, also beyond the arm's working space
  limited?: boolean; // ... it is beyond: the TCP waits at the limit
  ik: IkInfo | null;
  leader: string | null;
  kind: string;
}

export interface JawState {
  state: TrackState | "uncalibrated";
  age_ms: number | null;
  aperture_m: number | null;
  jaw_pos: [number, number] | null;
  rms_px: number | null;
  mount_shift_px: number | null;
  quality: "ok" | "no_mount" | "approx_intrinsics" | null;
  rejected: number;
  rejecting: boolean;
}

export interface MamiState {
  state: TrackState;
  age_ms: number | null;
  T_W_tcp: Pose7 | null;
  rms_px: number | null;
  n_tags: number;
  trail: [number, number, number][];
  jaw: JawState;
  align?: Pose7 | null; // T_A_W: W turned to its arm's start pose (set at ENGAGE, arm base not measured); lead mode uses A
}

export interface CubeState {
  state: TrackState;
  age_ms: number | null;
  T_W: Pose7 | null;
  rms_px: number | null;
  n_tags: number;
}

export interface CamState {
  uid?: string;
  kind?: string;
  fps: number;
  target_fps?: number;
  frames?: number;
  dropped?: number;
  opened?: boolean;
  calibrated?: boolean; // intrinsics measured, not guessed
  error?: string | null;
  size?: [number, number] | null;
  perc?: { hz: number; detect_ms: number | null; lat_ms_p50: number | null; lat_ms_p95: number | null; error: string | null };
}

export interface DetState {
  size: [number, number];
  tags: number[][]; // [id, x0, y0, x1, y1, x2, y2, x3, y3] normalised
  approx: boolean;
  vfov_deg?: number;
}

export type RecSource = "mami" | "arms";

export interface RecState {
  source: RecSource; // what episodes are made of: MAMI poses or arm joints
  state: "idle" | "armed" | "recording" | "stopped" | "saving";
  task: string;
  t_s: number;
  episode: number;
  session: string | null;
  busy: string | null;
  exporting?: number; // LeRobot exports queued + running
  last_qa: { ok: boolean; flags: string[]; tracked: Record<string, number>; duration_s: number } | null;
  dataset: { repo_id: string; fps: number; image_width: number; private: boolean; auto_export: boolean; root: string };
}

/** The gripper while its motor is moved with buttons; positions in encoder steps (4096 a turn). */
export interface GripState {
  now: number | null;
  lo: number;
  hi: number;
  closed: number | null; // marked there
  open: number | null;
  moving: -1 | 0 | 1; // closing, still, opening
  stopped: -1 | 0 | 1; // held up in that direction: an end stop
  swapped: boolean;
  travel_deg: number | null;
  done: boolean;
}

export interface WizardState {
  kind: string;
  target: string;
  state: string;
  samples: number;
  need: number;
  message: string;
  result?: any;
  // cube
  sides?: { seen: number; need: number };
  fast?: boolean; // the cube moves too fast for a sharp picture
  // joints
  phase?: "middle" | "range";
  steps?: number; // encoder steps per turn
  joints?: Record<string, { lo: number; hi: number; now: number; done: boolean; free?: boolean; deg?: number; need?: number | null }>; // every servo; free: no end stops
  grip?: GripState | null; // joints (second step) and gripper: moved by its motor
  // servos: the joints in chain order, the servo ID found for each, the joint to move now
  order?: string[];
  ids?: Record<string, number>;
  current?: string | null;
}

export interface State {
  type: "state";
  seq?: number;
  t: number;
  mock: boolean;
  mode: "basic" | "lead" | "collect";
  estop: "off" | "hold" | "torque_off";
  engaged: boolean;
  arms: Record<string, ArmState>;
  layout?: {
    arms: string; // "dual" or the name of the single arm
    chosen?: boolean; // one or two arms: was decided once
    facing: "away" | "user" | null; // null: sideways or mixed
    facing_fixed: boolean; // every arm in use was measured by `cal base`: nothing to choose
    axes?: 5 | 6; // the followers: the SO-101 as it comes, or with the elbow roll
  };
  control: {
    leaders: Record<string, any>;
    teleop: boolean;
    control_hz: number;
    tick_ms_p95: number | null;
    lat_ms: { p50: number | null; p95: number | null };
    lead: { scale: number; w_pos: number; w_rot: number; absolute: boolean; gripper_follow: boolean; mapping: Record<string, string> };
    hwtest?: HwTestState;
  };
  mamis: Record<string, MamiState>;
  cubes: Record<string, CubeState>;
  world: { cube?: string; confirmed?: boolean; visible?: boolean; age_ms?: number | null; T_W_C?: Pose7 | null };
  cams: Record<string, CamState>;
  dets: Record<string, DetState>;
  rec: RecState;
  wizard: WizardState | null;
  hwplay?: HwPlayState | null;
  token?: TokenInfo;
  views?: Record<string, { placed: boolean; sees_world: boolean; T_W_C: number[] | null }>; // overview cameras
}

export interface HealthCheck {
  name: string;
  ok: boolean;
  warn: boolean;
  detail: string;
  fix: string | null;
}

export interface CubeConfig {
  source: string;
  family: string;
  tag_edge_m: number;
  tags: number[];
  T_K_tag: Record<string, number[]>; // column-major 4x4
}

/** The arm's working space (base frame, m): an upright profile swept around the pan axis, a thick horseshoe. */
export interface ArmReach {
  axis: [number, number];
  profile: [number, number][]; // (distance from the axis, height), counter-clockwise
  half_deg: number; // to either side of forward
  free_deg: number; // the gripper turns that far about any axis in it
}

export interface ArmConfig {
  role: "follower" | "leader";
  port: string;
  id: string; // LeRobot calibration
  calibrated: boolean; // that calibration exists
  gripper_motor?: boolean; // followers: false while the gripper servo is not fitted (the gripper is simulated)
  reach?: ArmReach | null; // 6-axis followers
  motor_ids?: Record<string, number> | null; // followers: joint -> servo ID, once assigned
}

/** What the setup can choose from (GET /api/hardware). */
export interface Hardware {
  ports: { port: string; desc?: string | null }[];
  calibrations: { followers: string[]; leaders: string[] };
  cameras: { uid: string; name: string }[];
}

/** The hardware test's numbers at the tool tip (mm, s; null: not measured). */
export interface HwResult {
  hold_mm: number | null; // how close the arm stops to its command
  track_fast_mm: number | null; // how far it trails in fast moves
  track_slow_mm: number | null; // and in slow ones
  jitter_move_mm: number | null; // shake while moving slowly
  jitter_hold_mm: number | null; // shake while holding
  settle_s: number | null; // time to settle after a fast move
  total_mm?: number | null; // estimate only: calibration and stopping error together
}
export type HwSettings = Record<string, number | boolean>;
export interface HwTest {
  time: string;
  arm: string;
  settings: HwSettings;
  result: HwResult;
  duration_s: number;
}
export interface HwArm {
  estimate: { values: HwResult; source: "bench" | "test"; unsure: string[]; same_as_test: boolean };
  model_mm: number | null; // the calibrated model's residual (accuracy file), null: not measured
  last: HwTest | null;
  previous: HwTest | null;
  same: HwTest | null; // the latest test with exactly the current settings
  play?: HwPlay[]; // the last two joint play measurements, oldest first
  mount_cube?: string | null; // the tag cube whose place on this arm was measured
  base_measured?: boolean;
}
/** One joint's play: its encoder while pushed both ways, and with a tracked cube what the camera saw. */
export interface HwPlayJoint {
  n: number;
  play_deg?: number | null; // the stroke length most strokes share, stop to stop (torque off)
  play_steps?: number;
  strokes?: number; // strokes seen
  counted?: number; // of those, the ones of that length
  too_far?: number; // longer: pushed on past the stop, the gears turned
  short?: number; // shorter: not to the stop
  last?: "ok" | "far" | "short" | null; // the latest stroke
  not_on_arm?: boolean; // the camera's cube did not move with the arm
  tip_mm?: number; // the play at the tool tip, at this pose
  cam_mm?: number | null; // the cube moved (camera)
  enc_mm?: number | null; // the encoders say it moved
  hidden_mm?: number | null; // what the encoders did not see
  n_cam?: number;
}
export interface HwPlayRest {
  enc_noise_steps?: number;
  cam_noise_mm?: number | null;
  offset_mm?: number | null; // at rest: the cube from where the model puts it (mount known)
  offset_B_mm?: number[]; // the same in the arm's base frame (x forward, y left, z up)
  not_on_arm?: boolean; // that offset is too large: the cube is not on this arm
  n_cam?: number;
}
export interface HwPlay {
  time: string;
  arm: string;
  cube: string | null;
  rest: HwPlayRest;
  results: Record<string, HwPlayJoint>;
}
export interface HwPlayState {
  state: "rest" | "joint" | "done" | "aborted";
  arm: string;
  cube: string | null;
  mount: boolean;
  base: "measured" | "from the cube";
  joints: string[];
  joint: string | null;
  why: string | null;
  rest_left_s: number | null;
  cam: { seen: boolean; role: string | null; n: number } | null; // n: camera samples so far
  rest: HwPlayRest;
  results: Record<string, HwPlayJoint>;
  saved: boolean;
}
export interface HwSummary {
  settings: HwSettings;
  defaults: HwSettings;
  ranges: Record<string, [number, number]>;
  arms: Record<string, HwArm>;
  cubes?: string[]; // tag cubes that can be an end effector (not the world cube)
}
export interface HwTestState {
  state: "idle" | "running" | "done" | "aborted";
  what?: "test" | "show";
  arm?: string;
  label?: string;
  progress?: number;
  t_s?: number;
  why?: string | null;
}

export interface Config {
  mock: boolean;
  versions: Record<string, string | null>;
  rig: { status: string; sources: Record<string, any>; T_cube_tcp: number[][]; cube_edge_m: number; tag_family: string; jaw_tags: Record<string, any>; report: string };
  cubes: Record<string, CubeConfig>;
  mami: { T_M_tcp: number[]; T_M_cube: number[]; aperture_cad: number; pinion_radius: number; cubes: Record<string, string> };
  world: { cube: string; confirmed: boolean };
  tracking: Record<string, any>;
  lead: Record<string, any>;
  safety: Record<string, any>;
  motion?: Record<string, any>;
  hardware?: HwSummary;
  dataset: Record<string, any>;
  jaws: Record<string, boolean>; // MAMI -> jaw zero calibrated
  arms: Record<string, ArmConfig>;
  lerobot_calibrations: { followers: string[]; leaders: string[] };
  camera_roles: Record<string, { uid: string }>;
  lan?: { http?: string; https?: string }; // where other devices reach the bridge; https: phones as cameras
  dirs: Record<string, string>;
  urdf: string; // the followers' model, 5 or 6 axes
  axes?: 5 | 6;
  joints?: string[]; // the followers' joints, the gripper last
}

export interface ReplayData {
  id: string;
  meta: any;
  videos: Record<string, { url: string; t: number[] }>;
  mamis: Record<string, { t: number[]; pose: number[][] }>;
  jaws: Record<string, { t: number[]; aperture: number[] }>;
  arms: Record<string, { t: number[]; urdf_q: Record<string, number>[] }>;
  qa: any;
}

export interface SessionInfo {
  id: string;
  task: string;
  source: RecSource;
  duration_s: number;
  qa: { ok: boolean; flags: string[] } | null;
  exported: boolean;
}
