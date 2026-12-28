# The 6-axis follower: model and inverse kinematics

The SO-101 with the rotating elbow (part studio `SO101-rotating-elbow`, assembly `7DOF-SO101` in the MAMI Onshape
document) has a sixth joint, **`elbow_roll`**. It sits between the elbow and the wrist flex and turns the forearm
about its own length. With six joints the arm reaches a full pose: position and orientation. The 5-axis arm reaches
its position and only matches the orientation softly (IK weights 1.0 / 0.01, section 7 of
[architecture.md](architecture.md)).

In SETUP, after demo or hardware, the app asks for **5 axes** or **6 axes**. The answer is stored as `axes` in
`config/layout.yaml`; the demo and the hardware each keep their own. It applies to every follower of the setup. Leader
arms stay 5-axis.

| | 5 axes | 6 axes |
|---|---|---|
| Joints, in bus-ID order | pan 1, lift 2, elbow_flex 3, wrist_flex 4, wrist_roll 5, gripper 6 | pan 1, lift 2, elbow_flex 3, **elbow_roll 4**, wrist_flex 5, wrist_roll 6, gripper 7 |
| URDF | `assets/urdf/so101_parallel/` | `assets/urdf/so101_6axis/` |
| LeRobot calibration | `…/calibration/robots/so_follower/<id>.json` | `…/calibration/robots/so_follower_6axis/<id>.json` |
| IK | LeRobot `RobotKinematics` (placo) | `mami_lab/robots/kinematics6.py`: closed form, numpy only |

A 5-axis setup refuses an arm on which a motor with ID 7 answers ("a 7th motor answers, this is a 6-axis arm"), so a
6-axis arm is never driven with the 5-axis joint map.

## 1. The model

### Where it comes from

```bash
python tools/onshape_export.py --arm6          # assets/cad/so101_6axis/: one STL per part, assembly.json (poses, mates)
python tools/build_follower_urdf_6axis.py      # assets/urdf/so101_6axis/: URDF, meshes, build_report.json (~2 min)
```

The export needs `ONSHAPE_ACCESS_KEY` and `ONSHAPE_SECRET_KEY` in a file `.env` in the repository's folder (create
the keys at <https://dev-portal.onshape.com/keys>).

The 6-axis URDF is the 5-axis URDF with the forearm replaced:

1. The CAD parts that the 5-axis arm also has (upper arm, rotation pitch, wrist-flex motor holder, wrist roll pitch)
   are registered onto the 5-axis meshes with ICP. RMS: 0.28 to 0.38 mm.
2. Everything up to the elbow and everything from the wrist flex on stays as in the 5-axis URDF.
3. In between are two new links: `elbow_link` (the elbow part and its servo) and `forearm_link` (underarm, wrist
   motor holder, servo), joined by `elbow_roll` on the CAD's revolute mate.
4. The CAD's elbow axis lies 1.5 mm from the 5-axis URDF's elbow axis. The parts beyond the elbow are moved onto the
   URDF's axis, so that the roll axis crosses it exactly.

### Zero pose and directions

- **`elbow_roll` = 0:** the wrist-flex axis is parallel to the elbow axis, so the forearm is as on the 5-axis arm.
  With every joint at 0, the TCP is within 4 mm and 0.5° of the 5-axis arm's (a test checks this).
- **Positive direction:** the URDF axis points into the servo horn, the same rule as for pan, wrist flex and wrist
  roll.
- **Limits:** ±150°. This is an assumption: the CAD mates have no limits, so on the real arm the cables decide.

LeRobot counts 0° as the **middle of the range moved through during calibration**. So `elbow_roll` = 0 is right only
if the forearm turns equally far both ways from the pose described above. After the joint calibration, check this in
the 3D view: with the arm in its calibration pose, the wrist must bend in the same plane as the elbow.

### Where the other joints' angles count from

The middle of a joint's calibrated range is not the URDF's zero: the end stops are not symmetrical about it. In URDF
degrees, from the CAD's meshes turned until they touch, and as measured on the arm:

| joint | CAD | measured | correction |
|---|---|---|---|
| lift | -110 to +104 | -105.7 to +100.9 | the middle is -2.4 |
| elbow | -113 to +91 | -109.2 to +90.7 | the folded stop is +90.7 |
| wrist flex | -110 to +106 | -102.2 to +102.5 | none |
| wrist roll | -242.6 to +89.2 | 333 to 345 of travel | the middle is -76.7 |

- **Elbow:** folded, the forearm lies on the upper arm at 90.7 degrees. The stock SO-101 goes on to 96.8. With the
  forearm twisted by 45 degrees or more it touches at 84.5 already, so following folds it to 84 at most. The other end
  varied by 10 degrees between calibrations, so the angle counts from the folded stop.
- **Wrist roll:** the calibration asks for at least 325 degrees. It may start anywhere: readings are counted on past
  the encoder's end, and the joint is homed anew with its range in the encoder's middle.
- A measurement of the arm (`config/accuracy/`) replaces the corrections of lift, elbow and wrist flex.
- After a joint calibration the arm's model is built anew at once, so the 3D view is right without a restart.

### Geometry the IK relies on

Measured on the built URDF (`build_report.json`, `geometry_mm`):

| | |
|---|---|
| pan ⟂ lift, lift ∥ elbow | as in the 5-axis arm |
| roll axis ⟂ elbow axis, and crossing it | 0.0°, 0.0 mm |
| roll axis ⟂ wrist-flex axis | 0.0° |
| wrist flex and wrist roll cross (the **wrist centre**) | 0.0 mm |
| roll axis to wrist centre | **5.0 mm** |
| elbow axis to wrist centre, along the roll axis | 134.4 mm |
| TCP to wrist centre | 180.8 mm |
| roll axis ∥ wrist-roll axis in the zero pose | 0.007° |

### What the CAD showed

- The wrist-roll servo in the CAD is 3.95 mm from where it is on the 5-axis arm (the axis directions agree within
  0.01°). The URDF keeps the 5-axis position, because the gripper and wrist are the stock parts.
- In the CAD the elbow axis is 1.5 mm off the 5-axis URDF's (see step 4 above).

## 2. Inverse kinematics

Notation: product of exponentials. Joint *i* turns about the unit axis ω*ᵢ* through the point p*ᵢ*, both taken in the
base frame in the zero pose. R(ω, θ) is the rotation by θ about ω. M is the TCP pose in the zero pose, and c is the
wrist centre. The target is T = (R_T, t_T).

### Step 1: the wrist centre

Wrist flex and wrist roll both pass through c, so they do not move it. Its target follows from the TCP target alone:
C = R_T · c_tip + t_T, where c_tip is c in the TCP frame (fixed).

The roll axis does not pass through c; it misses it by 5 mm. So in the zero pose the wrist centre, turned by the elbow
roll, is c₄(q₄) = p₄ + R(ω₄, q₄)(c − p₄). Steps 2 and 3 take q₄ as known; step 5 deals with that.

### Step 2: pan

Lift and elbow turn about axes parallel to ω₂. Such rotations do not change the component of a point along ω₂. After
the pan, the lift axis points along R(ω₁, q₁) ω₂ = ω₂ cos q₁ + (ω₁ × ω₂) sin q₁ (ω₁ ⟂ ω₂). So, with u = C − p₁:

  A cos q₁ + B sin q₁ = k,  where A = ω₂ · u,  B = (ω₁ × ω₂) · u,  k = ω₂ · (c₄ − p₁)

  q₁ = atan2(B, A) ± acos(k / √(A² + B²))

The two solutions are the arm reaching forward and the arm reaching back over the top. Beyond reach, |k| > √(A² + B²)
is clamped: the arm points toward the target. If √(A² + B²) = 0, the wrist centre is on the pan axis and the pan is
free (a singularity).

### Step 3: elbow, then lift (Paden-Kahan 3, then 1)

Turn the target back by the pan: C′ = p₁ + R(ω₁, −q₁)(C − p₁).

- **Elbow.** The lift turns about p₂, so the distance from p₂ to the wrist centre depends on the elbow alone:
  |R(ω₃, q₃)(c₄ − p₃) + p₃ − p₂| = |C′ − p₂|. In the plane ⟂ ω₃ this is a triangle with two known sides. With u₁ and
  v₁ the projections of c₄ − p₃ and p₂ − p₃, and δ² = |C′ − p₂|² − (ω₃ · (c₄ − p₂))²:

    q₃ = θ₀ ± acos((|u₁|² + |v₁|² − δ²) / (2 |u₁| |v₁|)),  θ₀ = atan2(ω₃ · (u₁ × v₁), u₁ · v₁)

  These are elbow up and elbow down. Beyond reach the cosine is clamped and the arm stretches.
- **Lift.** One rotation about ω₂ takes the elbow-turned wrist centre onto C′: q₂ = SP1(ω₂, p_e − p₂, C′ − p₂).

### Step 4: the wrist (Paden-Kahan 2, then 1)

The last three joints must make R_w = (R₁R₂R₃)ᵀ R_T Mᵀ. Wrist roll leaves its own axis ω₆ in place, so roll and flex
must turn ω₆ onto t = R_w ω₆: R(ω₄, q₄) R(ω₅, q₅) ω₆ = t. The intermediate direction z = R(ω₅, q₅) ω₆ lies on both cones:

  z = a ω₄ + b ω₅ ± γ (ω₄ × ω₅)

with a, b from z · ω₄ = t · ω₄ and z · ω₅ = ω₆ · ω₅, and γ from |z| = 1. Then q₅ = SP1(ω₅, ω₆, z) and q₄ = SP1(ω₄, z, t).
The two signs are the wrist flipped one way or the other. Finally q₆ = SP1(ω₆, ω₅, (R₄R₅)ᵀ R_w ω₅).

**Straight wrist.** In the zero pose ω₆ is parallel to ω₄. So with q₅ = 0, z lies along ω₄ and q₄ is undefined: only
q₄ + q₆ matters. The solver then keeps q₄ from the joints now.

### Step 5: the 5 mm offset

Steps 2 to 4 use c₄(q₄) with the elbow roll of the joints now. If step 4 finds another q₄, the wrist centre was
assumed in the wrong place. Steps 2 to 4 are therefore repeated with the new q₄, up to 3 passes. Each pass shrinks the
change of q₄ about 25-fold (the offset over the forearm, 5/134). Up to 6 undamped Newton steps on the full URDF then
remove what remains, including the model's small deviations from parallel and perpendicular.

A solution counts only when it reaches the target within 0.1 mm and 0.05°. Code:
[`Chain6`](../mami_lab/robots/kinematics6.py) (`_pan`, `_arm`, `_wrist`, `refine`).

### Choosing a solution

Steps 2 to 4 give up to 8 branches: pan forward or back, elbow up or down, wrist flipped or not. Each is turned by
whole turns into its joint limits, nearest to the joints now. They are ranked by distance from the joints now, and the
first one that becomes exact wins.

Two cases step instead, by damped least squares, from the joints now (`Chain6.step`). The damping is adaptive:
λ_max = 0.02 below the smallest singular value 0.04, and 1 rad of orientation counts as 10 cm.

1. **The wrist is almost straight** (|wrist flex| < 15°) and the target is near (within 5 cm and 30°). There the
   closed form leaves the split between the two rolls, and the direction of the bend, to the noise. The step keeps
   them still, and the bend follows smoothly through straight.
2. **No exact solution within the limits.** The step then gets as close as it can, position first.

**Near singular poses** (straight wrist, stretched arm, wrist centre above the pan axis), a target that moved a little
can ask a lot of a joint. Example: with the wrist bent 2°, 20 mm and 8° ask for 80° of both rolls. The safety layer
refuses an IK result more than 30° from the measured joints. So when the target is near and the exact solution would
move a joint more than 12°, the IK steps there instead, at most 12° per call. The arm moves 1.8° per tick at most
anyway (90°/s at 50 Hz), so it gets there just as fast. Meanwhile the residual is shown.

For a near target the IK tries only the two nearest branches, and its step takes 6 damped iterations (12 otherwise):
the control loop calls it again on the next tick, and the arm itself moves at most 1.8° per tick. When the target has
not changed since the last call and the result is exact or no longer changes, the loop reuses the result instead of
calling the IK again.

### What it achieves

Measured on this machine:

| | |
|---|---|
| closed form finds the true joints (random poses within the limits) | 297 of 300; the rest are a straight wrist or a stretched arm, where neighbouring solutions are a hair apart |
| tracking at 50 Hz (random paths, including through a straight wrist) | error 0.000 mm / 0.00°, largest joint step 0.5 to 0.8° per tick |
| from random far-away joints | 298 of 300 within 1 mm and 1°; the other two (wrist centre near the pan axis) within 0.22 mm and 2.2° |
| demo, 60 s engaged, two arms | no IK refusal (73 before the 12° step limit) |
| time per call | 0.1 to 0.2 ms compiled (numba); the reference in Python 1.2 to 1.6 ms, damped steps about 2 ms |

### Compiled

`robots/kinematics6_jit.py` is the same IK compiled with numba: the same steps on arrays, NaN where the Python returns
None. It releases the interpreter while it runs (`nogil`), so the camera threads go on meanwhile. numba compiles it in a
separate process the first time the bridge starts (about a minute; the Python version runs meanwhile) and keeps the
result on disk, so later starts load it in half a second. It is used once it gave the same joints as the Python version
on a test pose; `MAMI_IK_JIT=0` turns it off. `test_the_compiled_ik_gives_the_reference_joints` compares the two on
300 targets: the same joints, or, where two branches are equally near and rounding picks the other, a result at least
as exact.

Both add 1e-12 to the damping of every step: an undamped step at an exactly singular pose then stays solvable instead
of raising.

### Known behaviour

- **Straight wrist with a noisy MAMI pose.** The two rolls turn about the same line there, and noise in the MAMI's
  orientation moves them. With 0.6° of raw jitter and the wrist bent less than 5°, the elbow roll wanders over 14 to
  18° in 10 s, by up to 2.7° per tick. From a 20° bend on it is calm (< 5°). In practice: work with the wrist a little
  bent.
- **Ready pose.** The zero pose has a straight wrist, so lead mode started there turns the rolls a long way: a hand
  whose tilt circles winds the forearm and wrist rolls toward their limits (±150°), and the IK then takes the slow
  damped and no-exact paths. So a 6-axis arm's HOME, and the demo arm's start, is `READY_6` in `robots/arm.py`: lift
  −20°, elbow 5°, wrist 60° (the gripper 45° down, 31 cm out and 14 cm up). In a closed-loop simulation of the demo
  hand from there, both arms keep the rolls within ±100° with no IK refusal, against 10 to 16 refusals a minute from
  the zero pose. A HOME set in `arms.yaml` wins. Its `wrist_roll` counts from level (the
  gripper's rods horizontal, camera on top), not from the calibrated zero, which is halfway between the end stops.
- **Wrist centre right above the pan axis.** The pan is undefined there. The arm holds its pan and gets close.

## Following a hand

The hand's pose is a target, not a command: the TCP glides to it (`robots/glide.py`), and every tick the joints take one
small step along (`ArmKinematics6.track`, always from its own last answer).

- **One smooth motion.** The TCP moves like a critically damped spring with a top speed (`motion.smooth_hz`, 2.5 Hz). A
  target that jumps, or comes late, only changes where it is heading. When poses come unevenly the spring gets slower, so
  that the arm is still under way when the next one arrives. A joint at its top speed (90 degrees/s) slows down all of
  them, the turning first: the TCP's place comes first.
- **An untwisted elbow.** Every gripper pose can be reached with two elbow rolls half a turn apart, the wrist bent one
  way or the other. One of the two is always within 90 degrees of untwisted, so the roll stays within 100 degrees and the
  arm goes to the nearest exact pose there. Without that limit it winds up in the mirrored pose until the wrist roll
  meets its stop, and has to swing all the way back. A swing of more than 100 degrees is made only if the gripper would
  otherwise point more than 25 degrees wrong.
- **A straight wrist is passed through.** There the roll hardly turns the gripper but would have to swing round to
  follow exactly. It follows slowly instead, the wrist flex changes sign, and the gripper is a few degrees off meanwhile.
- **Directions out of reach** are eased toward the arm's natural pose at that place, just until an exact pose exists.
  That depends on the target alone. Chased step by step, the arm would contort itself into dead ends.
- **One side of the elbow.** The elbow is straight at -74 degrees. The other way it meets its stop after 23 degrees, a
  dead end, so following stays on the side with room.
- **Blocked.** The IK never looks at how far the arm trails. A joint more than 15 degrees behind its command slows the
  glide down, near 30 degrees it stops (`check_behind`).

Measured with a model of the servos fitted to the arm's own hardware tests (12 random hands each from HOME and from the
folded rest pose, turns up to 35 degrees), against the version before, which stepped ahead, waited, and refused jumps:

| | before | now |
|---|---|---|
| time the arm was frozen by a refused jump | 0.6 to 0.7 s of 14 s | none |
| TCP behind the hand (from HOME, median) | 24 mm | 8 mm |
| elbow roll beyond 120 degrees (from the rest pose) | 5 of 12 hands | none |
| speed ripple of the commanded joints above 3 Hz | 17 to 23 degrees/s | 5 to 6 |

### The working space

`robots/reach.py` holds the space the app draws around the arm. Nowhere can the gripper turn all the way round: the wrist
centre lies 18 cm behind the TCP. In this space it can turn 20 degrees about any axis from a usual working direction:
fingers between level and straight down, up to 30 degrees to either side of straight away from the base. Which of these
directions, depends on the place: pointing straight down only works low, near the table.

The pan joint turns all of that round the base, so the space is one upright profile swept 85 degrees to either side of
forward: a thick horseshoe of 49 L, 18 to 43 cm from the pan axis and up to 30 cm high, with a hollow around the base.
The profile was measured with the IK, with a convex outline fitted to it (93 % of it, 2 % beyond, on its rim). Its
lowest inner corner is cut from 16 to 18 cm: there the gripper only works straight down. At the two ends about 10 to
30 % of the profile no longer meets the rule. Joint limits only, but in the poses tried the gripper stays 4 cm clear of
the rest of the arm.

The gripper's direction is kept to what the space was measured for, too (`Reach.face`): up to 45 degrees to either side
of straight away from the base, 20 beyond that, 20 above level. While following, the shoulder goes no further than 70
degrees and the wrist no further back than 75. Without these limits a hand far to the side with the gripper still
pointing forward made the arm fold itself up to its stops, and it did not come out again.

Beyond it the TCP waits at the nearest point of the space. To a hand on the other side of the base the arm goes round
the front: its target is never more than 35 degrees further round than the arm, so the straight way there does not cut
through the hollow. Behind the arm it waits at the end on its side. An arm engaged outside of the space is not pulled
in, it only cannot go further out.
