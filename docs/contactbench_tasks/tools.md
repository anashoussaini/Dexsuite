# Tool tasks (`dexsuite/environments/single/contactbench/tools.py`)

A hand tool held in the gripper turns a fastener: a screw of the kit's toy assembly block (tasks 13-16, the Allen key
and the screwdriver) or a nut on a bolt (tasks 17-18, the wrench). Nothing joins the tool to the fastener: it turns
it only through contact (the 5.0 mm square drive in the 5.48 mm square socket, the wrench's jaw faces on the nut's
flats). The tool starts pinched between the pads: an initial state placed at the first physics step after the
robot's reset (the fingers touching its faces, the tool at rest in its grip pose, nothing pressed into anything), the
finger drives commanded 10 N (Allen key, wrench; ContactBench 9.5 N) or 12 N (screwdriver; 11-12 N) past the touch.
Contact model: the base's (pads mu 1.4 with a 10 ms time constant, `PAD_TIMECONST`; the no-slip pass at 40
iterations); the fastener rides the kit's thread joint (a slide along its axis and a hinge about it, coupled at the
CAD lead) with the kit's thread friction (`cb.ThreadFriction`) and touches nothing at the start.

Screw scene: `cb.installed("toy_assembly_block", "", "screw-<l>")`, both halves and the captive nut fixed on the
table, the block's centre drawn uniformly in a 0.15 m square around (0.50, 0.0) m, its yaw in 90 +- 30 deg. Horizon
1200 steps (60 s, the paper's limit). The nut scenes and horizon are under tasks 17-18.

Shared success checks (all from measured state, events tracked every physics step):

- `turned_by_tool_in_hand`: both pads on the tool (> 0.5 N each) for 98 % of the time the fastener turned, no
  contact between the robot itself and the block or bolt (< 0.05 N), less than 2 deg of turning without the tool on
  the fastener. "On the fastener": contact force past 0.05 N; for the nut also the jaw seated on the flats (task 17).
- `tool_stayed_seated`: while the tool turned the fastener it was seated (screws: the tip at least 1 mm inside the
  socket, within 1 mm of the screw axis, its flats within 15 deg of the socket's; the nut: the jaw at least 3 mm over
  the nut's flats, the throat's centre within 1.5 mm of the nut's axis, the faces within 10 deg of the flats); less
  than 1 deg of turning otherwise (no cam-out, no turning with the jaw on the nut's top).
- `tool_kept_in_hand`: pinched by both pads now and for 98 % of the episode, never on the table, its centre less than
  8 mm from where it started in the hand frame (ContactBench's tool-centre-to-TCP drift).
- `tool_off_fastener`: no contact with the block, the tip at least 10 mm above the fastener's face and 30 mm from it.
- `moved_away_and_stopped`: the grasp point 50 mm or more from where the tool last touched the fastener, and still
  (under 5 mm/s, every arm joint under 0.05 rad/s) for the last second.
- The holding test (ContactBench's probe), run by the task once the fastener is done, the tool clear and the robot
  still for 0.3 s (screws: 5 mN m on the hinge for 1 s each way; the nut: a torque-limited drag, task 17).

Stages (`progress`): tool on the fastener, seated (tighten) / preload broken (loosen), done, tool off and robot
stopped, holding test passed.

The verdicts carry the base's two wrist peaks: `peak_wrist_force_N`, the gripper's net contact force averaged over
10 ms (`WRIST_FORCE_WINDOW_S`, a wrist F/T sensor's bandwidth), and `peak_wrist_force_raw_N`, its largest physics
step; the experts add the tool's drift in the hand, the tool-on-fastener contact peak, the tool's largest distance
from the fastener's axis while turning, the tool-on-static-part peak and the pinched share of the episode.

## The arm's IK in the tool experts (`_tools.ARM`)

`make_env`'s arm IK has a posture cost on every joint (0.02) whose target is the arm's configuration at the IK's
first solve after reset, and it is never updated. Turning the hand about the vertical, that cost pulled joint 7 back
toward its start, so the IK turned the hand with joints 1, 3 and 5 instead: the elbow swivelled through 90 deg at 45
deg/s, the hand fell up to 5 mm behind its target, the tool's tip was driven onto the socket's floor, and the hand
climbed the tool by up to 13 mm (the drift past ContactBench's 8 mm limit and the jams of the screwdriver's tip in
the socket). The tool experts build the task with `make_env(..., arm=ARM)`: joint 7's posture cost is 0, the other
joints' 0.1 (at 0.5 the arm could not reach the block; at 0.02 with joint 7 free the elbow still swivelled 120 deg),
so joint 7 alone turns the tool. Shared change: `make_env` takes an `arm` dict merged into the arm controller's
config (backwards compatible: the default is unchanged). Turning faster than about 40 deg/s the IK still swivels the
elbow (at 56 deg/s joint 1 went to 40 deg, joint 3 to -45 deg), so the strokes stay paced by the arm's lag.

## The screw experts (`scripts/contactbench/experts/_tools.py`, `drive_screw`)

They hold the squeeze at the task's start value by closing the finger targets on the measured squeeze (the pad's and
the finger frame's contact force along the closing axis, what a finger force sensor reads); the open-loop command
gives 7-8 N. The hand points down and turns the tool about the vertical with joint 7 (range +-166 deg). Near joint
7's limit the IK gives up the grasp point by tens of mm, so the turn is done in strokes with joint 7 inside
+-135 deg (checked on the measured joint). Each stroke is planned from the measured joint 7: the hand turns back by
as few quarter turns as give the stroke room for the turn left, or as many as joint 7 allows; the next stroke turns
the rest. At a stroke's end the tool is unwound 4 deg and lifted 10 mm, the hand turned back (40 deg/s mean), the tip
centred over the head on its measured position and lowered back in with a 1 N press (the re-seat between strokes).
While turning (40 deg/s, ramped over 0.4 s; 15 deg/s over the last 25 deg before the seat) the expert integrates two
measured errors into the grasp target: the tool's lean in the hand (lateral compliance: the hand's grasp point
against where the unstrained tool puts it above the tip) and the tip's depth (held at 3.3 mm, off the socket's
floor); a push along the axis past 2 N is yielded to (axial compliance). Past 1.5 N of sideways force on the hand
(the tip on the socket's wall) the lean trim steps no further into it and gives way along it, 5e-5 m per N a step:
the pads' torsion lets the tool turn in the pinch, so its lean no longer measures its strain, and on `-l7p5` seed 0
the trim had pushed on to 10.8 N with the tip 1.08 mm off the axis (`tool_stayed_seated`; with the give: 2.8 N, 0.44
mm). The turn slows down while the arm's tracking error, less its 1 s mean, is past 1-2.5 mm. If the tip leaves the
socket the expert lifts and re-engages. With the IK fix the tool drifts at most 0.52 mm in the hand (below), so the
tool is not re-seated in the hand.

Differences from ContactBench: the tool starts in the hand (the paper's start; ContactBench's Allen key rows and its
`_from_table` screwdriver rows pick the tool up from the table first); the strokes run at 40 deg/s rather than
60 deg/s and are planned on joint 7, slowing down while the arm lags; the expert holds ContactBench's grip force by
closing the finger targets on the measured squeeze; the loosening tasks use the 7.5-revolution screw (task 14 says
why); DexSuite's Franka + UMI and its IK replace ContactBench's FR3 rig.

## `cb_tighten_screw_with_allen_key` (website 13, paper 13)

Grammar: `cb_tighten_screw_with_allen_key[-l6p5|-l7p5]`, ContactBench's "Required rotation amount" as the kit's
screw length: `l6p5` (default, "6.5 revolutions") or `l7p5` ("7.5 revolutions"). 2 variants.

The screw sits in its hole on the start of the captive nut's thread, threads not yet engaged: the slide's upper
end, where the CAD's threads stop overlapping (0.63 turns above the seat for `l6p5`, 1.63 for `l7p5`). The key's
long leg lies on the grasp axis, drive end down 45 mm below the grasp point, the short leg across the pads.

Checks: `screw_tightened` (seated within 1 deg after at least 24 mN m through the tool while seated),
`stationary_under_small_torque` (less than 1 deg in each probe window), and the shared checks. "Seated" is read on
the fastener's turn, as ContactBench reads it (`appendix_tasks/_allen_key.py`: within the kit's `seat_tol_deg`, 1
deg, of the seat); the thread's own test (`ThreadFriction.seated`) reads the slide against that tolerance's rise (6.5
um), which the slide jittered past for a few physics steps while the turn stood still (nut `l8` seed 0: out four
times after the tightening at -0.225 deg, and one drop aborted the holding test 70 ms before its end).

Expert (`scripts/contactbench/experts/tighten_screw_with_allen_key.py`): carry the key over the head, turn to the
first stroke's start, centre and insert, turn clockwise in strokes, creep onto the seat, torque up to 30 mN m and
hold it 0.5 s, unwind 4 deg, lift 30 mm, retreat 70 mm and keep still for the probe.

## `cb_loosen_screw_with_allen_key` (website 14, paper 14)

Grammar: `cb_loosen_screw_with_allen_key` (no variants: the kit's 7.5-revolution screw, 1.63 turns of thread above
the seat; ContactBench's screw has 1.71). 1 variant.

The screw starts seated (on its thread joint at the seat, no contact pressed in) with ContactBench's loosening
preload (20 mN m of breakaway above the running friction, released after 10 deg of backing off). Not the default
6.5-revolution screw: its thread ends 0.63 turns (228 deg) above the seat, so after the 198 deg back-off the holding
test's loosening window ran it into the slide's upper end, where the kit's thread model counts the end stop's
reaction as thread load; the tightening window then measured 0 deg and the check failed on a free screw.

Checks: `screw_loosened` (at least 180 deg off the seat after the tool broke the preload with more than 20 mN m),
`rotates_freely_under_small_torque` (more than 5 deg in each probe window), and the shared checks.

Expert (`loosen_screw_with_allen_key.py`): turn the hand clockwise first so one counter-clockwise stroke covers the
whole back-off, insert, turn 198 deg, unwind, lift, retreat, keep still.

## `cb_tighten_screw_with_screwdriver` (website 15, paper 15)

Grammar: `cb_tighten_screw_with_screwdriver[-l6p5|-l7p5]` as task 13. 2 variants.

As task 13 with the screwdriver: it points down the grasp axis, the pads on the handle's flats 95 mm from the tip
(ContactBench's in-hand screwdriver grasp). Same checks and expert strategy.

## `cb_loosen_screw_with_screwdriver` (website 16, paper 16)

Grammar: `cb_loosen_screw_with_screwdriver` (no variants). 1 variant. As task 14 with the screwdriver.

## The thread pairs' slide: a numerical run-away, and the 100 g armature (assets, 2026-12-09)

The fastener rides the kit's installed pair: a slide along the axis and a hinge about it, coupled by the helix
equality at the CAD lead (about 2690 rad/m). On the light moving parts (the nut 0.95 g) the equality let go for a few
physics steps in float32: the slide jumped at up to 1.08 m/s (the run-down is 2.5 mm/s) with the helix violated by up
to 2.16 mm (5.8 rad, almost a turn). Measured with a detector on every pair and every physics step (the slide's
speed, |q_hinge - z/L|, and the runs of steps over 0.05 m/s, "snaps"), replays deterministic to the last digit:

| `tighten_nut_with_wrench-l7`, seed 0 | snaps (more than 1 mm below the thread's end) | largest slide speed | largest helix violation | wall s per sim s | success, wrist peak (10 ms / raw) |
|---|---|---|---|---|---|
| float32, the old assets | 68 (64): in every stroke (13, 8, 4, 8, 8, 5, 9, 7, 3, 1), 2 with the wrench off the nut, z 1.1-15.1 mm | 1.079 m/s | 2.16 mm | 6.60 | yes, 1.0 / 4.6 N |
| float32, the slide topped up to 10 g (runtime armature) | 25 (19), 9 in the first stroke | 1.024 m/s | 2.05 mm | 6.54 | yes, 1.4 / 2.3 N |
| float32, topped up to 100 g | 5 (4), all in the first stroke, the first 1-1.5 mm of the thread | 0.115 m/s | 0.23 mm | 6.60 | yes, 5.4 / 8.0 N |
| float64, the old assets | 0 | 0.003 m/s | 8.4 um (at the seat) | 6.49 | yes, 0.6 / 0.7 N |
| float64, topped up to 10 g | 0 | 0.005 m/s | 15.2 um (at the seat) | 6.50 | yes, 4.2 / 6.5 N |

(A screw run without snaps, `tighten_screw_with_allen_key-l6p5` seed 0, peaks at 16.5 um: the measure has no
offset.) Over the old matrix's 41 screw and nut runs the 10 g top-up gave 41/41 against 39/41; the two failures were
the run-away: `tighten_screw_with_allen_key-l7p5` seed 2 (the screw's slide ran away, the wrist read 3431 N filtered,
17156 N raw; in float64 on the old assets the same run succeeds, 0 snaps, 3.5 N) and `tighten_nut_with_wrench-l9`
seed 1 (`tool_stayed_seated`). Float64 needs the UMI's tactile observation off (`dexsuite/utils/tactile_utils.py`
builds its tensors in float32; the experts never read it), so its wall time above is without that observation.

The fix (in the assets, `scripts/assets/contactbench/mechanisms/thread.py`): every
screw and nut pair a rigid tool drives has its slide topped up to 100 g with armature (`M_MIN` for the screw, nut and
nut_block kinds: the bolts' `installed-nut`, the toy block's `installed-screw-l6p5/l7p5`, `installed-bolt-llong-nut`
and C01's `c01-nut-screw-l6p5/l7p5`; the slides now read `armature` 0.098-0.099 kg), and the seat (the slide's lower
limit) is set from m_z / m so that it keeps the stiffness, damping, virtual mass and ratchet time it has on the
part's own mass (solimp d = 1 / (1 + (1 - d0) / d0 m_z / m), timeconst tc0 d0 / d, dampratio sqrt(d / d0); on the l7
nut `solimplimit` 0.98963, `solreflimit` 4.04 ms / 0.995). An intermediate install (20:23, the armature alone, the
seat's d kept and its timeconst scaled by sqrt(m_z / m)) kept the stiffness but put about 1000 kg of virtual mass on
the seat and damped it 10 times harder (thread.py's note: the nut's preload read 7 % above the friction law); the
first 15 nut jobs (`l7`, `l8`, `l9` on seeds 0-2 and 100, `llong` on 0-2) ran on it (below, "100 g only"). The runs
below are on the final files (and see "Verdicts, tasks 13-16" for which hook each ran on).

## Verdicts, tasks 13-16

The final verdicts of tasks 13-18 are the final sweep (2026-12-10 00:26 on, every job on
the current shared hook, `dexsuite/utils/contactbench.py` md5 dad9ba26). Its seeds 0-2 (ok, wrist peak 10 ms / raw,
the tool's drift in the hand, the episode's length):

| variant | s0 | s1 | s2 |
|---|---|---|---|
| `tighten_screw_with_allen_key-l6p5` | ok 1.8/2.0 N, 0.37 mm, 19 s | ok 3.5/3.9 N, 0.36 mm, 26 s | ok 4.7/4.8 N, 0.96 mm, 24 s |
| `tighten_screw_with_allen_key-l7p5` | ok 3.1/3.2 N, 0.63 mm, 44 s | ok 3.4/3.4 N, 0.44 mm, 44 s | ok 3.5/3.5 N, 1.03 mm, 44 s |
| `loosen_screw_with_allen_key` | ok 2.0/2.4 N, 0.36 mm, 19 s | ok 1.8/1.8 N, 0.62 mm, 19 s | ok 3.3/3.3 N, 0.24 mm, 23 s |
| `tighten_screw_with_screwdriver-l6p5` | ok 2.1/2.5 N, 0.27 mm, 19 s | ok 2.4/2.9 N, 0.25 mm, 20 s | ok 3.8/4.2 N, 0.29 mm, 24 s |
| `tighten_screw_with_screwdriver-l7p5` | ok 3.2/3.9 N, 0.70 mm, 43 s | ok 3.2/3.9 N, 0.66 mm, 43 s | ok 3.7/3.9 N, 0.21 mm, 43 s |
| `loosen_screw_with_screwdriver` | ok 2.3/2.5 N, 0.31 mm, 19 s | ok 2.4/2.8 N, 0.26 mm, 19 s | ok 2.6/2.9 N, 0.23 mm, 18 s |

The tables below (and those under tasks 17-18) are the PRE-HOOK-CHANGE runs (2026-12-09
20:50-22:39), not the verdicts. The shared hook changed at 21:50:03, during that run: the slide armature's share was
taken out of the helix load (`ThreadFriction.F_eq`), which moves the hinge's friction cap and so the trajectories.
41 of those 66 jobs, the ones launched before then, imported the old hook. They are all 24 wrench tightenings,
`loosen_nut_with_wrench` seeds 0-2, the Allen key's tightenings on seeds 0-2, and the screwdriver's tightenings and
both loosenings on seeds 0-1. The other 25 imported the current hook. Replayed on the current hook, the old-hook jobs
part from their verdicts in the last digits. For example, `tighten_screw_with_screwdriver-l6p5` seed 0 runs 380
steps against 382 (raw wrist 2.51 against 3.14 N), and `tighten_screw_with_allen_key-l6p5` seed 0 runs 380 against
379. Every one still succeeds.

`scripts/contactbench/experts/<task>.py <variant> --seed <s> --episodes 1`, one process per variant and seed, on the
final pair files (the 100 g slide armature, with solimplimit and solreflimit rescaled for the as-built seat). Each
cell gives the wrist peak (the gripper's net contact force averaged over 10 ms / its raw per-step peak), the tool's
largest drift in the hand and the episode's length. The second table compares the final files with the 100 g armature
alone (no screw jobs were run on it) and the old assets. On the old assets, `tighten_screw_with_allen_key-l7p5`
failed once with a 3431 N wrist peak (raw 17156 N): the slide's run-away above.

| variant | s0 | s1 | s2 | s100 | s101 | s102 |
|---|---|---|---|---|---|---|
| `tighten_screw_with_allen_key-l6p5` | 1.8/2.0 N, 0.37 mm, 19 s | 3.3/3.7 N, 0.40 mm, 26 s | 4.7/4.8 N, 0.96 mm, 24 s | 1.8/2.1 N, 0.40 mm, 19 s | 3.6/3.8 N, 1.10 mm, 24 s | 4.8/4.9 N, 0.83 mm, 24 s |
| `tighten_screw_with_allen_key-l7p5` | 2.9/3.2 N, 0.43 mm, 44 s | 3.4/3.4 N, 0.48 mm, 44 s | 3.5/3.5 N, 1.03 mm, 44 s | 6.6/7.9 N, 0.64 mm, 44 s | 6.1/6.6 N, 0.90 mm, 44 s | 3.5/3.9 N, 0.68 mm, 44 s |
| `loosen_screw_with_allen_key` | 2.0/2.4 N, 0.36 mm, 19 s | 1.8/1.8 N, 0.63 mm, 19 s | 3.3/3.3 N, 0.24 mm, 23 s | 2.0/2.0 N, 0.41 mm, 19 s | 2.1/2.5 N, 0.39 mm, 18 s | 2.2/2.2 N, 0.22 mm, 18 s |
| `tighten_screw_with_screwdriver-l6p5` | 2.1/3.1 N, 0.27 mm, 19 s | 2.4/2.9 N, 0.25 mm, 19 s | 3.8/4.2 N, 0.29 mm, 24 s | 5.3/6.7 N, 0.33 mm, 20 s | 3.6/4.5 N, 0.48 mm, 23 s | 4.0/4.3 N, 0.35 mm, 24 s |
| `tighten_screw_with_screwdriver-l7p5` | 2.9/3.4 N, 0.67 mm, 43 s | 3.0/3.5 N, 0.62 mm, 43 s | 3.7/3.9 N, 0.21 mm, 43 s | 5.3/6.6 N, 0.77 mm, 43 s | 3.4/4.2 N, 0.64 mm, 44 s | 4.0/4.1 N, 0.21 mm, 43 s |
| `loosen_screw_with_screwdriver` | 2.3/2.5 N, 0.31 mm, 19 s | 2.4/2.8 N, 0.26 mm, 19 s | 2.6/2.9 N, 0.23 mm, 18 s | 5.0/6.2 N, 0.33 mm, 19 s | 4.9/6.2 N, 0.33 mm, 18 s | 2.7/2.7 N, 0.27 mm, 18 s |

36/36 succeeded; wrist peak (10 ms) 1.8-6.6 N, raw 1.8-7.9 N; drift 0.21-1.10 mm; off axis <= 0.72 mm; tool on
fastener <= 37.6 N; held >= 0.9999; non-finite steps: ['None']; t 17.9-44.2 s

| variant | final files | 100 g only | old assets |
|---|---|---|---|
| `tighten_screw_with_allen_key-l6p5` | 6/6, 1.8-4.8 N (raw 2.0-4.9) | - | 6/6, 1.7-3.8 N (raw 1.9-4.2) |
| `tighten_screw_with_allen_key-l7p5` | 6/6, 2.9-6.6 N (raw 3.2-7.9) | - | 5/6, 3.0-3431.4 N (raw 3.0-17156.4) |
| `loosen_screw_with_allen_key` | 6/6, 1.8-3.3 N (raw 1.8-3.3) | - | 6/6, 1.7-3.4 N (raw 1.7-3.4) |
| `tighten_screw_with_screwdriver-l6p5` | 6/6, 2.1-5.3 N (raw 2.9-6.7) | - | 6/6, 2.0-4.9 N (raw 2.1-5.9) |
| `tighten_screw_with_screwdriver-l7p5` | 6/6, 2.9-5.3 N (raw 3.4-6.6) | - | 6/6, 2.9-5.0 N (raw 3.4-6.1) |
| `loosen_screw_with_screwdriver` | 6/6, 2.3-5.0 N (raw 2.5-6.2) | - | 6/6, 2.3-4.7 N (raw 2.3-5.8) |

- The NaN in the first matrix (Genesis' "invalid constraint forces", `tighten_screw_with_allen_key-l7p5` seed 2) came
  7 s into the third episode of its process, before the key had turned the screw; the old jams came 30-40 s in. Seed
  2 alone in a fresh process, with the old IK, ran without it at 10 ms (failed `tool_stayed_seated`, 36.2 N, drift
  3.3 mm) and at 20 ms (success, drift 6.9 mm). It was the carry-over of the previous episodes' state (fixed in the
  base's reset), not the jam.
- The kit's screw geoms have solimp 0.99 (0.9999 only on the joint limits and the helix equality); nothing was
  changed there.
- The Allen key can wedge in the socket during the snug: in the matrix before the slide's fix (seeds 0-5), on
  `-l7p5` seed 1 the key-screw contact force reached 75-91 N for 0.45-1.1 s at 25-50 mN m (its corners bear on the
  socket's walls), with the wrist at 11.7 N at most and the screwdriver's contact at 20-53 N. On the final files the
  tool-on-screw contact stays at 37.6 N at most.

## The wrench's collision asset (`wrench/wrench_planar_jaw.xml`)

The kit's `wrench.xml` collides through 16 convex pieces from an automatic decomposition. Around the jaw they do not
follow the part: their faces in the jaw lie at about 10.4 and 15.8 deg to the shank instead of parallel, and the
opening narrows to 15.4 mm 47 mm out, so the kit's 15.50 mm nut fitted only at the mouth; the pieces stand
0.005-0.801 mm outside the part. The printed wrench (its visual mesh, the CAD's tessellation) has two flat jaw faces:
fitted to the mesh's side-wall triangles that face the opening, they are parallel to 0.011 deg, flat to 0.133 and
0.038 mm, 16.101 mm apart and 10.000 deg off the shank; the throat behind them is a circular arc of radius 9.283 mm
(fit within 0.010 mm) about (49.359, 1.039) mm in the wrench frame.

`scripts/assets/contactbench/wrench_planar_jaw.py` rebuilds every piece from the visual mesh (38 pieces in
`meshes/collision/wrench_planar_jaw/`; the kit's `wrench.xml` is untouched, `WRENCH.file` selects the new one):

- the two jaw faces are made exactly parallel (their mean normal), each at its own fitted offset (0.5030 and
  -15.5979 mm across the jaw axis); each prong is one convex piece, the material on its side of its face;
- the throat is cut into 9 wedges of 15 deg about its centre (a chord stands 0.08 mm into the arc), the head's back
  beyond into 13 sectors halved until their hulls stand within 0.15 mm of the part, the shank and its neck one piece
  each, the ring round the hanging hole 12 wedges of 30 deg;
- every piece is the convex hull of the material inside its cell (the mesh's vertices in it, the mesh's edge
  crossings of its walls, and the walls' corners inside the material).

Checked against the visual mesh: the pieces stand at most 0.039 mm outside the part at the prongs, 0.072 at the
throat, 0.112 at the back, 0.013 at the shank, 0.057 at the neck and 0.389 mm at the ring (the hanging hole's
chords, away from anything the tasks touch); no point of the part's surface lies more than 0.077 mm outside every
piece, and 0.05 % of it more than 0.02 mm. The nut sits in the jaw with 0.60 mm of clearance across the flats
(16.10 against 15.50 mm), so it turns 4 deg either way in the jaw before a corner meets a face.

## `cb_tighten_nut_with_wrench` (website 17, paper 17)

Grammar: `cb_tighten_nut_with_wrench[-l7|-l8|-l9|-llong]`, ContactBench's "Required rotation amount" as the kit's
bolt: `l7` (default), `l8`, `l9` (`cb.installed("bolt", "<l>", "nut")`, the bolt on its head on the table, its centre
uniform in a 0.15 m square around (0.50, 0.0) m, any yaw) or `llong` (the long bolt through the toy block,
`cb.installed("toy_assembly_block", "", "bolt-llong-nut")`, placed as tasks 13-16). 4 variants.

The nut sits on the start of its thread (the slide's upper end): 6.50 / 7.51 / 8.51 / 9.07 turns above its seat
(15.2 / 17.5 / 19.8 / 21.2 mm), the seat the bolt head's top or, for `llong`, the block's top. The nut is the kit's
(0.95 g, 15.50 mm across the flats, 7.02 mm thick, 0.30 mm of radial clearance on the bolt) with the kit's thread
friction (0.00157 N m per N): it runs down under 0.016 mN m. The wrench is pinched across the shank at its balance
point, 45 mm from the throat's centre, the fingertips 3.0 mm below the wrench's lower face (measured).

Checks: `nut_tightened` (seated within 1 deg after at least 30 mN m through the wrench while seated; ContactBench's
`TAU_TIGHT` stall), `stationary_under_small_torque` (the drag test: at most 1 deg each way, its torque reaching 0.9
of its cap), `wrench_clear_of_the_bolt` (the wrench never on the bolt or the block, < 0.05 N), and the shared checks.
"On the nut" (`NutTask.tool_on_part`): the wrench's contact force on the nut past 1 mN (`NUT_TOUCH_N`), or the jaw
seated on the flats. The free nut runs down under 0.016 mN m, so the jaw drives it with 2-4 mN of contact force,
under the 0.05 N `TOUCH_N` of the other checks; the seated jaw lets it turn at most 4 deg without its faces on the
flats.

The holding test (`DragProbe`, ContactBench's `_wrench_hook.py`): a torque-limited drag on the nut's hinge, its
reference advancing at 60 deg/s from the nut's angle at each window's start (1 s the loosening way, then 1 s the
tightening way), the torque a PD on the reference (0.03 N m/rad, 2e-4 N m s/rad) clipped to 5 mN m. A tight nut holds
and the torque saturates; a loose one follows at a fraction of the cap.

Horizon: 6000 steps (300 s), below.

## `cb_loosen_nut_with_wrench` (website 18, paper 18)

Grammar: `cb_loosen_nut_with_wrench` (no variants: the long bolt through the toy block, ContactBench's bolt block).
1 variant.

The nut starts seated with ContactBench's loosening preload (20 mN m of breakaway above the running friction).
Checks: `nut_loosened` (at least 90 deg off the seat after the wrench broke the preload with more than 20 mN m;
ContactBench's 0.9 of its 100 deg), `rotates_freely_under_small_torque` (the drag: at least 30 deg the loosening way,
the torque past half its cap for at most half the window; ContactBench's `FREE_MIN_DEG`),
`wrench_clear_of_the_bolt` and the shared checks. Horizon as task 17.

## The nut expert (`_tools.drive_nut`; `tighten_nut_with_wrench.py`, `loosen_nut_with_wrench.py`)

The squeeze is held at 10 N per finger on its measured value, as in the screw experts.

- Carry (3 s): the jaw to 29 mm above the nut's top or the bolt's end, the hand turned to the first stroke's start.
- Engage: lift the jaw 4 mm clear of the nut's top and the bolt's end, on its measured height, off the nut at
  12 mm/s with the faces kept square to the flats and the throat centred (below), then at 30 mm/s (once the jaw is
  off the nut its offset in the hand is measured again: the wrench can shift in the hand while the jaw bears on the
  nut); turn back by a multiple of 60 deg (the fewest that give the stroke room for the turn left, joint 7 starting
  within +-145 deg); go down to 2 mm above the nut's top and the bolt's end; square the faces to the measured flats
  (0.75 deg) and centre the throat on the nut's axis (0.15 mm, at the jaw's lower face); down at 30 mm/s to 2 mm
  above the nut's top, the faces kept square, and square and centre again there; then at 12 mm/s to 2 mm above the
  jaw's height on the nut, the faces kept square until the jaw is 0.2 mm above the nut, and the rest at 2 mm/s with
  the jaw's measured height error integrated into the grasp target. The jaw's height on the nut: its lower face 0.25
  mm below the nut's (the 7.5 mm jaw over the 7.0 mm nut), at least 1.5 mm above the seat; on the long bolt near its
  seat the fingertips at least 0.7 mm above the block, or down to 0.3 mm where that keeps the jaw 3.25 mm on the
  flats. Hold until the jaw's height is within 0.15 mm of that. Up to three attempts, 0.5 deg apart.
- Strokes: the hand turns about the nut's axis, 75 deg/s commanded and slowed while the arm's tracking error, less
  its 1 s mean, is past 1-2.5 mm (about 37 deg/s), ramped over 0.4 s, 25 deg/s over the last 30 deg before the seat,
  slowing over the last 10 deg of joint 7's room. Lateral compliance: the throat's measured offset from the nut's
  axis, at the middle of the jaw's overlap with the nut, is integrated into the grasp target. Height: the jaw's
  height error too, within 0.6 mm of its value at the stroke's start and held while the hand reads more than 1 N.
  Axial compliance: a push up past 1 N is yielded to (at most 3 mm, and never so far that the jaw is less than 3.125
  mm on the flats). A stroke ends at joint 7's +-135 deg, when the jaw comes off (the throat 1.2 mm off the axis, or
  less than 2.5 mm over the flats), or when the hand reads more than 3 N for 0.2 s (the jaw bears on the nut; the
  free nut takes millinewtons). Then the hand turns until the faces stand square to the flats and the nut has stopped
  (release), and the next engage re-seats the jaw.
- Snug (tighten): from the hand's measured yaw, turn on at 2 deg/s while the torque is under 34 mN m, hold while it
  is under 68 mN m, turn back past that; done after 0.4 s above 31 mN m (ContactBench stalls at 30 mN m), 6 s at
  most. Loosen: break the preload and back the nut off 120 deg (ContactBench 100 deg; the task checks 90 deg).
- End: release, lift the jaw 12 mm above the nut's top and clear of the bolt's end, retreat 45 mm along the handle
  and 30 mm up over 1.4 s, keep still for the drag test (`NUT_T_STILL` = 8 s: room for the test, 0.3 s settle and
  two 1 s windows, to run twice; the episode ends at the success).

The failures that led to the changes above (`tool_stayed_seated`, `turned_by_tool_in_hand`):

- the faces landed off the flats (`l9` seed 2): squared 2 mm above the bolt's end and lowered past it with the hand
  yaw fixed, the faces reached the nut 4.64 deg off the flats, past the jaw's play (4.1 deg either way for the
  15.50 mm nut and the 0.6 mm clearance), sat on the nut's top 1.08 mm above it and snapped on, turning it 5.78 deg
  in one physics step with the jaw 2.49 mm on the flats (10.9 N on the nut). Now the faces are kept square on the way
  down and squared again 2 mm above the nut.
- the jaw short of 3 mm on the long bolt's seat (`llong` seed 1, loosen seed 101): with the fingertips held 0.7 mm
  above the block the jaw's depth on the flats is 6.3 mm less the fingertips' drop below the jaw's lower face, which
  moves with the wrench's lean in the pinch (3.22-3.78 mm): on loosen seed 101 the jaw reached 2.94, 2.98 and 2.98 mm
  in three attempts and turned the nut 15.3 deg at 2.92 mm (5.4 deg of it without contact, the nut running ahead in
  the jaw's play). Now the jaw goes to 3.25 mm on the flats where the fingertips can stay 0.3 mm above the block.
- the snug's torque (`llong` seed 1): the screws' snug (0.4 rad per N m of error, 0.3 deg steps) from the stroke's
  2.3-2.5 deg lead banged the jaw on the flats at 70-154 mN m; the wrench pitched in the pinch, the jaw rode up to
  2.52-2.82 mm on the flats and the seated nut turned 5.0 deg under it in 0.02 deg steps. The hand drives the nut
  through the handle against the arm's stiffness along the grasp point's arc (about 9 N m per rad), and the seated
  nut sticks and slips (23 mN m at 1.8 deg past the seat at 0.15 deg/s on `l7`). From 0.15 turns above the seat
  (a debug start) the new snug peaks at 37 / 44 / 59 mN m (`l7` seed 0, `l9` seed 2, `llong` seed 1).
- the approach (found with the debug start, `llong` seed 1): the arm's height error changes with its height, so the
  hover's trim does not hold 5 mm lower: lowered at 12 mm/s to 0.8 mm above its height and at 2 mm/s on the hover's
  trim, the jaw ran 0.73 mm past its height and the fingertips touched the block with 8.7 N
  (`turned_by_tool_in_hand`). Now the last 2 mm go at 2 mm/s on the measured height.

Why the height trim is bounded and a loaded stroke ends: on `llong` seed 0, 53-60 s into the episode, the jaw went on
0.2 mm deeper than its height, the height trim lifted the hand while the jaw, pressed on a flat with 0.6 N, went on
down with the nut; unbounded, the trim rose 5.5 mm in 3 s, the wrench tilted in the hand (drift 0.57 to 2.0 mm), the
jaw bore on the nut with up to 19 N (the wrist read 19 N), and the lift after the stroke, open-loop on the wrench's
old offset in the hand, left the jaw 0.5 mm above the nut instead of 4 mm: the swing back dragged the jaw over the
nut's corners, and the wrench was later pulled from the hand.

Why the throat is centred at the middle of the jaw's overlap with the nut (at the jaw's lower face as it goes on, at
the nut's mid-plane once it is on): the wrench settles in the pinch leaning about the closing axis, the jaw end down
(2.5-4.6 deg after the first 30-40 s; on `l7` seed 1 the wrench's axis in the hand frame went from (0.0001, 0, 1) to
(0.0386, 0.0016, 0.9993), 2.2 deg, by 20 s), and the throat's axis leans with it. The jaw clears the nut by 0.30 mm a
side across the flats and 0.33 mm at the corners. Three ways were tried:

- centred at the jaw's lower face (the first matrix): at 4 deg the throat stood 7.3 mm x tan 4 deg = 0.5 mm off the
  nut's axis at its top once the jaw was on, and bore on it; on `l7` seed 1 the strokes ended pressed again and
  again and the nut later turned 14 deg with the jaw off it (`turned_by_tool_in_hand`);
- centred at the nut's mid-plane: the jaw's lower edge, 0.46-0.57 mm off the axis, landed on the nut's top with 1-4 N
  before the jaw was 3 mm on, and the nut turned 0.3-1.1 deg a step there; all 12 tightening runs failed
  `tool_stayed_seated` (on `llong` seed 0, 6.4 deg of turning unseated by 140 s; 0.0 deg centred at the lower face);
- the hand tilted about the closing axis to hold the jaw's axis on the nut's (closed on the measured lean): the lean
  held at 0.1 deg, but the wrench then slipped back in the pinch by 2.2-5.5 deg in one step in three short runs out
  of three (on `l7` seed 1 the jaw came 6 mm up out of the nut in a stroke). Left alone, the lean showed no step over
  1 deg in three long runs.

Centred at the overlap's middle, the throat is on the axis where the jaw first meets the nut, and once the jaw is on
its two ends stand 3.5 mm x tan 4.6 deg = 0.28 mm off at most. Lifting off, the jaw rises at 12 mm/s so the centring
follows the overlap as it shrinks.

Differences from ContactBench's wrench rows: the wrench starts pinched in the hand (the paper's start); DexSuite's
Franka + UMI and its IK; the strokes run at about 37 deg/s, the rate at which this IK turns the hand with joint 7
alone; the jaw goes on square and centred on the measured flats and axis, as ContactBench gates it.

### The horizon

The episode lengths in the final sweep on the current hook (seeds 0-2) are 172 s (`l7`), 200-204 s
(`l8`), 224-227 s (`l9`), 240 s (`llong`, seed 1; seeds 0 and 2 still running) and 16 s (loosening). The lengths
below are from the pre-hook-change runs (seeds 0-2 and 100-102; see "Verdicts, tasks 13-16"),
against the 6000-step (300 s) horizon:

- `tighten_nut_with_wrench-l7`: 170-175 s
- `tighten_nut_with_wrench-l8`: 200-203 s
- `tighten_nut_with_wrench-l9`: 222-229 s
- `tighten_nut_with_wrench-llong`: 238-241 s
- `loosen_nut_with_wrench`: 16 s

The longest, `llong` at 241 s, leaves 59 s of the horizon.

## Verdicts, tasks 17-18

The final verdicts are the final sweep (current hook). Its seeds 0-2 (as under tasks 13-16):

| variant | s0 | s1 | s2 |
|---|---|---|---|
| `tighten_nut_with_wrench-l7` | ok 0.6/1.2 N, 0.73 mm, 172 s | ok 0.8/1.1 N, 0.87 mm, 172 s | ok 0.7/1.0 N, 0.78 mm, 172 s |
| `tighten_nut_with_wrench-l8` | ok 3.6/3.9 N, 0.85 mm, 204 s | ok 0.9/1.3 N, 0.92 mm, 201 s | ok 0.7/1.2 N, 1.12 mm, 200 s |
| `tighten_nut_with_wrench-l9` | ok 4.1/6.4 N, 1.11 mm, 227 s | ok 0.7/0.8 N, 1.16 mm, 224 s | ok 3.0/3.6 N, 1.20 mm, 227 s |
| `tighten_nut_with_wrench-llong` | (running) | ok 1.4/1.6 N, 1.05 mm, 240 s | (running) |
| `loosen_nut_with_wrench` | ok 0.5/0.6 N, 0.36 mm, 16 s | ok 0.4/0.5 N, 0.32 mm, 16 s | ok 0.3/0.5 N, 0.37 mm, 16 s |

Everything below is from the PRE-HOOK-CHANGE runs (see "Verdicts, tasks 13-16"). There, all
24 tightenings and loosening seeds 0-2 ran on the old hook, and loosening seeds 100-102 on the current one.

`scripts/contactbench/experts/<task>.py <variant> --seed <s> --episodes 1`, one process per variant and seed, on the
final pair files (the 100 g slide armature, with solimplimit and solreflimit rescaled for the as-built seat). Each
cell gives the wrist peak (the gripper's net contact force averaged over 10 ms / its raw per-step peak), the tool's
largest drift in the hand and the episode's length. The second table compares the final files with the 100 g armature
alone (tightening only: 15 jobs) and the old assets. Wrench-on-nut contact peak (`tool_on_fastener_peak_N`) over the
24 tightening jobs: median 104.5 N, range 35.4-172.7 N (the jaw on the flats while the seated nut is snugged; the
wrist reads 4.3 N at most). On the 100 g armature alone, `l7` seed 0 failed `stationary_under_small_torque`; on the
final files all 30 succeed.

| variant | s0 | s1 | s2 | s100 | s101 | s102 |
|---|---|---|---|---|---|---|
| `tighten_nut_with_wrench-l7` | 0.7/1.4 N, 0.72 mm, 172 s | 0.8/0.9 N, 0.79 mm, 172 s | 4.3/4.6 N, 0.82 mm, 175 s | 2.3/4.2 N, 0.70 mm, 174 s | 1.1/2.0 N, 0.74 mm, 170 s | 0.7/1.2 N, 0.81 mm, 172 s |
| `tighten_nut_with_wrench-l8` | 3.7/4.2 N, 1.02 mm, 203 s | 0.8/1.8 N, 0.91 mm, 200 s | 0.7/1.3 N, 1.08 mm, 200 s | 1.5/4.6 N, 0.88 mm, 203 s | 0.7/0.8 N, 0.91 mm, 202 s | 1.1/1.1 N, 1.01 mm, 201 s |
| `tighten_nut_with_wrench-l9` | 3.4/4.1 N, 1.03 mm, 227 s | 2.3/4.1 N, 1.11 mm, 226 s | 0.7/1.2 N, 1.21 mm, 224 s | 0.9/2.4 N, 1.03 mm, 222 s | 3.2/3.7 N, 1.14 mm, 229 s | 0.8/1.9 N, 1.22 mm, 224 s |
| `tighten_nut_with_wrench-llong` | 0.8/2.1 N, 1.16 mm, 238 s | 1.0/1.4 N, 1.07 mm, 239 s | 0.8/3.8 N, 1.19 mm, 239 s | 0.7/3.4 N, 1.17 mm, 240 s | 1.8/3.8 N, 1.15 mm, 241 s | 0.6/1.7 N, 1.22 mm, 238 s |
| `loosen_nut_with_wrench` | 0.5/0.6 N, 0.36 mm, 16 s | 0.4/0.5 N, 0.32 mm, 16 s | 0.3/0.5 N, 0.37 mm, 16 s | 0.3/0.8 N, 0.41 mm, 16 s | 0.3/0.5 N, 0.50 mm, 16 s | 0.3/0.5 N, 0.35 mm, 16 s |

30/30 succeeded; wrist peak (10 ms) 0.3-4.3 N, raw 0.5-4.6 N; drift 0.32-1.22 mm; off axis <= 0.14 mm; tool on
fastener <= 172.7 N; held >= 1.0000; non-finite steps: ['None']; t 16.0-241.1 s

| variant | final files | 100 g only | old assets |
|---|---|---|---|
| `tighten_nut_with_wrench-l7` | 6/6, 0.7-4.3 N (raw 0.9-4.6) | 3/4, 0.7-1.5 N (raw 0.9-2.8) | 6/6, 0.7-1.2 N (raw 2.9-4.6) |
| `tighten_nut_with_wrench-l8` | 6/6, 0.7-3.7 N (raw 0.8-4.6) | 4/4, 0.7-1.5 N (raw 1.3-3.5) | 6/6, 0.6-2.7 N (raw 2.8-7.8) |
| `tighten_nut_with_wrench-l9` | 6/6, 0.7-3.4 N (raw 1.2-4.1) | 4/4, 0.7-0.9 N (raw 1.2-2.4) | 5/6, 0.9-2.3 N (raw 2.3-5.8) |
| `tighten_nut_with_wrench-llong` | 6/6, 0.6-1.8 N (raw 1.4-3.8) | 3/3, 0.8-0.8 N (raw 1.4-3.8) | 6/6, 0.6-2.3 N (raw 2.2-6.9) |
| `loosen_nut_with_wrench` | 6/6, 0.3-0.5 N (raw 0.5-0.8) | - | 6/6, 0.3-0.9 N (raw 0.4-1.0) |

The 24 tightening jobs were run again with the ThreadFriction fix (`dexsuite/utils/contactbench.py`), with the
expert and the pair files unchanged. All 24
succeeded, as on the final files. The wrench-on-nut peak's median fell from 104.5 N to 70.9 N; its range moved from
35.4-172.7 N to 41.4-178.2 N. The wrist peak rose to 5.8 N over 10 ms (7.3 N raw), from 4.3 N (4.6 N). The episode
lengths did not change.

| variant | seeds | landed fix: ok, wrist 10 ms (raw), wrench on nut median (range), t | final files: the same |
|---|---|---|---|
| `tighten_nut_with_wrench-l7` | 0 1 2 100 101 102 | 6/6, 0.6-1.9 N (1.0-4.7), 67.0 N (49.0-173.7), 170-174 s | 6/6, 0.7-4.3 N (0.9-4.6), 112.7 N (51.4-172.7), 170-175 s |
| `tighten_nut_with_wrench-l8` | 0 1 2 100 101 102 | 6/6, 0.6-3.6 N (0.8-3.9), 52.3 N (41.4-146.0), 199-204 s | 6/6, 0.7-3.7 N (0.8-4.6), 134.0 N (69.5-172.6), 200-203 s |
| `tighten_nut_with_wrench-l9` | 0 1 2 100 101 102 | 6/6, 0.7-4.1 N (0.8-6.4), 140.1 N (45.5-178.2), 224-227 s | 6/6, 0.7-3.4 N (1.2-4.1), 105.2 N (57.5-164.2), 222-229 s |
| `tighten_nut_with_wrench-llong` | 0 1 2 100 101 102 | 6/6, 1.3-5.8 N (1.4-7.3), 70.8 N (66.5-171.4), 240-242 s | 6/6, 0.6-1.8 N (1.4-3.8), 70.0 N (35.4-112.6), 238-241 s |

## `cb_assemble_toy_block` (website C01, paper C2.1)

Grammar: `cb_assemble_toy_block` (no variants: the website lists none). 1 variant. Horizon 12756 steps (637.8 s).
Env: `dexsuite/environments/single/contactbench/assembly.py` (its module docstring has the full model); expert:
`scripts/contactbench/experts/assemble_toy_block.py`; asset: `scripts/assets/contactbench/toy_block_halves.py`.

The scene: the kit's toy block in its two halves (the bottom half on its lower face, the hex pockets down; the top
half standing on its two tabs), two of the kit's fastener bins free on the table (three 6.5-revolution screws in one,
three nuts in the other), and the kit's Allen key, screwdriver and wrench. The checks split the paper's criterion:
`bottom_half_fixed_on_table` (the Velcro switch fired), `nuts_in_both_pockets`, `top_half_on_bottom_half` (0.5 mm, 1
deg), `top_half_held_by_both_screw_heads`, `both_screws_tightened` (24 mN m through a tool, as tasks 13 and 15),
`robot_released_block` (< 0.05 N), `robot_stopped`.

The start is handed over at rest (`START_REST`, the bins family's `_start_at_rest`), and the verdicts carry its
`start` fields. Under the old rule the start still moved 0.5-2.0 mm in a 4 s hold with the arm at home (a nut; seed
102: 2.0 mm). On the 15 validation seeds (reset only, g69, assembly.py 6c6072d7) every start passed on its first
draw: 4.0 s, or 12.0 s on seed 102, with the last 4 s summing to 0.16-1.71 mm. Each was the same draw as under the
old rule, and each passed C01's checks: the screws in the screw bin, the nuts in the nut bin, the halves and the
tools on the table. The parts stood within 0.53 mm of where the old rule handed them over, except on seed 102, where
a screw had since moved 7.0 mm.

### The halves and their contacts

- Cut pieces (`toy_block_halves.py`): the kit's block is one body with 90 convex pieces that stand into the screw
  holes (to 4.73 mm from the axis; the thread reaches 4.95 mm) and the hex pockets (to 7.25 mm; the nut's flats are
  7.75 mm out). Each kit piece is cut by the CAD's voids (the holes as 16-sided prisms, r 5.25 mm; the pockets as a
  16.00 mm hexagon with a 1 mm chamfer at the mouth) into convex cells, merged back while their hull stays out of
  every void. The bottom half has 125 pieces (75 of them its skin, below) and 3 slabs, the top half 106 (52 skin) and
  1 slab, against the kit block's 90 for both.
- Skins and slabs: seated on each other, the halves' cut pieces round the holes made about 400 piece pairs and 635
  contacts, and the constraint solver took 180 ms a physics step (2.4 ms with the top half lifted off). Each half's
  pieces within 3.5 mm of its mating face are its skin (contype/conaffinity bits that do not meet the other half's
  skin); the skins meet through the halves' slabs instead (the convex hull of each skin region, no mass, meeting each
  other alone). Measured with the halves seated: 10-15 contacts on the top half; the scene's physics step 14-16 ms,
  against 11-12 ms with the top half lifted clear (two runs back to back, the rest of the start scene as it is).
  Pair table after the build: skin x skin 0 of 3900 pairs, slab x slab 3 of 3.
- Alignment kept: the slabs only replace the mating faces' plane contact; the top half's tabs and the bottom half's
  side notches are skin pieces against non-skin pieces and still collide (the notches' faces clean of the cut, 0.000
  mm; each tab inside its notch's box with 0.25 mm a side). Landing tests (the top half put down on the fixed bottom
  half, 500 physics steps each): from 0.2 mm above, dropped from 6 and 20 mm, thrown down at 1 m/s, dropped 8 mm 0.2
  mm and 0.3 deg off, dropped 10 mm tilted 4 deg: all seated within 0.23 mm and 0.09 deg (deepest penetration
  0.04-0.72 mm); put down 20 mm off with its tabs on the face, it stays on the face 4.98 mm up; slid in from the side
  5.6 mm up, it stays up (the tabs on the face); pushed against the block's side it stops there.
- Robot pairs: Genesis applies an MJCF entity's contype/conaffinity between its own bodies only, so every entity but
  the robot applies them between entities too, and the robot's pairs with the table hulls and the slabs are taken out
  of the collider's pair table after the build (`_robot_off`: 327 pairs). The robot still meets every part's real
  collision pieces: checked on the pair table, every bin piece, each half's pieces, the nuts and the screws keep
  every pair with the hand's geoms.

### The expert

`scripts/contactbench/experts/assemble_toy_block.py` (its module docstring has the phases in full). One arm, the
tools taken from the table as needed; every move planned on the measured state and checked on the measured result.
The block goes together at SITE (0.50, 0.0) m with its x axis along the world's y axis (both holes at the same
distance from the robot).

- 0, the bins: the UMI's fingers do not reach a part on a fastener bin's floor, so each bin is emptied onto the
  table: pinched across its x walls from above, carried over its spill patch and turned 130 deg about the closing
  axis in settled 10 deg steps (the turn planned on the Franka's kinematics: the joints 7 deg inside their limits and
  the arm, hand and bin 30 mm over the table at every step), shaken while a part stays in and turned back. It is
  then put back 80 mm farther from the robot than it stood (`bin_back`), or 60 or 40 mm, the first shift whose
  footprint holds no loose part and that the arm reaches; failing all three, where it stood. The reason is in the
  short-jam paragraph below.
- 1, the nuts: each taken with the bins family's pinch planner, set down flat near its pocket's place, pinched again
  across its flats and set down at the place, its corners on the block's x axis (mod 60 deg) as the pocket's, the
  second 50 mm from the first, measured. On the carry the hand turns the nut about the vertical by the turn mod 60
  deg (the hexagon's corners) that keeps the arm's joints SENSE_MIN inside their limits at the travel's top before
  and after the turn and over the place (`nut_take`). On seed 100 (md5 e7de6002) a nut lying 40 deg off flat, turned
  39 deg on the carry, ran joint 7 to 164 deg with the grasp point 33 mm off its target, and the guard stopped the
  phase; turned 62 deg instead (the corners +60 deg), the joints kept 0.53 rad inside (g48, md5 637245b6). A nut
  standing on a side is first tipped over by the closed fingers, pushed against its upper half. They push the way
  with room, and of those the way away from the nearest other nut (a nut lying flat does not block the push: its top
  is 4 mm under the fingers). When no pinch is found, a nut lying more than 10 deg off flat is pushed off what it
  lies on, the same way (the re-lay's fallback, below). A push whose line runs inside a bin's disc (`push_blocked`:
  the room across the line to the bin's centre, less 35 mm, under 0) would run into the bin and is not flown. On seed
  162 (a dev seed) the pour left nut_2 standing on a side against the nut bin's wall: on md5 6aa64287 (fe4338cd's nut
  phase) its pushes had room -29 to -14 mm, the fourth brought the hand down at 78 mm/s onto the bin's rim (the
  wrist's 10 ms force 48.1 N), the guard stopped the phase at 135.6 s, and the episode failed at 142.3 s (48.7 N over
  10 ms, 60.0 N raw). With the cut (md5 6e73245a; the expert as it is, md5 dc782b78, differs from it in docstrings
  and in two rules of the re-lay, below, neither of which seed 162 reaches) neither of its two topples was flown
  (room -29 mm), nut_0 and nut_1 were set at their places, the phase ended True at 137.15 s (1.5 N over 10 ms), and
  the episode succeeded at 370.20 s (10.94 N over 10 ms, 11.04 N raw), no arm link touching anything. The cut is 0
  and not TOPPLE_WIDTH = 45 mm, under which the room is logged and the push flown: at 45 mm it would have dropped
  pushes that tipped their nuts over on val seeds 0 and 2 (40 mm of room) and on dev seeds 126, 135, 143, 149, 158,
  166 and 168 (1-35 mm). On seed 0, a nut tipped over onto another lay at 28 deg, and neither had a pinch. A nut that
  lies on something is never carried to its place nor counted as set down (`off_table`): its lowest point more than
  RAISE = 1.5 mm over the table, or another nut's centre within NUT_FLATS = 15.5 mm of its own and lower (a corner in
  the other's bore leaves it under 1.5 mm up). One standing on a side is tipped over with the push that much higher.
  Once those standing on a side are tipped over, one lying on something within TOPPLE_TILT = 30 deg of flat, in no
  pocket, is re-laid on the free table (`relay_lying`, `relay_nut`): pinched as it lies (the bins family's planner,
  the pinches refused on it in the try left out), lifted RELAY_CHECK_LIFT = 4 mm and held 0.2 s, and the nuts by it
  (their centres within 2 NUT_R of its own) measured. One that rose more than RELAY_MOVED_UP = 1.0 mm or moved more
  than RELAY_MOVED_ACROSS = 2.0 mm across came along: the hand goes back down to where it pinched (guarded at 3 N),
  opens, rises 30 mm and waits for the nuts to lie still, and that pinch (its grasp point within 3 mm, its closing
  axis within 15 deg) is refused for the try. Else the nut is lifted to 40 mm, its axis turned up in the hand,
  carried to a free patch of table near where it lay (`free_spots`: RELAY_FREE = 35 mm clear of every other part and
  bin, and RELAY_PLACES = 45 mm from both pockets' places at least) and let go with its lowest point RELAY_DROP = 4
  mm over the table, so that it falls flat. Each nut has RELAY_TRIES = 2 re-lays over the phase for each way it lies
  on something (`relay_lie`), flat (within FLAT_TILT = 10 deg of flat) or tilted, outside the pocket's NUT_TRIES; a
  refused one is counted in the way the nut lay when it was flown, one where nothing was flown is not. The two lies
  behave apart under the check: lying flat on something, the nuts under it stayed as it was lifted (seed 143: risen
  0.01 mm; the heap start: 0.00 mm; both below), and lying 16-17 deg off flat on a nearly coaxial nut, that nut came
  along with both its pinches (seed 147, under Not handled: risen 3.84 and 3.82 mm). So a nut whose re-lays were
  spent lying tilted is re-laid again once it lies flat on something. On a debug start from seed 147 (its run to
  105.20 s, both of nut_1's re-lays refused lying tilted and nut_0 set at its place; then nut_1 set flat on nut_2,
  2.0 mm off its axis and 7.0 mm up), md5 94b5e271 did not re-lay it (its re-lays spent) but pushed it off nut_2 at
  its own level (trigger 3, below; it moved 18.8 mm), took it from the table and set it at pocket 1's place, and the
  phase ended True at 139.10 s. With the budget per lie (md5 bfd2e64b) its first re-lay lying flat was flown: nut_2
  rose 0.01 mm and moved 0.00 mm across at the check, nut_1 lay flat 0.2 mm from the patch, its lowest point -0.01 mm
  over the table, the move 11.70 s (the wrist's peak in it 0.03 N over 10 ms, 0.06 N raw), nut_2 was set at pocket
  1's place, and the phase ended True at 130.25 s. Both episodes then succeeded, at 384.55 and 436.45 s (9.97 and
  9.93 N over 10 ms, no arm link touching anything). A nut laid flat on something by its own push-over (no pinch
  found, above) is re-laid in the same try, before the take is planned again (`relay_lying` on it alone, then its
  trigger-3 push): the try may be the pocket's last, with no later try to re-lay it in. On a debug start from seed
  147 (its run on md5 bfd2e64b to the end of nut_1's push-over in pocket 1's fourth and last try, at 148.35 s; then
  nut_1 set flat on nut_2 as above, the push counted as having laid it flat), md5 bfd2e64b found nut_1 not on the
  table and nut_2 with no pinch and no push to clear it, and the phase ended False at 149.15 s. With the re-lay in
  the try (md5 dc782b78) nut_1 was re-laid there: nut_2 rose 0.01 mm and moved 0.01 mm across at the check, nut_1 lay
  flat 0.2 mm from the patch, its lowest point -0.01 mm over the table, the move 10.00 s (the wrist's peak in it 0.09
  N over 10 ms, 0.20 N raw), nut_2 was set at pocket 1's place, and the phase ended True at 172.45 s; the episode
  succeeded at 439.50 s (10.53 N over 10 ms, no arm link touching anything), where md5 bfd2e64b's failed at 154.80 s.
  No push-over on the dev and val seeds laid its nut flat on something: the 11, on seeds 110, 147 and 149, left it on
  the table or still tilted. The pushes off what a nut lies on are the re-lay's fallbacks: where it has no pinch as
  it lies, its pinches were refused or its re-lays for the way it lies are spent, or where it was tipped past
  TOPPLE_TILT by another nut's push after the topple loop (seed 110, below), it is pushed off as before. A nut lying
  flat is pushed SPREAD_PUSH = 30 mm across the table (`spread_nut`) when it has no pinch (trigger 1), when it lies
  within PLACE_CLEAR = 30 mm of the place of the nut to be taken there (2: never a nut set down or in a pocket, and
  only along a way that ends 30 mm from the place; nut 1's place is 50 mm from nut 0 as it lies, so nut 0's corners
  stay 41 mm from it), or when it lies flat on another nut and was not re-laid (3). The closed fingers come down
  behind it, their lowest point SPREAD_LOW = 3 mm over its own lowest point or the table, and push it the way, of 12
  round, with the most room at the push's end, of those along which the hand keeps CLEAR_WALL from the bins and
  CLEAR_PART from every other part (the screws, the halves, the tools, the other nuts) and the nut's outline slid
  along the push runs into no other part (two nuts touching along a common flat may slide apart). The way down is
  guarded at 2 N (then no push) and the push at 3 N (it ends there, and that line is not pushed again); a nut is
  pushed twice at most while it lies where the last push left it, and each push is logged with its trigger. While
  another nut lies within 2 NUT_R = 17.9 mm of a place after its push, no nut is carried there. A move that failed
  and left a nut as it lay is not flown on it again while it lies so, a move with no IK either way is not flown, and
  the phase ends when nothing is left to try. On seed 110 (a dev seed) the pour left nut_2 standing on a side with
  its lowest point 2.6 mm over the table. On md5 00def0f9 its topples failed three times (73, 80 and 35 deg), the
  push it was then given too, then nut_1's topple (90 deg), and the nut phase ended False at 206.8 s. With these
  rules (md5 6aa64287) each topple of nut_2 was pushed that much higher (2.6-2.9 mm) and it lay flat at 116.9 s; the
  last left nut_1 propped on it, 76 deg off flat with its lowest point 2.4 mm over the table (their centres 8.9 mm
  apart across): tipped past TOPPLE_TILT by that push after the topple loop, it was not re-laid but pushed over flat,
  and the phase ended True at 133.5 s, the wrist's peak 1.2 N over 10 ms. Run to its end with md5 6e73245a and
  dc782b78 (md5 fe4338cd's actions at every control step), the episode succeeded at 332.95 s, the wrist's peak 11.0 N
  over 10 ms and no arm link touching anything. On a debug start (seed 110) with three nuts heaped on a place, nut_0
  lying flat on nut_1 and nut_2, which lie touching across pocket 0's place (centres 15.8 mm apart, flats facing),
  md5 00def0f9 took nut_0 off the pair and set it down on them again four times, and the phase ended False at 32.3 s
  (8.6 N); pushed off them instead (trigger 3, md5 6aa64287), nut_0 lay 18-20 mm from both, no push then cleared
  either of the pair off the place, and the phase ended at 11.65 s with nothing left to try. Re-laid (md5 6e73245a),
  nut_0 was pinched as it lay, the pair stayed (risen 0.00 mm and moved 0.00 mm across at the check), and it lay flat
  on the table 0.2 mm from the patch, its lowest point -0.01 mm over it, the move 14.75 s (the wrist's peak in it
  0.07 N over 10 ms, 0.09 N raw); the pair were pushed clear of the place (trigger 2), nut_0 and nut_1 were set at
  their places, and the phase ended True at 51.20 s (0.35 N over 10 ms, 1.77 N raw), no arm link touching anything.
  On seed 143 (a dev seed) the pour left nut_2 lying flat on nut_1, 7.0 mm up, the centres 1.7 mm apart. Pushed off
  it (trigger 3, md5 fe4338cd), the episode succeeded at 315.10 s (the wrist's peak 8.97 N over 10 ms). Re-laid (md5
  6e73245a) at 82.75 s, nut_1 rose 0.01 mm and moved 0.02 mm across at the check, and nut_2 lay flat 0.1 mm from the
  patch, its lowest point -0.01 mm over the table, the move 11.50 s (the wrist's peak in it 0.08 N over 10 ms, 0.10 N
  raw); the episode succeeded at 379.15 s (12.32 N over 10 ms, 12.94 N raw), no arm link touching anything, 64.05 s
  later than with the push: its second screw was let go off the thread (0.28 mm off the hole's axis; with the push
  the thread took it as it was let go) and turned down by the hand from free until it took, 83.0 s against 20.7 s. On
  md5 6e73245a 36 of the 60 dev seeds 110-169 were run: 110-140, 143, 147, 149, 162 and 168 (110, 143, 147, 149, 162
  and 168 to their end, the others through the nut phase; seed 168 succeeded at 346.55 s, 10.62 N over 10 ms, no arm
  link touching anything). The re-lay was flown on seeds 143 (once, re-laid) and 147 (twice, both refused; below) and
  the cut on seed 162 (twice); every other seed's nut phase was md5 6aa64287's at every control step. With the budget
  per lie (md5 bfd2e64b) seeds 143 and 147 and the heap start ran to their end step for step as with md5 6e73245a's
  code: the re-lays of seed 143 and the heap start were flown lying flat, and seed 147's nut_1 lay 14-18 deg off flat
  at every try, so its re-lays stayed spent; the other 34 flew no re-lay, so the budget never came into play. With
  the re-lay in the try (md5 dc782b78) seeds 110, 147 and 149, the only ones with a push-over, ran to their end step
  for step as before, none of their push-overs having laid its nut flat on something. On the other 24, md5 6aa64287's
  logs show no nut lying on something, no push-over and no push with its room under 0, so neither the re-lay, its two
  rules included, nor the cut had a case to act on there.
- 2, the bottom half: pinched across its width, carried over the two nuts as they lie, lowered onto them (a jam
  lifts it and tries again), pressed on the table until the Velcro switch fires (6 N, then 10 N), let go.
- 3, the top half: pinched across its width over its tabs, carried over the fixed bottom half, lowered with its
  tabs into the notches, let go.
- 4, the screws, one hole at a time. A screw on the hole's thread, or standing in the hole (within 1 mm and 6 deg of
  its axis), is screwed down from where it is. Otherwise the expert takes the free screw tried least so far, of those
  the highest (the top of a pile). A screw lying on the table is pinched from above across its head (`head_plan`: the
  bins family's pinch planner over the head's candidates, the closing axis square to the screw or turned 8 deg, the
  pads over the head alone, no push). Of the pinch's two senses that keep the arm's joints SENSE_MIN = 0.10 rad
  inside their limits through the turn to hang tip down (`turn_path`), the expert takes one that lands the screw in
  phase with the hole's thread start, or that a turn about the hole's axis the arm can make brings into phase (the
  thread take, below), then the one with the larger margin. With no pinch, or with no sense that keeps that margin,
  the screw is not taken from where it lies. A screw with another part by its head is first taken by itself and laid
  down (`lay_screw`) at one of the 6 free places nearest LAY_SPOT (0.58, 0.0) m, its tip along one of 8 directions.
  The expert takes the place and direction whose planned head pinch keeps the joints furthest inside their limits,
  planned in the pose the screw will lie in (`lay_choice`; `lie_pose`: on the head's rim and the thread's end, the
  axis about 9 deg up toward the head). A screw held by its upper end instead is let fall (`fall_plan`). The plan
  tries the 6 free places nearest LAY_SPOT (nothing within 60 mm) and 8 directions round the vertical. The hand turns
  about the vertical until its closing axis is square to the direction. It then turns about the closing axis, at 15
  deg/s, until the approach is 20 deg under that direction. The hand's body then lies nearly flat, with the wrist
  above the grasp point. The hand is lowered to the lowest let-go at which the hand's link boxes and the arm's links
  4-7 (their collision meshes' bounds, placed by the kinematics) stay 5 mm clear of the table, the parts, the bins
  and the screw heads in the holes. The joints must stay SENSE_MIN inside their limits throughout, and the screw's
  lowest point must be at least 3 mm over the table. Before the descent, a cap from the links' measured bounds can
  shorten it. The robot's contacts are logged after the yaw, after the pitch and at the let-go. After the let-go the
  hand rises to TURN_BACK_Z = 0.16 m over the table and turns back the same way at 15 deg/s. If no place passes, the
  fallbacks run in turn, each logged: 6 places on the open table nearer the robot plus the 6 nearest LAY_SPOT with 35
  mm free; then all 18 with the approach 40 deg under the horizontal; then a let-go from 0.10 m pointing down. The
  phase does not stop on a failed plan: the screw is taken again from wherever it lands. Taken across its head, the
  screw is lifted, carried to 0.10 m over its hole turned about the vertical so that its tip points back along the
  holes' line, and turned there with the hand about the closing axis until the approach is horizontal along that
  line: the screw hangs tip down from the pads; more than STAND_TILT = 15 deg off the vertical, it is let go there.
  Before it is carried over the hole, the arm's links 5-7 are foreseen along the moves left, from the hold as
  measured (`insert_clear`, below): where one would come nearer than LINK_CLEAR = 10 mm to another part, a bin or the
  table, the turn into phase about the hole's axis is replaced by the one of -45 to +45 deg in 15 deg steps
  (LINK_TURNS) nearest it that keeps them clear and passes the reach and bin tests, and with none the screw is let go
  there too. Over the hole it is turned about the hole's axis into phase (at most 45 deg), its axis is servoed onto
  the hole's 3 mm over the face (0.1 mm, 0.3 deg), and it is lowered in at 3 mm/s until its tip bears on the nut's
  mouth (1 N on the hand) or the finger frames are 1.5 mm over the top face. Stopped short of the nut, it is lifted 4
  mm and lowered again from over the hole (3 tries). On the nut's mouth, still held upright in the pads, it is turned
  clockwise about the hole's axis at 10 deg/s until the thread start takes it (`take_thread`, at most TAKE_TURN = 5
  deg, and only with the landing phase in TAKE_BAND, below), and let go (let go 1 mm over the nut instead, a screw
  fell 2.7 mm into the mouth and stood 2.1 deg off the axis). The hand rises 50 mm, then to 0.16 m over the table,
  and turns back to pointing down at 15 deg/s (`pitch_back`, below). Then the screw is pinched on its head from above
  and screwed down to its seat in wrist strokes (the threads family's `Screwing`, the hole's thread start its
  `start`; below); a screw the take did not put on its thread is caught by the same strokes on the nut's mouth. A
  failed try leaves the screw where it ends up, and it is tried again from there.
- 5, the screwdriver: pinched on its handle from above (the pads 30 mm from the tool's middle toward the handle's
  end, DRIVER_STATION; where a loose part leaves no pinch there or the pinch misses, at the next of 22, 38, 14 and 46
  mm, planned on the tool as it then lies, and after two misses the take stops), lifted (as much higher as the pads
  sit farther from the tip than at 30 mm), turned about the vertical until its tip points along -y, then about the
  closing axis until the approach is +y: it hangs tip down. Over each screw its tip's flats are turned onto the
  socket's (mod 90 deg, the turn that puts the approach's yaw within 45-135 deg, or a quarter turn from there where
  the controller's IK foresees the hand settling nearer its target, `drive_turn`, below), the tip is centred on the
  screw's axis 2 mm over the head and lowered into the socket at 2 mm/s (the tool's measured offset integrated into
  the hand's target while the hand bears on nothing), and the hand orbits the screw's axis clockwise until the tool's
  torque has held 30 mN m for 0.5 s (60 deg at most); then the tip is lifted out, and the hand moves away and keeps
  still with the screwdriver in it.

Every phase runs under `phase_guard`. It stops the phase, and so the expert, when the wrist's 10 ms force passes
GUARD_N = 30 N (the bar is 40 N; the expert's own moves stay under 12 N), or when one of the arm's seven joints is
within 3 deg of its limit while the grasp point is more than 25 mm off its target (the arm cannot follow its target).
The hand then holds its measured pose and rises 30 mm. Every travel across goes at least TRAVEL_Z = 0.10 m over the
table (the grasp point; `C01Picker`). Each phase's end is logged with the wrist's 10 ms and raw peaks so far and the
time each was reached.

Seed 2, before these. Every pinch takes the closing axis's sense nearer the wrist's home orientation (`Picker.quat`),
but the push that tips a nut over set its orientation with `quat_for` alone. After the push on nut_1, 0.71 m out, the
next pinch's travel turned the wrist back through home in place (VIA_HOME, the turn over 90 deg). Joint 7 ran into
its limit (166 deg), and the arm's other joints swung the hand 330-393 mm off its target, down onto the table: a
finger frame on the table at 165 N, then the hand at 712 N (the wrist 1126 N over 10 ms, 1666 N raw). The push now
takes its sense as a pinch does (`sense_quat`: the sense nearer home, unless `path_margin` along the move leaves the
joints under SENSE_MIN inside their limits and the other sense keeps more), and `C01Picker`'s pinches use the same
check.

Seeds 1 and 4, before the let-fall's turn back. A screw standing on its head (or leaning more than 30 deg) is laid
down first. Taken by its upper end, it is turned to lie in the hand (the approach horizontal) and let fall from 25
mm. The hand turned to +x, away from the robot, and the next travel turned it from there through the home orientation
in place. One joint reached its limit (joint 7 was at 73 and -64 deg, so a guard on joint 7 alone did not fire), and
the arm swung the hand 135 and 97 mm off its target: onto the table at 315 N over 10 ms (816 N raw, seed 1), and onto
the screws' bin at 82 N (seed 4). On seed 3 the same turn came after a screw's let-go in hole 1 (the approach
horizontal along the holes' line), on the way to the pinch from above: joint 7 reached 165 deg with the grasp point
27 mm off its target, and the guard stopped the phase. Now every travel from a horizontal approach to one pointing
down first rises and turns the hand back to pointing down about the horizontal, the way it turned from it
(`C01Picker.travel`). The guard now covers every joint.

That was not enough for either case.
- Seed 3, md5 e7de6002: after a let-go in hole 1 off its thread, the turn back itself ran joint 7 into its limit
  (166 deg, the grasp point 26 mm off its target). The turn back (`pitch_back`) now goes in pieces of at most
  30 deg. Before each piece, the rest of the turn is solved on the arm's kinematics from the measured joints. If a
  joint would come within SENSE_MIN of its limit, the hand first turns about its approach (joint 7 alone) by the
  roll between +-30 and +-120 deg that keeps the joints furthest inside.
- Seeds 1 and 4, md5 e7de6002: the let-fall's approach was checked on the joints alone, and the hand turned
  straight to +y with the closing axis along y. The hand stood on its 204 mm side, and its body met the table at 82
  and 118 N. On seed 1, link 7 also met a lying screw at 16 N.
- md5 ac26f345 (not run) would have held the hand level with its lowest point 5 mm over the table. Against the
  arm's meshes, that puts link 7 (44 mm round the approach's line) 7 mm into the table. Pointing away from the robot,
  the wrist also hangs 88 mm under that line. This is why `fall_plan` checks the clearances above.

The debug starts on seed 1's layout (by hand: the block assembled, the bins put back, a screw standing on its head
42-47 mm from two lying ones) ran the expert's `lay_screw`. On g49 the screw was let go 34 mm over the table at
(0.60, 0.02). The only robot contacts after the yaw, after the pitch and at the let-go were the pads on the held
screw (1.2 N each), and the wrist peaked at 0.15 N. The screw came to rest lying, 19 mm away, and the two lying
screws did not move. g50 (md5 285a5d44) forced the fallbacks. With the 20 deg plans made to fail, the 40 deg
approach let the screw go 32 mm over the table at (0.60, 0.00), with the same contacts only, and it came to rest
lying 10 mm away. With every plan made to fail, the screw was let go from 0.10 m pointing down and came to rest
lying 20 mm from the let-go. In neither did the robot touch anything but the held screw (wrist peak 0.15 N).
g51 (md5 a1dd9a98) repeated g49 with `pitch_back`'s plain turn read as out of reach (its real margin was 1.04
rad). The hand turned -30 deg about its approach first (0.95 rad inside) and then turned back to pointing down
in 30 deg pieces. Joint 7 went from 7 to -60 deg, nothing touched, and the screw lay where it had on g49.

v4 seed 0, md5 e7de6002: the screw's let-go in hole 1 was off its thread but counted as in the hole (0.66 mm off, 4.1
deg). The trim's -45 deg and the held turn's -20 deg had left the approach 25 deg off pointing away from the robot.
screw_down's travel turned the hand back to pointing down in one glide, 99 mm over the table. The arm fell 65 mm
under its target, the finger frames hit the table (394 and 89 N), and the guard stopped the phase at 630 N (722 N
raw). The joints stayed 0.53 rad inside their limits, so neither the joint guard nor `pitch_back`'s margin check
covers this. The debug start g52 (seed 1's layout, hole 1's thread start made never to take, the turn over the hole
forced to -45 deg) reproduced it: 629.8 N, 65 mm off, joint 7 -42 deg. From the same start, `pitch_back` (md5
a1dd9a98) did not touch anything, but the grasp point fell up to 29-30 mm behind its target, and the fingertips came
within about 2 mm of the screw's head below. At the glide's 60 deg/s the arm swung joints 1 and 3 some 70 deg against
each other while the Jacobian's least singular value fell from 0.20 to 0.08. The arm could not follow. With the
approach 20 deg off +y instead, the error still reached 16 mm. The turn back now goes at PITCH_BACK_RATE = 15 deg/s,
its glides holding for the arm up to 3 s, from TURN_BACK_Z = 0.16 m over the table at least, and the let-fall's turn
to its approach goes at the same rate (md5 cfc62c5e). On g53 (the same start), the worst error in the turn back was
5.7 mm for seed 0's case and 2.2-2.3 mm for hole 1 at 0 and +45 deg and hole 0 at +45 deg. The fingers stayed 97-102
mm over the face, and nothing touched. The slow turn alone, from 0.10 m, kept the error to 4.8 mm, but the fingers
came within 37 mm of the face.

v5 (md5 cfc62c5e): seeds 0, 1 and 2 succeeded (345.35, 431.85 and 434.25 s). Seeds 3 and 4 failed the same way.
After the second screw's let-go in hole 1, pinched in the sense +1 with the approach along +y, the turn back ran
joint 7 into its limit (165-166 deg) with the grasp point 27 mm off its target, and the joint guard stopped the
phase. The joints' margin along the turn, solved on the plain least-squares IK (`Franka.ik`), had passed. That IK
has no posture task, so it predicts a different arm from the controller's. The controller's IK draws joints 1-6
toward home (cost 0.1) and leaves joint 7 free (`ARM`). At the end of a turn back, the plain IK's joints were
13-86 deg off the measured ones (debug start g57).

The expert now predicts these motions with the controller's own IK (`CtrlIK`, md5 b5123238 on). It is the Mink
backend's solve on a private solver state: the same model, tasks, costs, joint and step limits, and 12 iterations
of 1/240 s, with the live state's posture target. It starts from the measured joints and steps one control step at
a time through the same targets the glides will give (`glide_poses`, `turn_poses`). At every step it reports the
joints and the grasp point's predicted lag (the solve's residual). On g57 its end joints were within 0.2 deg of the
measured ones, at 3-4 ms a step.
- `pitch_back` covers the turn backs in `C01Picker.travel`, in `screw_down` and after a let-fall. It predicts the
  whole rest of the turn plus CTRL_SETTLE = 20 steps. At every step it needs the seven joints SENSE_MIN inside
  their limits, joint 7 J7_TURN_ROOM = 25 deg inside its own, and the lag within CTRL_LAG = 5 mm. If that fails,
  the hand first turns about its approach by the smallest roll in PITCH_ROLLS that passes, with the turn predicted
  after it.
- `fall_plan` predicts the travel to each place (once a place), the yaw, the pitch and the way down. It checks
  `fall_need` where the predicted joints put the hand and links 4-7 (every fifth step of the turns, their ends, and
  every step down), and the margin and lag all along. The let-go is the lowest clear step on the way down. When no
  candidate passes, it logs what ruled them out. If the second plan, made from the place, finds none, the first
  plan is kept and the expert logs a "let-fall re-plan fallback" (the table counts it).
- `stand_choice` checks `head_plan`'s choice for a lying screw along its moves as they are commanded (`stand_poses`:
  the travel to the pinch, with its turn in place first where `home_turn` makes one, below; the way down, the pinch
  and the lift; the travel to STAND_Z turned about the vertical; the turn about the closing axis; the travel over the
  hole, the way down onto the nut and the held turn), plus CTRL_SETTLE steps. It needs the joints SENSE_MIN inside
  their limits, joint 7 STAND_ROOM = 15 deg inside its own and the lag within CTRL_LAG all along. If the choice
  fails, it takes the next of `head_plan`'s ranking that passes (its other sense, then the reversed approach where
  that is allowed; four at most), or else the one nearest to passing, and logs every one turned down. On val1 (md5
  e5a3230e, the 15 validation seeds) seeds 0, 1 and 4 failed for want of it: the second screw's pinch for hole 1, in
  the sense +1, wanted the hand's yaw 163-180 deg from home. `Picker.travel` turned it through home and on the
  shorter way, anticlockwise, joint 7 ran into its limit (-166 deg) with the grasp point 27-30 mm off, and the guard
  stopped the phase. `head_plan`'s plain IK had turned the other way (joint 7 to 123-136 deg) and passed the sense +1
  at 0.68 rad over the sense -1's 0.67. On the validation of md5 00def0f9 it turned a choice down 7 times on 5 of the
  15 seeds (4, 100, 104, 105 and 109), and no phase stopped at a joint's limit.

A travel through the home orientation from a level hand (within LEVEL_TOL = 10 deg of pointing down) to a level goal
is checked on a model of joint 7 first (`home_turn`, in `C01Picker.travel`): joint 7 falls by the hand's
anticlockwise turn about the vertical and rises with the grasp point's azimuth about the arm's base (on seed 104's
first travel, -137.6 deg predicted after an 84 deg turn, -137.2 measured). Where the way through home would bring
joint 7 within STAND_ROOM of its limit, the hand rises as the travel would and first turns in place onto the goal's
closing axis, in glides of at most PINCH_TURN_STEP = 30 deg: the shorter way round if that keeps joint 7 STAND_ROOM
inside at the turn's end and at the goal, else the longer way, else whichever comes nearer. The travel then has no
turn to make. `travel_poses` mirrors it, so `stand_choice` checks the moves as commanded. A travel after a turn back
(`pitch_back`) is left as it was. On seed 4 (md5 06953077) the travel to the screwdriver's pinch, from joint 7 at 139
deg, turned the hand toward home the shorter way; joint 7 ran into its limit (165 deg) with the grasp point 26 mm
off, and the guard stopped the phase. With `home_turn` (md5 2c509b1c, the same start) the hand turned +112 deg in
place in four glides, joint 7 from 139 to 39 deg, and travelled straight to the pinch (joint 7 -1 deg there, the
model's 2); the screwdriver was held 10 s later. On the validation of md5 00def0f9 the hand turned in place first 5
times, on seeds 0, 1 and 105 (179-220 deg), and no travel brought a joint to its limit.

The test for the sense +1 failure is g58: seed 1's layout, with the screw laid where hole 1 is pinched in the sense
+1 without forcing (at (0.601, -0.173), tip yaw 0), the turn over the hole -45 deg, and the thread never taking.
Without a roll, the prediction had the joints 0.00 rad inside their limits and joint 7 at its limit. The hand
turned -60 deg about the approach first (predicted: 0.27 rad, joint 7 31 deg inside, 2.2 mm), and the turn back ran
clean. The roll itself, at the glide's 60 deg/s, swung joints 1 and 3 by 35 deg and put the grasp point 14 mm off,
which the prediction (perfect tracking) did not show. The roll and the let-fall's yaw now also go at PITCH_BACK_RATE
(md5 c4b33bb1). On g59 (the same layout, the turn over the hole -3 deg as on seed 4) the prediction left joint 7
14 deg from its limit and the hand turned -30 deg first (0.66 rad, 44 deg). With the screw's tip yaw 180 (the sense
-1) no roll was needed (0.69 rad, 58 deg, 0.8 mm). On g55 (the let-fall by the bin wall, md5 b5123238) both plans
were as before: let go 61 mm over the table, predicted 0.65 rad and 1.5 mm, no robot contact but the pads, wrist
peak 0.16 N. The turn back after it was predicted at 0.75-0.84 rad, joint 7 68 deg inside, 1.4 mm.
On md5 c4b33bb1 (the slow roll and the 5 deg held turn) the same layout's turn back again turned -60 deg first
(predicted 0.40 rad, joint 7 46 deg inside, 1.5 mm). The roll moved joint 7 alone (62 to 3 deg, joints 1-6 still),
and the grasp point stayed within 2.0 mm of its target all through the turn back. Joint 7 ended at 119 deg, 47 deg
from its limit, and the joints stayed 0.40-0.63 rad inside theirs, as predicted. With the tip yaw 180 (the sense
-1, g58) no roll was needed (0.40 rad, 48 deg). With the turn over the hole -3 deg (g59) the shorter held turn left
joint 7 at 72 deg, and no roll was needed either (0.51 rad, 29 deg). The let-fall by the bin wall (g55) was as
before (let go 61.0 mm over the table, only the pads on the screw, wrist peak 0.16 N).

Still planned on the plain IK: the pour's turn (`plan_turn`), the bin's put-back (`bin_back`), the nuts' set-down
turn (`nut_take`), the halves' pinch sense (`half_sense`), every pinch's wrist orientation (`sense_quat`), the
screwdriver's stand (`turn_sense`, `turn_path`), the screws' as `head_plan` ranks them (its choice then checked on
the controller's IK, `stand_choice`), the lay-down (`lay_choice`), and the phase turn and held turn over a hole
(`reachable`, `trim_reach`). `head_from_above` uses a linear model of joint 7 (it moves with the hand's turn about
the vertical, counted as made: `pinch_turn`), and the bins family's `Picker` plans its own travels and pinches
(`_bins.py`, read-only).

The held turn (`take_thread`). Every take seen came within 1.5 deg of turn (32 of them). When the thread did not
take, the 20 deg turn only twisted the pads on the head. The screw stopped turning, a finger's frame came onto the
head, and the wrist force grew by about 1.2 N a degree and stayed at its peak (g59: 2.3 N at 3 deg, 7.8 N at 7.5,
12.5 N at 10.4, 19.8 N at 14.9, 25.0 N at 19.8 deg; the frame on the head 18.3 N). These turns gave the episodes'
highest wrist forces: 24.2 N over 10 ms (30.2 N raw) on v5 seed 0, 26.8 N on seed 3, and 20-27 N on g53, g56, g58
and g59. On seed 100 (debug replay g54, md5 cfc62c5e) the turn reached 30.2 N and the guard stopped the phase. The
twist also pushed the top half round the seated first screw, by 0.72 deg on seed 102 and 0.40 deg on seed 100. The
held turn now stops at TAKE_TURN = 5 deg, or sooner once the wrist bears TAKE_N = 8 N, with the hand then held
where it is measured (md5 11eac458 on).
On g59 (md5 c4b33bb1) the 5 deg turn, not taken, ended at 4.3-4.7 N (the frame on the head 2.7 N), and the
take was over 1.5 s sooner. The debug starts' wrist peaks up to the pinch from above fell from 20-27 N to
4.6-5.0 N over 10 ms. Let go after it, the screw leaned 3.9 deg on one start (0.8-2.3 deg after the 20 deg turns
seen); the pinch from above stands it up across its lean.

The held turn is made only with the landing phase on the nut's mouth inside TAKE_BAND = -0.60 to +0.45 mm (the
capture's -0.45 to +0.30 mm and 0.15 mm more either way). On val1's 26 held turns every take came at -0.48 to +0.20
mm and every screw not taken at -1.04 to -0.74 or +0.67 to +0.90 mm, where the turn only pressed the screw on and
twisted the pads on its head. Outside the band the screw is let go untouched and screwed down from above. On the
validation of md5 00def0f9 7 held turns were not made, one on each of seeds 2, 3, 4, 102, 104, 105 and 109, and each
of those screws went on its thread in the screw-down from above.

The slow second screw-downs (75-141 s, against 13-37 s otherwise) follow the top half turned 0.4-0.9 deg round
the first screw, which moves hole 1 about 0.5 mm off its nut. The g54 traces (md5 cfc62c5e, seeds 100-102) show two
causes. One is the held turn above. The other came on seed 101 after the first screw seated: with the pads open,
its preload rose from 4.6 to 191 N within 0.4 s and the top half turned 0.61 deg. The second screw then took
141 s (v4). On the g54 replay its first stroke on its thread turned it at about 3 deg/s for over a minute (the
strokes go at up to 40 deg/s, and slow to a fifth of that while the grasp point lags its target sideways).

The second cause was the release. As the pads let go, the family's `track` took the hand's lag along the axis (1.0 mm
at the seat) into the trim, KI a step. The hand came down 1.1 mm in 0.35 s, and the finger frames' ends went from
1.15 to 0.06 mm over the top face (debug start g62, hole 1, md5 c4b33bb1; on hole 0 a frame met the face at 1.6 N).
On seed 101 a frame met the top half 0.25 s after the pads let go (1.4-12 N for 0.3 s) and turned it 0.62 deg, and
the half stayed wedged against hole 0's head (215 N, then 45-53 N). The release (`HandScrewing.release`, md5
9ec9095a on) now goes in four steps:
- It holds the squeeze with the hand's target servoed along the axis on the wrist's vertical force (3e-5 m/N a
  step, at most 3 mm either way) until that force is within 1 N of zero for 3 steps (0.3-1.0 s). The arm then
  neither presses on the seated screw nor pulls it.
- It opens the pads 1 mm a side until both are off the head (0.5 N, waited for 0.3 s at most).
- It rises 5 mm in 0.5 s, the pads beside the head.
- It opens the pads and rises the rest of the 50 mm.

The trim is held through the hold and the opening, and along the axis to the end. Its sideways part had only wound up
against the seated screw: 0.9 mm in 0.6 s, with the head pushed 3.4 N the other way and the top half tilted 0.38 deg
(md5 e0a512e1). Brought up by the lag instead (md5 470eb697), the hand did not come down, but it pulled the seated
screw up 9 N through the hold. On g62 (md5 9ec9095a, and bit-identical on e5a3230e):
- The hold took 0.45 s on both holes: the force went from +0.65 to +0.06 N on hole 1 and from +1.7 to -0.1 N on
  hole 0.
- As the pads let go the hand came down 0.48 and 0.40 mm, and the frames' ends stayed 0.86 and 0.90 mm over the face.
- Nothing but the pads touched the halves. The preload held at 11.9 and 15.8 N, and the top half tilted 0.15 deg at
  most.

v5's slowest success was 434.25 s (seed 2), and 1.5 times that is 651 s, over the 600 s HORIZON. The expert therefore
takes `--horizon-s`, which runs each episode up to that much simulated time instead of HORIZON. v6 (md5 c4b33bb1, all
eight seeds again) runs with 1200 s so that the slowest seeds are measured. On the validation of md5 00def0f9 (15
seeds, `--horizon-s 1200`) the slowest success was 425.20 s (seed 109); HORIZON is 1.5 times that, 12756 control
steps (637.8 s). On the dev seeds the slowest success was seed 149 at 571.1 s (md5 fe4338cd, and md5 6e73245a and
dc782b78 step for step), 66.7 s inside the horizon: its nut phase took 166 s, over 21 pushes with less than
TOPPLE_WIDTH of room (3-6 mm, logged and flown), until nut_0 lay flat at 223.9 s.

Planned on the arm's kinematics (the expert's `Franka`: Craig's DH parameters, placed by the measured base and wrist,
a damped least-squares IK inside the joint limits): from seed 0's start, with the hand over the holes or 10-20 cm
over the table near the block, a horizontal approach along the world's y axis keeps the seven joints 0.7-1.1 rad
inside their limits; pointing away from the robot (+x) they are at their limits (turned that way 10 cm over the table
the hand rose 33 cm, and the screwdriver's tip stayed 10-16 mm off the screw's axis). With the screwdriver's tip in
either socket the approach's yaw is reachable from -135 to 135 deg (0.8-1.0 rad inside the limits at 75-105 deg,
0.2-0.3 near 0-15 deg). The pinch's sense (the closing axis or its reverse) for a part turned to hang from the pads
is the one whose path keeps the joints furthest inside their limits (`turn_sense`): `Picker.pinch` takes the sense
nearer the home orientation, and with it joint 7 reached its limit (-2.9 rad) at the screwdriver's pinch and the
screwdriver hung 22 deg off the vertical.

A loose part by the screwdriver's handle: between the pads it leaves no pinch at DRIVER_STATION (the planner's
between test: within 3.5 mm of the handle's half-width across, inside the pads' 13 mm each way along), and under a
finger it stops the way down (the 3 N guard); the take then ended. On a debug start (seed 0, md5 00def0f9: a spare
screw set on the table and settled, the other fasteners and the halves parked, the bins moved off), with the spare
across the handle, its middle 45 mm from the tool's middle toward the handle's end and 22 mm to its side, the pinch
at 30 mm was planned, a finger came down on the spare's end and the guard stopped it (4.25 N over 10 ms): the take
ended False. With the stations (md5 fe4338cd) it missed there the same way, then took the pads at 22 mm, and the tool
hung tip down at 19.1 s. Parallel to the handle by its end, 16.8 mm off its axis, the spare stopped the pinch at 30
mm too (8.0 N; it was pushed 12.4 mm), and at 22 mm the tool hung tip down at 19.2 s. With every pinch on the tool
let go again and counted missed (a debug patch), the take missed at 30 and at 22 mm and stopped there: False at 16.25
s, the wrist under 0.5 N. Over 1252 placements of a spare screw round the handle, planned only (seed 0's layout), the
pinch at 30 mm had none at 24, each with the spare between the pads, and a later station had one at all 24 (the first
at 22, 38, 14 and 46 mm on 6 each). The drive needs nothing new: it follows the hold as measured (`hand_target_for`),
and on the arm's kinematics the drive poses' joint margins differ by 0.06 rad at most between the pads at 14 and at
46 mm.

Over each screw the turn onto the flats is checked on the controller's IK (`drive_turn`): the travel over the head
from the measured joints, then the centring's target held DRIVE_SETTLE = 40 steps. Where the grasp point is foreseen
DRIVE_LAG = 2 mm or more off its target, the hand is turned a quarter turn about the tool's axis (the flats are
square, so the tool meets the socket the same way) to the posture foreseen nearest, with the joints SENSE_MIN inside
their limits, joint 7 STAND_ROOM inside its own and the travel's turn within VIA_HOME (through the home orientation
the hand points down and the tool across), if that is DRIVE_GAIN = 1 mm nearer at least; else the turn is kept. On
the validation of md5 208d5dac, screw 1's centring ended with the offset at its 4 mm cap on 8 of the 15 seeds, about
(3.3, -2.2, -0.6) mm each time, and on 4 of them the tip met the head off the socket on all three tries. On seed 1
(md5 06953077) the hand settled 6.77 mm off its command, steadily and with the tool touching nothing. The
controller's IK on that command foresaw 7.8 mm (6.6 mm on the target alone); over screw 0 it foresaw 1.3 mm, and 0.7
mm was measured. Over screw 1 the arm reaches out (joint 2 at 78 deg, joint 4 at -46), and the controller's posture
cost toward home holds it off its target. Turned -90 deg the hand was foreseen 0.9 mm off (joint 7 at -130 deg, the
joints 28 deg inside their limits at the least); turned +90 or 180 deg, joint 7 came to its limit. On the validation
of md5 00def0f9 it turned the hand a quarter turn over 14 of the 30 screws (foreseen 3.7-7.6 mm off with the turn
onto the flats alone, 1.0-1.1 mm with the quarter turn) and kept the turn over the rest (0.8-1.5 mm foreseen); every
centring's offset ended at 0.81 mm at the most, and 30 of the 30 screws were tightened.

Why not a pivot on the table or against the block: stood on its tip by an arc of the hand about the tip's lowest
point (the table holding the tip, the pads' torsion giving way) or against the fixed block's side, the screw turned
with the pads only while the side's push stayed under the pads' axial friction (about 2.3 N), so the result hung on
the screw's roll, and the finger frames met the table at the pivot's start (19.8 and 40.8 N on the wrist).

The thread take (`land_phase`, `head_plan`, `take_thread`). The hole's thread start (`HoleThread`, over the threads
family's `ThreadStart`) takes a free screw when, at once, it is coaxial with the hole (0.30 mm and 0.75 deg, 1.2-6.5
mm over its seated pose), turns the engaging way (0.05 rad/s), sits on the nut (half its weight) and is in phase: its
height over the seated pose less the thread's rise for its twist, e = z - L (yaw + 2 pi k), is within -0.45 to +0.30
mm (L = 0.372 mm/rad, 2.34 mm a turn). On the nut's mouth a screw stands 2.24 mm over its seated pose (Z_LAND), so
there its twist alone sets e. Let go on the mouth before the take, a screw in phase went on its thread as the pads
let it go (hole 1 of seed 1's debug start; hole 0 of seeds 2, 3 and 101, md5 8818bbeb), and one out of phase was left
to the screw-down's strokes. On hole 0 of the debug start (e = -1.04 mm) the strokes brought e into the window only
while the screw leaned 0.84-1.9 deg or turned the wrong way. It went on its thread 17 s after the pinch in one run
and 77 s in another; on seed 0's full run it did not in 152 s (the next try took it in 76 s), and on seed 102 it took
81 s. On seed 0 (md5 8818bbeb) a finger frame met the top half at 218 N during the strokes, and the guard stopped the
phase. The expert now plans the phase. On hole 1 the pinch's two senses land the screw in the same phase: it turns
with the hand alike either side up (792 of 792 layouts in the kinematics scan g67). The reversed approach lands it
half a lead (1.17 mm) away. `head_plan` predicts each one's landing phase from the screw's pose in the pads as it
lies and the planned turns (`land_phase`; planned +0.13 mm, measured +0.13 mm on hole 0). Over the hole the hand
turns the screw about the hole's axis into LAND_BAND = -0.40 to +0.20 mm (at most 45 deg, where the arm keeps its
joints SENSE_MIN inside their limits, `trim_reach`). For the first hole, when neither sense can be brought into phase
over the hole's own approach, the reversed approach is planned too: on the debug start the sense in phase kept the
joints under 0.10 rad inside, and the other needed a 99 deg turn the arm could not make (it reached 22 deg). On the
nut's mouth, held upright in the pads, the screw is coaxial (0.02 mm, 0.02 deg) and sits on the nut, and the held
turn makes it turn in phase. Measured on the debug start with the bins put back (g47, md5 e7de6002), both screws took
this path:
- Planned in phase (+0.13 mm), so no phase turn was needed.
- Lowered onto the nut's mouth, 14.09 and 14.13 mm in, the axis 0.013-0.018 mm off the hole's.
- Taken by the thread start after a held turn of 1.0 deg, 0.1 s after landing. The capture's jump was 0.25 and
  0.23 mm.
- Let go on its thread (0.003 mm off the axis, 0.00 deg), pinched from above, and seated 18 and 16 s after the pinch.

The episode's wrist peak, the two bin pours included, was 10.2 N over 10 ms (10.2 N raw). On the same start before
the bins were moved (g46, md5 71cf420b), hole 0's three lowerings all stopped 8.5 mm in on the screws' bin. The
screw, let go there, fell onto the mouth leaning 3.9 deg.

Held in the pads, a lowered screw stopped short of its nut 3.9-9.2 mm in, at either hole:
- 6.1 and 6.2 mm on the two debug starts with a phase turn (-22 and -27 deg);
- 8.5 mm with the approach reversed;
- 9.2 mm on seed 100 and 3.9 mm (twice) on seed 102 (md5 8818bbeb).

In each case the screw's axis was 0.01-0.06 mm off the hole's and the finger frames 7-13 mm over the face. Freed
there, the screw fell onto the mouth, leaning 2.3-3.9 deg. On one debug start it went on its thread as it landed,
turning 2.5 rad/s the engaging way.

The cause is the hand's housing on a bin. With the contacts logged (g46, the reversed approach on hole 0), all three
lowerings stopped 8.5 mm in, with the hand's body on the screws' bin at 2.2-2.4 N. The pads were on the screw at
1.5-1.9 N. The hand points along the holes' line, so its housing (the Franka hand's body: 92 mm along the approach,
204 mm across it along the closing axis) sits 87-179 mm behind the grasp point. Over a hole it covers x 0.40-0.60 m
on the side the approach comes from. The bins stand at x 0.62 +-0.02 m, y +-0.10 +-0.02 m (yaw 90 +-10 deg, 40.7
mm across x), so their near walls are at x 0.58-0.62 m. A phase turn swings the housing farther toward them.

The fix has two parts:
- Each bin is put back 80 mm farther from the robot after its pour (above). That clears the housing by 50 mm or
  more at no turn.
- The plan checks the hand's link boxes (`hand_boxes`, read at rest) against the bins with the screw lowered onto
  its nut (`hand_over_bins`, 8 mm clear of the footprint up to the rim). `head_plan` takes a sense and approach that
  is clear at its phase turn, or else one clear with no turn. Over the hole, the phase turn and the held turn are
  cut back until the hand is clear.

A lowering stopped short with the hand on a bin is not tried again. Another stop short is tried again from over
the hole, up to 3 tries, with the robot's contacts logged.

The arm's links over the hole (`insert_clear`). The screw hangs 9-11 deg off the vertical in the pads (its tilt as it
lay, pinched), and the hand's pitch that sets it upright holds the wrist up. A hang that slipped toward the vertical
lowers the wrist onto the part beside the hole on the wrist's side: the screwdriver at hole 1, the wrench at hole 0.
The pinch's other sense moves joint 7 alone (joints 1-6 stay as they are), so it does not lift link 6; the turn about
the hole's axis swings the wrist sideways past the part. So before a screw is carried over its hole, the arm's links
5-7 are foreseen along the moves left (the travel over the hole, the way down onto the nut and the held turn, held 20
control steps) on the controller's own IK from the measured joints, the hand's targets from the screw's pose in the
hand as measured. Each link's collision pieces are bounded by their convex hulls: a surface point's largest signed
distance to a hull's facet planes is never more than its distance to the hull. The mesh bounds' boxes (`LINK_BOUNDS`)
are too coarse for this: on a debug start link 7's reached 19 mm under the table where its hull stayed 27 mm over it.
Where a link would come nearer than LINK_CLEAR to another part, a bin or the table, the turns are tried nearest the
in-phase turn first, each passing the reach and bin tests, and the first that keeps the links clear is taken; out of
phase, the held turn may not be made, and the screw-down from above takes the screw from the nut's mouth. With none,
the screw is let go over the hole and the next try is made; there is no carry elsewhere and no check at planning
time. On a debug start (seed 0's layout, hole 1, the approach +y), planned along the take on the controller's IK: as
hung, links 6-7 came 23 mm from the screwdriver and 27 mm over the table; hung 4 deg nearer the vertical, 9 mm and 15
mm; 8 deg nearer, link 6 into the tool and link 7 3 mm over the table; hung 4 deg nearer and turned -22 deg about the
hole's axis, 14 mm. Flown on that start (md5 fe4338cd) with the screw turned in the pads as it hung, 4 deg nearer the
vertical (10.4 to 6.4 deg off it), the links were foreseen 9.8 mm from the screwdriver at the turn into phase (-11
deg) and 11.3 mm at -15 deg, which was taken: the screw took the thread start in the pads and was seated at 131.7 s,
the links came 12.1 mm from the screwdriver at the least (13.5 mm to the meshes' vertices) and 16.5 mm over the
table, no arm link touched anything, and the episode succeeded at 165.8 s, the wrist's peak 9.9 N over 10 ms. Turned
8 deg nearer (to 2.4 deg), none of the seven turns foreseen kept them clear (in phase link 6 reached 4.8 mm into the
screwdriver; the best, +30 deg, left link 7 4.7 mm over the table; +45 deg failed the reach or bin test): the screw
was let go over the hole at 84.4 s and taken again where it lay. On that try, hung 10.3 deg off the vertical,
foreseen 26.7 mm clear and turned -21 deg, it took the thread start and was seated at 148.7 s; the links came 29.8 mm
from the screwdriver and 27.6 mm over the table at the least, no arm link touched anything, and the episode succeeded
at 183.1 s (9.9 N). On the 15 validation seeds (below) the check did not fire: over their 30 insertions the links
were foreseen 15.8 mm clear at the least (seed 104, link 7 from the screwdriver on the way down onto the nut), and as
flown links 5-7 came no nearer than 20.7 mm to anything (the proximity probe).

The screw-down (`screw_down`, `HandScrewing`): let go on the nut's mouth, a screw that has not gone on its thread
stands on its tip and leans against the hole's wall (1.4 deg, 0.3 mm off the axis at the nut, hole 0 of seed 0's
debug start). It is pinched on its head from above with the hand level and the closing axis across the lean (within
0.3 deg of upright any axis will do), the pinch centred on the hole's axis: the pads' upright faces close the head
onto the axis and stand the screw up in the one plane it leans in (1.39 deg to 0.25 deg, 0.095 mm off the axis). The
finger frames' ends are TIPS_OVER_UNDER = 1.0 mm over the head's underside: the frames reach 1.67 mm past the pads'
edge (`umi.xml`), and at 0.5 mm they met the top half at the seat with 8 N; at 2.0 mm the pads held 3.4 mm of the
head and the screw did not go on its thread in 60 s. Of the closing axes the lean allows (its two senses; any axis
when the screw is upright), the expert takes the one that starts joint 7 nearest -125 deg (the strokes turn it up),
within -160 to 20 deg, or else up to 145 deg. Joint 7 moves with the hand's turn about the vertical. The plan counts
that turn as it is made: the shorter way round, or the longer way (at most 270 deg) where only that leaves joint 7
inside -160 to 20 deg (`pinch_turn`). The turn is made in place before the travel down (`turn_level`, in glides of at
most 30 deg). A travel would turn the hand through its home orientation the shorter way, and that need not be the way
planned.
- Seed 4 (md5 cfc62c5e and c4b33bb1) and seed 3 (cfc62c5e): after the let-go in hole 1, joint 7 stood near 130 deg.
  The plan counted the turn the long way, some 255 deg to start joint 7 at -125 deg, and the travel turned the other
  way. Joint 7 reached its limit (165-166 deg) with the grasp point 27 mm off, and the guard stopped the phase.
- A debug start of seed 4 (g66) failed the same way with the turn counted as made (+165 deg; md5 58ee3110): the
  travel turned toward home the shorter way, by 0.2 deg. With the turn made in place first (md5 470eb697), joint 7
  went from 135 to -13 deg and the pinch held at -30 deg.
- For a screw leaning in hole 1, the far axis was planned the shorter way only, which put joint 7 at 305-309 deg. The
  near axis was taken instead, at joint 7 125-129 deg, which left strokes of 20-30 deg. On debug start g68 (md5
  e0a512e1) there were 16 strokes and no seat. On g68b (md5 9ec9095a) three screw-downs, none seated.
- Turned the longer way, +191 and +192 deg in place, the same two starts' pinches started at joint 7 -51 and -55 deg.
  Both screws seated on the first screw-down, 93 and 74 s after the pinch (g68f, g68g, md5 bd1f1345).

The threads family's `Screwing` then runs as on its own tasks (approach, settle, strokes, rewinds, the release), with
the hole's `HoleThread` as its thread start. `HandScrewing` changes nine things:
- While a free screw is in the pinch, it moves the admittance's sideways offset into the trim each step. The offset
  also goes into the trim's value at the last light contact, so a hard contact's bleed leaves it alone. The command
  is the family's, step for step, and the trim, on the screw's axis error, is then the only sideways integrator. With
  two integrators, the admittance giving way to the pads' force and the trim holding the screw on the axis wound up
  against each other while the hand stayed put. The watchdog's target (the admittance's offset, not the trim's) ran
  off, and a fold at a reseat turned the wound-up offset with the hand.
  - On v6 (md5 c4b33bb1), five of the six hole-1 stops were this: the target 4.0 mm off while the grasp point was
    0.5-2.9 mm off (seeds 2, 100 and 102; seed 102 failed).
  - On debug start g68b (md5 9ec9095a) the admittance went to -2.7 mm and the trim to +2.8 mm in 4 s.
  - With the offset in the trim (g68f and g68g, md5 bd1f1345), the admittance stayed under 0.04 mm and the target
    under 0.33 mm, and the trim under 1.8 mm (g68b: 2.7, 4.0 and 5.2 mm).
- Its release unloads the arm before the pads let go (above, after the slow second screw-downs).
- It keeps the hand level. The family's tilt follows a part that pivots in the pinch: it followed the leaning screw
  to its 3 deg limit, the screw stayed leaning, and the frames' corners stood 1 mm lower.
- It turns the hand back on a free screw only while joint 7 stays above -135 deg. At the family's 161 deg, with the
  hand tilted 3 deg, the arm reached the joint's limit, the hand fell 25 mm and the frames met the table at up to
  820 N; at 150 deg it ran on to 165 deg.
- It adds a watchdog. The screw-down stops when any of these happens:
  - the wrist reads over 20 N for 3 control steps;
  - the wrist reads over 15 N in a single step while the screw is off its thread;
  - the grasp point, or the hand's target with the admittance's offset, is 4 mm off the hole's axis;
  - joint 7 passes 163 deg;
  - one of the hand's links other than the pads (a finger frame, a finger, the body) presses with over WATCH_RIGID_N
    = 10 N, or those links together with over WATCH_RIGID_SUM = 15 N (`rigid_forces`, each link's net contact force).

  When it stops, the hand opens where it is and rises 50 mm. The screw is tried again from where it ends up; if it
  is still in the hole, it is pinched from above again. A hole gets up to SCREW_TRIES = 3 tries.

  The 4 mm and 15 N limits come from seed 0 (md5 8818bbeb). The screw there was off its thread, and the strokes
  carried the hand's target and the hand 7.6 mm off the axis at 21 mm/s. A finger frame then hit the top half. The
  phase guard stopped the phase in that same control step (134.7 N over 10 ms), before the old limits (12 mm, and
  20 N for 3 steps) could fire. The episode's peaks were 218 N over 10 ms and 238 N raw. The engaged drive reads
  8-9 N.

  The 10 and 15 N limits on the hand's links do not catch seed 109's failure (md5 208d5dac, hole 1). The screw had
  been let go off its thread, and through its screw-down both finger frames stayed on it for 33 s (258-292 s),
  pressing it from either side, so that they cancel in the wrist's net force. In the control steps from 288.85 to
  291.70 s they read 3.4-8.0 N each and 13.3 N together at the most, under both limits. The 614 N came within the
  next control step, in one sub-step (291.72 s) as the thread start's capture moved the screw onto its thread, and
  the phase guard stopped the phase at that step's end at 59.4 N over 10 ms (94.5 N raw). The regrip below puts the
  pads back on the head before the strokes instead. On that run's other seeds the two frames together pressed a screw
  at 10.6 N at the most, and never touched the halves. On the validation of md5 00def0f9 they stopped one screw-down,
  seed 109's at 307.95 s (its right finger frame at 10.6 N, the links 13.9 N together), and in the other screw-downs'
  control steps a finger frame pressed 5.9 N at the most (seed 2).

- A free screw whose stroke stalls up to TURN_ON_UNDER = 0.40 mm under the thread start's capture window is lifted
  and turned on into it (`rewind_goal`), as the family turns on one stalled within NEAR of a lead under the window
  (0.23 mm on this kit's 2.34 mm lead). On seeds 100 and 105 (md5 e5a3230e) every stalled stroke of a screw let go
  off its thread in hole 0 ended 0.23-0.34 mm under the window (the helix offset -0.68 to -0.79 mm), at or just past
  the family's band. Turned back BACKOFF, the next stroke stalled at the same place, four times a screw-down, while
  the trim wound up 3.3 mm sideways and the grasp point ran WATCH_OFF off the axis: seed 105's three screw-downs
  never took the thread. On the validation of md5 00def0f9 it turned 3 stalled screws on (seeds 4, 105 and 109, 77
  deg from -0.70 mm, 79 deg from -0.71 mm, 80 deg from -0.72 mm), and each took the thread in the stroke after.
- In a stroke on a free screw the yaw command goes back at most PULL_BACK_MAX = 30 deg from the furthest it turned on
  in the stroke. The family's hold sets the command back onto the measured screw in one step, and its bound (the
  command at most LAG_MAX ahead of the screw) then follows a screw the hand drags back: on seed 100's hole 0 (md5
  e5a3230e) the hand and the screw ran back together, 66 deg in 2.2 s, and on the threads family's bulb 164 deg at 76
  deg/s, the bulb flung at 197 N. The other strokes of seeds 100 and 105 came back 10-29 deg (sampled every 0.1 s),
  the threads family's bulbs 27 deg at most in 224 runs. A rate bound of 10 deg/s instead (md5 4748c987) held
  ordinary strokes back: on seed 104's hole 0, which val1 seated in one 46 s screw-down, it held the command back 39
  steps and that screw-down took 68 s. On the validation of md5 00def0f9 it bound the command in 1 stroke (seed 4),
  25 steps at the most, asked up to 37 deg back.
- A regrasp that starts with the hand REGRASP_LAG = 0.5 mm or more over its target along the axis holds the trim's
  height to its end, as the release does. With the pads open the family's `track` took that lag into the trim, KI a
  step: on seed 104 (md5 e5a3230e, hole 1) the hand came down 1.13 mm in 0.35 s, the finger frames from 1.15 mm over
  the top face onto it, and they pressed on it at up to 11 N through the 3 s turn back while hole 0's seated screw's
  preload jumped three times, to 98, 106 and 131 N. With the hold (md5 a5404dd7, the same start) the trim stayed at
  -0.32 mm and the hand 0.50 mm over its target, the frames touched the top half in 2 steps at 0.25 N at most, hole
  0's preload held at 23 N through the turn, and the wrist's peak to the screws' end fell from 17.7 to 10.2 N over 10
  ms (35.0 to 10.2 N raw). On the validation of md5 00def0f9 it held the trim's height in 1 regrasp (seed 4, the hand
  0.56 mm over its target).
- Before each stroke on a free screw, the pads' overlap with its head along its axis is measured from the links'
  collision vertices on the screw's measured pose (`head_cover`). Under PADS_ON_HEAD = 3.4 mm the hand grips the
  screw again first (`regrip`): the family's regrasp at the hand's yaw (open, along the axis, close and squeeze), to
  where the finger frames' ends stand TIPS_OVER_UNDER over the head's underside, as the pinch from above puts them
  (the pads then over 4.3 mm of the 7.02 mm head). 3.4 mm is the pinch with the frames' ends 2.0 mm over the
  underside, which never took the thread in 60 s (above). On seed 109 (md5 af9b73da, hole 1) the pads covered 4.29
  and 4.17 mm of the head along its axis at the first two strokes' starts (4.23 and 4.11 mm in height). In height,
  the rewind between them slid them 0.1 mm up the head, the second stroke 2.25 mm and the rewind after it 1.12 mm, to
  0.74 mm at 283.0 s and 0.70 mm at the third stroke's start (0.74 mm along the axis). The frames then carried the
  pinch, 2.6-8.7 N each against the pads' 0.8-3.8 N, and at the capture, the pads over 0.36 mm, they clamped the
  screw between them (above, the watchdog). The 8 free strokes of that validation's 6 other seeds with a free screw
  began with the pads over 3.82-4.43 mm along the axis, so 3.4 mm fires on none of them. With the regrip (md5
  1540da28, the same start) the hand gripped seed 109's screw again before the third stroke, the pads from 0.74 to
  4.83 mm over the head. That stroke ended free, and the next, begun with the pads over 3.67 mm, slid them to 1.6 mm
  until WATCH_RIGID_N stopped the screw-down (the right frame at 10.6 N). After a new pinch from above the pads had
  slid to 1.77 mm by the next stroke's start, and after that stroke stalled, to 2.09 mm by the one after; the hand
  gripped the screw again before both (the pads then over 4.39 and 4.59 mm), and the last took the thread at 341.5 s,
  in the capture window. The seed passed at 425.2 s, the wrist's peak 14.9 N over 10 ms (26.3 N raw). With
  PADS_ON_HEAD = 1.0 mm (md5 60fc9d5e) the 1.77 mm stroke went on and WATCH_RIGID_SUM stopped it (the links 15.2 N
  together). On the validation of md5 00def0f9 it fired 3 times, on seed 109; every other stroke on a free screw
  began with the pads over 3.67-4.43 mm along the axis, and the seeds where it did not fire ran step for step as on
  md5 af9b73da.

Measured from debug starts on the final pair files. The test harness, not the expert, sets the start: the halves
assembled, the nuts in their pockets, the screws on the table.
- Hole 1: the screw went on its thread as the pads let it go, and was screwed down and seated in 27 s. Wrist peak
  9.4 N.
- Hole 0: the screw was let go leaning 1.4 deg and pinched level across its lean (0.25 deg). It went on its thread
  22 s after the pinch and was seated 78 s after it. Wrist peak 11.5 N. While it turns the engaged screw, the hand
  reads 8-9 N sideways, fixed in the hand's frame. From the same start with the family's tilt and the tilted pinch,
  the screw had not gone on its thread 20 s after the pinch, when the watchdog stopped the hand at joint 7 163 deg
  (7.4 N).
- The screwdriver, with both screws set on their threads and seated by state: both tightened, 36.3 and 29.4 mN m
  held (peaks 100 and 126 mN m).

### Not handled

- Two nuts stacked nearly coaxially (seed 147, a dev seed): nut_1 lying 16-17 deg off flat on nut_2, its lowest point
  3.4 mm over the table, their centres 2.7-3.0 mm apart across it. Re-laid (md5 6e73245a), both of nut_1's pinches
  took nut_2 along at the check (it rose 3.84 and 3.82 mm and moved 0.54 and 0.44 mm across): each was set back down
  and refused (the moves 9.30 and 6.60 s, the wrist's peak 3.75 N over 10 ms, 4.17 N raw), the fallbacks then ran as
  on md5 fe4338cd, and the phase ended False at 148.35 s (the episode at 154.0 s, no arm link touching anything; md5
  bfd2e64b and dc782b78 the same step for step). With md5 fe4338cd over four tries nut_1's eight topples, the push
  that much higher, and four pushes off what it lay on left it on nut_2, nut_2 had no pinch and no push cleared it
  (the pushes dragged the pair 67 mm), and the phase ended False at 139.35 s (1.2 N). Md5 00def0f9 carried nut_1 to
  pocket 0's place four times: it lay 16.7-18.2 deg off flat there three times and 36 deg the fourth, and the phase
  ended False at 128.4 s (8.5 N). Pinched as it lay and let go 4 mm over a free patch of table with no check (a debug
  patch), nut_1 took nut_2 along, the finger frames on both, and the pair landed stacked again four times (nut_1
  16-18 deg off flat, 3.3-3.6 mm up): False at 122.7 s (5.2 N). This is the re-lay's measured limit: with the centres
  that close, every pinch flown on the upper nut took the lower along.
- A nut held up by another alone, off its axis (the centres about 11 mm apart, 12-13 deg off flat, its lowest point
  about 3.4 mm up): not reproducible here. Placed with the lower nut flat and its corner inside the upper nut's bore
  (the centres 10.5-11.7 mm apart, 10-14 deg off flat with the far side the lower, a corner or a flat toward the
  lower nut, the upper's lower face 0.1 mm over the lower's top), all 18 stacks fell to the table within one control
  step (0.05 s) and lay 34-40 deg off flat there: the corner sat 0.9-2.4 mm off the upper nut's axis, inside its 4.05
  mm bore and clear of the bore's wall. With the near side the lower, the upper nut clears the lower one only with
  the corner under it, not in its bore, and those 4 slid down too (32-38 deg). Dropped from 0.5 mm, or placed with
  the lower nut's rim inside the bore (8-15 deg, either side the lower), the stacks slid down too. Whether the re-lay
  takes such a stack is untested.
- Two nuts lying flat by the nut bin's wall, 23 mm apart (a debug start, seed 110): neither has a pinch, and no push
  on either passes the push's checks; nothing is flown, and the phase ends at 0.8 s.
- Nuts landing on their sides close together: the topples, with 13-14 mm of room, leave one standing on a side within
  2 NUT_R of pocket 0's place. Only a nut lying flat is pushed clear of a place, so it blocks the place, and the nut
  carried there leans on it, 12 deg off flat; nothing is left to try, and the phase ends False. No dev or val run has
  a nut still on a place after the pushes, and on the dev seeds the topples with that little room (seeds 143 and 158)
  were followed by nut phases that passed.

### Verdicts

The validation of md5 6e73245a (`--horizon-s 1200`, one process per seed; the expert as it is, md5 dc782b78, differs
from it in docstrings and in two rules of the re-lay, its budget per lie and the re-lay in the try after a push-over,
and md5 bfd2e64b and dc782b78 ran seed 0 step for step as md5 6e73245a did): the wrist's peak (10 ms / raw), the arm
links' largest contact force, the regrips, the screw-downs stopped by the limits on the hand's links, the finger
frames' largest force on a screw in a control step of a hand screw-down, the top half's largest tilt on the bottom
half, and the episode's simulated length. No rule added since md5 00def0f9 (the nuts lying on something and their
re-lay, the spread pushes, the cut on pushes into a bin, the screwdriver's stations, the arm's links over the hole)
fired on these seeds, and each run's actions were md5 00def0f9's and md5 fe4338cd's at every control step (the
per-step digests equal), so the rows hold for all three, and for md5 dc782b78: with no nut lying on something and no
push-over on these seeds, neither of its two rules comes into play.

| seed | verdict | wrist peak | arm links | regrips | links' stops | finger frames | top tilt | length |
|---|---|---|---|---|---|---|---|---|
| 0 | ok | 10.4 / 10.5 N | 0.0 N | 0 | 0 | 0.0 N | 0.07 deg | 376.75 s |
| 1 | ok | 9.6 / 10.0 N | 0.0 N | 0 | 0 | 0.0 N | 0.31 deg | 326.00 s |
| 2 | ok | 10.6 / 10.6 N | 0.0 N | 0 | 0 | 5.9 N | 0.61 deg | 361.40 s |
| 3 | ok | 10.5 / 10.6 N | 0.0 N | 0 | 0 | 5.0 N | 0.28 deg | 349.00 s |
| 4 | ok | 10.3 / 10.4 N | 0.0 N | 0 | 0 | 4.0 N | 0.26 deg | 359.80 s |
| 100 | ok | 10.2 / 10.2 N | 0.0 N | 0 | 0 | 0.0 N | 0.24 deg | 358.55 s |
| 101 | ok | 10.3 / 10.3 N | 0.0 N | 0 | 0 | 0.0 N | 0.07 deg | 331.05 s |
| 102 | ok | 10.4 / 10.4 N | 0.0 N | 0 | 0 | 5.2 N | 0.25 deg | 350.25 s |
| 103 | ok | 11.3 / 11.9 N | 0.0 N | 0 | 0 | 0.0 N | 0.09 deg | 318.30 s |
| 104 | ok | 9.0 / 10.7 N | 0.0 N | 0 | 0 | 5.4 N | 0.32 deg | 350.30 s |
| 105 | ok | 9.8 / 9.8 N | 0.0 N | 0 | 0 | 3.9 N | 0.21 deg | 348.35 s |
| 106 | ok | 8.6 / 8.7 N | 0.0 N | 0 | 0 | 0.0 N | 0.16 deg | 299.70 s |
| 107 | ok | 11.5 / 11.5 N | 0.0 N | 0 | 0 | 0.0 N | 0.07 deg | 343.65 s |
| 108 | ok | 10.1 / 11.4 N | 0.0 N | 0 | 0 | 0.0 N | 0.08 deg | 317.10 s |
| 109 | ok | 14.9 / 26.3 N | 0.0 N | 3 | 1 | 10.6 N | 1.01 deg | 425.20 s |

Seed 109's top half tilted 1.008 deg at 308.03 s, past `top_half_on_bottom_half`'s 1 deg, as the hand opened after
the WATCH_RIGID_N stop at 307.95 s (the finger frames' contacts on the screw summing to 15.04 N at 308.028 s); it
ended at 0.365 deg, and the check reads the end state.

The thread load on hole 0's seated screw jumped on three of the 15 validation seeds with nothing of the robot's or a
held tool's on the block (from 14-23 N, within 0.4 s): 64 and 76 N on seed 2 (351.7 s, the screwdriver over screw 1;
360.7 s, the robot still), 117 N on seed 108 (239.0 s, the second screw being lowered into hole 1), 102-108 N and 85
N on seed 109 (283.2 s, the hand turning the free screw in hole 1 back; 339.7 s, the pads letting it go, the screw
falling 0.28 mm sideways and 1.1 deg over). Traced at 283.2 s (md5 208d5dac, the same run there), hole 0's head rose
0.018 mm against the top half's face and the top half reached 0.19 deg of tilt, its largest to then. No check reads
that load, and every check passed at the end.

The finals of the expert as it is (md5 dc782b78), from reset under the task's 637.8 s horizon, one process per seed,
with the arm probe: seeds 0-2 and the held-out seeds 1000-1029 and 2000-2011. The expert was developed on other
seeds; where a held-out failure led to a fix, the fix was built from its kind of failure, and three fresh seeds were
added after it (the 2000s). 44 of the 45 succeed, no arm link touched anything, and the wrist peaked at 12.7 N over
10 ms (20.9 N raw). On seed 1015 a push-over laid a nut flat on another; md5 dc782b78 re-lays such a nut in the same
try (the second of its two rules), and the episode succeeds (on md5 bfd2e64b it failed, at 164.75 s). Seed 2005 is
the last case under "Not handled", nuts landing on their sides close together: the phase ended False at 119.25 s, the
same on md5 94b5e271 and bfd2e64b. The columns mean what they do in the validation table.

| seed | verdict | wrist peak | arm links | length |
|---|---|---|---|---|
| 0 | ok | 10.4 / 10.5 N | 0.0 N | 376.75 s |
| 1 | ok | 9.6 / 10.0 N | 0.0 N | 326.00 s |
| 2 | ok | 10.6 / 10.6 N | 0.0 N | 361.40 s |
| 1000 | ok | 10.2 / 10.2 N | 0.0 N | 337.70 s |
| 1001 | ok | 9.5 / 20.9 N | 0.0 N | 387.05 s |
| 1002 | ok | 9.8 / 10.2 N | 0.0 N | 326.10 s |
| 1003 | ok | 10.4 / 10.7 N | 0.0 N | 336.10 s |
| 1004 | ok | 9.4 / 9.4 N | 0.0 N | 285.55 s |
| 1005 | ok | 10.3 / 10.3 N | 0.0 N | 314.05 s |
| 1006 | ok | 11.0 / 11.0 N | 0.0 N | 329.85 s |
| 1007 | ok | 9.8 / 10.1 N | 0.0 N | 427.65 s |
| 1008 | ok | 10.2 / 11.2 N | 0.0 N | 330.35 s |
| 1009 | ok | 10.9 / 10.9 N | 0.0 N | 370.10 s |
| 1010 | ok | 10.2 / 10.2 N | 0.0 N | 366.50 s |
| 1011 | ok | 10.3 / 10.4 N | 0.0 N | 342.95 s |
| 1012 | ok | 10.0 / 10.1 N | 0.0 N | 357.85 s |
| 1013 | ok | 11.2 / 11.2 N | 0.0 N | 392.25 s |
| 1014 | ok | 10.8 / 11.1 N | 0.0 N | 321.55 s |
| 1015 | ok | 11.7 / 11.8 N | 0.0 N | 417.30 s |
| 1016 | ok | 11.2 / 14.6 N | 0.0 N | 307.80 s |
| 1017 | ok | 9.6 / 9.7 N | 0.0 N | 314.50 s |
| 1018 | ok | 11.3 / 12.6 N | 0.0 N | 341.00 s |
| 1019 | ok | 10.4 / 10.4 N | 0.0 N | 344.00 s |
| 1020 | ok | 10.7 / 10.7 N | 0.0 N | 318.70 s |
| 1021 | ok | 11.3 / 11.4 N | 0.0 N | 316.05 s |
| 1022 | ok | 11.4 / 11.5 N | 0.0 N | 366.15 s |
| 1023 | ok | 10.3 / 10.4 N | 0.0 N | 323.25 s |
| 1024 | ok | 10.5 / 10.6 N | 0.0 N | 396.40 s |
| 1025 | ok | 10.9 / 10.9 N | 0.0 N | 324.45 s |
| 1026 | ok | 10.4 / 10.5 N | 0.0 N | 323.45 s |
| 1027 | ok | 9.4 / 9.5 N | 0.0 N | 307.85 s |
| 1028 | ok | 11.2 / 11.4 N | 0.0 N | 302.75 s |
| 1029 | ok | 10.6 / 16.3 N | 0.0 N | 363.65 s |
| 2000 | ok | 10.0 / 10.3 N | 0.0 N | 338.65 s |
| 2001 | ok | 9.0 / 9.0 N | 0.0 N | 323.95 s |
| 2002 | ok | 10.4 / 10.6 N | 0.0 N | 336.25 s |
| 2003 | ok | 10.8 / 10.9 N | 0.0 N | 282.60 s |
| 2004 | ok | 9.9 / 10.0 N | 0.0 N | 306.60 s |
| 2005 | **fail** | 1.6 / 3.7 N | 0.0 N | 125.10 s |
| 2006 | ok | 9.1 / 10.2 N | 0.0 N | 326.95 s |
| 2007 | ok | 10.7 / 10.8 N | 0.0 N | 346.75 s |
| 2008 | ok | 9.4 / 10.7 N | 0.0 N | 325.20 s |
| 2009 | ok | 10.6 / 10.6 N | 0.0 N | 307.95 s |
| 2010 | ok | 12.7 / 14.2 N | 0.0 N | 329.30 s |
| 2011 | ok | 9.9 / 10.0 N | 0.0 N | 330.05 s |
