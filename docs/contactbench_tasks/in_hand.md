# In-hand tasks (ContactBench 11 and 12)

Code: `dexsuite/environments/single/contactbench/in_hand.py` (both tasks, auto-registered by
`dexsuite/environments/__init__.py`), experts `scripts/contactbench/experts/in_hand_repose.py`,
`in_hand_grasp_transition.py` and their shared moves `_in_hand.py`, tests `tests/contactbench/test_tasks_in_hand.py`.

ContactBench has no simulation of either task ("relies on controlled sliding and rolling inside the grasp, which
depends on pad friction and compliance that are not calibrated in this simulation"), so there is no ContactBench
expert, start distribution or success threshold to copy. Everything below the spec fields is ours and is stated
here so it can be checked.

## `cb_in_hand_repose` (website 11, paper 11)

- Name grammar: `cb_in_hand_repose-<object>`, `<object>` one of `key1` (Key 1, default), `usb` (kit usb_stick_3),
  `screw` (kit screw, 6.5 revolutions). 3 variants. No invalid combinations.
- NAME "In-hand repose", SKILLS ("In-hand Repositioning",), SUCCESS_CRITERION verbatim from Table C1.
- Desired pose, measured relative to the pads (o = pad centre, a = approach, c = closing axis, b = c x a): the
  object's axis within 10 deg of a in the pads' plane and within 10 deg of that plane, a flat object's faces within
  10 deg of the pads', the leading part past the fingertips:
  - key1: pinched by the bow, the whole blade (from the bow's shoulder) past the fingertips;
  - usb: pinched by the body, the plug and 2.5 mm of the body past the fingertips;
  - screw: pinched by the head, at least half the shank past the fingertips.

## `cb_in_hand_grasp_transition` (website 12, paper 12)

- Name grammar: `cb_in_hand_grasp_transition-<object>`, `<object>` one of `allen` (default), `screwdriver`,
  `wrench`. 3 variants. No invalid combinations.
- NAME "In-hand grasp transition", SKILLS ("In-hand Repositioning",), SUCCESS_CRITERION verbatim.
- Grasp types (GRASP taxonomy, Feix et al., the paper's [39]): start in a palmar pinch (Feix 9), the tool across
  the fingers pinched at the middle of its handle near the pads' tips; goal a parallel extension (Feix 22), the
  tool along the fingers (same angle checks as task 11), the handle's centreline inside the pads' outline
  (66 x 26 mm) over at least 30 mm, the working end past the fingertips (Allen key: the long leg's end at least
  15 mm past). The outline check matters for the L-shaped Allen key: an early expert ended with the pads on its
  short leg and the long leg along the fingers 25-31 mm to the side, which a check along a alone accepted.

## Checks (both tasks)

- `held_throughout`: both pads touch the object (> 1 mN) at every physics step since the reset; gaps up to 0.1 s
  allowed; sticky. A put-down and re-grasp opens the pads and fails it.
- `at_desired_pose` (11) / `desired_grasp_type` (12): the pose above, now.
- `stable_in_hand`: in that pose, no contact with the table, the fences or the floor, and still relative to the
  pads (theta and plane within 1 deg, the grip point within 0.5 mm) for 1 s.
- Stages (progress): turned halfway; at the goal; stable at the goal.

## Start

At the reset's physics step (a hook after the robot's own reset): the arm by IK with the pads' centre 0.22 m above
the table, uniform in the 0.15 m square around (0.45, 0); approach straight down; closing axis yawed +-30 deg; the
object 60-90 deg off the approach in the pads' plane, either way, either face on the left pad; the grip point 18-29
mm (per object) from the pads' centre towards the fingertips and up to 2-3 mm along the object; the fingers closed
with 2 N per pad. The object is a free body held by the pads' contact.

The screw's grip point starts 22.5-25 mm deep (26-29 mm until 2026-12-09). ContactBench has no in-hand simulation,
so this range is ours, and the screw's fence pivot sets it (Experts, screw). Through the turn the face's push slides
the head 2-4 mm towards the fingertips (up to 7.6 mm on one probe). When the head's fingertip-side rim (3.55 mm past
the grip point) nears the pads' end (33.3 mm), the head ends up pinched diagonally, one rim on each pad. It then
tilts out of the pads' plane, turns back when the hand leaves the fence, or drops. The range's limits:

- 26-29 mm passed 55 of 60 unseen seeds (200-259; earlier expert, its tip 1.5 mm under the fence's top). Seed 202
  dropped with the head 30.0 mm out, and seed 246 turned back 10 deg off the goal with the head 31.8 mm out.
- 23.5-26.5 mm (probes, the tip 2.5 mm under the top): seeds 100 and 208 of 8 ended with the head 32.0-32.9 mm out
  and the tilt at 10.9-11.4 deg, past the goal's 10.
- 21-24 mm (19 probes, all passed): on 5 of them the shank ended short of the goal. The goal needs the grip point at
  least 23.25 mm deep (the shank's middle, 11.75 mm past the grip point, past the fingertips at 35 mm). The
  controlled slip that then slid the screw out overshot, to 2.3-12.1 mm past the fingertips. On seed 110 (21.6 mm
  deep at the touch) the fingers touched the fence.
- 22.5-25 mm passed 12 of 12 probes. The head was at most 28.7 mm out (its rim 32.3 mm), there was no controlled
  slip and no hand-fence contact.

## Scene additions: two fences, grooved for the Allen key and the screwdriver

Two fixed boards (10 mm x 40 mm high, x 0.30-0.62 m, mid-planes at y = +-0.16 m, friction 1.0 like the table) stand
either side of the start square. In the Allen key's and the screwdriver's scenes a 4 mm board stands 6 mm in front of
each face, making a 6 mm groove (their far ends are 5 mm thick). ContactBench names no fixture for these tasks; the
brief allows pushing against the table or a fixture. The pad model is the base's, unchanged (pad mu 1.4, 10 ms pad
time constant, no-slip pass 40 iterations, torsional friction `PAD_TORSION_MU` = 5 mm per pad, `_base.PadTorsion`).
Measured on the base as of 2026-12-09 10:54, an external torque on the object ramped at 5 mN m/s, 0.6 N per pad, the
grip being the torque at which the object has turned 10 deg (or 1 deg) over the pad force:

| measured                                     | key1 | usb  | allen | screwdriver | wrench |
|----------------------------------------------|------|------|-------|-------------|--------|
| torsional grip / pad force (mm), 10 deg      | 22.8 | 30.6 | 38.6  | 37.7        | 38.3   |
| same, 1 deg                                  | 22.0 | 14.9 | 29.0  | 30.6        | 36.6   |
| before the torsion (10 ms pads, 1 deg)       | (pads unequal) | 14.9 | 24.0 | - | 27.3 |
| lever, pinch to far end (mm)                 | 38   | 31   | 34    | 92          | 77     |

The key at 0.3 and 1.2 N per pad: 21.4 and 19.1 mm. The screw's round head, which each pad touches at two points:
19.7, 15.3, 13.5 and 9.8 mm at 0.05, 0.1, 0.2 and 0.6 N per pad. So gravity turns none of them: the screw (1.59 g,
its centre of mass 5.4 mm from the pinch) has at most 0.09 mN m about the pinch, which the torsion holds above 8.4 mN
per pad, and its weight needs about 9 mN per pad to hold.

A pressed end slides on the table at 0.2-0.36 of the press; the pinch holds about 1.7 times the pad force along
the object. A table push turns the object in the pinch only if it leans past vertical away from its side of the
approach; for the three short objects that needed 100-115 deg of hand tilt for a start 90 deg off, against the 78
deg the table pivot uses (with the table alone, 20 ms pads: key 2/3, stick 1/3, Allen key 0/3). A fence's vertical
face pushes at right angles to an object hanging from the pinch.

A single push (face or table) leaves the pads' contact free to pivot about its far end, so the slipping pinch also
carries the object sideways. Measured: key and stick 1-3 mm; screwdriver on the table 9.5 mm, then it lost a pad (1
of 3 seeds, 10 ms pads); Allen key on a face 25-31 mm, its long leg leaving the pads for its short leg (4 of 4
seeds, 20 ms pads). In the groove the two walls hold the end and the pads slip round the pinch: the Allen key's leg
moved at most 7 mm sideways (5 seeds) and stayed between the pads. With the torsion on, the wrench ends 16-19 mm
across the pads, on the table or on a face. The plain fences hold it too: its jaw, 16 mm across, goes astride a
fence's 10 mm top (below, "The wrench with the pads' torsion").

## Experts

All use `_in_hand.make_in_hand_env` (`make_env` with the arm IK's posture cost 0.1 on joints 1-6 and 0 on joint
7, as the tool experts): with joint 7 held, the 28 deg yaw and 76 deg lean of the key's fence pivot swung joints
1/2/3 by +85/-81/-104 deg and the key slid 1 mm along the pads; with joint 7 free, joint 7 takes the yaw (-22 to
-103 deg) and joints 1-3 move less than 50 deg.

- key1, usb: fence pivot (yaw so the far end points at the near fence's face, lean to 8 deg off vertical, set the
  end on the face 7 mm under the top, turn the hand back to upright about the pinch while the face holds the end,
  walk the pinch round the end to vertical), then squeeze 3 N, lift 30 mm, upright. Through the turn, an
  admittance along the face's normal keeps 0.4 N on the face. It presses harder (3 % a step, up to 2 N) while the
  object has turned more than 2 deg from its lean back against the hand, the face turning it faster than the hand
  does. Until 2026-12-09, `fence_pivot`'s docstring said it pressed harder while the object turned with the hand,
  which the code never did, on either side. key1 and usb were tuned and run with the code's rule and keep it; the
  screw uses the docstring's rule (below).
- allen, screwdriver: slot pivot (yaw, hang the tool straight down, lower its far end 10 mm into the groove, turn
  hand and tool together until the end bears on both walls (0.3 N on the wrist), turn the hand about the pinch at
  0.4 N per pad until the tool is along the fingers, squeeze 3 N, turn hand and tool back to vertical about the
  end), then lift 30 mm, upright. Then a controlled slip if the tool's end is not yet `Held.clear` + 1 mm past the
  fingertips: the grip goes down from the pads' measured force towards 3 mN per pad over 1.5 s (up again while a pad
  reads under 2 mN), the tool slides out under its own weight and the pads squeeze 3 N again. Only the Allen key's
  seed 2 needs it, its end 14.7 mm out after the upright against the goal's 15 mm (after the slot pivot the end is
  3.6-4.6 mm short of the grip's start depth, and seed 2 starts least deep, 19.3 mm): it slides at about 16 mN per
  pad (the key weighs 1.93 g) and stops 16.8 mm out. Without it the key crept out at 3 N and passed at 53.6 s of 60.
- screw: fence pivot as key1 and usb, with these changes:
  - its tip goes on the face 2.5 mm under the top (2.2-2.4 mm measured);
  - 0.4 N per pad and 0.3 N on the face;
  - the face presses harder while the screw turns with the hand (`press_with_hand`, the rule the docstring
    described);
  - the hand steers the screw's axis back into the pads' plane (`steer` 0.05, since 2026-12-09 evening). Every
    step of the turn and the walk it moves along the closing axis by 0.05 of the tip's offset out of the plane
    (signed), at most 0.05 mm a step and 4 mm in all. The face holds the tip, so the move turns the axis about the
    tip;
  - after the upright, a controlled slip (`draw_out`, as for the Allen key) if the shank's middle is not yet past
    the fingertips. None of the probes at a 22.5-25 mm start needed it (12 in Start, 15 with the steer below).

  Its shank reaches only 4-7 mm past the pads' outline. The shank's collision pieces are slabs 0.5-1.3 mm long at
  the thread's radius (4.9 mm) round most of the circumference, with the thread's groove (3.7-4.5 mm) on one side,
  the groove turning with the thread. Over its last 2.5 mm the shank tapers from 4.8 to 3.5 mm.

  The earlier setting: the tip 1.5 mm under the top, the code's push rule, a start 26-29 mm deep. On seeds 200-259
  (Main's run) it passed 55 of 60. Replaying the five failures reproduced their verdicts and showed three causes:
  - seeds 206 and 224, starts 84-87 deg off: within 1 s of the touch, the shank's tapered end rode up to the top
    edge, and over the next 5-7 s onto the fence's top (up to 0.7 mm above it and 1.9 mm past the face). The screw
    turned with the hand, and the pivot ran out its 25 s with theta at -26 and -15 deg.
  - seeds 202 and 246: the head slid to the pads' end (Start).
  - seed 256: the code's rule pressed harder while the screw turned past the hand. The face turned the screw 63
    deg in 4 s, the hand 48 deg, and the screw ended 11 deg past vertical. The squeeze and the shift off the fence
    then knocked it to theta -18 deg (5.3 N).

  With the tip 2.5 mm under the top the end stays under the edge. In probes at 2.5 mm (a start 23.5-26.5 mm deep and
  a 4 mm release off the face after the pivot):
  - with the code's rule, the face turned the screw past vertical on seeds 224 and 246 (to 28 and 30 deg). Seed 246
    failed, 4.45 N raw.
  - with `press_with_hand`, no probe went more than 1 deg past vertical (6 seeds here, and the 12 at 22.5-25 mm in
    Start).

  The tilt, and why the steer: without it, seeds 101, 277, 287 and 299 failed in the 123-seed run (seeds 0-2,
  100-119 and 200-299; that run's numbers are under Results).
  - Mechanism: early in the turn, the head goes from two contacts per pad to one rim per pad. In every probe
    checked (15, all four start classes), the left pad keeps the rim nearer the fingertips. The pinch slips in
    steps (the grip point 0.5-0.9 mm across the pads at each), and each step tilted the screw 1-2.5 deg further out
    of the pads' plane, to 3.7-9.4 deg by the end of the turn (11 probes, all four start classes). Between the
    steps the pads' friction holds the tilt: a 1.2 N squeeze with the hand off the face did not reduce it (3.0-3.8
    deg before, the same or up to 1.8 deg more after).
  - How the four failed: on 101, 277 and 287, the wedged head left both pads within one control step, late in the
    turn or in the walk (theta -11 to -3 deg), and the screw fell. On 299, the screw slipped 5 mm towards the
    fingertips and turned 20 deg with the hand. It then turned back 13.5 deg once the hand was off the fence.
  - Pattern: all four have theta < 0 and flip 0, 36 of the 123 starts. That class passed 32 of 36; the other
    three passed 87 of 87.
  - With the steer, on the four and on the 11 seeds the earlier settings were tuned on (202, 206, 208, 222, 224,
    235, 246, 256, 257, 273, 293): 15 of 15. The tilt stayed under 2.8 deg through the pivot (1.1-2.8 deg at
    most, sampled every 5 steps), and the hand moved 0.1-1.8 mm along the closing axis, the same way on every
    seed. Peaks 0.72-1.53 N, except seed 257 at 6.93 / 7.33 N: in the 3 N squeeze after the walk, the shank (its tip
    by then 6.3 mm under the top) wedged between the face and the top edge, and the screw ended at theta -6 deg.
  - Recovering instead of steering: stop the turn when the tilt passes 3 deg, move the pinch
    along the closing axis until it is under 1 deg, then go on. With the grip down to 0.08 N per pad in the pause,
    the pads lost all force, the screw slid 3.6 mm deeper and later 12.6 mm across the pads, and seed 101 dropped.
    With the grip kept at 0.4 N and 0.6 N on the face, seeds 101, 277 and 287 passed with one pause each (299 not
    probed). The steer needs no pause and was kept. Starting the failing class's pivot from a passing class's
    state has no move to do it: in the pads' frame the class is the sign of theta and the screw's roll about its
    axis, which a parallel jaw cannot change without a re-grasp (yawing the hand 180 deg to use the other fence
    changes neither).

  Tried and not kept: each candidate passed some of these seeds but dropped others it had not dropped before. On
  12 seeds (10 that failed under one of the settings, plus 208 and 224), the 2.5 mm expert passed 8, the tip 3.0
  mm under the top 8, a 0.25 N grip 8, and the pause below 10. Probes of the four failures, with the same pivot
  otherwise:
  - the tip 3.0 mm under the top, its contact on the first full thread instead of the taper: passed the four, but
    dropped 4 of the other 32 in that class, all of which pass at 2.5 mm;
  - 2.75 mm: 3 of the 4;
  - 3.5 mm: 2 of the 4, the head sliding up to 30 mm out;
  - pausing the turn when the tilt passes 3 deg (at most three times), the hand 1.5 mm off the face and back, with
    a 1.2 N squeeze in the pause: the four, but 2 drops in 36 others. Without the back-off: 3 of the 4. Without
    the squeeze: the four (not screened further);
  - a 0.6 N grip: 1 of the 4;
  - an 8 deg/s turn: 2 of the 4;
  - the push capped at 0.8 N: 0 of the 4 (the push never reached 0.8 N).

  Earlier probes (start 26-29 mm, the code's rule):
  - at 3 mm, the top edge caught the thread and pushed the screw up 0.44-0.49 N, against 0.21-0.23 N off the face.
    The head slid to the pads' end and both pads let go (seeds 100, 101 and 104 of 100-109).
  - at 4.5 and 5.5 mm, the tip slid 2-3 mm down the face and the tilt reached 11.8 deg.
  - at 7 mm, the fence caught the fingers as the hand drew back (6.8 N).

  Its gravity pivot (the grip lowered until the screw turned) no longer turns it with the pads' torsion on; the
  function is removed.
- wrench: the same slot pivot, its jaw astride a plain fence's 10 mm top (the jaw's opening is 16 mm across, its
  faces 10-15 deg off the handle), the tines' ends 13 mm under the top; the load up to 30 deg, the turn up to 60
  deg past upright (a jaw that climbs the fence leaves the wrench up to 55 deg from vertical). The jaw turns up to
  31 deg further with the hand before it jams (37-41 deg from vertical; seed 6's at 18 deg), and the hand follows
  the pinch meanwhile: each step it moves by 0.2 times the grip point's offset in the pads from where the turn
  began, 40 mm in all, until the wrench, past 8 deg, turns less than a sixth of the hand's turn (1 deg in 0.5 s).
  From then on the hand holds its offset, so the pads slip round the pinch and brake the wrench. Then squeeze,
  lift, upright (below, "The wrench with the pads' torsion" and "The slot turn's drift").
- All closed-loop on the measured object pose, pad forces and wrist force; normal action interface via
  `make_env` and the Pilot; nothing sets scene state.

## Results

Every variant, one process per seed (`python scripts/contactbench/experts/<task>.py <object> --seed N --episodes 1`),
on the final base (2026-12-09 10:54: 10 ms pads with the pads' torsion; joint 7 free) and the final experts: the
screw with its steer (2026-12-09 21:11), the wrench with its hold and the 60 deg turn (23:18). The other four experts
have not changed since their runs (the screw's and the wrench's changes are options only they set): run again on
2026-12-10, seeds 0-2 and 200-204 of each (in the arm probe, below) and the Allen key's seed 3 repeat the kept
verdicts exactly. Seeds 0-999 only. Each row: passed; the highest peak of the gripper's net contact force averaged
over 10 ms (`peak_wrist_force_N`) / the highest raw per-step peak (`peak_wrist_force_raw_N`), N, with their seeds;
the episode time of the passes (control steps at 20 Hz), s, of the 60 s horizon.

| variant | seeds | passed | highest peak_wrist_force_N / peak_wrist_force_raw_N | episode time of the passes, s |
|---|---|---|---|---|
| `cb_in_hand_repose-key1` | 0-2 | 3 of 3 | 1.29 (seed 0) / 1.29 (seed 0) | 16.8-19.6 (median 18.6) |
| `cb_in_hand_repose-key1` | 200-229 | 30 of 30 | 1.61 (seed 210) / 1.67 (seed 210) | 16.1-20.8 (median 19.0) |
| `cb_in_hand_repose-key1` | 300-329 | 30 of 30 | 1.77 (seed 312) / 1.97 (seed 312) | 16.5-21.9 (median 18.9) |
| `cb_in_hand_repose-usb` | 0-2 | 3 of 3 | 1.70 (seed 2) / 1.72 (seed 0) | 17.7-20.6 (median 19.9) |
| `cb_in_hand_repose-usb` | 200-229 | 30 of 30 | 2.12 (seed 204) / 2.24 (seed 204) | 17.1-22.1 (median 20.2) |
| `cb_in_hand_repose-usb` | 300-329 | 30 of 30 | 2.03 (seed 313) / 2.04 (seed 313) | 17.4-23.4 (median 20.2) |
| `cb_in_hand_repose-screw` | 0-2 | 3 of 3 | 0.95 (seed 0) / 0.95 (seed 0) | 16.2-20.2 (median 18.1) |
| `cb_in_hand_repose-screw` | 100-119 | 20 of 20 | 2.40 (seed 100) / 3.93 (seed 100) | 15.8-21.6 (median 18.4) |
| `cb_in_hand_repose-screw` | 200-299 | 100 of 100 | 6.93 (seed 257) / 7.33 (seed 257) | 16.1-21.4 (median 18.8) |
| `cb_in_hand_repose-screw` | 300-399 | 100 of 100 | 2.29 (seed 399) / 2.30 (seed 399) | 16.6-21.8 (median 18.9) |
| `cb_in_hand_grasp_transition-allen` | 0-6 | 7 of 7 | 2.93 (seed 2) / 3.16 (seed 2) | 24.4-28.9 (median 27.1) |
| `cb_in_hand_grasp_transition-allen` | 200-229 | 30 of 30 | 3.35 (seed 211) / 3.63 (seed 204) | 23.8-30.1 (median 26.8) |
| `cb_in_hand_grasp_transition-allen` | 300-329 | 30 of 30 | 3.38 (seed 324) / 3.77 (seed 324) | 23.9-32.5 (median 26.6) |
| `cb_in_hand_grasp_transition-screwdriver` | 0-2 | 3 of 3 | 1.55 (seed 2) / 1.79 (seed 0) | 20.8-23.2 (median 22.4) |
| `cb_in_hand_grasp_transition-screwdriver` | 200-229 | 30 of 30 | 1.81 (seed 219) / 1.82 (seed 219) | 19.9-24.8 (median 23.1) |
| `cb_in_hand_grasp_transition-screwdriver` | 300-329 | 30 of 30 | 1.75 (seed 314) / 1.81 (seed 310) | 20.3-25.5 (median 22.6) |
| `cb_in_hand_grasp_transition-wrench` | 0-6 | 7 of 7 | 2.03 (seed 2) / 2.06 (seed 2) | 24.2-27.6 (median 26.1) |
| `cb_in_hand_grasp_transition-wrench` | 200-229 | 30 of 30 | 3.01 (seed 216) / 3.07 (seed 216) | 23.2-29.1 (median 25.9) |
| `cb_in_hand_grasp_transition-wrench` | 300-329 | 30 of 30 | 2.79 (seed 320) / 2.82 (seed 320) | 23.2-29.6 (median 25.8) |

Seeds 0-2 (each cell: success, the two peaks, the episode time):

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `cb_in_hand_repose-key1` | yes, 1.29 / 1.29, 19.60 s | yes, 1.18 / 1.22, 16.80 s | yes, 1.28 / 1.28, 18.60 s |
| `cb_in_hand_repose-usb` | yes, 1.63 / 1.72, 20.60 s | yes, 1.59 / 1.60, 17.70 s | yes, 1.70 / 1.71, 19.85 s |
| `cb_in_hand_repose-screw` | yes, 0.95 / 0.95, 20.25 s | yes, 0.68 / 0.68, 16.25 s | yes, 0.65 / 0.68, 18.15 s |
| `cb_in_hand_grasp_transition-allen` | yes, 2.41 / 2.42, 27.75 s | yes, 2.26 / 2.36, 24.40 s | yes, 2.93 / 3.16, 28.90 s |
| `cb_in_hand_grasp_transition-screwdriver` | yes, 1.46 / 1.79, 23.20 s | yes, 1.39 / 1.43, 20.75 s | yes, 1.55 / 1.56, 22.45 s |
| `cb_in_hand_grasp_transition-wrench` | yes, 1.18 / 1.26, 27.25 s | yes, 1.42 / 1.42, 24.65 s | yes, 2.03 / 2.06, 26.65 s |

546 of 546; every pass ends by 32.5 s of 60 (the slowest, allen seed 315). The highest peaks: 6.93 N (screw seed 257)
and 7.33 N raw (screw seed 257), against the 40 N limit.

The 40 N check counts only the gripper's net contact force. The arm's links (link0-link7 and the attachment) were
checked with a read-only probe (at every 2 ms physics step, each link's net contact force, raw and over
10 ms, with the touching body when over 5 N; a probed run's verdict is the unprobed run's, and the probed runs here
repeat the kept verdicts):

| variant | probed seeds | largest arm-link force, raw / 10 ms mean (N) | link, partner |
|---|---|---|---|
| `cb_in_hand_repose-key1` | 0-2, 200-204 (8) | 0.00 / 0.00 | no contact |
| `cb_in_hand_repose-usb` | 0-2, 200-204 (8) | 0.00 / 0.00 | no contact |
| `cb_in_hand_repose-screw` | 215, 218, 221-299 (81) | 0.00 / 0.00 | no contact |
| `cb_in_hand_grasp_transition-allen` | 0-2, 200-204 (8) | 0.00 / 0.00 | no contact |
| `cb_in_hand_grasp_transition-screwdriver` | 0-2, 200-204 (8) | 0.00 / 0.00 | no contact |
| `cb_in_hand_grasp_transition-wrench` | 0-2, 200-204 (8) | 0.00 / 0.00 | no contact |

Earlier versions on the same base: before its steer the screw failed 4 of 123 (seeds 0-2, 100-119 and 200-299): 101,
277 and 287 lost the screw (`held_throughout`) and 299 ended off its pose (`at_desired_pose`), each the full 1200
steps. The wrench with the follow capped at 20 mm failed 4 of 49 (0-6, 200-229, 300-311: 215, 223, 302 and 307,
`desired_grasp_type`); with the hold and the turn's limit at 40 deg, 1 of 52 (0-6, 200-229, 300-314: 219, 15.4 deg
off). With the 60 deg limit 26 of those 52 end differently: 219 passes, and the other 25, whose turn the 40 deg limit
had ended before the wrench was along the pads (1.3-6.6 deg off on the probed seeds), pass 0-22 steps later ("The
slot turn's drift").

Tests: `tests/contactbench/test_tasks_in_hand.py`, 26 fast and 22 slow (every variant's expert among them): 48 passed
(2026-12-09 21:13-21:40, with the screw's steer); after the slot pivot's change the three grasp-transition experts
again (3 passed, 22:50-23:11), and after the wrench's 60 deg turn its expert (1 passed, 23:49-23:56).

An early table-pivot draft (replaced) peaked at 2859 N on key1 (raw metric). It leaned hand and key rigidly by 74
deg in the air, dropped at 40 mm/s to 4 mm above the table, then came down slowly until the wrist felt the table.
The key arrived turned 77 deg in the pads (theta -84 to -162 deg), so its end was not below the pads, and the turn
about the pinch drove the hand into the table: 0.03 N 24 deg into the turn, 1429 N within the next 6 deg, where it
aborted. That was a stiff arm pressing over several steps, not a one-step spike. The slip does not reproduce in
the current base. Replaying the draft's lean, drop and slow approach on the same seeds (joint 7 held, as then, or
free; 10 ms pads, and 20 ms in a probe) keeps theta within 0.2 deg, with touch peaks of 0.75-10.4 N raw. With
joint 7 held, the lean swings joints 1/2/3 by +60/-78/-104 deg over 3 s. The base and this task have changed since
the draft, so what turned the key then is not known. The experts now stop 8 mm above the table and close the last
distance at 5 mm/s until the wrist reads 0.15 N, come down to a fence from 15 mm above its top, and stop a turn
above 15 N on the wrist.

## The wrench with the pads' torsion

With the torsion off the table pivot passed (3 of 3 seeds before the torsion; seed 0 at 18.45 s in a diagnostic
run with the torsion switched off). With it on, the turn needs 28 mN m from the table instead of 17 (same
diagnosis), the wrench still ends along the fingers (theta within 1 deg, its jaw past the
fingertips), but its grip point ends 16.7-18 mm across the pads (b), past their 13 mm half-width, so its handle's
centreline is outside the pads' outline, the overlap is 0 and `desired_grasp_type` fails.

Where the 17 mm comes from (seed 0, the pads' centre of pressure and the grip point traced every 10 steps): the
handle starts across the pads 25 mm from their centre, towards the fingertips. In the walk the pads slip round it
while the table's press slides it about 9 mm along itself. In the turn the hand turns about the pinch, the wrench
pivots on its jaw with the hand (2.5 deg here; 7-16 deg with other turn centres), and the pads' contact turns about
its centre of pressure near the fingertips (25-28 mm from the pads' centre), so the line through the jaw ends to
the side of the pads' midline by about the jaw-to-pinch distance (64-77 mm) times the sine of that pivot, plus what
the press's offset adds. The torsion raises the push the turn needs, and with it the pivot and the slip.

Tried, seeds 0-2 unless noted, the grip point's final distance across the pads in mm:

| variant                                                             | across (mm)            |
|---------------------------------------------------------------------|------------------------|
| table pivot as is                                                   | 16.7-18.0              |
| turn about the centreline's crossing with the pads' midline, fixed  | 16.2-17.5              |
| the same, re-measured every step down to 15 or 25 deg               | 15.9-17.8, or stalled  |
| the press's travel capped at 3-4 mm in the turn, or walk and turn   | 14.9-17.5, or stalled  |
| press 0.45 N (seeds 0, 1)                                           | walk stalled; 15.4     |
| hand following the grip point's drift                               | walk stalled (3 of 3)  |
| lean 94 deg, no walk (seed 1, the press's travel capped at 3 mm)    | 16.2                   |
| lean 103-110 deg (seeds 0, 2): the descent never felt the table, then the hand jammed, 184-296 N (380-723 N raw) | rejected |
| fence pivot (also the face's admittance capped at 3 or 6 mm)        | 18.2-19.5              |
| fence pivot, 0.3 N per pad                                          | 18.7-20.1              |
| slot pivot in a 30.5 or 31.5 mm groove (probe-only scene)           | about 20, seed 1 dropped |
| deepen first: the wrench, still across the pads, on two supports (the handle's end on a fence top, the jaw on the table), the hand pressed down until the handle's centreline was 11 or 8 mm from the pads' centre (22-24 before), then the table pivot | seed 2: 9.7 / 5.0, but the jaw's neck 1-3 mm inside the fingertips; seed 1: 16.9 / 16.9; seed 0: the walk slid it 30 mm along itself |
| slot pivot, the jaw astride a plain fence's top, the tines' ends 10 or 13 mm down | 12.9-14.5 (5 of 6), the sixth lost both pads |
| the same, the hand following the pinch's slip, at most 20 mm (the expert) | within 6.5: 9 of 9 pass (seeds 0-5 at 13 mm, 0-2 at 10 mm) |
| the same, at most 40 mm | seed 1 turned on with the hand to 51 deg and ended 12.6 deg off: fails; seeds 0, 2 pass |
| the same, 20 mm, the load on to 1 N on the wrist (seeds 0, 1, 2, 4) | 4 of 4 pass; the jaw still turned 1-20 deg further in the turn |

No single push keeps the wrench inside the outline. A two-sided hold does, as the groove does for the Allen key and
the screwdriver: the jaw's opening, 16 mm across, goes over the 10 mm fence's top, and the jaw holds once it jams,
37-41 deg from vertical (its faces are 10-15 deg off the handle). Until then the wrench turns with the hand about
its jaw, which alone carried the pinch 12.9-14.5 mm across, so the hand follows the pinch (next section). The fences
are the same plain boards; nothing in the scene was changed for the wrench.

## The slot turn's drift

With the follow capped at 20 mm the expert failed 4 of 42 seeds: 215 and 223 of 200-229, 302 and 307 of 300-311,
each `desired_grasp_type` (215: the grip point 15.1 mm from the pads' centre line at the end, overlap 0; 223: 13.4
mm, overlap 22 mm). A probe that only reads state split the grip point's drift in the pads, every 5 steps
of the turn, into the object's own motion in the world, the hand's tracking error, the follow's offset and the
hand's orientation error, and logged the wrist and the wrench's angle on every step of the load:

- The pads go where they are told: the hand tracks its command to 1.2-1.5 mm and its orientation to 1.2 deg.
- The drift is the wrench's own turn. The load stops at the first 0.3 N on the wrist. On 215 and 223 that came at 9
  and 11 deg: the jaw rubbing on the fence's side (0.13-0.75 N from 7-9 deg on, the wrench still turning with the
  hand to within 0.7 deg), not the jam. In the turn the wrench then went on turning with the hand about its jaw to
  the jam (215: from 9 to 37 deg from vertical; 223: from 11 to 38), which carried the grip point 31-34 mm, against
  the follow's 20 mm. The other 11-14 mm was the handle sliding under pads that were where the hand put them.
- So the pinch's 12-15 mm across the pads is the command not matching the wrench's motion (the turn's centre fixed
  where the pinch began, the wrench free to turn about its jaw until it jams), not slip at mu 1.4: in the turn the
  pads slip round the pinch by design, and a contact that already slips gives no further hold against sliding.

Following further keeps the pinch centred but has a cost. Each step the follow moves the pads towards where the
handle went, and the pads drag the handle with them wherever the jaw lets it turn. Past the jam that pull turned
the wrench on, its jaw climbing the fence (the jaw's tip up to 6 mm), so the turn ran out at its limit (then 40
deg past upright) before the handle was along the pads. So the hand now follows until the wrench stops turning,
then holds, and the turn may go 60 deg past upright for a wrench whose jaw climbed before it stopped. Probes
on the seeds noted:

| variant | result |
|---|---|
| the follow at most 20 mm (the expert before) | 215, 223, 302, 307 fail; 0-6 pass |
| at most 30 mm (0-6, 215, 223) | 215 and 223 pass (the pinch 4.3 and 2.5 mm across); seed 1 turned on to 51 deg and ended 11.7 deg off: fails; seeds 2 and 4 stopped by the turn's limit 7.2 and 3.4 deg off |
| following the handle's centreline, the grip point back to the pads' centre line, at most 40 mm (0-6, 215, 223) | 1, 3, 4 and 5 turned on to 53-60 deg and ended 14.6-20.3 deg off: fail |
| the load on until the wrist feels 0.3 N on 3 steps running (1, 215, 223) | pass; 215 and 223 8.5-8.9 mm from the centre line |
| the load on until the wrench slips 1.5 deg in the firm pads, 27-33 deg (0-6, 215, 223, 302) | the pinch within 1.6 mm; 9 pass; the loaded jaw climbed on seeds 2, 3 and 302 (to 44-51 deg), seed 3 ending its turn 12 deg off (stopped there) |
| the follow at most 40 mm, held once the wrench, past 8 deg, turns less than 1 deg in 0.5 s | 8 of 8 (1-4, 215, 223, 302, 307), the pinch at most 7 mm across; the expert's own runs of 215, 223 and 302 repeat the probes exactly. In the expert's runs of 0-6, 200-229 and 300-314 with it, 219 failed: the follow turned the wrench on, its jaw climbing the fence, to 54 deg before it held, and the turn ran out at its limit 15.4 deg off |
| the same, the follow also stopped once the jaw's tip has risen 2 mm (219) | stopped at 28 deg, then the pinch slid 15.5 mm across, overlap 0: fails |
| the hold, the turn's limit 60 deg past upright (the expert; 2, 219, 307) | 3 of 3, ending within 0.2 deg (219: 0.13 deg off, the pinch 4.4 mm across) |

With the hold, the jaw still climbed on three of the seeds, the pads braking it: seeds 2 and 307 turned 5-6 deg on
past the jam (to 45-46 deg from vertical), the pinch 6.3 and 7 mm across, and with the 40 deg limit ended 5.1 and
5.9 deg off; 219's had turned on to 54 deg when the hold began. With the 60 deg limit the three end within 0.2 deg.
The validation runs are in Results.

## Differences from ContactBench

- No ContactBench simulation, expert or thresholds exist for these tasks; the desired poses, grasp types,
  tolerances (10 deg, 1 s still) and starts are ours (above).
- Two fences added to the scene, grooved for the Allen key and the screwdriver; the wrench's jaw goes astride a
  plain fence's top (above).
- USB is one stick (usb_stick_3) for the website's single "USB" token; the spec lists four sticks.
