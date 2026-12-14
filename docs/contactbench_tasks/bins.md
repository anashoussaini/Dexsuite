# Bins: parts in and out of the kit's storage bins

Module `dexsuite/environments/single/contactbench/bins.py`; experts `scripts/contactbench/experts/<task>.py` with
the shared helpers in `scripts/contactbench/experts/_bins.py`; tests `tests/contactbench/test_tasks_bins.py`.

| website | paper | env | variants |
|---|---|---|---|
| 02 | 2 | `cb_retrieve_single_utensil_from_bin` | 28 |
| 03 | 3 | `cb_retrieve_single_fastener_from_bin` | 14 |
| 07 | 7 | `cb_collect_utensils` | 10 |
| 08 | 8 | `cb_collect_fasteners` | 16 |
| 10 | 10 | `cb_place_utensil_into_bin` | 12 |
| C04 | C2.4 | `cb_sort_utensils` | 1 |
| C05 | C2.5 | `cb_sort_fasteners` | 1 |

## Shared by the family

**Objects.** The kit's free parts (`chopstick` `fork` `knife` `spoon`; the screws `l6p5` `l7p5`, the bolts `l7`
`l8` `l9` `llong` and the `nut`) collide as the kit's convex pieces of their meshes, with the kit's masses. The bins
(`utensil_bin_horizontal` 220 x 57 x 41.5 mm, `utensil_bin_vertical` 45 x 65 x 92 mm, `fastener_bin`
56.5 x 40.7 x 46 mm) are fixtures on the table, as in ContactBench (Velcro in the paper). Each floor piece standing
on the table reaches 10 mm down into it (`FLOOR_DEPTH`, `DeepFloorBin`), so that a part landing hard on a floor is
pushed back up out of it, not on through it into the table; above the table the bins are the kit's. Their inner
footprints are measured on the kit's CAD at build time, the way ContactBench measures them (rim = mesh top; floor
and inner half-widths by ray casts, linear in height between 3 mm over the base and 1 mm under the rim).

**Nut on nut.** Dropped flat onto another nut at rising speeds, a nut takes a lasting flip from 1.25 m/s, at 2 ms and
at 1 ms alike and with the kit's floors and the deep floors alike. The fastest nut-on-nut impact logged in 17 C05
runs on development seeds is 0.935 m/s (a falling nut meeting one on the rebound), a 1.34x margin. A smaller time
step does not move it: how deep a landing goes is set by the contact's time constant (4 ms; about 0.37 v tau) and by
the nut's thin ring-segment hulls, not by the step, so it is accepted as a property of the simulator and not tuned.

**Start states** are made by physics before the episode and drawn from `self._rng`, never placed for a grasp:

- a bin is filled one part at a time, in a random order, each released clear of what is already there, then the
  scene runs until nothing moves (ContactBench's `fill` for task 2). Vertical bins use ContactBench's drop plan
  (head up, leaning away from the robot); the horizontal bin lowers each utensil lying along it (turned up to
  4 deg); the fastener bin drops each part in a uniformly random orientation. A part that does not end up in the
  bin is put in again, up to three times, as in ContactBench; one still outside after that would be taken out of
  the scene and listed in `fill_report` (`left_out`). None of the finals' starts leaves a part out;
- scattered starts lay each part at rest on the table at a random place and yaw, its footprint 12 mm clear of the
  others and 40 mm clear of the bin;
- bins sit where ContactBench puts its bins relative to the robot (0.50 m in front of the base for the horizontal
  bin, 0.53 m for the vertical one), sampled in the paper's 0.15 x 0.15 m square and turned up to +-15 deg;
- the parts settle slowly. While a bin is filled or a pile is made, and while it settles afterwards, no point of a
  part moves faster than 0.1 m/s, and the next part goes in once the last one has landed. Once the scene has settled
  (no part faster than 1 mm/s or turning faster than 0.5 deg/s, watched for up to 4 s), any part in a contact that
  carries more than the weight of all the parts in the fill is taken out, put in again, and left to settle. This
  repeats for up to three rounds. A part that this settle lets out of the bin is put in again too, while one of its
  three tries is left; ContactBench takes such a part out of the scene. Of the 609 starts of the finals that fill a
  bin (C01's among them), that happened in one fill, the twelve mixed utensils of seed 0, which four variants
  share: a chopstick that was in the bin after the drops lay outside it once the fill had settled, and went in
  again. `fill_report` lists the parts put in again (`redropped`, `unwedged`) and any still wedged (`wedged`). The
  check is needed because the base's no-slip pass, kept on for the grasps, holds a wedged part in place. Measured on
  seed 0 with the kit's floors, before the bins' floors were made deep: the forces are read 1 s after reset, then
  the highest part is pulled straight up at 5 cm/s for 0.4 s. A free part moves about 12 mm that way.

  | fill | contact forces, all parts | largest pair | pulled part moved | others moved |
  |---|---|---|---|---|
  | fastener bin (9 parts, 0.15 N), dropped freely | 2.1 N | - | - | 1.6 mm |
  | fastener bin, slow settle | 2.4 N | - | - | 0.9 mm |
  | fastener bin, slow settle and the check (6 parts put in again) | 1.1 N | 0.26 N | 12.2 mm | 1.9 mm |
  | mixed utensil bin (20 parts, 1.26 N), slow settle | 84 N | 78 N, a knife between a fork's tines | 1.3 mm | 1.4 mm |
  | mixed utensil bin, slow settle and the check (the knife put in again) | 2.6 N | 0.33 N | 8.6 mm | 2.7 mm |

  With the deep floors, seed 0's fastener fill (12 parts, 0.20 N) has no contact over 0.11 N, and its highest part,
  a bolt, moves 11.7 mm. In seed 0's mixed fill the highest part is a knife standing between a fork's tines, the
  two pressed on each other with 1.03 N. That is under the limit (1.26 N, the weight of the 20 parts), so the check
  leaves the knife where it is, and the pull moves it 0.3 mm: the check does not see a part held with less than
  the fill's weight. What such a hold costs an expert has not been measured.

  The parts do not stay still after the fill. During the fill they are slowed whenever a point bound
  (|v| + |w| x reach) passes 0.1 m/s, which also damps a chopstick rolling about its own axis, and the fills report
  being still. Once that stops, the base's no-slip pass makes stacked parts jitter. Seed 0, the fastest part in each
  0.5 s window over the 12 s after reset:

  | bin | no-slip 40 (the base) | no-slip 0 (probe only) |
  |---|---|---|
  | horizontal, 12 chopsticks | 2-17 mm/s, spikes to 40 mm/s; heights change by 5 mm | 0.2-1.3 mm/s, two bursts of 4-11 mm/s |
  | vertical, 20 mixed utensils | 0.5-3 mm/s, spikes to 14 mm/s; tilts unchanged | not measured |

  The experts that pick from a bin therefore follow the target's measured motion (`track` in `Picker.pinch`).

**Starts at rest.** Once the start is made, the arm is held at home and the scene runs in 0.5 s windows until no
point of any part has moved more than 0.5 mm in two windows in a row, for at most 10 s (in the fastener bin parts
slip in bursts: 0.03 mm in one window, 2-4 mm in the next two). That rule still hands over starts that move: in a
4 s hold with the arm at home right after it, a part moved more than 0.5 mm in 24 of 28 task-02 starts, 21 of 45
task-03 starts, 8 of 13 C04 starts and all five task-10 `fork-vertical` starts (0.8-5.7 mm), and in C05 seed 102 a
nut slid 10.3 mm. A task can opt into a stricter rule (`START_REST`: 02, 03, 10, C04, C05, and C01's
`AssembleToyBlock`). Its start runs on until each of the last eight windows (4 s) moved no point of any part more
than 0.5 mm and the eight together less than 2 mm, so a part that slides within those 4 s starts the wait again.
The sum leaves room for creep: the parts never come fully to rest in Genesis 0.4.3, and a 20 s hold after the start
still moved them 0.01-0.38 mm per window at 16-20 s. A start that has not passed after 15 s is drawn again from the
episode's generator (so a seed always gives the same start), up to five starts; if none passes, the one closest to
passing is drawn again and handed over, flagged (`start_fallback` in `fill_report`). Tasks that do not opt in, 07
and 08 here, keep the first rule.

**Checks.** "In the bin" is ContactBench's test: the part's lowest point inside the bin's inner footprint at that
height (with the draft, +1 mm) and at most 10 mm over the rim. "On the table": the lowest point less than 2 mm over
the table, the part slower than 5 mm/s, and no point over the bin's outer footprint grown by 2 mm.
`robot_stopped`: every arm joint slower than 0.05 rad/s. `robot_released`: no contact above 0.05 N between the
robot and any part or bin. Success is all of a task's checks at once; `info["progress"]` follows its STAGES.

**Experts.** Every pick is planned on the measured scene. Candidate pinches (an approach, a closing axis, where the
pads centre on the part, how deep the fingertips go) give the opening from the part's section between the fingers.
Each is checked against the gripper's own collision hulls, read from the hand at calibration and swept back along
the approach: clear of the bins (2 mm), of the part itself (0.6 mm), the fingertips 1.5 mm over the table, and no
other part where the closing fingers would meet it (in the pads' area down to the fingertips, outside the target's
width and inside the opening). Other loose parts may be brushed, at a cost. The first version of the last test
rejected any other part inside the target's section. That rejected every pinch on the four forks of the mixed bin
(n14, seed 0), because a utensil leaning on a fork's face within its width is never touched by pads that stop on
the fork's edges. The best candidate is executed with
guarded moves: a descent at 40 mm/s that stops at 3 N on the hand (with `track`, the grasp point follows the
part's measured motion since the plan: at the pre-grasp point, at every step of the descent and before the close;
a part that moved more than 8 mm is planned again), a touch-down on the table for parts under 7 mm thick (0.1 mm
per step, stopping at 0.3 N), a slow close to a squeeze of 1-2.5 N per finger (5 N for a part pulled out from among
others, `EXTRACT_N`), and a check that both pads hold the part and nothing else. Moves wait for the arm when it
lags its target by more than 12 mm or 8 deg. A failed pick or place is planned again from the new state, and grasp
points that failed cost score within 6 mm.

Additions, each opt-in and used where it was measured to be needed (the defaults are unchanged):

- `slow_push` (03, C05): a pinch planned to push into other parts by more than 10 (PUSH_COST's sum, mm) comes down
  at 10 mm/s. Fasteners lying on the table are pressed into it from above, not pushed aside; at 40 mm/s (2 mm per
  control step) the force on the hand passed 30-40 N within one step, before the guard stopped the descent (C05,
  seed 2: pushes 87-115, 10 ms peaks 32-40 N).
- `two_stage` (03): such a pinch comes down at 40 mm/s, guarded at 3 N, until 10 mm before the fingers first come
  within 2 mm of another part (`first_touch`, scanned in 2 mm steps on the parts' measured poses), and at 10 mm/s
  from there. At 10 mm/s all the way, a pushing pinch spent 6 s of its 7-8 s coming down (03 `l8-n12`, seed 0).
- `centre` (03): `close_centred` closes at 10 mm/s of gap, and while one pad touches something (0.1 N) and the
  other does not, moves the hand towards the touching pad by half of each closing step (at most 4 mm, not once the
  hand feels 4 N), so that the other pad meets the part too; then it squeezes as `Pilot.close` does.
- `push_path` (02 `roll`, 03 `push_off_wall`): the grasp points along a push with the closed fingers, down onto a
  part and across, where the whole gripper is checked against the walls (1 mm).
- `mates` (C04, C05): when sorting, a part of the same type may be pinched along with the target, since it goes
  to the same bin. The double-grasp test ignores such parts, and the hold check accepts them on a pad as long as
  the target is on one pad and each pad is on the target or a mate. C05 seed 2 gave up with six fasteners left:
  they lay on the table in touching groups, and every pinch on them that cleared the table had another fastener
  where the closing fingers would meet it.
- `stir` (02, vertical bins): when no copy of the target has a clear pinch, the closed fingers come down beside
  the upper end of the highest copy that has room for them (25 mm under its top, 2 mm clear of everything) and
  nudge it 8 mm sideways at 10 mm/s towards the most room, stopping at 3 N; then the expert plans again (up to two
  nudges). In mixed n12 seed 2 every one of the 192 pinches on each of the three chopsticks had another utensil
  where the closing fingers would meet it. In mixed n14 seed 0 a nudge with 1.25 N on the hand moved a chopstick's
  upper end by 40 mm, and it could be pinched. A harder sweep (27 mm at 30 mm/s) met 17-26 N within one control
  step in the jammed n12 seed 2 and freed nothing. Without a nudge the expert gives up, so nudges change only
  episodes that would fail.
- `follow` (02, `lay_down`): the tipping of a utensil towards lying stops where the arm no longer follows it, and
  the utensil is let go from where the hand is (see task 02).
- `bundle_pinch` (C05, in `sort_fasteners.py`): a scatter's pinch is planned on the fastener and the ones it touches
  as one part, the pads outside them all (see C05).

The arm controller leaves joint 7 out of the IK's posture task (`ARM` in `_bins.py`, passed to `make_env`). With
every joint held to the posture, a 30 deg turn of the wrist over the bins (0.45, 0, 0.12 m) swung joint 1 by 70 deg.
With joint 7 free, joint 1 stays at 0 deg up to a 120 deg turn. Static accuracy over the bins is the same either
way: within 1.5 mm at 32 poses (x 0.45-0.62 m, tilts up to 20 deg, turns up to 60 deg). A pinch and its mirror (the
closing axis reversed) are the same, so the expert takes the one nearer the home orientation. Turns of more than
90 deg pass through home, and set-downs stay within 120 deg of home. Joint 7 is at -45 deg at home and stops at
-166 deg: at 135 deg, joint 1 swings by 77 deg and the grasp point lags 7.5 mm; at 180 deg it misses by 42 mm.

**Reproducing a verdict.** Every verdict comes from its own process (`--seed k --episodes 1`), run on the CPU (the
experts' command lines and the tests call `set_device("cpu")` before `make_env`). On the CPU an episode does not
depend on what ran before it in the process. Seed 1 run alone and seed 1 run after seed 0 (`--seed 0 --episodes 2`)
gave the same joint positions and velocities at every control step: all 64 steps of 03 `l6p5-n9` and all 1048 of 02
`vertical-chopstick-n12`, with the same verdict. A fill run first after the build and the same fill run after
another episode were also bit-identical over 120 steps. The differences between a first and a later fill reported
earlier were measured with probes on `make_env`'s default device, CUDA; on the CPU none showed.

**One env per scene.** The bin tasks run one env per scene: `BinTask._reset_task` raises `NotImplementedError`
for `n_envs > 1` (`SimOptions`), because every start is made by physics in its own scene (the fill, then the
settle). To run several episodes in parallel, start separate processes with one env each, for example one per
seed (`--seed k --episodes 1`, as above), with `OMP_NUM_THREADS` set so they share the cores. C04's 13 seeds in
the results below ran that way, 13 processes at once with `OMP_NUM_THREADS=3`.

**Deferred starts (`defer_auto_reset`).** A task with starts at rest (`START_REST`, above) spends a reset mostly
on making that start: the fill and the settle. On the CPU a reset took 56-134 s of wall time in C05 seed 103
(4172-5039 physics steps) and 434-1098 s in task 10's `fork-mixed` seed 0 (17464-43744). Such a task makes no start
when its scene is built. Its parts wait parked off the table, and the first `reset()` makes the start, as does a
`step()` taken before any reset. Set `env.defer_auto_reset = True` (default `False`) and the same goes for the
reset that `BaseEnv.step` makes in the step that ends an episode: it parks the parts and leaves the start due, and
the next `step()` or `reset()` makes it first. This is for scripted collection, where the runner stops when an
episode ends and resets with the next seed (as `Episode.run` does), so that start would go unused. The step that
ends the episode keeps its `info`, and with it the verdict, because `BaseEnv.step` computes the info before it
resets; the `obs` that step returns are those of the parked scene, not of a new start. Leave the default for RL
training, where that start begins the next episode and the returned `obs` are its first.

## 02 Retrieve single utensil from bin: `cb_retrieve_single_utensil_from_bin`

Grammar: `cb_retrieve_single_utensil_from_bin[-<arrangement>][-<target>][-<count>]`, tokens in any order.

- Arrangement (the website's three videos): `horizontal` (default; chopsticks in the horizontal bin), `vertical`
  (chopsticks in the vertical bin), `mixed` (mixed utensils in the vertical bin).
- Target: `chopstick` `fork` `knife` `spoon`. Default: the arrangement's own (chopstick; spoon for `mixed`).
- Count, the utensils in the bin, the target's copies included: `n12` `n14` `n20`. Default: the video's count
  (12 horizontal, 14 vertical, 20 mixed). `n20` exists only for `mixed` (rejected in `valid_combination`).

The task: take one copy of the target out of the bin and put it on the table, leaving the rest in the bin. The bin
holds ContactBench's composition: n - 1 chopsticks plus one utensil of the target's type in the chopstick bins (n
chopsticks for a chopstick target), dropped in a random order; in the mixed bin knives, forks, spoons and chopsticks
in the video's 6 / 5 / 4 / 5 proportions, spoons first. In the horizontal bin a fork, knife or spoon target goes in
last, as one copy of task 03's target does (the paper: the target "is placed in the bin alongside multiple other
utensils"): lowered in at its place in the random order, it can lie on the floor or under chopsticks, out of the
fingers' reach (Reach, below).

Checks: `single_target_on_table` (exactly one utensil is out of the bin, it is a copy of the target and it is on the
table), `others_in_bin`, `robot_stopped`, `robot_released`.

Expert (`retrieve_single_utensil_from_bin.py`): wait until the utensils are at rest, then plan a pinch on every copy
of the target and take the best. On a copy's upper end the approach runs down its axis or is blended towards straight
down, the fingertips 12-34 mm past the end; on a spoon standing in the vertical bin also 45 and 56 mm, the pads over
the whole bowl and the neck under it: the bowl stands out of the bin, 45 mm wide, and pinched 12-34 mm deep it slid
out of the pads in 4 of 7 pulls. A knife or a spoon is preferably pinched across its thickness: pinched across its
width, the pads met the blade's or the bowl's curved edges at one point each, and the part turned about the line
between them and slid out as it was pulled from the pile. On its upper end a knife is pinched only across its 4 mm
thickness (the closing axis within 20 deg of the blade's normal) until nothing else is left: of the knives pinched on
their upper end, across 6 mm or less 10 of 12 came out, across 6-9 mm 0 of 4 and across more 5 of 15 (vertical and
mixed bins, seeds 0-2). In the horizontal bin a pinch across the copy from above is also tried, the pads over at
least 60% of its height, and with none of those, a knife, fork or spoon standing on its edge (its face 60 deg or more
off flat) is pinched across its faces from above, the fingertips 4-12 mm past its upper edge: the knife lying 63 deg
off flat against a wall had no other pinch, 70 of those passed and it came out (horizontal `knife-n12` seed 0); with
no such gate they were planned on the fork lying 23 deg off flat and missed 6 times (`fork-n12` seed 0). The fingers
keep 2 mm from the walls, or 0.5 mm where that pushes less into the others, and they are also checked closed onto the
copy (1 mm past its width) inside the bin's opening: checked open only, a finger outside the horizontal bin's long
wall closed onto its rim (`fork-n12` seed 0: 8.8 N rising to 16.9 N on the bin, and the pinch missed). Below the rim
the fingers stay inside the bin, open and closed, as in task 03 (`fingers_in_bin`): the opening's test looks only at
the points over the bin, and it passed a pinch on a spoon's upper end with the fingers up to 19.5 mm outside the bin
below its rim; on the way down to it the hand pressed on a chopstick with 39.4 N, 36.9 N over 10 ms (vertical
`spoon-n12` seed 2). A pinch may push into the others at most 60 (PUSH_COST's sum, mm) until nothing else is left to
try, and none is planned within 4 mm of one that missed or lost the copy: with a cost of 2 per miss, one pinch across
a fork stayed the best and missed 8 times in 35 s (horizontal `fork-n14` seed 0). The descent follows the copy's
measured motion. Across a utensil in the horizontal bin, the arm yields only along the approach and the fingers'
width while the fingers close (`give`, as in task 03): the fingers come within 0.5-2 mm of the walls there, and
yielding along the closing axis put 16 N on the bin (horizontal `fork-n12` seed 0). A fork, spoon or chopstick
pinched on its upper end with a pad pressing less than 1.5 N (0.5 N for a chopstick) after the close is let go at
once, until four pinches have missed since the last start: 11 of 32 spoons held so came out (up to 1.34 N on the
weaker pad), against 12 of 19 held harder. A knife whose pads both still press 0.05 N is firmed up before it counts
as a miss: pinched 27-44 deg off its thickness, it turned in the closing fingers and the pads, on it at the
fingertips only, pressed 0.09-0.14 N (vertical `knife-n12` seed 0). The hold is firmed up to 5 N per pad on an upper
end and 2 N across, stopping when another utensil comes onto a pad. The copy is pulled out along its axis from the
vertical bin and straight up from the horizontal one. A utensil held by its end is turned to lean away from the bin,
lowered to just over a free place on the table and tipped about its lowest point towards lying before it is let go;
one held from above is set down flat. The tipping stops where the arm no longer follows it (the grasp point still
more than 12 mm off its target after `glide` has waited), and the utensil is let go from where the hand is
(`lay_down`'s `follow`). Tipped towards the robot's base, the arm fell 35 mm behind while the target went on down,
then swung the hand into the table: 168 N in vertical `chopstick-n12` seed 1, and 1146 N in `chopstick-n14` seed 1,
where the arm stayed pressed on the table for the rest of the episode. A glide also stops, the hand held where it is
measured, once two of the arm's links three or more apart in its chain come within 40 mm of each other and closer
than at the step before (`ArmPicker`): tipping a fork so, with the elbow at its joint limit, the arm swung link 5
onto link 2, 5-8 mm closer at each control step, and the two pressed on each other at 274-295 N for 0.9 s, unseen by
the wrist's sensor (1.2 N; `mixed-fork-n20` seed 1). The stop came in two of the 84 episodes, both in a tip towards
the base. In that one it came at 33.8 mm (41.4 mm the step before), the fork was let go there and came to rest on the
table, the force on the arm's links went from 954.8 N raw and 450.5 N over 10 ms to none, and the episode succeeded
in 17.9 s (20.55 s before), the wrist's peak unchanged (1.2 / 3.1 N). In `mixed-chopstick-n20` seed 2 it came at 37.2
mm (42.9 mm the step before), where link 2 and link 5 had come within 23.4 mm without it, nothing touching the links
either way, and the episode succeeded in 19.4 s (19.65 s before), the wrist's peak unchanged (0.8 / 1.0 N). The other
82 episodes ran as before. Their closest approaches came in the release after a tip towards the base: link 2 and link
5 48.1 mm apart while the fingers opened (`mixed-knife-n12` seed 2; 48.8 mm in the tip's last glide), and link 1 and
link 6 49.0 mm apart while the hand held still and then backed off (`mixed-knife-n14` seed 1). Each pinch's travel
passes 30 mm over the highest utensil (`TRAVEL_OVER`). At its pre-grasp height, a pinch tilted 72 deg on the far side
of the mixed bin carried the hand across the standing utensils' tops at 218 N (`mixed-fork-n20` seed 0).

When no copy has a pinch, or one has missed, the expert changes the scene and plans again:

- horizontal bin (`rearrange`), unless a copy has a pinch pushing at most 10, or none has missed yet: move the
  utensil most in the way of the copies' pinches to the far side of the bin (`dig`; it stays there, so nothing has to
  be put back), else move the utensils lying over a copy, and those lying over them, to the table, highest first
  (`uncover`), else roll a copy sideways into the room beside it (`roll`; with no room beside it, by its own width
  towards the bin's middle), else roll a utensil lying over a copy off it. A roll's whole way, down onto the utensil
  and across, is checked against the walls (`push_path`): checked only at its two ends, the closed fingers came down
  beside a chopstick near a wall, met the bin instead and pressed on it at 16-73 N (horizontal `chopstick-n14` seed
  0, four rolls). Pinches for these push at most 60 before any pushing harder, and never more than 120: none of the
  25 pinches in the horizontal bin planned to push more held, and each cost 5-7 s.
- vertical bin: move aside a utensil leaning on a copy's upper end (`unblock`: the sets of utensils that most of a
  copy's pinches would close on too, smallest and most common first, each tried until one is moved; others that are
  not copies may come along, since the utensils round a copy lean on one another), else pinch a knife's upper end
  across more than its thickness (once), else nudge a copy's upper end 8 mm sideways with the closed fingers, as far
  as the walls of the bin's opening leave room (`stir`; counting the utensils only, two nudges pushed a knife's upper
  end 6.7 and 6.2 mm towards the wall, after which no pinch fitted: vertical `knife-n14` seed 1), else take the copy
  out together with the utensils boxing it in (`take_out`: pinched together on the copy's upper end, pulled out and
  laid on the table together, pushing into the others at most 60: none of the 18 take-outs planned to push more held,
  2 of 12 pushing less did). A nudge that moves no copy's upper end 2 mm is not made again until something else moves
  a utensil 2 mm, a start over aside: of 63 nudges in 13 starts, the 39 that moved the copies less (34 under 1 mm)
  were followed by no pinch, the 24 that moved them 2-8 mm by 4 (3 held); each took 5-7 s.
- with none of these left, a pinch on a copy that pushes harder into the others (at most 120 in the horizontal bin).
- with none of that either, the expert starts over on the bin as it is now, its misses and moves counted afresh, if
  anything was tried since the last start; else, in the horizontal bin, it drags a copy with no room beside it 5 mm
  towards the bin's middle (twice at most): the fork lying 2.5 mm from the long wall had no pinch, moved 1.4 mm so
  and 4 pinches across it passed (horizontal `fork-n12` seed 0). With nothing left to try at all, the robot rests
  clear of the bin until a utensil moves 2 mm, and starts over then.

Last, `sort_back` puts every utensil that is out of the bin back except one copy on the table: each is picked off the
table and laid along the horizontal bin, or stood up and lowered upright into the vertical one (`insert_upright`,
from task 10). On the way down to such a pick, link 7 keeps 10 mm from the bins and the other utensils (`arm_clear`,
as in C04): picked straight down, a knife lying against the mixed bin's wall had link 7 meet a chopstick standing in
the bin, unseen by the wrist's sensor (15 N, `mixed-spoon-n20` seed 2). A copy on the table that does not rest there
clear of the bin is picked again and set down flat (`keep_on_table`, twice at most). Taking out more than the copy
and putting the rest back (`uncover`, `take_out`) runs only after a single pinch has missed or when none exists, and
only while the time left covers the move and the put-backs (`roomy`: 16 s for the move, 20 s for each utensil put
back into the vertical bin and 12 s into the horizontal one, and 2 s). A utensil out of the bin otherwise (one that
fell over the rim) goes back as soon as the time left no longer covers a move and its put-back after it, and the
expert starts over then. No move starts with less than 18 s left. The 16 s is under most moves, not all: from its
plan to the success, a copy pulled out of the vertical or mixed bin and laid on the table took 13.0-32.9 s (median
17.9 s; 12 of 48 under 16 s), and the one take-out that ended an episode 14.7 s. So a move may start that does not
fit (vertical `knife-n12` seed 0, Open problems), and one that would fit in less may not start.

Reach: the horizontal bin is 50 mm wide inside. The fingers, 2 x 9-18 mm thick where they enter it, fit only over
utensils of the top layer near its centre line, hence a fork, knife or spoon target last. Lowered in at its place in
the random order, as in ContactBench: at the start of horizontal `knife-n12` seed 0, 2 of the 16854 pinches across
the knife and none of its 115 end pinches fit the walls at 0.5 mm, nor does any pinch on the five chopsticks lying
flat on the floor. With the target last, at the start of seeds 100-119 of the six variants the expert's first plan
was a pinch on the copy in 37 of the 40 forks, 39 of the 40 spoons and 15 of the 40 knives: a knife lies flat on the
chopsticks, and the pinches across it push into them. In the vertical bins the copies' upper ends stand above the
rim, so the fingers reach them; there the failures come from copies boxed in by the others.

## 03 Retrieve single fastener from bin: `cb_retrieve_single_fastener_from_bin`

Grammar: `cb_retrieve_single_fastener_from_bin[-<target>][-<count>]`.

- Target, by the kit's tokens: `l6p5` (default; the video's screw), `l7p5`, `l7`, `l8`, `l9`, `llong`, `nut`.
- Count: `n9`, `n12` (default). The kit's photo shows the bin filled to about 10 mm under its rim, as twelve
  fasteners fill it (three layers). Nine fill it about two layers deep. Smaller counts are left out: six lie in one
  layer on the floor, below where the UMI's fingers reach in a bin this narrow.

The task: take one copy of the target out of the fastener bin and put it on the table. A third of the fasteners are
copies of the target, so a single copy is a choice; the rest are the kit's other fasteners in the kit's order. They
are dropped in a random order and orientation, but one copy of the target goes into the bin last, onto the others
(the paper: the target "is placed in the bin alongside multiple other fasteners").

Checks: as for task 02 (`single_target_on_table`, `others_in_bin`, `robot_stopped`, `robot_released`).

Expert (`retrieve_single_fastener_from_bin.py`): wait until the fasteners are at rest, then plan over the copies of
the target, highest first, and take the first that has a clear pinch. A pinch comes from above or tilted up to 24
deg, with the closing axis at any turn, centred on the fastener's centre of mass, its head or its shank. A screw or
bolt that stands or leans more than 30 deg is also tried on its upper end. The fingers keep 2 mm from the walls, else
1 mm, else 0.5 mm, and closed onto the copy (1 mm past its width) they keep 0.5 mm. Every plan tries the three in
turn: with the 0.5 mm pinches tried only once nothing else was left, a copy whose one pinch came 0.5 mm from a wall
waited while other fasteners were moved (`l8-n9` seed 0). Below the rim the fingers stay inside the bin, open and
closed; a finger crosses a wall only above the rim (`fingers_in_bin`). The walls' tests look only at the fingers'
points over the bin, so a finger hanging beside the bin below its rim, its pad above the rim on a copy leaning on the
wall, passed them and closed onto the wall: the fingers stopped 10.4 mm apart on nothing, 16 N on each from the bin,
53.5 N on the hand over 10 ms (`l6p5-n12` seed 0). A pinch may push into the others at most 60 (PUSH_COST's sum, mm),
even when nothing else is left: of the 40 pinches planned to push more (every variant, seeds 0-1), one held, in an
episode that failed; each cost about 7 s, and they pressed the copy deeper into the fill (`l7p5-n9` seed 0: its
lowest point sank 15 mm over six tries). Pinches that push come down at 40 mm/s until 10 mm before the fingers first
come within 2 mm of another fastener, and at 10 mm/s from there (`slow_push`, `two_stage`): at 10 mm/s all the way,
such a pinch spent 6 s of its 7-8 s coming down (`l8-n12` seed 0). The grasp point follows the copy's measured
motion. The fingers close slowly, and while one pad touches something and the other does not, the hand moves towards
the touching pad by half of each closing step (at most 4 mm, and not once the hand feels 4 N), so that the other pad
meets the fastener too (`close_centred`): pushed by one pad alone, a bolt turned or slid out from between them
(`l8-n12` seed 0: 0.0 and 1.19 N on the pads after the close). While the fingers close, the arm yields only along the
approach and the fingers' width, not along the closing axis (`give`). Yielding along it, the hand moved towards the
side the fastener lay off centre, and a finger 0.5-2 mm from a wall pressed it (`l7-n9` seed 0: 16-21 N on the bin,
28 N on the hand). After the close the hold is firmed up to 2 N per pad. The firm-up stops and opens back by 0.4 mm
once the weaker pad's force falls below half the most it reached: pressed harder, a bolt turned out of the pads
(`l7-n9` seed 1: 0.5 and 0.92 N after the close, 0.0 and 1.25 N after 2.7 mm more). It also stops once the hand feels
10 N: with a fastener on both pads the hand felt at most 3.4 N after the close and 7.0 N after the firm-up (54 and 60
pinches), and on the pinch above, closed on nothing, the firm-up pressed the fingers into the bin with 8.6 to 30.5 N.
After a miss the fingers open with the hand held where it is measured, and then leave along the approach
(`back_off`): held at the measured point with the trim (5.9 mm) added again, the hand pressed 2.2 mm further down
while the fingers opened, and a finger's frame pressed on the bin's rim with 33-37 N (`l9-n9` seed 1: 54.7 N over 10
ms). The arm settles some millimetres off its command, by how much depending on its pose, and `Pilot.reach` takes the
error into the trim only within 4 mm: settled 4 to 10 mm off in free space, the hand takes the error into the trim at
once and settles again (`settle`). Carried from another pose, a trim of 5.3 mm left the hand 4.4 mm under the
pre-grasp point of a pick off the table, and the fingertips, planned 2 mm over the table, met it with 110.8 N over 10
ms (`l9-n9` seed 1). Once the copy's lowest point is 20 mm over the rim, the fastener is lifted out and set down on a
free place on the table.

When no copy has a pinch of its own, or two of them have missed, the expert falls back in this order:

- `take_out`: a pinch that may hold the fasteners beside the copy too (the copy on a pad), the fingers 1 mm from the
  walls: one planned at 0.5 mm, pushing 57 into the others, came down onto the bin's wall, 64.5 N over 10 ms (`l9-n9`
  seed 2). They come out together and are let go 10 mm over the table, where they come apart; the others go back
  afterwards.
- `push_off_wall`: with no pinch at all, a copy lying within 3 mm of a wall is pushed 12 mm towards the bin's middle.
  The closed fingertips come down onto its top on the wall's side and move across, guarded at 8 N; the way down and
  across is checked against the walls (`push_path`). A pad needs 1.8 mm beside the copy and a fingertip is 2.2 mm
  thick, so a copy closer to a wall has no pinch on that side.
- `dig_out`: with no pinch at all, of the fasteners most in the way of the copies' pinches that only other fasteners
  block, one lying over a copy is moved off it: let go in the bin where its footprint keeps 3 mm from the copies' and
  from the room their pinches need under the rim, or else set on the table, up to three times a round. Let go on the
  bin's far side, a long bolt lay over the copies again (`l6p5-n12` seed 0: the same bolt moved seven times in 120
  s).
- `dig`: the fastener most in the way, lying beside a copy, is moved to the far side of the bin, where it stays (up
  to four times), never one under a copy: with the two bolts the nuts rested on taken out, the nuts sank to the
  floor, out of the fingers' reach (`nut-n9` seed 0).
- With none of that either, the expert starts over on the fill as it is now, its misses and digs counted afresh, if
  anything was tried since the last start. Else the round ends: the fasteners out of the bin go back and a new round
  plans again with every count afresh; after a round with nothing to try at all, the robot rests clear of the bin
  until a fastener moves 2 mm. A move starts only while the time left covers it (16 s) and putting back what is out
  of the bin (12 s each), with 2 s to spare: a dig planned at the start set its bolt on the table at 15.8 s
  (`l6p5-n9` seed 101), and a put-back took 8.6-10.5 s.

After the placement, `sort_out` puts back every fastener that is out of the bin except one copy. Each is pinched off
the table and let go over the bin's middle, one longer than the opening is wide turned to lie along the bin: let go
across it, a long bolt (43 mm in an opening 37 mm wide) came to rest on the rims three times, and the episode ended
with it out of the bin (`nut-n9` seed 2). If no copy is left out, the expert plans again from the start.

Classes. At the start and after each move, the copies are in one of four classes by their best pinch among those the
expert plans, with the fingers 0.5 mm from the walls: A1, a pinch of the copy alone passes the planner's checks; A2,
only with other fasteners between the pads; B, only pushing into the others more than 60; C, none clears the walls,
the copy itself and the table. Of the 49 episodes of the last round (seeds 0-2 of every variant, and seven starts of
seeds 100-103), 29 started in A1 (28 succeeded), 5 in A2 (3), 11 in B (1) and 4 in C (none). The moves changed the
class as follows (a change while the fasteners settled after a move counts for that move; `pinch` is a pinch of a
copy that missed or lost it, `sort_out` a round's put-back):

| move | class before | moves | class after |
|---|---|---|---|
| `dig_out` | A2 | 1 | A1 1 |
| `dig_out` | B | 16 | A2 2, B 13, C 1 |
| `dig_out` | C | 12 | C 12 |
| `pinch`, missed | A1 | 13 | A1 11, A2 2 |
| `push_off_wall` | B | 8 | A2 1, B 7 |
| `put_back` | A2 | 1 | A2 1 |
| `sort_out` | A2 | 3 | B 3 |
| `sort_out` | B | 5 | B 5 |
| `sort_out` | C | 5 | C 5 |
| `take_out`, missed | A1 | 1 | A1 1 |
| `take_out`, missed | A2 | 8 | A1 2, A2 4, B 2 |

C is this task's measured limit: no move made a C copy anything else (`dig_out` 12 of 12, `sort_out` 5 of 5). Probes
on C starts with the kit's floors and the expert before these rules found nothing else: a stir of the copies found no
place to nudge from, 30 drags of the copy across the pile (a grid of poses) changed no class, and no press on a
copy's end fitted (2 of 2): the closed fingers are 25 x 33 mm in section in an opening of 52 x 37 mm, and every press
met a wall, 0.8 to 7.5 mm into it.

B is the other measured limit, within the 60 s horizon: 1 of the 11 B starts succeeded. At the first `dig_out` of
each, the fewest other fasteners whose removal would let one of a copy's pinches pass (the rest left where they are)
were 1 in 4 starts, 2 in 2, 3 in 3, 4 in 1 and 5 in 1, and the least push among a start's pinches was 96 to 474.
Where one was enough, `dig_out` moved that fastener when it had a pinch of its own (3 of the 4): the copy came free
once (`l6p5-n9` seed 2: A2, then the copy came out), and twice the move shifted the copy 19 and 24 mm and left it B
and C (`l7-n9` seed 103, `l7p5-n9` seed 102); in `nut-n9` seed 0 the one fastener in the way, a long bolt, had no
pinch with the fingers 2 or 1 mm from the walls that pushed 60 or less. None of the 7 starts that needed two or more
succeeded: a `dig_out` took 7.4-18.0 s (median 12.6 s, 16 moves), and each fastener it set on the table took about 10
s more to put back.

Of the 17 failures, 8 stopped with fasteners moved out of the bin and too little time left for another move and their
put-back (B 7, C 1; the expert put them back and stopped), and 9 with nothing left to try since the last start over
(A1 1, A2 2, B 3, C 3).

Reach: the bin is 52 x 37 mm inside and 45 mm deep. The UMI's fingers (their convex hulls) are 25 mm thick and
33 mm wide 45 mm from their tips. With the pads 2 mm clear of a 10 mm shank, the fingertips reach no lower than
about 12 mm above the floor, at the middle of the bin, so a fastener lying lower than that cannot be pinched.
ContactBench leaves this task out of its simulation for the same reason: the fastener bin is too narrow for its
hand. On `l7p5-n9` seed 0, of the 8544 pinches on the highest copy, 8309 bring the fingers within 0.5 mm of a wall.
Of the 162 whose fingers fit the opening, none clears the copy itself by 0.6 mm.

## 07 Collect utensils: `cb_collect_utensils`

Grammar: `cb_collect_utensils[-<objects>][-<count>]`.

- Objects: `mixed` (default; forks, knives, spoons and chopsticks in turn), `chopstick`, `fork`, `knife`, `spoon`.
- Count: `n3`, `n6` (default).

The task: every utensil lies on the table; put them all into the horizontal utensil bin (0.62 m in front of the base,
in a 0.10 m square, +-15 deg).

Checks: `all_in_bin`, `robot_stopped`, `robot_released`.

Expert (`collect_utensils.py`): nearest first, pinch each utensil across its width from above, near its centre of
mass. A knife lies 2-4 mm thick, so it is pinched with the fingertips touched down on the table. Carry it over the
bin, turned to lie along it, centred over the next of six places across the opening, its lowest point 8 mm over the
rim. Let go, leave upwards, and check on its measured pose that it is in the bin; parts that are not get another
round (three rounds).

## 08 Collect fasteners: `cb_collect_fasteners`

Grammar: `cb_collect_fasteners[-<objects>][-<count>]`.

- Objects: `nut` (default; the video's), `l6p5`, `l7p5`, `l7`, `l8`, `l9`, `llong`, or `mixed` (the seven in turn).
- Count: `n4`, `n8` (default).

The task: the fasteners lie on the table in front of the fastener bin (x 0.33-0.55 m); put them all in.

Checks: `all_in_bin`, `robot_stopped`, `robot_released`.

Expert (`collect_fasteners.py`): as for task 07. A nut is pinched across two of its flats; a screw or bolt across
its shank or head. Each part goes to the next of eight places over the opening. The way down over the bin stops once
the contact force on the hand passes 4 N; the hand is then held where it is measured and the part is let go there
(`guard` in `put_in_bin`). A long bolt stands out of the bin, and the hand bringing the next one came down on it
(`llong-n4`, seed 1). Without the guard that episode failed at 51.9 N (58.2 N raw). Stopping the motion alone
changed nothing: the guard tripped on the descent's last step, whose target was 8 mm under the lagging hand, and held
at that target the arm pressed on the bolt at 14-49 N for 1.4 s. Held where it is measured, the episode succeeded
at 8.5 N (12.4 N raw).

With parts standing out of the bin, `put_in_bin` also keeps clear of them. The carry passes 8 mm over every part
(`STAND_CLEAR`; the held part and the fingers both count). The part is let go with what is carried at least 8 mm
over the parts under it, those within 3 mm of the footprint of the part and the fingers (`STAND_MARGIN`). The last
12 mm of the way down are at 40 mm/s, guarded. Without this, on `llong-n8` with every part as built, the fingers came
down at 150 mm/s onto a bolt standing out of the bin and pressed on it with 43-45 N (seed 0). In seed 2 the held bolt
was pressed down among them until another bolt touched a pad; the hold then no longer counted, `put_in_bin` returned
without opening the fingers, and the bolt went up with the hand. It now opens the fingers unless nothing is on a pad.

A part longer than the bin's opening is wide is turned on the way to lie along the bin's length (`too_long_across`,
with `put_in_bin`'s `along`). Only the long bolt is: it is 42.95 mm long, and the opening is 54.45 x 38.71 mm at the
rim (`l9`, the next longest part, is 29.45 mm). Let go at the yaw it was picked at, a long bolt cannot drop in
across the bin. On `llong-n8` (seeds 0-2 and 100-119, with the deep floors and with the kit's), of the long bolts
let go into a bin with nothing standing out of it, 29 of the 34 let go at 72 deg or more to the bin's length came to
rest on its long walls' tops, the head 15.6 mm over the rim; at 60-72 deg 7 of 23 came to rest with the lowest point
within 15 mm of the rim, under 60 deg 1 of 105. Such a bolt is in the bin by its test, but every part after it is
let go 8 mm over it (above), up to 40 mm over the rim, and those that landed on it slid along the walls' tops or
rolled over a wall. 14 parts ended outside the bin, each after a bolt let go at 63-86 deg had come to rest at the
rim or leaning out of the bin, and 6 of the 46 episodes failed: 2 of 23 with the deep floors and 4 of 23 with the
kit's, so the floors are not the cause. Turned, all 23 succeeded with the deep floors and all 23 with the kit's: all
322 let-gos were in line with the bin's length and came to rest in the bin, the pile's top at most 7.8 mm over the
rim with the deep floors (31.7 mm before), and the slowest episode took 111.15 s of the 120 s horizon (before:
116.00 s, and 2 failed). The turn also changes `llong-n4` and `mixed-n8` (whose seventh part is a long bolt): on
seeds 0-2 and 100-109 all 13 episodes of each succeeded before and after, and the slowest `mixed-n8` episode took
110.30 s (111.20 s before). The other 13 variants run as before, step for step (seeds 0-2: the same state at every
control step, the same actions and the same physics-step digests).

## 10 Place utensil into bin: `cb_place_utensil_into_bin`

Grammar: `cb_place_utensil_into_bin[-<held>][-<arrangement>]`.

- Held: `fork` (default; the video's), `chopstick`, `knife`, `spoon`.
- Arrangement, the bin and what it stores: `mixed` (default; 20 mixed utensils in the vertical bin, the task's
  photo), `vertical` (14 chopsticks in the vertical bin), `horizontal` (12 chopsticks in the horizontal bin).

The task: the episode starts with the utensil pinched between the pads at the arm's home pose and squeezed with 4 N
per finger at reset (an initial state, not a weld). Put it in the bin among the stored utensils.

- Vertical bin: upright and head up, the pads centred 30 mm below its top end, across its thickness. A spoon is
  pinched 22 mm below its top end: just under the bowl the handle bends 2-4 mm proud of the bowl's rim, and with the
  pads lower they met that bend and the back of the bowl on a diagonal, so the spoon slid. A fork is pinched across
  the width of its head: the head bends 18 mm across its thickness over the pads' length, so pinched across the
  thickness it touched the pads only at the two ends of the bend and slid out within 0.2 s.
- Horizontal bin: lying flat, pinched across its width near its centre of mass. Between the pads (26 mm) the
  utensil must be at most 16 mm wide, and under the finger frames down to the fingertips (29 mm) nothing may be wider
  than that. Checking only the pads let a spoon's bowl, which hangs below the handle, meet a fingertip: 37 N on that
  finger against 3 N on the other.

Checks: `target_in_bin`, `robot_stopped`, `robot_released`.

Expert (`place_utensil_into_bin.py`): keep the start's squeeze. For the vertical bin, search the opening for the
pocket with the most room for the utensil's lower end (1.5 mm from the walls; the stored utensils are loose, so
brushing their upper ends counts less), at four turns about the vertical. Lower it there with the descent guarded at
4 N. On the way down the hand follows the utensil's measured lowest point and keeps it over the pocket, by up to
20 mm (`POCKET_FOLLOW`). Held by its upper end, a utensil can turn in the pads under its own weight while it is
carried. Before the pads had torsional friction, a fork pinched across its head went from 3 to 7 deg in 3 s, so its
lowest point, 190 mm under the pads, came down 13 mm off the pocket and outside the bin; `fork-vertical` failed 0/3
that way. With the friction the fork stays within 0.5 deg and its lowest point comes down within 0.1 mm of the
pocket (seed 0), so the follow now has little to do. A descent that
stops with the utensil still over the rim, or ends outside the bin's inner footprint, goes back up and tries the next
pocket. For the horizontal bin, turn the utensil to lie along the bin and let it go 8 mm over the rim. Then rest
clear of everything.

## C04 Sort utensils: `cb_sort_utensils`

Grammar: `cb_sort_utensils` (the website lists no variations).

The task: a vertical bin 0.42 m in front of the robot holds a pile of eight utensils, two of each type, dropped in
as ContactBench fills its mixed bin; four empty vertical bins stand in a row 0.62 m in front of the robot, 0.12 m
apart (each jittered by +-2 cm and +-10 deg). Put every utensil into the bin of its type.

Checks: `all_sorted` (every utensil is in one of the sorting bins), `one_type_per_bin`, `each_type_in_one_bin`,
`robot_stopped`, `robot_released`.

Expert (`sort_utensils.py`; its docstring has the rules in full): a type gets its bin when its first utensil is put
away, the empty sorting bin nearest the robot's base or one that already holds that type only (a utensil fell in
there; `Homes`). Each round takes one utensil, until all eight are in their bins (at most 48 rounds):

- In a bin (the pile, or a wrong sorting bin): a pinch on its upper end as in task 02, with the approach anywhere
  from down the utensil's axis to straight down, the closing axis at any turn about it, the fingertips 12-56 mm past
  its end, and the gripper's own collision surface swept along the approach against the other utensils and the bins.
  Ranked by depth, less a cost per type from how pinches came out of the pile in earlier runs (a spoon 56 mm deep
  across its handle, a fork 12 mm deep across its tines' tips with the approach within 10 deg of its axis or 56 mm
  deep across its head, a knife or a chopstick across less than 8 mm: `kind_cost`), less 0.7 per failed pick of that
  utensil, so that the others go first, and less 1.0 per earlier descent that stopped on that line or pull that lost
  the utensil with that closing axis (`line_cost`). Pinches that put link 7 within 0.30 m of the arm's shoulder are
  left out and those within 0.34 m score less (`base_dist`): there the elbow folds to its limit and the forearm meets
  link 1. So are pinches less than 2 mm clear of the other utensils (`PILE_CLEAR`), and pinches with the approach
  30 deg or more from straight down that bring the arm's last links within 130 mm of a bin or another part at the
  grasp or the pre-grasp point (`arm_free`, the utensil itself left out; `pile_rules`). Any pinch, in a bin or
  outside the bins, that brings link 7's own hull within 0.5 mm of a bin or another utensil at the grasp point, the
  pre-grasp point 60 mm back along the approach or the four points between them where the gripper's hulls are checked
  is left out too (`link7_rule`). A utensil whose pinch was not taken twice with the hand off it (the next item)
  since the scene last changed is picked only when nothing else can be, until the scene changes again: a utensil put
  away, or a point of any part moved 10 mm.
- The pinch (`grab`): the hand goes over every part and bin within 50 mm of its way (fingertips 30 mm over them,
  `path_clear`) to the pre-grasp point, every move there guarded at 8 N: up, across, the way down, the settle and
  the glide after the utensil's measured motion. The way down is taken only with the hand within 20 mm across of its
  target where the moves across end, and the approach only with the hand within 20 mm across of the pre-grasp point
  after the settle (`OFF_XY`); otherwise the pick has failed. Then down the approach guarded at 3 N and following
  the utensil's measured motion, at 40 mm/s and at 20 mm/s from 8 mm before the gripper would come within 5 mm of
  another part or a bin (`near_along`). The close on a utensil standing in a bin is guarded at 8 N on the hand
  (`close_guarded`): past it the fingers open, the hand backs off and the pick has failed. After the close, a spoon
  or a fork with a pad under 1.5 N, or a chopstick under 0.5 N, is let go at once: such pinches nearly always lost
  it on the pull. Otherwise firmed up to 5 N per pad, stopping once either pad or the hand reaches 8 N.
- Letting go (`leave`, after every let-go): the fingers open (a pinch let go in a bin after a weak close, a close
  stopped at 8 N or no hold: back to its planned opening, not wider; otherwise 12 mm past the hold and at least 10 mm
  past their measured opening), a utensil caught on a finger is freed (`free_fingers`), one left within 0.5 mm of
  both fingers is let out by opening them once more, to its width along the closing axis and 4 mm more, as far as
  they stay 0.5 mm clear of the bins and of the other utensils (`WEDGE_CLEAR`, `WEDGE_OPEN`), and the fingers back
  out along the approach by 40-60 mm (a pinch's own approach after a grab) and at least until their tips are 10 mm
  past the upper ends of the utensils let go and of every utensil within 50 mm of the hand, at most 0.12 m. The
  back-out stops once the force on the hand rises 8 N over what it began at or passes 25 N; the force it began at is
  in the trace. Every carry first rises straight up from among the parts until the fingertips are 30 mm over every
  part (but those in the hand) and bin within 50 mm of the hand: the first 20 mm at 40 mm/s, all of it guarded at 8 N
  (`carry`).
- The pull (`pull_out`), along the utensil's axis: a change of 8 N on the hand, the hand pressing another utensil
  with 10 N (`PRESS_N`), a slip of 4 mm or a turn of 5 deg in the pads stops it; the hand eases back down until the
  force the pull built up is gone, stopping sooner once the force on the hand has risen 1 N over what it read when
  the pull stopped (`EASE_RISE_N`), firms up and pulls again (three tries, the last straight up). Another utensil
  rising 20 mm with it also stops it: the utensil is lowered back and let go.
- Putting it away (`put_away`): a fork or a spoon hanging more than 15 deg off the vertical is first turned to hang
  upright, over the bin it came from and with the raise and the move there at 80 mm/s (`straighten`). A pocket in
  its bin for everything in the hand (each lower end inside the opening, the most room from what is in already, the
  gripper 4 mm clear of the other parts from 150 mm over the pocket down; with a level approach, the arm's last
  links 130 mm clear of the bins and parts, `arm_free`, and link 7 0.34-0.70 m from the shoulder, `shoulder_dist`),
  carried over everything with the moves across guarded at 8 N and the way down at 4 N, the last 50 mm at 50 mm/s;
  planned again over the bin if the utensil swung in the pads on the way; lowered in at 45 mm/s (stopping if the arm
  lags 30 mm) and let go only with every lower end 10 mm inside, then the fingers are moved off a utensil still
  caught on one (`free_fingers`). With no pocket for it as it hangs, it is turned to hang upright and tried again,
  then stood back in the pile bin, then set on the table to be picked again.
- Outside the bins (`pick_loose`, up to 8 picks per utensil): leaning steeply on a bin, it is pinched on its upper
  end where the gripper, closed on it, stays 0.5 mm clear of the bins all along the pull (`pull_clear`), and pulled
  50 mm up its axis at 50 mm/s, guarded as a pull is (`pull_loose`): a change of 8 N on the hand, the hand pressing a
  bin or another utensil with 10 N, the hand 8 mm behind the pull or the utensil no longer held stops it, the hand
  eases back down the axis (at most 4 mm) only until the force the pull built up is gone or the force on the hand has
  risen 1 N, lets go, and plans around that pinch as around a miss. Lying on the table, it is pinched across it from
  above near its centre of mass, lifted, carried lying towards its bin and turned on the way so that the closing axis
  points at the base, then stood up at most 0.52 m from the base with the wrist beside it (`stand_sideways`; a fork
  head up only, below), and put away. When the arm lags the stood-up pose by 30 mm it is stood in the pile bin
  instead, and one that no bin takes is turned back to lying and laid on a free place on the table (`lay_back`).
- With none of these, the upper end of a standing utensil is nudged sideways (`stir`, at most three times). After
  three stirs, or a stir that finds nothing to nudge, a pinch at least 0.4 mm clear of the other utensils is taken
  (`PILE_CLEAR_LOW`, the other pile rules as they are); with none, the expert stops.

What changed since the verdicts of 0 of 3 (that expert picked only from the pile bin, gave the four bins to the four
types in a fixed order and gave up after 24 picks), each change for what the traces showed:

- Utensils outside the pile are picked again: from a wrong bin as from the pile, leaning on a bin by the upper end,
  lying on the table across the middle and stood up on the way. In the three earlier verdicts, utensils that came
  out of the pile in failed pulls or fell from a failed insertion ended every episode.
- A type's bin is the empty sorting bin its first utensil goes into, or one that already holds only that type, so a
  utensil that falls into an empty sorting bin starts its type's bin there instead of failing `one_type_per_bin`.
- Pinches are planned with the gripper's collision surface swept along the approach, ranked by type from the pile's
  statistics (`kind_cost`) and away from what failed before (`ITEM_FAIL_COST`, `line_cost`, and a lying pinch that
  lost the utensil on the lift); after the close, a pinch with a pad under `WEAK_N` is let go at once rather than
  pulled.
- The pull stops on a jam, a slip, a turn in the pads or a neighbour rising with it. After a jam the hand eases back
  only until the force the pull built up is gone: pushed back down 4 mm three times onto a fork caught in the pile,
  the hand pressed on it with 42 N.
- Every move is guarded, the moves across too, and the hand goes over what stands near its way: crossing a sorting
  bin at the height it left it at, the open hand pressed a standing chopstick with 48 N; carrying a fork down onto a
  pocket at 0.3 m/s, it met a chopstick standing in the next bin with 180 N. A guard is read once per 50 ms control
  step, so at 40 mm/s a stiff contact still built up 23-53 N in the step that stopped it: descents slow to 20 mm/s
  where the gripper passes within 5 mm of another part or a wall, and carries take their last 50 mm at 50 mm/s.
- A fork or a spoon hanging tilted in the pads is turned upright before it is carried, slowly and over the bin it
  came from: a fork pinched on its tines' tips hung 30 deg off the vertical, turned in the pads over 6 s, fell out
  on the way down to its pocket and came to rest beyond reach (the earlier code also took it for a utensil that had
  swung; a part that falls on the way is now noticed there). Turned upright 0.09 m outside the pile bin, a fork
  pinched on its tips 16 deg off its axis slid out of the pads and came to rest between two sorting bins, where no
  pinch reaches it: such slanted pinches on the tips now count against them.
- The arm's own links are kept clear, which the wrist's force sensor does not see (an arm probe on every verdict
  run reports them):
  - With a level approach (a utensil stood up from the table), the last links are checked against the bins and parts
    where it is let go (`arm_free`): lowered into the pile bin with the wrist on its far side, link 7 met the
    sorting bins and a chopstick standing there with up to 535 N while the wrist read 0.1 N.
  - Link 7 is kept away from the shoulder: a knife leaning towards the base, pinched down its axis, put link 7
    0.24-0.26 m from the shoulder, folded the elbow to its limit and pressed the forearm on link 1 with 518 N
    (10 ms; 1659 N raw). Such pinches are left out, and level poses must keep link 7 0.34-0.70 m from it.
  - A utensil picked lying is stood up with the wrist beside it, not on the base's side: 0.52 m out that pose was
    out of reach (the arm stayed 109 mm off it). One that has to go back on the table is turned back to lying first:
    set down as it stood, with the hand at its middle 0.12 m over the table, link 6 met the table with 1327 N.
- The way to a pinch is guarded all along, and the approach is not taken where the arm has not got there. The arm
  stopped 31 mm short of a knife's pre-grasp point 0.58 m out, the way down went 60 mm in 0.25 s, and the hand came
  down on the knife's top while the arm caught up, pressing on it with 24 N in the settle, which was not guarded
  then, and in the glide after it (31 N over 10 ms, 41.5 N raw; seed 107, where the hand ended 27-162 mm off in six
  carries).
- With those guards, seed 107 (307 s) showed what the pile rules are for. Planned 0.95 mm clear of the others, the
  close on spoon_1 put a pad on spoon_0 (46.7 N over 10 ms, 73.2 N raw). Pinching spoon_0 on the pile bin's far
  side, 54 deg from straight down with link 7 0.72 m from the shoulder, link 7 met knife_1 standing in its bin with
  46.9 N while the wrist read 3 N. And knife_0's level pinches, 56-57 deg from straight down, were not taken six
  times, the hand 29-57 mm off its target where the moves across ended. Checked at all 64 pinches of this run and
  seed 2, `arm_free` failed 10 of the 55 under 30 deg, none of which touched the arm (the nearest part 98-130 mm from
  its axis), and 7 of the 9 from 30 deg on: it is checked from 30 deg.
- After a let-go the fingers back out past the utensils' tops, and the next carry first rises from among the parts
  (`leave`, `carry`). Backed out only as far as its approach (60 mm) after a weak close on fork_0 pinched 56 mm deep
  in the pile bin, the next carry went across through the tops of the utensils standing beside it: 5.9 N over 10 ms
  and 18.6 N raw, five of them pushed 1.6-4.1 mm (seed 0). Re-run from the same start with the change from 46 s on
  (the first 934 steps were the same), that carry read 0.0 N and moved nothing. Opened 12 mm past the hold instead,
  as a first version of the change did, the backs of the fingers pressed two spoons with 16.0 N over 10 ms (30.1 N
  raw, seed 0), so a pinch let go in a bin opens only to its planned opening, which was swept clear of the utensils
  around. A pull now also stops when the hand presses another utensil with 10 N (`PRESS_N`, robot contact on any
  utensil not in the hand), as on a jam.
- A fork is stood up head up only. Of its four turns (two yaws, each turned either way), `stand_sideways` took the
  one with the wrist nearest its home and never looked at the fork's head; stood up head down, a fork goes into its
  bin tines first. Of the 21 stand-ups from lying in 110 logs of this task, 6 were of forks, and of the 4 of those
  whose state was recorded, one came up head down (seed 0, an earlier version of the expert): it was let go tines
  first into the pile bin and then into its own bin, falls of 45-80 mm (0.94-1.25 m/s), over the 0.75 m/s from which
  a fork dropped tines first onto a bin's floor takes a lasting flip. A fork now takes only the
  turns that leave its tines up (one per yaw); with neither within the wrist's limit and the arm's reach, it is
  turned the way that leaves its tines up, whatever that does to the wrist (`stand_head_up`). The other utensils'
  stand-ups are as before. Letting a head-down fork go lower instead was rejected: its grasp would have to come down
  to about 8 mm over the bin's floor, the fingers 35-70 mm into the 42 x 62 mm opening among the utensils already
  there.
- A utensil leaning on a bin is pulled up its axis slowly and guarded (`pull_loose`). Lifted unguarded, 30 mm at
  50 mm/s and 20 mm at 150 mm/s, a fork leaning 53 deg on a sorting bin's outer wall and pinched on its upper end
  after a weak close slipped out of the pads 13 mm behind its target, and a pad then struck the bin with 196 N
  (162.2 N over 10 ms and 185.1 N raw at the wrist; a debug start on seed 0). On 14 such debug starts (a fork leaning
  40-53 deg on a bin, handle or tines up, picked twice each), the unguarded lifts passed 40 N over 10 ms on 5 (up to
  162.2 / 185.1 N) and took the fork out on 6; the guarded pull, its path tested (below), at most 22.4 N over 10 ms
  (77.8 N raw in a close before any pull, the same as unguarded). In the 17 leaning pulls that went the full 50 mm,
  on those starts and on seed 101's spoon_1, the force on the hand changed by at most 5.5 N, nothing else was pressed
  and the hand ran 5.1-6.0 mm behind; the old lift's faster part ran 9.5-9.9 mm behind, past the 8 mm stop, so the
  pull keeps to 50 mm/s.
- A leaning utensil's pinch is taken only where the gripper, closed on it at the pinch's width, stays 0.5 mm
  (`CLOSE_WALL`) clear of the bins at 21 points 2.5 mm apart up the 50 mm pull, the rims' sections included
  (`pull_clear`, at planning). Checked on the guarded pulls of 20 debug starts and seed 101's spoon_1, it leaves out
  the pinches of all 13 stopped pulls in which the hand touched a bin (one of them with a pad striking a sorting
  bin's rim with 106.7 N, 92.8 N over 10 ms at the wrist, failing 10 mm up the pull) and of 8 of the 14 that touched
  none, and none of the 11 that went the full 50 mm (the least clearance along them 0.78 mm). With it the guarded
  pull took the fork out on 9 of those 14 starts, against 7 without it. It adds 0.8-1.1 s to a plan (2.6-3.6 ms per
  pinch).
- After a pull stops, the hand's ease-back also ends once the force on the hand has risen 1 N over what it read at
  the stop (`EASE_RISE_N`). Seed 0's highest peak in the table this one replaces, 18.1 / 24.8 N, came in the firm-up
  after the hand had eased back down the full 4 mm onto spoon_1, jammed in the pile bin with spoon_0 on a pad, after
  its second pull; with the stop, the third pull takes spoon_1 out and seed 0 peaks at 11.1 / 14.6 N. Read once per
  control step, the stop comes after the step that raised the force: where that rose within an ease-back's first step
  (26.9 / 40.0 N on a debug start), it ended the ease-back after 2 steps instead of 4, after the peak. On seed 108 it
  ended the ease-back one step in after spoon_1's pull had stopped on a 4 mm slip 38 mm up (95.25 s), where the
  expert this one replaces eased on down the 4 mm through 95.60 s; the next pull took spoon_1 out (97 of 97 mm),
  where that expert's lost it 33 mm up and four weak closes on the spoons followed, and seed 108 finished at 161.4 s
  instead of 187.6 s, at 10.1 / 15.8 N against 10.2 / 15.8 N.
- Where no pinch passes the pile rules and the policy would otherwise stop (after three stirs, or a stir that finds
  nothing to nudge), a pinch at least 0.4 mm clear of the other utensils is taken: the least clearance at which a
  close was measured, twice on seed 111 (chopstick_0 and knife_1), and both held with the hand at 5.3 N or less. On
  seed 111 the expert this one replaces stopped there after three stirs, with both knives and both chopsticks in the
  pile bin (126.5 s); with the tier it takes knife_1's pinch, 0.41 mm clear, and pulls it out with knife_0 on a pad,
  both knives go away together and then both chopsticks, and the run succeeds at 159.4 s, at 11.3 / 13.9 N. Of the 36
  runs on seeds 0-4, 6 and 100-129, only seed 111 came to that point.
- A utensil left within 0.5 mm of both fingers once they have opened (`WEDGE_CLEAR`) is wedged between them: before
  the back-out the fingers open once more, to its width along the closing axis and 4 mm more (`WEDGE_OPEN`), at most
  as far as they stay 0.5 mm clear of the bins and of the other utensils, and not at all if that is less than 1 mm
  more. On seed 125 the expert this one replaces let fork_1 go in its bin 21 mm over the floor, pinched across its
  middle at the far ends of the pads; the fork dropped and leaned out, and the flare of its head (22.3-24.6 mm
  across) came down between the fingertips, opened to 21.4 mm, 0.21 and 0.07 mm from the two fingers. Still touching
  the robot (0.2 N), it kept the episode from ending at that let-go, where all 33 successes on seeds 0-4, 6 and
  100-129 ended; the back-out dragged it 25.5 mm of its 41 mm, the rise to rest (straight up, unguarded) carried it
  out of the bin by its head, and the next pick's opening dropped it back in at 329.1 s, but at the horizon the hand
  was still turning towards that pick, everything sorted. This expert parts from that run at 157.95 s (the guarded
  leaning pull of spoon_1) and does not come to that let-go; with the release added to a copy of the expert this one
  replaces, run from reset, the fingers opened there from 21.4 mm, 1.2 mm a control step, and as they passed 25.0 mm
  the fork stopped touching the robot: the episode ended at 324.65 s, everything sorted, at 20.7 / 33.1 N. Of the 307
  back-outs in the 29 runs whose every control step's state was recorded (seeds 0-2, 100-109, 111 and 115-129), only
  that one began with a utensil within 0.5 mm of both fingers; the next closest touched one and was 1.38 mm from the
  other (seed 115, spoon_1).
- Every pinch, in a bin or outside the bins, is also kept clear of link 7, which the planner did not check
  (`link7_rule`): at the grasp point and back along the approach to the pre-grasp point, where the gripper's hulls
  are checked (`SWEEP`), link 7's own hull, rigid with the hand, must keep 0.5 mm (`LINK7_CLEAR`) from the bins, as
  boxes and as surfaces, and from the other utensils; a pinch that does not is passed over for the next best, and the
  trace says so. On seed 125, without the test, the expert picked spoon_1, leaning 55 deg on the pile bin from
  outside it, with the approach 55 deg from straight down: link 7, 0.26 m behind the grasp point, came down onto the
  handle of knife_1 standing in its sorting bin and stayed in it for 6.2 s (8 mm deep by the hulls), through the end
  of the descent, the close on nothing, the firm-up and the open, with up to 163 N, while the wrist read 0 N and no
  guard stopped it. Over the 709 pinches planned in the 57 runs whose every control step's state was recorded
  (seeds 0-2, 100-109, 111 and 115-129), the test leaves out that one alone; the next nearest kept link 7 9.7 mm
  clear (the same spoon, 77 s before), and no pinch in a bin came within 41 mm. With the test, seed 125 runs as
  before up to that plan (248.5 s), where the test leaves out that pinch and four more; neither the pinch taken
  instead (score -2.17 against -0.78) nor the one taken at the next plan, after the test had left out two more
  (link 7 0.2 mm from knife_1 10 mm back), held the spoon, and the expert stopped at 269.0 s with spoon_1 still
  leaning there (`nothing to do`), everything else sorted, the arm at 0 N and the wrist at 18.4 / 27.0 N.

Results: 13 of 13, seeds 0, 1, 2 and 100-109, each in its own process (`--seed N --episodes 1`) with no limit on its
length (24000 steps), with an arm probe that records the contact force on every arm link (link 0 to 7 and the
gripper's attachment), which the wrist's sensor does not see, and a record of every close (the bins touching the
robot while the fingers closed and when they stopped, and the gap they stopped at against the pinch's planned width).
CPU, `OMP_NUM_THREADS=3`, up to 16 of this family's simulations at once next to the other families': 1248-2100 s wall
per episode, 0.45 s per control step (median). Every control step's state digest was recorded, and the expert of the
table this one replaces was run again on the 13 seeds with the digests but not the record of the closes: on 9 of the
13 seeds (1, 2, 100, 102, 103, 104, 106, 107 and 109) both gave the same state at every physics step, none of the new
rules acting there; this expert parts from it on seed 0 at control step 2961 (148.05 s, the ease-back's rise stop),
on seed 101 at step 3358 (167.90 s, the guarded leaning pull of spoon_1), on seed 105 at step 3437 (171.85 s, the
rise stop) and on seed 108 at step 1907 (95.35 s, the rise stop). The table's runs are of this expert before the
wedge release and the link 7 test, which act on none of these 13 seeds (no utensil was within 0.5 mm of both fingers
at a let-go, and the link 7 test leaves none of their pinches out): with the wedge release added, seeds 0, 1 and 108
gave the same state as the table's runs at every physics step, as did seed 1 with the link 7 test added too.

| seed | outcome | wrist, 10 ms / raw | before | steps | time | arm, 10 ms / raw | back-outs | rules, guards fired |
|---|---|---|---|---|---|---|---|---|
| 0 | ok | 11.1 / 14.6 N | 18.1 / 24.8 N | 4264 | 213.2 s | 0 / 0 N | 14, 0.0 N, 0 | carry not down 1 |
| 1 | ok | 3.5 / 16.7 N | 3.5 / 16.7 N | 2989 | 149.5 s | 0 / 0 N | 8, 0.0 N, 0 | - |
| 2 | ok | 4.9 / 10.8 N | 4.9 / 10.8 N | 3547 | 177.4 s | 0 / 0 N | 11, 0.0 N, 0 | - |
| 100 | ok | 9.8 / 23.2 N | 9.8 / 23.2 N | 3861 | 193.1 s | 0 / 0 N | 11, 0.1 N, 0 | clearance 1, arm_free 2 |
| 101 | ok | 9.2 / 20.0 N | 9.2 / 20.0 N | 3631 | 181.6 s | 0 / 0 N | 9, 0.0 N, 0 | - |
| 102 | ok | 5.9 / 13.4 N | 5.9 / 13.4 N | 2961 | 148.1 s | 0 / 0 N | 7, 0.0 N, 0 | - |
| 103 | ok | 5.7 / 9.0 N | 5.7 / 9.0 N | 3162 | 158.1 s | 0 / 0 N | 7, 0.1 N, 0 | - |
| 104 | ok | 7.0 / 17.8 N | 7.0 / 17.8 N | 2759 | 138.0 s | 0 / 0 N | 7, 0.0 N, 0 | - |
| 105 | ok | 16.6 / 31.1 N | 14.2 / 24.0 N | 4186 | 209.3 s | 0 / 0 N | 15, 0.0 N, 0 | close 1 |
| 106 | ok | 7.5 / 9.2 N | 7.5 / 9.2 N | 4260 | 213.0 s | 0 / 0 N | 13, 0.2 N, 0 | close 1 |
| 107 | ok | 12.3 / 15.2 N | 12.3 / 15.2 N | 3428 | 171.4 s | 0 / 0 N | 10, 0.2 N, 0 | carry not down 1, arm_free 1 |
| 108 | ok | 10.1 / 15.8 N | 10.2 / 15.8 N | 3227 | 161.4 s | 0 / 0 N | 9, 0.0 N, 0 | - |
| 109 | ok | 3.4 / 4.2 N | 3.4 / 4.2 N | 3378 | 168.9 s | 0 / 0 N | 8, 0.0 N, 0 | - |

The back-outs column counts the let-goes' back-outs, the most force on the hand any of them began at, and how many
its guard stopped. The last column counts what the trace notes: a carry's way down not taken (`OFF_XY`), a close
stopped at 8 N (`close_guarded`), a plan whose pick a pile rule changed (clearance, `arm_free`), a utensil
deprioritized, a stir, a pull stopped by a press (`PRESS_N`). "before" is the wrist peak on the same seed in the
table this one replaces (the expert before the guarded leaning pull). The highest peak, seed 105's 16.6 / 31.1 N,
came at 172.8 s in the pile bin, in firming up on chopstick_0 after its first pull jammed 5 mm up (a change of 8.4 N)
and the hand had eased back: pinched 45 mm deep across 28.3 mm, the chopstick pressed the hand with 25.2 N, and the
hand read 9.4 N at the end of that control step, past the firm-up's 8 N stop, which is read once per step. The second
pull jammed and the third lost it; the next pick, 18 mm deep across 5.5 mm, took it out. In the table this one
replaces that pinch peaked at 14.2 / 24.0 N, in the firm-up after its close, and its second pull lost it. None of the
142 closes had a bin touching the robot, and none stopped more than 0.5 mm wider than the pinch's planned width (the
widest 0.25 mm over it): no close was on a wall. One fork was stood up from lying (seed 107, fork_0), head up; its
turn with the wrist nearest its home was head up already, and `stand_head_up` never ran. The slowest, seed 0, took
4264 steps (213.2 s); the horizon stays at 6620 steps (331 s), 1.5 times the 4413 steps seed 0 took in the table this
one replaces.

## C05 Sort fasteners: `cb_sort_fasteners`

Grammar: `cb_sort_fasteners` (no variations).

The task: four 6.5-revolution screws and four nuts lie in a pile on the table (dropped one at a time in random
orientations over a 20 mm disc, 0.44 m in front of the robot); two fastener bins stand 0.62 m in front, 0.10 m to
either side. Put the screws in one bin and the nuts in the other.

Checks: `all_sorted`, `one_type_per_bin`, `each_type_in_one_bin`, `robot_stopped`, `robot_released`.

Expert (`sort_fasteners.py`): the first bin takes the screws, the second the nuts. Repeatedly plan over every
fastener still out, highest first, and pinch the first that has a clear pinch (from above or tilted up to 24 deg). A
fastener of the same type may come along (`mates`), since it goes to the same bin. Lift it and let it go with its
lowest point 8 mm over the rim, over the place in its bin farthest from the fasteners already there (`drop_offset`).
The pile is tight. Pinches planned to push into the others met them on the way down and the guarded descent stopped
(seed 0: 9 of 15 pinches, pushes 37-84). So the planner tries, in order:

1. pinches pushing into the others at most 10 (PUSH_COST's sum, in mm);
2. pinches pushing at most 30 (`HEAVY_PUSH`), but not on a fastener whose pinch pushing more than 10 missed while
   the scene is unchanged: the others are tried first;
3. `scatter`, when no fastener has a pinch within 30. They then lie in touching groups of both types. The highest
   one (one whose pinch missed last) is pinched together with what it touches, lifted 50 mm over the table, carried
   40 mm away from the other fasteners and let fall. The parts come apart where they land, and the expert plans
   again. The bundle's pinch is planned on all its fasteners as one part, so the pads come down outside the group
   (`bundle_pinch`, pushing into the others at most 30). Planned on the one fastener, the pads came down where its
   neighbours lay: in seed 100 the four bundle pinches pushed 68-212 into them, every descent stopped on them,
   nothing was lifted, and the expert gave up at 202 s with four left. A scatter is not tried twice on a fastener
   while the scene is unchanged;
4. `shove`, when no bundle can be pinched either: a fastener lying on the table with another within 12 mm of it is
   pushed 18 mm out of the cluster with the fingers 4 mm open, no pinch needed. On its way it comes no nearer the
   others than 0.2 mm inside the lesser of 1 mm and the gap it starts with, and it ends 3 mm from them. In a
   touching cluster there is no room for a finger between two parts at the table (a test start, seed 5: a lying
   screw with a nut against it on two sides, 0.1 and 0.5 mm off; none of 96 pushes per part kept the gripper 2 mm
   from the others), so a part taller than its neighbours is also pushed higher up its side, the fingertips 2.5 mm
   over the neighbour's top and at least 3 mm under its own;
5. any clear pinch.

There is no count of picks or scatters. A scatter (or a shove) is begun only with 11 s (8 s) left for it and 13 s
for a pick after it: in seed 101 the scatter took 10.8 s and the five picks after it 10.0-12.9 s each. With nothing
left to try, the expert starts afresh on the scene as it is (the misses, the grasp points planned around and the
blocks forgotten), if anything was tried since the start or the last start afresh. It stops when every fastener is
in its bin, when the episode ends, or when a start afresh finds nothing to try. Pinches that push come down at
10 mm/s (`slow_push`), and a fastener whose pinch failed twice waits until the others have been tried. Seed 101
needed `scatter`: without it, the expert gave up at 62 s with three of eight sorted. The push limits come from two
seeds. In seed 0, nuts stood in a touching group, and four pinches pushing 89-198 missed one after the other. In
seed 101, one pinch pushing 24 held, and others pushing 21-114 missed.

No step plans a pinch the arm cannot reach: link 7 within 0.77 m of the shoulder at the grasp point and at the
pre-grasp point (`in_reach`; farther out the arm stops short and the fingers close off the fastener), and, for a
put-away, where the fastener is let go over its bin's middle (`let_go_reach`: the hand keeps its turn on the way, so
a pinch tilted towards the base puts link 7 about 0.1 m farther out there, and the arm would let the fastener go
short of the bin). A fastener with no pinch in reach is left where it lies, and the place a fastener is let go over
is drawn in towards the bin's middle until it is in reach. The limit was measured on seed 0, the grasp point sent
out station by station along rays 35 and 50 deg off the robot's front, the fingertips 6 and 60 mm over the table,
from above or tilted 24 deg outwards, inwards or sideways, the closing axis along, across or at 45 deg to the ray:
the arm put it within 0.8 mm of every target with link 7 up to 0.777-0.801 m from the shoulder (the least tilted
outwards, at the table), missed the next ones out (0.797-0.821 m) by 4.7-16.1 mm and never brought link 7 past
0.795-0.816 m; the closing axis made no difference. The limit keeps 7 mm inside the least.

A fastener of the other type that rises 5 mm with one lifted off the table is caught on it, and the two are let fall
apart on the table as a scatter's bundle is (`let_fall`): in a test start (seed 5) a lying screw pinched end to end
lifted the nut lying against it, with no robot contact on the nut, and both went into the screws' bin.

**A descent stopped on a neighbour.** In seeds 107 and 109 the planner's only pinch left pushed 24 and 26 into the
nut lying beside its target. Each descent stopped on that nut at the 3 N guard with nothing moved, and the same
pinch missed 19 and 18 times running until the expert's 24 picks then ran out (both failed, at 201 and 211 s). A
pinch whose descent stopped on another fastener, with neither of the two moved 1 mm, is now left out while the scene
is unchanged (`planner`: every pinch within 4 mm and 10 deg of it), and that fastener's next rounds take these steps
in order: drop it apart from what it touches, as in 3 (`scatter` on it); plan it again; and if a descent stops on
another fastener again, pinch it with the fasteners of its type it touches and put them in its bin as one (`pair`,
when the bundle fits the bin's opening 2 mm in from the rim). A fastener is pinched at most three times (`MISS_CAP`)
while the scene is unchanged (no fastener put away, no bundle dropped apart or shoved), so that the others are tried
in between. In seed 109 the drop parted the nuts. In seed 107 its pinch missed; the planner went on to the other
fasteners, and once the nut beside the target was put away the target had a clear pinch. MISS_CAP counts the pinches
in one version of the scene and not a scatter's fallback pinch, so a lone fastener whose pinch missed with nothing
moved could be pinched the same way again in each scatter and, after a start afresh, in each version. A pinch that
missed with the fastener and those it involved (its bundle, what the descent stopped on, what touches it) left
within 1 mm and 2 deg is now kept against their poses, and no pinch like it (the grasp point within 4 mm, the
approach and the closing axis within 10 deg) is planned in any step while they all stay there (`dead_out`).

Results: 13 of 13, seeds 0, 1, 2 and 100-109, each in its own process (`--seed N --episodes 1`) with a horizon of
7638 steps (382 s), with the arm probe, a record of every close (as in C04) and every control step's state digest.
CPU, `OMP_NUM_THREADS=3`, up to 16 of this family's simulations at once next to the other families': 1559-3360 s
wall per episode, 1.02 s per control step (median). Seed 0 run again with none of the records but the digests gave
the same state at every one of its 1976 control steps and every physics step.

| seed | outcome | wrist, 10 ms / raw | steps | time | arm, 10 ms / raw | rules that fired |
|---|---|---|---|---|---|---|
| 0 | ok | 0.5 / 1.2 N | 1976 | 98.8 s | 0 / 0 N | scatter 1 of 1, dead_out 1 |
| 1 | ok | 2.7 / 2.8 N | 2584 | 129.2 s | 0 / 0 N | scatter 3 of 3 |
| 2 | ok | 0.5 / 0.7 N | 2331 | 116.6 s | 0 / 0 N | scatter 1 of 2 |
| 100 | ok | 6.8 / 8.3 N | 2439 | 122.0 s | 0 / 0 N | scatter 2 of 2 |
| 101 | ok | 0.7 / 1.0 N | 2136 | 106.8 s | 0 / 0 N | scatter 1 of 1 |
| 102 | ok | 0.7 / 1.4 N | 1941 | 97.1 s | 0 / 0 N | scatter 1 of 2 |
| 103 | ok | 0.9 / 1.8 N | 2121 | 106.1 s | 0 / 0 N | scatter 2 of 2 |
| 104 | ok | 0.3 / 0.7 N | 1932 | 96.6 s | 0 / 0 N | - |
| 105 | ok | 0.6 / 1.3 N | 2157 | 107.9 s | 0 / 0 N | scatter 1 of 1 |
| 106 | ok | 0.3 / 0.8 N | 1963 | 98.2 s | 0 / 0 N | scatter 1 of 1, let_go_reach 6 |
| 107 | ok | 8.5 / 8.7 N | 2327 | 116.4 s | 0 / 0 N | scatter 1 of 1, dead_out 1, let_go_reach 1 |
| 108 | ok | 1.2 / 1.3 N | 1990 | 99.5 s | 0 / 0 N | scatter 1 of 1 |
| 109 | ok | 7.0 / 7.9 N | 2328 | 116.4 s | 0 / 0 N | scatter 1 of 1, dead_out 1 |

The last column counts what the trace notes: the scatters that dropped a bundle apart of those begun, the pinches
that missed with nothing moved and were kept against the poses (`dead_out`; no later pinch was left out for them),
and the plans that `let_go_reach` thinned (each kept some of its pinches). No pinch was left out for the arm's
reach, no fastener was out of reach, no place in a bin was drawn in, and `shove`, `pair` and `let_fall` never ran.
No fastener left its bin once put in (every part's bin over the episode), the robot never touched a fastener already
in a bin, and none of the 123 closes had a bin touching the robot or stopped wider than the pinch's planned width.
The slowest, seed 1, took 2584 steps (129.2 s): the horizon is 3876 steps (194 s), 1.5 times that. It was 3819
(191 s), from seed 109's 2546 steps with the expert before these changes, on the kit's floors. The expert reads the
horizon only to begin a scatter (11 s for it and 13 s for a pick after it) or a shove (8 s and 13 s); with 3876
steps each of these episodes still has at least 64 s left when it ends, so each makes the same moves under it as
under the 7638 steps it ran with.

## Where this differs from ContactBench

ContactBench's simulation builds task 2's scene, with no scripted policy, and leaves the rest of this family out: 03
because the fastener bin is too narrow for its hand, 07 and 08 because they are meant for hands that gather several
parts at once (with a parallel-jaw gripper they become a series of single picks), 10 because a full bin is slow to
simulate and beyond scripted placement. It implements no chained tasks (C04, C05). Here every task has a scene, its
checks and an expert.

- Taken from ContactBench: task 2's fill (the drop plan for the vertical bins, each arrangement's composition, the
  bins' poses relative to the robot in the paper's 0.15 m square), its in-bin test, its single-target-on-table test,
  and the bins as fixtures.
- Changed in task 2's fill: in the horizontal bin a fork, knife or spoon target is lowered in last, onto the
  chopsticks, as one copy of task 03's target is (the paper: the target "is placed in the bin alongside multiple
  other utensils"). Lowered in at its place in the random order, as in ContactBench, it can lie on the floor or under
  chopsticks, where no pinch fits the bin's 50 mm width (Reach, under task 02).
- Made here from the website's descriptions and videos: the scenes of 03, 07, 08, 10, C04 and C05 (where the bins
  stand, the counts, the piles), with bands kept within the Franka + UMI's reach.
- Added: the fills' slow settle and the check that takes a wedged part out and puts it in again, because the base's
  no-slip pass holds a wedged part in place (Start states); task 10's held start, a 4 N pinch at reset, not a weld.
- CONDITIONING, contact damping (`FILL_DAMPRATIO`, `TOUCH_HOLD_S` in `bins.py`). A part that the robot is not
  touching has contact damping ratio 3 instead of 1, the value it is built with. A contact takes the mean of its two
  geoms' solref, so the ratio is 3 between two such parts and 2 against a bin or the table. As soon as the robot (arm
  or gripper) touches a part, the part gets its as-built contact parameters before the next physics step. It keeps
  them until the robot has not touched it for 0.2 s, so a contact that comes and goes does not flip it back and
  forth. Task 10's held utensil has them from the start. The switch runs in `BinTask`'s pre-step hook, so every task
  of the family uses it. The robot therefore meets the parts as built, and the piles it does not touch keep still.
  The tables follow the settled start below.
- Added, a settled start (`_settle_start`): after the start is made, reset runs the scene with the arm held at home
  in 0.5 s windows until no point of any part has moved more than 0.5 mm in two windows in a row (at most 10 s),
  and only then hands over. `fill_report` gives `start_settle_s`, `start_residual_mm` (the last window's largest
  motion) and `start_still`. Two windows, because in the fastener bin parts slip in bursts: 0.03 mm in one window,
  then 2-4 mm in each of the next two.

  Measured with the arm held at home for 12 s after reset: the largest motion of any point of a part in each 0.5 s
  window, summed over the 12 s, and its largest value over the last 2 s. "Before" is ratio 1 with no settle at the
  start; "after" is ratio 3 after `_settle_start`. The first 0.5 s column is the motion in the episode's first
  window.

  | scene | settle at the start | first 0.5 s, before / after | summed, before / after | last 2 s, before / after |
  |---|---|---|---|---|
  | 03 `l8-n9`, seed 1 | 1.0 s, 0.05 mm left | 14.5 / 0.03 mm | 44.5 / 0.4 mm | 1.8 / 0.011 mm |
  | 02 `vertical-knife-n12`, seed 0 | 1.0 s, 0.09 mm | 0.64 / 0.05 mm | 25.2 / 2.4 mm | 2.4 / 0.14 mm |
  | 02 `horizontal-chopstick-n12`, seed 1 | 1.0 s, 0.20 mm | 1.15 / 0.67 mm | 20.7 / 7.6 mm | 0.38 / 0.32 mm |
  | 02 `horizontal-chopstick-n14`, seed 0 | 1.0 s, 0.07 mm | 0.58 / 0.10 mm | 16.2 / 3.7 mm | 0.46 / 0.16 mm |
  | 02 `mixed-spoon-n20`, seed 0 | 2.0 s, 0.43 mm | 3.2 / 0.38 mm | 57.8 / 9.3 mm | 9.4 / 0.36 mm |
  | C04, seed 0 | 2.0 s, 0.18 mm | 0.41 / 0.28 mm | 6.0 / 5.9 mm | 0.28 / 0.28 mm |
  | C05, seed 1 | 1.0 s, 0.02 mm | 0.012 / 0.018 mm | 0.3 / 0.4 mm | 0.005 / 0.09 mm |

  Ratios 6 and 10 did no better. At 10, `horizontal-chopstick-n12` seed 1 moved 22.4 mm in all; at 6, a chopstick
  of `vertical-knife-n12` seed 0 slid 5.4 mm in one window 9 s in. In the horizontal bin bursts of 0.5-1 mm per
  window remain at ratio 3, and the experts still follow the target's measured motion (`track`).

  CONDITIONING, measured. Creep: the arm held at home for 12 s after reset, with the settle at the start. Each cell
  is the largest motion of any point of a part in each 0.5 s window, summed over the 12 s / its largest value over
  the last 2 s, in mm. With the arm at home nothing touches the parts, so under the switch every part stays at 3 and
  the scene is the ratio-3 column.

  | scene | as built (1) | 3 | (a) as built, joint damping, tau 0.1 / 0.15 / 0.2 s | (b) 3 for the settle, then 1 |
  |---|---|---|---|---|
  | 03 `l8-n9`, seed 1 | 18.4 / 1.76 | 0.42 / 0.011 | 7.8 / 0.28, 19.7 / 0.33, 7.5 / 0.35 | 9.0 / 0.32 |
  | 02 `vertical-knife-n12`, seed 0 | 22.2 / 0.54 | 2.4 / 0.14 | 13.9 / 0.45, 15.7 / 0.63, 16.6 / 0.55 | 57.0 / 1.73 |
  | 02 `horizontal-chopstick-n12`, seed 1 | 8.8 / 0.23 | 7.6 / 0.32 | 13.2 / 0.81, 20.4 / 1.18, 20.5 / 1.15 | 36.8 / 1.84 |
  | 02 `horizontal-chopstick-n14`, seed 0 | 16.2 / 0.46 | 3.7 / 0.16 | 12.0 / 0.72, 15.3 / 0.67, 20.4 / 1.22 | 44.5 / 0.85 |
  | 02 `mixed-spoon-n20`, seed 0 | 38.3 / 0.85 | 9.3 / 0.36 | - | - |
  | C04, seed 0 | 6.1 / 0.35 | 5.9 / 0.28 | 12.3 / 0.36, 9.3 / 0.40, 9.3 / 0.62 | 44.3 / 1.50 |
  | C05, seed 1 | 0.16 / 0.029 | 0.40 / 0.086 | 1.07 / 0.031, 0.71 / 0.043, 18.8 / 0.003 | 2.75 / 0.55 |

  Two other ways of keeping the robot's contacts as built were measured and rejected:

  - (a) The parts as built, with viscous damping on each part's free joint: c = diag(M) / tau, which Genesis
    applies as -c v with its implicit term. It never came near ratio 3. In the horizontal bins and in C04 it moved
    the piles more than no damping did: horizontal-chopstick-n12 seed 1 moved 13-20 mm in all, against 8.8 mm as
    built and 7.6 mm at 3. It would also act against a part the robot carries.
  - (b) Ratio 3 for the settle at the start, then 1 for the episode. The piles that had settled at 3 moved as soon
    as their contacts stiffened, more than piles that were at 1 all along. In its first window
    horizontal-chopstick-n12 seed 1 moved 3.2 mm, against 0.96 mm as built, and 36.8 mm in all.

  The switch on the first pick of an episode: the expert's pinch, closed to its light squeeze, then held for 0.5 s.
  It is compared with two runs from the same seed. "Every part as built" has ratio 1 everywhere; "the old model" has
  every part at 3, touched or not. On the table all three start from the same state. In a bin, the old model is
  identical to the switch up to the first touch, while every part as built starts from a pile that has crept
  differently.

  | pick | the part's largest motion over the 0.1 s after the first touch | pads after the close | gap command |
  |---|---|---|---|
  | 07 `knife-n3`, seed 0, table | 0.47 mm; every part as built 0.52; old model 0.09 | 2.85, 2.85 N; 2.85, 2.85; 1.50, 1.30 | 8.39 mm; 8.39; 8.23 |
  | 08 `l6p5-n4`, seed 0, table | 0.051 mm; 0.071; 0.056 | 1.68, 1.97 N; 1.68, 1.96; 0.73, 0.84 | 13.87 mm; 13.87; 13.67 |
  | 03 `l8-n9`, seed 1, bin | 3.66 mm, others 4.54; old model 3.95, 4.30 | 1.89, 0.70 N; old model 0.48, 0.91 | 6.12 mm; 2.92 |
  | 03 `l7-n12`, seed 1, bin | 0.48 mm, others 0.62; old model 0.37, 0.50 | missed; old model 0.68, 0.56 N | - |
  | 02 `horizontal-chopstick-n14`, seed 0, bin | 7.79 mm, others 2.13; old model 1.89, 1.59 | missed; old model 0.52, 0.90 N | - |

  For the same command, a held part gets the same squeeze as with every part as built, about twice the old model's.
  In the bins, two of the three first pinches missed under the switch where the old model held. At ratio 1 the pads
  push the part away instead of sinking into it.

  The switch alone, in a pile at rest: each part in turn was set as built for 0.1 s with nothing touching it, then
  set back to 3 for 0.4 s.

  | pile | that part's motion, median / largest | another part's, median / largest | the 0.4 s after |
  |---|---|---|---|
  | 03 `l8-n9`, seed 1, 9 parts | 0.007 / 0.040 mm | 0.013 / 0.053 mm | at most 0.17 mm |
  | 03 `l7-n12`, seed 1, 12 parts | 0.005 / 0.128 mm | 0.014 / 0.249 mm | at most 0.37 mm |
  | 02 `vertical-knife-n12`, seed 0, 12 parts | 0.008 / 0.056 mm | 0.035 / 0.157 mm | at most 0.15 mm |
  | 02 `horizontal-chopstick-n14`, seed 0, 14 parts | 0.046 / 0.743 mm | 0.217 / 3.10 mm | slips of 4.3, 11.4 and 13.2 mm |

  With nothing switched, the fastest point in these piles moved 0.01-0.19 mm per 0.5 s. In the fastener and
  vertical bins the switch adds nothing beyond that. The horizontal bin's chopsticks lie on one another at the edge
  of rolling, and three of the fourteen switches set off a slip. The slip starts while the part is as built: with
  each chopstick held as built for 0.5 s instead, three of the fourteen holds made another chopstick slip 4.7, 11.4
  and 15.1 mm during the hold. The stiffer contacts of the one part move its neighbours enough to start them
  rolling. Only a part the robot touches is switched, and in that pile the robot's own push moves the parts more
  (the pick above: 7.8 mm).

## Results

256 verdicts in all: the 82 variants with seeds 0, 1 and 2 each, and C04 with seeds 100-109 as well.

| task | episodes | variants on every seed | highest peak, 10 ms / raw | wall s per control step (median) |
|---|---|---|---|---|
| 02 | 68/84 | 17/28 | 27.7 / 51.0 N | 1.13 |
| 03 | 31/42 | 6/14 | 14.9 / 25.9 N | 1.18 |
| 07 | 30/30 | 10/10 | 15.2 / 15.6 N | 0.13 |
| 08 | 48/48 | 16/16 | 30.6 / 37.0 N | 0.28 |
| 10 | 36/36 | 12/12 | 25.0 / 25.6 N | 1.49 |
| C04 | 13/13 | 1/1 | 21.7 / 40.7 N | 0.65 |
| C05 | 3/3 | 1/1 | 15.2 / 15.7 N | 0.61 |

No 10 ms peak reaches 40 N; two raw peaks pass it, one in task 02 and one in C04 (Open problems). C04's row counts
seeds 100-109 too, each seed in its own process with `OMP_NUM_THREADS=3`, the 13 at once (its section). Tasks 02 and
03 also ran each seed in its own process with `OMP_NUM_THREADS=3`, up to 16 at once, with probes that only read the
state (02: the arm links' distances at every control step; 03: the start class after every move); their wall times
include the probes.

- Task 02's four `mixed-*-n12` episodes on seed 0 were run again once the fill kept their twelfth utensil in the
  bin (Start states). With eleven utensils all four had succeeded (2.4 / 3.3, 6.9 / 10.9, 0.3 / 0.8 and
  0.7 / 1.6 N); with twelve, `mixed-spoon-n12` fails (Open problems).
- Task 08's `llong-n4` and `llong-n8` were run again once the guard held the hand where it is measured. In the other
  42 episodes of task 08 the hand never felt 4 N (raw peaks up to 3.6 N), so the guard did nothing there and their
  verdicts are what the present code gives.
- The verdicts' `progress` was recorded one physics step before the checks were read: 18 of the 153 successful
  episodes show less than 1 because the stages they reached in their final step went unrecorded. The stages are now
  recorded on the state the checks see (`_update_stages`). Run again after that change, `collect_utensils-fork-n3`
  seed 0 gave the same 735 steps and peaks (0.4 / 0.76 N), with progress 1.0 instead of 0.75.

Each cell: the outcome (the failed checks in brackets), then the episode's peak wrist force averaged over 10 ms /
its raw peak over single 2 ms physics steps. Every episode ran with the pads' torsional friction (the base's
`PadTorsion`), from `--seed 0 --episodes 3`. Wall times (simulation and the expert's planning, the fill
excluded): CPU, `OMP_NUM_THREADS=4`, up to ten of this family's simulations at once next to the other families'.

### 02 `cb_retrieve_single_utensil_from_bin`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `horizontal-chopstick-n12` | **fail** (single_target_on_table), 3.5 / 3.5 N | ok, 1.8 / 2.0 N | ok, 0.3 / 0.4 N |
| `horizontal-chopstick-n14` | ok, 10.5 / 11.8 N | ok, 0.5 / 0.5 N | ok, 0.3 / 0.5 N |
| `horizontal-fork-n12` | ok, 8.3 / 9.0 N | ok, 1.2 / 1.6 N | ok, 1.0 / 1.8 N |
| `horizontal-fork-n14` | ok, 0.9 / 4.4 N | ok, 0.6 / 2.2 N | ok, 1.6 / 1.7 N |
| `horizontal-knife-n12` | ok, 6.7 / 10.5 N | **fail** (single_target_on_table), 11.7 / 15.2 N | **fail** (single_target_on_table), 6.4 / 8.1 N |
| `horizontal-knife-n14` | ok, 0.5 / 1.3 N | ok, 8.9 / 11.9 N | **fail** (single_target_on_table), 8.8 / 8.9 N |
| `horizontal-spoon-n12` | ok, 4.9 / 7.6 N | ok, 2.3 / 3.4 N | ok, 3.5 / 3.9 N |
| `horizontal-spoon-n14` | ok, 0.7 / 1.3 N | ok, 1.2 / 2.2 N | ok, 2.4 / 3.6 N |
| `mixed-chopstick-n12` | ok, 0.3 / 0.8 N | ok, 1.8 / 2.5 N | ok, 5.3 / 5.7 N |
| `mixed-chopstick-n14` | ok, 3.2 / 4.8 N | ok, 3.0 / 4.0 N | ok, 2.5 / 3.4 N |
| `mixed-chopstick-n20` | ok, 0.2 / 0.4 N | ok, 3.1 / 5.2 N | ok, 0.8 / 1.0 N |
| `mixed-fork-n12` | ok, 3.3 / 5.5 N | ok, 2.5 / 4.3 N | ok, 0.3 / 0.9 N |
| `mixed-fork-n14` | ok, 2.2 / 3.0 N | ok, 2.7 / 6.8 N | ok, 14.5 / 14.6 N |
| `mixed-fork-n20` | ok, 4.0 / 7.1 N | ok, 1.2 / 3.1 N | ok, 2.2 / 2.8 N |
| `mixed-knife-n12` | ok, 0.4 / 1.4 N | ok, 3.0 / 3.3 N | ok, 3.9 / 5.5 N |
| `mixed-knife-n14` | ok, 0.4 / 1.5 N | ok, 0.7 / 1.4 N | ok, 1.1 / 1.5 N |
| `mixed-knife-n20` | ok, 0.6 / 1.0 N | ok, 1.9 / 2.4 N | ok, 1.2 / 1.3 N |
| `mixed-spoon-n12` | **fail** (single_target_on_table), 1.1 / 2.3 N | **fail** (single_target_on_table), 14.7 / 20.8 N | ok, 1.4 / 2.4 N |
| `mixed-spoon-n14` | ok, 5.6 / 9.6 N | **fail** (single_target_on_table), 5.7 / 8.7 N | **fail** (single_target_on_table), 7.9 / 16.9 N |
| `mixed-spoon-n20` | ok, 11.6 / 51.0 N | ok, 2.0 / 2.8 N | **fail** (single_target_on_table), 10.1 / 11.9 N |
| `vertical-chopstick-n12` | ok, 9.4 / 11.7 N | ok, 8.1 / 15.2 N | ok, 0.9 / 1.6 N |
| `vertical-chopstick-n14` | ok, 6.0 / 13.0 N | ok, 4.6 / 6.8 N | ok, 8.9 / 18.9 N |
| `vertical-fork-n12` | ok, 8.8 / 11.3 N | ok, 6.2 / 9.7 N | ok, 2.0 / 2.5 N |
| `vertical-fork-n14` | ok, 8.4 / 9.8 N | ok, 4.4 / 8.7 N | **fail** (single_target_on_table), 22.9 / 24.8 N |
| `vertical-knife-n12` | **fail** (single_target_on_table, robot_stopped, robot_released), 8.1 / 10.1 N | ok, 1.8 / 4.6 N | **fail** (single_target_on_table), 27.7 / 30.0 N |
| `vertical-knife-n14` | ok, 14.0 / 14.4 N | **fail** (single_target_on_table), 5.0 / 6.7 N | ok, 18.6 / 19.3 N |
| `vertical-spoon-n12` | **fail** (single_target_on_table), 14.4 / 19.4 N | ok, 12.3 / 21.0 N | ok, 1.5 / 3.0 N |
| `vertical-spoon-n14` | **fail** (single_target_on_table), 5.0 / 11.4 N | ok, 1.6 / 2.8 N | **fail** (single_target_on_table), 4.7 / 12.4 N |

### 03 `cb_retrieve_single_fastener_from_bin`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `l6p5-n9` | **fail** (single_target_on_table), 12.6 / 16.6 N | ok, 4.5 / 7.4 N | ok, 3.7 / 3.8 N |
| `l6p5-n12` | **fail** (single_target_on_table), 12.2 / 12.4 N | ok, 0.1 / 0.2 N | ok, 5.8 / 7.2 N |
| `l7-n9` | **fail** (single_target_on_table), 4.5 / 7.5 N | ok, 4.7 / 7.8 N | ok, 1.1 / 1.3 N |
| `l7-n12` | **fail** (single_target_on_table), 3.7 / 4.0 N | ok, 0.1 / 0.2 N | **fail** (single_target_on_table), 7.6 / 15.2 N |
| `l7p5-n9` | ok, 14.9 / 25.9 N | ok, 0.9 / 1.7 N | ok, 0.5 / 0.6 N |
| `l7p5-n12` | ok, 1.0 / 1.0 N | ok, 0.0 / 0.0 N | ok, 0.7 / 1.2 N |
| `l8-n9` | **fail** (single_target_on_table), 14.7 / 25.2 N | ok, 5.9 / 8.8 N | ok, 1.3 / 1.4 N |
| `l8-n12` | ok, 0.1 / 0.4 N | ok, 6.1 / 9.9 N | ok, 2.3 / 3.4 N |
| `l9-n9` | ok, 0.9 / 1.0 N | **fail** (single_target_on_table), 11.0 / 11.1 N | ok, 1.3 / 1.8 N |
| `l9-n12` | ok, 0.3 / 0.6 N | ok, 0.1 / 0.2 N | ok, 0.2 / 0.2 N |
| `llong-n9` | ok, 0.3 / 0.4 N | ok, 0.3 / 1.0 N | ok, 0.2 / 0.2 N |
| `llong-n12` | ok, 0.7 / 1.0 N | ok, 0.3 / 0.3 N | ok, 0.2 / 0.3 N |
| `nut-n9` | **fail** (single_target_on_table), 0.0 / 0.0 N | ok, 4.5 / 9.0 N | **fail** (single_target_on_table), 8.4 / 8.9 N |
| `nut-n12` | **fail** (single_target_on_table), 7.3 / 9.7 N | ok, 0.0 / 0.1 N | **fail** (single_target_on_table), 0.6 / 1.5 N |

### 07 `cb_collect_utensils`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `chopstick-n3` | ok, 13.9 / 14.4 N | ok, 8.9 / 9.1 N | ok, 6.1 / 7.0 N |
| `chopstick-n6` | ok, 15.2 / 15.6 N | ok, 12.9 / 13.3 N | ok, 9.0 / 9.3 N |
| `fork-n3` | ok, 0.4 / 0.8 N | ok, 0.5 / 0.5 N | ok, 0.2 / 0.7 N |
| `fork-n6` | ok, 0.3 / 0.6 N | ok, 0.5 / 0.6 N | ok, 0.5 / 0.9 N |
| `knife-n3` | ok, 13.7 / 14.1 N | ok, 10.7 / 15.1 N | ok, 6.8 / 7.4 N |
| `knife-n6` | ok, 14.3 / 14.7 N | ok, 10.7 / 14.2 N | ok, 9.3 / 9.6 N |
| `mixed-n3` | ok, 14.1 / 14.5 N | ok, 4.6 / 5.5 N | ok, 6.8 / 7.4 N |
| `mixed-n6` | ok, 15.1 / 15.6 N | ok, 10.4 / 10.7 N | ok, 9.3 / 9.7 N |
| `spoon-n3` | ok, 2.4 / 2.8 N | ok, 2.5 / 4.0 N | ok, 2.5 / 4.2 N |
| `spoon-n6` | ok, 2.3 / 3.0 N | ok, 2.4 / 4.3 N | ok, 3.0 / 3.9 N |

### 08 `cb_collect_fasteners`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `l6p5-n4` | ok, 0.1 / 0.2 N | ok, 0.1 / 0.2 N | ok, 0.1 / 0.1 N |
| `l6p5-n8` | ok, 0.1 / 0.3 N | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N |
| `l7-n4` | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N | ok, 0.1 / 0.2 N |
| `l7-n8` | ok, 0.2 / 0.3 N | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N |
| `l7p5-n4` | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N | ok, 0.1 / 0.2 N |
| `l7p5-n8` | ok, 0.1 / 0.3 N | ok, 0.1 / 0.3 N | ok, 0.1 / 0.3 N |
| `l8-n4` | ok, 0.1 / 0.2 N | ok, 0.1 / 0.2 N | ok, 0.2 / 0.4 N |
| `l8-n8` | ok, 0.1 / 0.2 N | ok, 0.1 / 0.2 N | ok, 0.3 / 0.4 N |
| `l9-n4` | ok, 0.1 / 0.2 N | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N |
| `l9-n8` | ok, 0.2 / 0.3 N | ok, 0.1 / 0.3 N | ok, 0.1 / 0.2 N |
| `llong-n4` | ok, 11.9 / 13.7 N | ok, 8.5 / 12.4 N | ok, 9.2 / 17.0 N |
| `llong-n8` | ok, 9.1 / 10.4 N | ok, 8.2 / 12.8 N | ok, 30.6 / 37.0 N |
| `mixed-n4` | ok, 0.1 / 0.6 N | ok, 0.1 / 0.2 N | ok, 0.1 / 0.5 N |
| `mixed-n8` | ok, 0.1 / 0.6 N | ok, 0.6 / 1.1 N | ok, 0.1 / 0.5 N |
| `nut-n4` | ok, 0.6 / 1.0 N | ok, 0.1 / 0.5 N | ok, 1.5 / 3.6 N |
| `nut-n8` | ok, 0.4 / 1.1 N | ok, 1.0 / 1.9 N | ok, 0.8 / 1.1 N |

### 10 `cb_place_utensil_into_bin`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `chopstick-horizontal` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `chopstick-mixed` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.6 N | ok, 0.1 / 0.1 N |
| `chopstick-vertical` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `fork-horizontal` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `fork-mixed` | ok, 0.1 / 0.1 N | ok, 25.0 / 25.6 N | ok, 18.6 / 25.5 N |
| `fork-vertical` | ok, 0.1 / 0.2 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.2 N |
| `knife-horizontal` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `knife-mixed` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `knife-vertical` | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |
| `spoon-horizontal` | ok, 0.1 / 0.3 N | ok, 0.1 / 0.4 N | ok, 0.2 / 0.7 N |
| `spoon-mixed` | ok, 0.1 / 0.4 N | ok, 16.4 / 17.0 N | ok, 0.9 / 1.1 N |
| `spoon-vertical` | ok, 0.2 / 0.6 N | ok, 0.1 / 0.1 N | ok, 0.1 / 0.1 N |

### C04 `cb_sort_utensils`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `(default)` | ok, 6.7 / 8.6 N | ok, 4.9 / 7.9 N | ok, 8.1 / 13.8 N |

These three come from earlier code, as do seeds 100-109 (all ok, up to 21.7 / 40.7 N). With the starts at rest
(`START_REST`) and the expert of C04's section (the guards on the way to a pinch and on its close, the pile rules,
the let-go back-out, the fork rule, the guarded leaning pull, the ease-back's rise stop, the low pile tier, the wedge
release and the link 7 test), seeds 0-2 and 100-109 all succeed, up to 16.6 / 31.1 N.

### C05 `cb_sort_fasteners`

| variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `(default)` | ok, 15.2 / 15.7 N | ok, 10.2 / 12.4 N | ok, 9.2 / 9.3 N |

These three come from earlier code. With the starts at rest (`START_REST`) and the change for descents stopped on a
neighbour, seeds 0-2 and 100-109 all succeed (C05's section).

## Open problems

- **02: 68 of 84 episodes** (horizontal 20 of 24, mixed 31 of 36, vertical 17 of 24). Of the 16 failures, 5 never
  had a pinch on a copy that passed the planner's checks, and no move opened one: horizontal `chopstick-n12` seed 0,
  `knife-n12` seeds 1 and 2 and `knife-n14` seed 2 (below), and vertical `knife-n12` seed 2. In 10, every pinch on a
  copy missed or lost it (1 to 7 pinches each): 8 spoons (mixed `spoon-n12` seeds 0 and 1, `spoon-n14` seeds 1 and 2
  and `spoon-n20` seed 2, vertical `spoon-n12` seed 0 and `spoon-n14` seeds 0 and 2), vertical `fork-n14` seed 2 and
  vertical `knife-n14` seed 1. Vertical `knife-n12` seed 0 was laying the copy down when the 60 s ran out: its last
  pinch began with 19.8 s left. A spoon in the vertical or mixed bin is the worst target: 7 of 15 succeeded, against
  all 6 in the horizontal bin. Mixed `spoon-n12` seed 0 is a start whose fill now keeps its twelfth utensil (Start
  states); with eleven the episode had succeeded. With twelve, the expert pinched one spoon's upper end five times:
  two closes missed it, three held and were firmed up, and each pull along the spoon lost it. It stopped at 49.0 s,
  the time left covering no move.
- **02, a neighbour on a pad.** Counted before the four `mixed-*-n12` episodes of seed 0 were run again: of the
  126 pinches on a copy, 11 closed with another utensil on a pad as well, and all 11 missed (5 of them in vertical
  `spoon-n14` seed 2); of the 102 that closed on the copy alone, with it on both pads, 81 held.
- **02, a copy against the wall.** In horizontal `knife-n14` seed 2 the knife lay with no room on one side and 1.9 mm
  on the other, so no pinch across it fitted. The first two `dig` pinches on the chopstick most in the way missed
  (pushing 42.0 and 47.9), four rolls left the knife no room on either side, and the third held at 42.75 s, too late:
  the episode ended at 51.65 s.
- **02, raw peak over 40 N.** Mixed `spoon-n20` seed 0 (11.6 / 51.0 N, a success): at 9.4 s, pulling the spoon out
  along its axis, the wrist read 51.0 N in a single physics step, the hand pushed down by 49 N with 67.6 N of
  contact on the spoon. Not traced further.
- **02, tipping towards the base.** `lay_down` prefers to tip a utensil towards the robot's base (its yaw cost), the
  way that takes the elbow to its joint limit: 15 of the 28 lay-downs logged with their yaw went so, and the four
  episodes in which two of the arm's links three or more apart came within 50 mm were all laying a utensil down so.
  The glide stop (`ArmPicker`) lets the utensil go before it lies; both times it came to rest on the table and the
  episode succeeded. A stop inside a carry (`travel`, which then goes on with its next leg) never came.
- **03: 31 of 42 episodes** (6 of 14 variants on every seed; by start class A1 27 of 28, A2 3 of 5, B 1 of 8, C 0
  of 1). Of the 11 failures, 4 stopped with fasteners out of the bin and too little time left for another move and
  their put-back (`l6p5-n12` seed 0, `l8-n9` seed 0, `l9-n9` seed 1, `nut-n12` seed 2), and 7 with nothing left to
  try since the last start over (`l6p5-n9` seed 0, `l7-n9` seed 0, `l7-n12` seeds 0 and 2, `nut-n9` seeds 0 and 2,
  `nut-n12` seed 0). B and C are the measured limits (Classes, under task 03); in a C start no pinch fits the bin
  (Reach, under task 03), and ContactBench leaves the task out for that reason.
- **C04: slow pile picks.** 13 of 13 succeed, in 138-213 s (median 171 s) of the 331 s horizon. Picks in the pile
  that get nothing out take a part of that: seed 0 spent 58 s on 8 such picks of its 15 (fork_0 four times), seed 105
  61 s on 8 of 15 and seed 107 48 s on 5 of 11 (fork_0 four times). A utensil whose every pinch `arm_free` leaves out
  waits for a stir (in an earlier expert, seed 107's knife_0, lodged in the pile bin with its lowest point 54 mm up
  and its pinches 56-58 deg from straight down, got a pinch at 38 deg after one stir); after three stirs, or a stir
  with nothing to nudge, only the clearance is relaxed (`PILE_CLEAR_LOW`), not `arm_free`, and with no pinch then the
  expert stops. Not traced yet.
- **C04, raw peak 40.7 N** in seed 103 of the earlier code (21.7 N over 10 ms; Results): at 113.5 s, while the
  fingers closed on spoon_1 in the pile 56 mm deep across 25.5 mm (a pinch the weak check then let go), one pad
  pressed the spoon with 11.4 N while the other had 1.5 N; the wrist read 6.6-10.0 N at the control steps around
  it. A re-run with a probe that only reads state gave the same trace and peaks. With the present code and the
  starts at rest, seed 103 peaks at 5.7 / 9.0 N.
- **C04, not handled.** A utensil that comes to rest in the 52 mm gap between two sorting bins has no pinch and is
  not raked out (v13 seed 0 ended so; the slanted tip pinch that dropped it there now scores less, `TIP_COST`). A
  level hold (a utensil stood up from the table) reaches only places with link 7 0.34-0.70 m from the shoulder. The
  wrist's sensor does not see the arm's links: the expert keeps them clear by geometry (`base_dist`, `shoulder_dist`,
  `arm_free`, `link7_rule`) and the arm probe checks it. The grip numbers (`WEAK_N`, `EXTRACT_N`, `kind_cost`) come
  from the pile with the present contact settings; measure them again after a change there. A fork that comes to lean
  on its tines by itself is still pinched on its upper end as it leans and put in tines first: the head-up rule is in
  the stand-up only. In the 36 runs on seeds 0-4, 6 and 100-129 four utensils came to lean on a bin by themselves, on
  seeds 101 (spoon_1), 125 (spoon_1, lost turning it upright, and fork_1, head up) and 127 (knife_1, lost from a
  pull); no fork leaned on its tines. With the guarded leaning pull, seed 101's spoon_1 and seed 127's knife_1 came
  out at their first pulls (50 of 50 mm, at 2.59 and 0.99 N). Seed 125's spoon_1, leaning bowl up on the pile bin
  from outside it, never did, a known limit. Every pinch it got was at the bowl's end, which rested on the bin's rim
  (3-4 mm from the tip before the first pull, 14-18 mm after it): the spoon reached only the far 10-33 mm of the
  67 mm pads. Five pulls stopped 3-25 mm up (three lost it, two stopped on the force); in the first the spoon's foot
  stayed on the table and the spoon turned about it (from 54.8 to 50.6 deg off the vertical) while the pads slid off
  the bowl's tip, clear of it after nine control steps. Three grabs did not hold: on one side of each close the spoon
  met the pad only in its last 1.2-2.2 mm and touched that finger's frame (0.1-0.5 mm into it), which the pad test
  does not count, and that pad read 0 N, the other 1.8-10.0 N. The expert stopped with the spoon there (269.0 s,
  `nothing to do`). The expert this one replaces got it out only by accident: at 241.45 s a close that did not hold
  pushed it 23 mm and turned it 40 deg, off the bin and flat on the table, and the lying pick held it at the first
  close (249.9 s).
- **C04, a fork let go tines first.** On a debug start with a fork leaning on a bin, handle up, the fork came out at
  its first pull (50 of 50 mm, 0.56 N) and, held by its handle, was put into the empty fork bin tines first (above).
  Let go at 21.10 s, it fell to the bin's floor and spun up: 0.16 m/s at 21.20 s, 0.6 m/s at 21.25 s, 3.8 m/s and
  96.6 rad/s at 21.30 s, 7.5 m/s and 327.8 rad/s at 21.35 s; at 21.40 s the solver's state was absurd (the fork 13 km
  away), and the environment reset itself at 21.45 s, failing the episode. The wrist read 0 N through it (the
  episode's peak 2.4 / 11.9 N, in the pick at 10.3 s). The same start with the pile picked first puts the fork in the
  same way and succeeds, and no natural run failed so.
- **C04, a leaning fork with no pinch left.** On a debug start with fork_0 leaning 53 deg on sorting bin 4's outer
  wall, handle up, the leaning picks' plans kept 18 of 237, 16 of 247, 16 of 246 and 2 of 213 pinches clear of the
  bins along the pull (`pull_clear`), fewer as the misses were planned around: two closes that did not hold it, a
  pull stopped 3 mm up at a change of 14.4 N and one that lost it 3 mm up. The fifth plan kept none of 169, every
  pinch left bringing the closed gripper within 0.5 mm of the bin on the way up, and the expert stopped with the fork
  outside its bin (183.6 s; 16.1 / 23.8 N, letting go after the stopped pulls). Without the path test that start
  fails too, the fork still out when its 8 picks are used.
- **C04, a fork lowered beside the other.** On a debug start (seed 0, a dev copy of the expert, fork_0 leaning 50 deg
  on a sorting bin's outer wall), the leaning picks knocked the fork flat; it was picked lying, stood up and lowered
  into the fork bin, where fork_1 stood. Each of the three descents (`put_in`, guarded at 4 N and read once per
  control step) stopped only after the step in which a finger's frame struck fork_1: 72.5, 65.1 and 59.1 N, the hand
  5.5-5.8 mm behind its target before that step and 7.1-7.9 mm after it (up to 73.8 / 76.3 N at the wrist); the third
  let it go inside and the episode succeeded. A second came from another debug start (seed 0, this expert, fork_0
  leaning 53 deg on sorting bin 4's outer wall, handle up; its put-in and carry are those of the table's expert): as
  the hand came over the pocket beside fork_1, the left finger's frame struck fork_1 with 64.4 N, 55.8 / 64.1 N at
  the wrist, and the settle that follows, guarded and read once per control step, stopped at 17.5 N; four descents
  then stopped short of inside (8.3-16.5 N over 10 ms), and on a carry over its bin the fork slipped from the pads
  into it, the episode succeeding at 326.4 s. No natural run struck so: the forks stood up from the table on seeds 3,
  107, 115 and 125 went in at their first descent, none stopped. The once-per-step reading does show in natural runs
  under 40 N: on seed 123 knife_0's first descent into its bin stopped, not inside, at 19.0 / 24.4 N (knife_0 on the
  hand with 21.3 N), and the second went in.
- **C04, the set-down's tip.** A utensil that no bin takes is carried upright over a free place on the table, lowered
  until it touches and tipped about its lowest point towards where it is to lie, in 3 deg steps up to 30 deg, each
  guarded at 3 N and read once per control step, with the gripper kept 6 mm over the table but not tested against the
  bins, then let go to fall over (`set_down`). On a debug start (seed 0, a fork leaning on a bin, with a dev copy
  whose turn upright was guarded), the fork came out of the pads in the tip, the freed hand caught up the 6-8 mm it
  ran behind in one step, and a finger's frame struck a sorting bin with 151 N (130.4 N over 10 ms, 133 N raw at the
  wrist). In the 13 runs above and 23 more on seeds 3, 4, 6 and 110-129 no utensil was set down.
- **C04, a caught pair.** Seed 117 reaches the 331 s horizon with spoon_1 on the table and fork_0 in the hand on its
  way to its bin; this expert and the one it replaces give the same state at every control step up to it. spoon_1,
  pulled out at 53.5 s, was lost turning it upright at 58.9 s and lay on the table from 59.8 s. A utensil outside the
  bins is planned only in a round where no utensil standing in a bin has a pinch, and in all 24 rounds after, one
  had. From 216.4 s only fork_0 and knife_1 stood in the pile bin, parallel within 2 deg, leaning 27-31 deg, their
  axes 6-9 mm apart, the knife against the fork's head. Each pull of one lifted the other with it through their
  contact (3-100 N between them over a pull; the robot touched the one lifted in 2 of the 16 pulls, at most 0.9 and
  4.9 N), and the pull stopped on it: 11 such drags in 95 s. A drag costs the utensil 1.4 in rank and its grasp point
  is planned around, but only pinches not taken put a utensil back (`DEPRIO_SKIPS`): nothing remembers that a
  utensil's pulls drag. fork_0 came out at 320.8 s, after the knife had slid 6 mm down it and the fork had turned
  about 60 deg about its axis, and the horizon came at 10.7 / 20.4 N; with no limit on its length the run succeeds at
  408.0 s (26.5 / 41.1 N). From that state a probe nudged the pair with the pile's stir after each drag stop (both of
  them, the one lifted or the one pulled; from 216, 236, 265 or 275 s): none of the 38 stirs (5.6-8.7 s each, the
  hand at most 3.6 N) parted them, still touching after every one at 3.3-12.2 N on 5-11 points, their axes 7.0-8.6 mm
  apart, and 34 of the 35 pulls that followed dragged again (20.4-21.6 mm); the other, knife_1's, came out with
  fork_0 rising 8 mm, a pile rule having left fork_0's pinch out, and that run too ended at the horizon.
