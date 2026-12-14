# Thread and dial tasks (`dexsuite/environments/single/contactbench/threads.py`)

Three thread tasks use the kit's installed threaded pairs (`cb.installed`): the bottle and its cap, the socket and a
bulb, and the toy assembly block's long bolt and its nut. The fourth task is a dial. The static part (bottle, socket,
or the block with the bolt captive in it) stands on the table, its thread axis drawn uniformly in the paper's
0.15 x 0.15 m square around (0.45, 0) m. The block also gets a yaw of +-15 deg. The moving part is on the kit's
helical joint. Nothing is welded or kinematic: the part turns on its thread through contact with the pads. The thread
start's switch below is the one documented exception.

## Env names

An env name is `cb_<task>` followed by variant tokens, each after a `-`, for example
`cb_install_light_bulb-bulb2-d45-t3p5`:

- `cb_` marks a ContactBench task (DexSuite registers every class of this family as `cb_<TASK>`).
- `<task>` is ContactBench's task name: `put_bottle_cap_onto_bottle`, `install_light_bulb`, `thread_nut_onto_screw`,
  `turn_dial_to_target_position`. Each task's section below gives its website and paper numbers.
- Each token picks one value on one of the task's variation axes (ContactBench's website "variations"). The tokens
  may come in any order and in either case. An axis left out takes its default. An unknown token, two tokens on one
  axis, or a combination the task cannot build is rejected by `ds.make` before anything is built.
- The canonical name, used in the verdict files, lists one token per axis in the axis order:
  `cb_put_bottle_cap_onto_bottle-bottle1-t2`, `cb_install_light_bulb-bulb1-d55-t2`,
  `cb_turn_dial_to_target_position-push-flat-to90`.
- Token formats: `t2p5` is 2.5 revolutions (`p` for the decimal point); `d55` is a 55 mm diameter; `to90` is a
  90 deg target.

## Shared physics

- Thread friction is `cb.ThreadFriction`, set every physics step: load-dependent Coulomb friction, with the preload
  kept after tightening. A tightened part therefore holds by thread friction alone, and an engaged part does not
  back-drive while the hand is open between strokes; the kit's thread is self-locking.
- The UMI's pads use the base's pad model (`_base.py`): a 10 ms contact time constant, friction 1.4, Genesis's
  no-slip pass (40 iterations), and torsional friction (`PadTorsion`, on by default). For each pad and each part it
  touches, the torque about the contact normal is at most 5 mm times the normal force (ContactBench's MuJoCo condim
  4, mu_torsional 0.005 m). Below that limit a spring-damper holds the twist. A part pinched on a round section (the
  bulbs' globes, the caps) therefore no longer pivots freely about the line between the pads. The spring lets go of a
  wind-up only on a free part that touches nothing but the gripper, once the pads' contacts have held against it for
  50 ms. Anywhere else it keeps its torque until the part turns or the pads open. In these tasks the release does not
  act: a thread part sits on its start or its thread the whole time, and the dial's knob is on a hinge. The base's
  earlier versions let go on a seated part, and that tilted bulbs 2 and 3 by 1.0-1.4 deg in their sockets, past the
  start's 0.75 deg, so their threads never caught.
- Horizon: 3000 control steps (150 s, ContactBench's time cap) for the thread tasks, 600 (30 s) for the dial.

## The thread start

This is a documented mechanism, the brief's one exception. Genesis's convex collision pieces cannot follow a thread
start. Lowered coaxially, a free part's pieces rest on the static part's up to 2.8 mm above the CAD thread end, at
every phase, because the hulls fill the grooves (measured on every pair). The scene therefore holds three copies of
the installed file:

- the static part alone, fixed;
- the moving part free (the same body, collision pieces and inertia, on a free joint);
- the installed pair, parked off the table.

After each physics step the free part is switched onto the installed joint when all of these hold:

- it sits on the thread start: the static part carries at least half its weight;
- it is coaxial: axis within the pair's radial clearance (0.29-0.31 mm), tilt under 0.75 deg, its lowest thread at
  most 5 mm above the CAD thread end;
- it is turned the engaging way (clockwise from its free end) at 0.05 rad/s or more;
- the helix at its yaw (nearest turn) is at most 0.30 mm lower or 0.45 mm higher than the part, and the part's axis
  offset and that height mismatch together are at most 0.48 mm. This is the click of two thread starts meeting.

A part resting on the thread start meets the helix once a turn as it turns. A part already following the thread on
the hull pieces (turning and sinking with the lead) runs below the CAD helix; the kit's thread has 2.9 mm of axial
play. On the seed-2 starts of the 2-revolution pairs it ran 0.20-0.46 mm below:

- with the first window (the helix at most 0.05 mm higher), none of those starts engaged;
- at 0.30 mm, two still did not: bulb 1 at 55 mm and bulb 2 at 45 mm. They followed the thread 0.35-0.46 mm below the
  helix until the stroke ran out, the stroke's end turned them back, and every retry ended off the axis;
- at 0.45 mm they engage at the first meeting. The 0.48 mm bound on the switch keeps it under the brief's 0.5 mm.

Then the installed pair takes the static copy's frame and is set to the part's yaw, height and turning speed. The
switch moves the part by its axis offset and height mismatch (at most 0.48 mm together) and its tilt (under 0.75
deg). The pads hold it through the switch. Turned back 5 deg past the capture, the part comes off the thread: the
free copy takes the installed part's pose. Released this way, cap bottle 1 (t3p5, seed 100, before the strokes held
an engaged part; see the thread experts) moved 0.4 mm sideways in the first 0.04 s. In the next 0.12 s it moved 4.9
mm off the axis and 1.25 mm up, turning at up to 1.8 rad/s. It touched only the pads (5.5-6 N each), and the static
part carried nothing for 0.38 s, so this was not an overlap of the hulls. The hand moved it: the cap, free and off
the axis again, made the stroke hold, which set the yaw command back onto the cap at once (13 deg in one control
step), and the IK fell 5 mm behind. The installed slide's upper limit is 5 mm above the CAD thread end so that the
helix reaches the rest height. The lead, the seat and the friction are the kit's. A slide the kit tops up with
armature for a rigid tool's drive runs as built and damped, since here the pads turn the part (the nut's; see
`cb_thread_nut_onto_screw`). The price is up to half a turn more from the capture to the seat. Tests cover the
capture, each refusal (off axis, tilted, not turning, turned the loosening way, helix too high or too low, hanging in
the pinch), the jump bound and the release; the capture and the release also on the nut's pair (the switch moved the
nut 0.1 mm), and the nut's slide as built and damped.

## The start and the holding probe

The start is ContactBench's in-hand start:

- The part is pinched above the static part, coaxial within 1 mm, its lowest point 4 mm above the static part's top,
  at a random thread phase. The nut instead starts 0.6 turn onto the bolt's first thread.
- Joint 7 starts at -2.80 rad (its limit is -2.90), so the first clockwise stroke is long. The IK's start guess has
  the elbow swung out, so the strokes do not swing the arm through the shoulder.
- The fingers close on the part at reset: targets 4 mm inside the touch at 5000 N/m, giving 2.5-7 N per pad.

The holding probe is ContactBench's. It starts once the part is seated and the robot has been clear and still for
0.4 s. Clear means no gripper contact over 0.05 N, with the grasp point 50 mm above where the robot last touched
anything; still means under 1 mm/s. The probe applies 10 mN.m about the axis the loosening way for 1 s, then the
tightening way for 1 s. The part must turn less than 1 deg peak to peak in each window.

## `cb_put_bottle_cap_onto_bottle` (website 19, paper 19)

Grammar: `cb_put_bottle_cap_onto_bottle[-bottle1|-bottle2|-bottle3][-t2|-t2p5|-t3|-t3p5|-t4]`; defaults `bottle1`,
`t2`. Tokens:

- "Object geometry": `bottle1` `bottle2` `bottle3`, the kit's Bottle 1, 2, 3 with their caps.
- "Amount of rotation to tighten": `t2` `t2p5` `t3` `t3p5` `t4`, the kit's thread variants of 2, 2.5, 3, 3.5 or 4
  revolutions from the thread end to the seat.

15 variants.

Task: the cap starts in the hand above the open bottle. Screw it on, tighten it, let go and move away. The pads
pinch the cap's side, the fingertips 1 mm above the skirt's rim.

Checks:

- `held_in_hand_at_start`: over the first 0.5 s, each pad's mean force over 2 N and the cap dropped less than 1 mm.
- `cap_threaded_on`: engaged through the capture and turned on at least half the kit's revolutions.
- `seated_and_tightened`: on its seat with at least 1 N of preload.
- `stationary_under_small_torque`: the probe passed.
- `real_finger_grasp`: each pad's mean force over 1 N while the cap turned at 0.1 rad/s or more.
- `released_and_clear`: clear and still for 0.4 s.

Stages: thread engaged, seated and tightened, released and clear, holds the small torque.

## `cb_install_light_bulb` (website 32, paper 31)

Grammar:
`cb_install_light_bulb[-bulb1|-bulb2|-bulb3][-d45|-d50|-d55|-d60|-d65|-d70|-d80|-d90][-t2|-t2p5|-t3|-t3p5|-t4]`.
Tokens:

- "Object geometry": `bulb1` `bulb2` `bulb3`, the kit's Lightbulb 1, 2, 3 (the socket is the kit's
  `lightbulb_slot`).
- "Lightbulb geometry", the kit's bulb diameters: `d55` `d60` `d65` for bulb 1, `d45` `d50` `d55` for bulb 2, `d70`
  `d80` `d90` for bulb 3.
- The turns, as for the cap.

Defaults: `bulb1` with `d55`; a bulb named alone takes ContactBench's diameter (bulb 2: 50, bulb 3: 70 mm), and a
diameter named alone takes the first bulb that has it. 45 variants (9 bulbs x 5 turns).

Task: as for the cap. The pads pinch the bulb at its widest section (bulbs 1 and 2: the globe's equator; bulb 3: the
reflector's rim), with the fingertips at least 5 mm above the socket's top once the bulb is seated.

Checks: as for the cap, with `bulb_threaded_in`. For `d90`, `turned_by_contact` takes the place of
`held_in_hand_at_start` and `real_finger_grasp` (below).

Bulb 3's 80 and 90 mm reflectors need a 79.03 and an 88.71 mm grip, and the UMI opens to 79.4 mm. ContactBench's
`measure_pair` rejects both; here both are valid names.

- `d80`: the hand starts tilted 15 deg about the axis across its closing axis (`BULB_LEAN`). Along the tilted closing
  axis the reflector is 76.88 mm across, with the lower pad on the reflector 9 mm below the rim and the upper one on
  the rim. Level, the pads would have 0.2 mm a side to open between strokes; tilted, they have 1.3 mm. (Across the
  reflector's convex hull: 77.95 mm at 10 deg, 76.37 mm at 20 deg. On t2, seed 0, the bulb was seated with a 29.6 N
  peak at 10 deg and 10.6 N at 15 deg.) The expert keeps the tilt and backs the open hand off between strokes (see
  the thread experts).
- `d90`: no pinch of the UMI fits (`BULB_NO_PINCH`). The bulb starts half a turn onto the socket's thread, upright,
  with the open hand's fingertips 5 mm above its top. Dropped free onto the thread start, it lay down within 0.5 s.
  That start counts as the thread's capture: `bulb_threaded_in` asks for one, and a part that starts engaged has no
  capture of its own. The expert screws the bulb in without a grasp. It presses a finger frame's tip on the bulb's
  top and turns the wrist (step 6). `held_in_hand_at_start` and `real_finger_grasp` ask for a pinch, so for this bulb
  `turned_by_contact` replaces them. That check looks at every physics step on which the bulb turns. On steps where
  the robot's contact forces on the bulb sum to 1 N or more (`PRESS_N`; the bulb weighs 0.76 N) and the bulb turns
  the tightening way at 0.1 rad/s or more, the turn is added up. That sum must reach the revolutions
  `bulb_threaded_in` asks for (half the kit's). On steps where those forces sum to less than 1 N, the bulb must turn
  less than 1 deg in all. The holding probe's windows are left out of that second sum, because the probe turns the
  bulb on purpose and checks it itself. A bulb turned by anything but the robot's contact fails: in the test suite, a
  tightening torque on the bulb's hinge, with the open hand held 30 mm above, passes `bulb_threaded_in` and fails
  `turned_by_contact`. The check sees that contact and turning happen together, not that the contact does the
  turning; in this scene nothing else can turn the bulb. The other four checks are the other bulbs':
  `bulb_threaded_in`, `seated_and_tightened`, `stationary_under_small_torque` and `released_and_clear`.

Why no pinch fits the 90 mm reflector (rim radius 44.36 mm), measured on the reflector's convex hull and the UMI's
collision geometry:

- Through the axis, along a closing axis tilted below level, the reflector is 88.71 mm across level, 85.95 mm at
  15 deg, 84.50 at 20, 83.01 at 30, 82.97 at 35 (the least) and 83.74 at 45. The opening is 79.4 mm.
- Off the axis, across a chord, the pads meet the rim with their inner edges, because a body of revolution narrows
  away from its axis. The finger frames' convex hulls sit 0.25 mm behind the pad faces and reach 2 mm past the pads'
  edges at mid-pad (0.3-0.5 mm at the tips). The two fingers mirror each other, so one of them is always the wide
  one, and the frames reach the rim first. With a 75 mm chord set at reset, the frames took 15.9 and 16.4 N and the
  pads none; the bulb tilted 34 deg in 0.2 s and fell.
- From the side, the reflector is under 79 mm across from 17 mm below the rim down. There the pads meet the cone with
  their top edges, and the frames reach above them: frames 8.6 N each, pads 0 N. With the cone under the fingertips'
  last 7 mm, the pads took 4.5 and 6.5 N and the frames 2-4 N, and the bulb tilted 1.3 deg, past the thread start's
  0.75 deg. With the bulb seated, the arm's links 6 and 7 came 1.1-1.4 mm below the table top.

## `cb_thread_nut_onto_screw` (website 21, paper 20)

Grammar: `cb_thread_nut_onto_screw` (no tokens; the website lists no variations). 1 variant. The pair is the kit's
`toy_assembly_block` with `bolt-llong-nut`.

Task: the nut starts in the hand on the bolt, its bottom 1.5 mm (0.6 turn) onto the first thread. This is
ContactBench's start, the state right after a nut is started by feel. Turn it on until its threads are fully
engaged, let go and move away. The pads pinch two flats.

Checks:

- `held_in_hand_at_start`: over the first 0.7 s, each pad's largest force over 1 N and a drop under 1 mm.
- `threads_fully_engaged`: the whole nut on the bolt's full thread, its top face at or below the full-crest top (rise
  above the seat at most 15.18 mm, from ContactBench's `_nut_table_scene`).
- `nut_stays_put_after_release`: within 0.3 mm and 5 deg of where it was last touched.
- `real_finger_grasp`, as for the cap.
- `released_and_clear`: still for 1.2 s.

There is no probe. Stages: thread engaged, threads fully engaged, released and clear, stays put.

The pair's slide runs as built. The kit gives this pair's slide 100 g of armature, for the rigid tools that drive the
same nut, and changes the slide's limits so that the seat keeps its stiffness. Here the pads turn the nut, so the
runtime copy takes the armature off and restores the limits from the kit's conditioning (`as_built_slide`: solimp
0.9999, 4 ms; the seat's 596.5 N/mm on the nut's 0.95 g is unchanged). On seeds 0-2 and 100-109 the expert took
49.4-53.5 s with the slide as built (median 51.5 s), at 3.3-14.3 N windowed. With the 100 g it took 53.6-117.7 s
(median 87.3 s), at 10.2-27.2 N. On seed 0, in the second stroke, the pads went uneven (6.1 and 7.9 N) and the wrist
force rose from 2.0 to 11.4 N in 2 s, while the thread carried under 0.5 N. Past 8 N the expert's trim stops, so the
hand fell up to 3.6 mm behind sideways and the stroke ran at its slowest pace: the nut turned at 0.14 rad/s. As built
it turned at 0.70 rad/s there, with the pads at 5.8-6.3 N and the wrist force at 0.4-1.5 N. Two of the three regrasps
also loaded the nut axially at 10.6 and 11.3 N (as built: 2.9-3.3 N at each). Taking the armature's inertia out of
the thread friction's load, as the shared hook now does, changed neither: its share was under 0.15 N of up to 11.3 N,
and the 13 seeds took 53.8-114.3 s at up to 34.3 N.

The slide is also damped, 50 N s/m (`SLIDE_DAMPING`). Bare, the nut's 0.95 g on the soft helix moves far under a
small force: 0.3 N moves it about 1 mm in one 2 ms physics step. In the first stroke the trim stops past 8 N, and the
arm's lag pushes the engaged nut sideways. At a wrist force of 10-11 N the pads (about 8 N each) began to slip, and
in one step the nut slid 0.5-1.6 mm along the bolt without turning. In the next step the pads took 60-200 N (the
wrist up to 301 N raw), then read 0 for about 20 ms while the nut sprang back. In a start survey of seeds 0-399
(reset plus 0.7 s), 21 starts had a pad over 15 N, 8 of them over 60 N, and on 3 (seeds 68, 157 and 386) the nut
dropped 1.1-4.0 mm, which fails `held_in_hand_at_start`. In full episodes the jump is the episode's peak force, at
0.24-0.60 s on both pads: seeds 68, 157 and 386 failed only that check, at 39.0-60.1 N windowed (195-301 N raw), and
seeds 39, 112, 152, 376 and 380 succeeded at 20.7-42.5 N windowed (99-213 N raw). Genesis integrates joint damping
implicitly: in a step it adds c dt = 0.1 kg to the slide's mass (the kit's M_min), so the same 0.3 N moves the nut
0.012 mm. At the screwing speed (0.26 mm/s: the lead's 0.37 mm/rad at 0.70 rad/s) it costs 13 mN. Damped, all 400
starts held, with no pad over 11.4 N and no drop over 0.15 mm. Full episodes on seeds 39, 68, 152, 157, 376, 380 and
386 passed every check at 9.9-12.8 N windowed (13.0 N raw at most), and the slide moved under 0.05 mm in every step.
On 14 other seeds (0-2, 100-109 and 111) the times changed by at most 0.15 s and the windowed peaks by at most 0.7 N.
Less is not enough: on seed 157, 5 N s/m still jumped 0.22 mm (pads 39 N), and 10 g of armature in its place 0.13 mm
(pads 43 N). The caps' (4.8-14.4 g) and the bulbs' (36.7-65.1 g) slides are left as the kit built them. In 8 traced
runs the largest one-step move along an engaged slide was 0.003 mm on a cap and 0.011 mm on a bulb (during bulb 3's
127 N raw spike at 80 mm, a pad dragging on the seated bulb), and no cap's raw wrist force went over 22.9 N in 120
runs.

## Thread experts (`put_bottle_cap_onto_bottle.py`, `install_light_bulb.py`, `thread_nut_onto_screw.py`; `_threads.py`)

The strategy is ContactBench's in-hand thread expert, with every command closed on measured state:

1. **Centre and stand up.** The part's axis offset is integrated into the hand's target. Its lean is servoed into
   the hand's tilt, at most 3 deg each way: a lean along the closing axis tilts the hand about the axis across it,
   and a lean across the closing axis, past 0.3 deg, rolls the hand about the closing axis. The pinch holds the part
   rigidly both ways, about the closing axis through the pads' torsional friction. Without the roll, bulb 2 at 55 mm
   (t2, seed 101) leaned 1.2-1.7 deg across the closing axis from its first stroke on, and its thread did not engage
   in the 150 s episode. With the roll, its lean stayed under 0.3 deg and the thread engaged at 27 s.
2. **Lower onto the thread start** at 4 mm/s, then press lightly (0.5 N) through a vertical admittance. Settle
   until the part has sat coaxial and still for 0.3 s; set it down again if it sits off the axis.
3. **Strokes.** Grip at 6 N per pad (10 N once seated), set every step as an offset from the measured gap, since the
   UMI's pads give. Turn the wrist clockwise about the measured axis:
   - up to 40 deg/s, ramped over 0.3 s;
   - at most 12 deg ahead of the measured part, and slower while the grasp point's tracking error grows. An engaged
     part that falls further behind is waited for, not turned back. On cap bottle 1 (t3p5, seed 100) the pads
     slipped and the cap gave back 10 deg in 0.8 s; the bound turned the hand back with it until the thread start let
     the cap go, and the episode ran out of time. Waited for, the cap was seated in 117.9 s;
   - at 10 deg/s near the thread start's window, holding while the part is off the axis or tilted.

   The hand follows the helix down with no press once engaged. Between strokes it opens 5 mm a side, turns back at
   45 deg/s (smoothstep) and regrips. Bulb 3 at 80 mm is pinched with the hand tilted 15 deg, and its pads open only
   1.3 mm a side around the rim; turned back there, a pad caught the rim (17.6 N) and turned the bulb back up its
   thread. That hand therefore opens where it is (its tracking error taken into its target), centres itself on the
   bulb (midway between the bulb's extremes along the closing axis), backs off 60 mm along its approach axis and
   turns back. Over the swing's last 2 s it comes in again along the same line, giving sideways to any touch: the
   bulb is round, so the pads keep their clearance as the hand turns about its axis. While the hand slides along that
   axis, the trim takes only its error across the axis. It leaves the same way at the end, over 2 s (over 1.2 s, and
   before it opened where it was, it ran up to 1.3 mm off its approach axis, and its lower pad, which passes the rim
   on the way out, hit the seated bulb: 38 N, t2 and t2p5, seed 101). Measured on seeds 100-111 without the rest:
   - opened with the stroke's height lag in it (up to 6 mm), the hand took the lag out once the pads were open and
     rose along its tilted closing axis, its lower pad toward the reflector. That pad touched the reflector in 90 of
     268 regrasps (up to 127 N raw, 32.4 N windowed);
   - opened where it was, backing off, the trim spent its 5 mm/s on the arm's lag along the move (4.5 mm), and the
     lag across it (0.5-1.5 mm toward the upper pad) took the lower pad within 0.05 mm of the reflector (45 N raw);
   - opened where it was, up to 6 mm lower than the stroke's target, and backed off 50 mm from there, its lower pad
     passed within 0.4-1.2 mm of the bulb in the worst swings back and touched it twice (15.8 N raw; t2, seed
     102). Backed off from the stroke's target, 5 mm further, it had cleared the bulb in all 295 swings;
   - coming in over 1 s after the swing instead of in it, the lag taken into the trim carried the hand 7 mm past
     the move's end, onto the bulb (40 N raw).

   A swing back is never shorter than the come-in's 2 s: one of 11.5 deg, after a stroke that stalled, took 0.25 s,
   and the arm fell 29 mm behind. Back at the first grasp's height, a reset over 3 mm goes at 5 mm/s, giving sideways
   as the come-in does, and after it, or after a slowed swing, the pads close once the hand is within 1 mm of its
   target: along the tilted closing axis a mm of height moves 0.23-0.43 mm of clearance from one pad to the other,
   and over 0.3 s a 7 mm reset hit the bulb at 93-99 N raw.

   That hand's stroke on the thread that ends on its 300 deg turn goes on to joint 7's limit, 40 deg more, where the
   strokes after it would otherwise need one more to screw the bulb down: a regrasp costs 9 s, the longer swing back
   1 s. Without that and the come-in in the swing, the slowest seeds took 144-149 s of the 150 s. A free part is not
   let go: on the thread start it rests on the static part's pieces, and released there it slides off. Its first
   stroke therefore turns about a full turn (joint 7 to 155 deg), so the thread starts meet at any phase.

   A bulb's stroke under a hard contact (12 N on the gripper) holds its trim where it is. The family's bleed back to
   the trim at the last light contact pushed: on bulb 3 at 80 mm (t3, seed 112) that contact was 6.25 s and 128 deg
   of turn back, and bled back to it the wrist moved 4.4 mm along the closing axis into the loaded pad, whose finger
   stood on its open stop (13 to 55 N in 1.6 s; the run 108.6 N over 10 ms, 147.4 N raw). The stroke also gates the
   wrist force over 10 ms along the commanded closing axis and the axis: from 12 N along the first or 15 N along the
   second (off under 8 N) the turn and the height hold and the hand gives way to the force, the admittance's sideways
   offset taken into the command so that it turns with the hand; from 20 N in all the turn holds as well. A stroke
   that ends at 8 N or more along those two axes is unloaded before the pads open (to under 3 N, 0.5 s at most), and
   the open hand's moves after that pause and give way at 8 N. Without a push, a stroke's largest 10 ms force was
   12.0 N along the closing axis (a one-pad state, which the gate now cuts), 13.0 N along the axis (the screwing
   load) and 17.4 N in all, over 208 starts run to 8 s after the bulb engaged (bulb 3 at 80 mm at t2 to t4, bulb 2 at
   55 mm and bulb 3 at 70 mm at t2) and 18 full runs. With the gates, on all 210 starts (the two with a push among
   them) the trim held on 23, the gates fired on 2 and the unload on 2, and every bulb engaged; the 18 full runs and
   the two pushed seeds (seed 121 at t2 had pushed to 16.5 N) all passed, at 14.5 N or less over 10 ms (seed 112:
   13.2 N). Set to 4-6 N to test them, the gates fired 39 times on 3 seeds and the force fell every time.
4. **Recovery.** A free part's stroke that runs out of wrist range lifts the part 1.5 mm and turns it back in the
   hand at 20 deg/s (at 45 deg/s a pinched globe swings 5-13 deg about the pinch line). A stroke stalled on the
   thread start turns the part back 45 deg and tries again, at most 4 times. Stalled means under 1 deg in 1.5 s, or
   in 3 s within a tenth of a lead below the capture's window, where a free part climbing onto the thread creeps at
   0.7-1 deg/s (with 1.5 s there, bulb 1 at 55 mm, seed 2, stalled 0.3 mm short of the window, was turned back and
   never caught). A part stalled there is turned on instead: lifted 1.5 mm, turned to where it is 0.2 mm under the
   helix, and set down. Bulb 3 at 80 mm (t2, seed 102) rested 0.65-0.72 mm under the helix there, 15-20 deg short of
   the window. Turned on along the thread start, it was pushed 1-8 mm off the axis every time; turned back, it
   stalled at the same place again, and its thread never engaged in the 150 s. Set down ahead, it was centred again
   and its thread engaged 9 s after the stall, at 44 s. After a rewind the hand regrips an engaged part where the
   first stroke started, not where the last one did: from where the bulb was set down, joint 7 had room for 80 deg a
   stroke, and at 150 s the bulb was still 3.8 mm above its seat. Regripped at the first stroke's start, it was
   seated and tightened, and the episode took 108.7 s. The budget is 16 strokes (ContactBench's).

   A free bulb's stroke is bounded at the socket's thread start, which can hold it there (`Bulb.free_stroke`).
   Measured on seed 100 with the start's thread phase set to 0 and 15 deg (t4), and on seed 2 with it shifted
   (bulb 3 at 80 mm, t2):
   - bulbs 2 and 3 stalled 0.25-0.39 mm under the capture's window at t4, just past a tenth of a lead (0.23 mm),
     and bulb 3 at 80 mm 0.47-0.49 mm under it at t2 (a tenth: 0.47 mm), and were turned back 45 deg to stall at the
     same place again; bulb 1 stalled 0.09-0.23 mm under it at t4 and was turned on;
   - bulb 3 at 80 mm (t4) rocked a degree each way through the holds, which restart the stall's clock, for 14 s;
   - bulb 3 at 80 mm (t2) was pushed 1-2 mm off the axis past the window, where the capture cannot take it, and
     never engaged.

   A free bulb at the thread start (from 0.5 mm under the capture's window to its top) is now set down again where
   it is (lifted, centred while it hangs, lowered) when it turns on less than 2 deg in 3 s, its holds counted, when
   its axis is two radial clearances off for 0.3 s, or when its stroke stalls there, at most twice a stroke. Stuck
   once more, the stroke stalls, and a stall up to 0.5 mm under the window is turned on into it as above. A stroke
   that has kept a free bulb near the thread start 20 s in all stalls too: in 108 starts (seeds 1-2 and 100-114,
   every pinched bulb and thread length) the strokes that engaged spent at most 15 s there. In a free bulb's stroke
   the yaw command also turns back at most 30 deg from the furthest it has turned on (`Bulb.step`). A hold takes the
   command back at once to the part, which the lead bound lets trail it by 12 deg: on bulb 3 at 70 mm (t4, seed 100,
   phase 15 deg) that step turned the hand back past the bulb, the hold and the lead bound followed it back at
   76 deg/s for 164 deg, and the bulb was thrown off the thread start (197 N raw) and never engaged. In the 224
   other probe runs the command turned back at most 27 deg. In the 108 starts these fire on 1. On the 13 starts
   where they fire, 9 of the 10 that engaged before engage up to 12.9 s sooner (at 13-23 s from the start, against
   15-31 s), and one 8.9 s later, at 53.8 s (bulb 3 at 80 mm, t2, phase shifted 20 deg: set down where it was
   twice, where the turn-on had engaged it); the 3 that never engaged now do, at 43-49 s. The thrown bulb, turned
   back 30 deg, found stuck and set down again, peaks at 14.6 N raw.

   A free bulb can also hang cocked in the pinch, or be carried off the axis by a turn in the hand. Bulb 2 at 55 mm
   is pinched at its equator, its centre of mass 2.2-4.5 mm above the pinch line. On seed 101 with the start's thread
   phase set to 90 deg (t2), its first contact on the thread start's crest tipped it across the closing axis, the
   hand's roll ran to its 3 deg limit, and the bulb hung 1.26-1.29 deg tilted after each of its first 8 reseats, past
   the capture's 0.75 deg. Each reseat also restarted the stroke's stuck clock: the bulb was set down 28 times in 150
   s, up to 3 times at each place, and never engaged. A free part's trim centres the part, not the grasp point, so
   the grasp point drifts off its command, and a turn of a in the hand carries the part up to about 2 sin(a/2) times
   that off the axis. On 12 free turns on dev starts (bulbs 1-3 at t2, 23-299 deg, the grasp point 3.3-11.6 mm off)
   the part was carried 2.1-7.3 mm off the axis. Bulb 1 at 55 mm (seed 0, phase 120 deg) sat down 1.4 deg tilted
   after a 296 deg turn, hung 2.8 deg 18 s later, and engaged at 114 s, too late to be done. Now:
   - a free bulb that hangs more than 0.75 deg tilted with the roll at its limit hangs on before it is lowered, the
     roll going on past the limit (to 6 deg at most) until the bulb hangs within 0.5 deg, at most 3 s (`Bulb.lower`).
     Let go to be gripped again where it sat, the bulb toppled (1.2 to 11.4 deg in 0.3 s);
   - a free part about to be turned in the hand is centred first while it hangs if its axis is two radial clearances
     off, and its command is moved onto the grasp point if that is 1 mm off (`Bulb.rewind`). On 7 of 8 such turns the
     part stayed within 0.3-0.8 mm of the axis (1.7 mm on the other, 2.1 mm before);
   - the stuck clock stops while the part is set down and goes on from where it was, and a part stuck again within
     10 deg of where it was set down is turned on into the window from where it sat (`Bulb.free_stroke`). Without
     this, bulb 3 at 80 mm (seed 2, phase shifted 10 and 20 deg) ran as before, 16-23 s slower.
   Bulb 2 above is now done in 90.2 s (hung on, it stood to 0.48 deg in 0.95 s), and bulb 1 in 144.9 s.
5. **Finish.** Tighten to 5 N of preload (the nut: until it is 1.5 mm past the full-thread end; a bulb: down on its
   seat as well), hold 0.4 s, open, rise 70 mm and keep still for 6 s. In the 1 deg band above its seat a bulb counts
   as seated, and its preload there is the thread's axial load, which the wrist's twist alone takes past 5 N. Let go
   there, a bulb is left loose. Bulb 3 at 80 mm was done there on 3 of 51 runs (0.004-0.009 mm above the seat at
   6.3-9.2 N; t2 and t2p5 seed 102, t3p5 seed 111), and only the turn left in the hand's lag set it down.
6. **Bulb 3 at 90 mm**, which no pinch fits, is screwed in by contact (`NoPinch`). It uses the dial expert's IK
   settings (posture cost 0.1 on joints 1-6 and none on joint 7, so joint 7 alone turns the hand) and lets the IK
   move each joint 0.3 rad a solve (make_env: 0.15; see below). The fingers close to a 72 mm gap, and the hand sits
   3 mm off the bulb's axis along its closing axis. One finger frame's tip is then over the bulb's top 34 mm from its
   axis, on a 10-11 deg cone (the rim is at 44.4 mm). The other is 40 mm out, where the cone is about 1.1 mm lower,
   and stays clear. The hand comes down at 6 mm/s to 0.4 mm above the top (the first time from the bulb's convex
   hull, after that from the last touch less the bulb's descent since). It then creeps at 0.8 mm/s until the wrist
   feels 0.3 N (at 2 mm/s the arm's lag met the top with 20 N within one control step) and loads to 10 N over 0.25 s,
   through a vertical admittance on the wrist force. The wrist then turns clockwise about the bulb's axis, the
   command at 1.2 rad/s but at most 0.16 rad ahead of the hand's measured yaw; the hand turned at 1.08 rad/s. The
   frames' tips slipped at 0.025 N m per N of press 37 mm from the axis, measured (friction 1.0 on the frames, 0.5 on
   the bulb; the larger counts). The thread's running torque, measured, is 5.5-5.8 mN m unpressed and 7.0 mN m more
   per N of press: 0.076 N m at 10 N. A stroke takes joint 7 from -2.83 to 2.81 rad, about 0.9 of a turn. The hand
   then unloads over 0.2 s, lifts 3 mm and turns back counter-clockwise in the air, the command at 1.5 rad/s and at
   most 0.22 rad ahead; the hand turned at 1.45-1.47 rad/s (the thread is self-locking, so the bulb stays put). Over
   the last 0.45 rad of that turn it comes down to touch again. Over the last 0.35 rad before the seat the wrist
   slows to 0.25 rad/s: at 0.67 rad/s the seat stopped the bulb with 33 N on one physics step, 19 N over 10 ms. When
   the seat stops the bulb, the yaw command goes back to the hand's measured yaw, the press stays at 10 N, and the
   command turns on at 3 deg/s while the contact torque about the bulb's axis is under 180 mN m. The bulb is
   tightened when it stalls (under 1 deg in 0.15 s) under 150 mN m of that torque, down on its seat (its lift under
   0; seated alone allows 1 deg of turn above it), with the thread's own preload at 5 N or more. That preload is the
   seat's load less the bulb's weight and the press. The thread model remembers the seat's largest load, so the
   preload can be met above the seat: t4 seed 105 stalled 5 um above it on a remembered 19.8 N, and with the lift
   required crept down in 2.5 s more. The hand holds 0.3 s, unloads, rises 70 mm and keeps still. In the sweep (seeds
   0-2 and 100-139 of every thread length, one episode each, through the read-only arm probe), 215 of 215 episodes
   succeeded: t2 in 23.2-24.6 s, t2p5 in 32.5-33.6 s, t3 in 35.6-36.8 s, t3p5 in 44.7-46.0 s, t4 in 54.2-57.2 s. The
   largest windowed peak was 28.0 N (stroke, t2p5 seed 123), the largest raw peak 28.5 N (stroke, t2p5 seed 123), and
   the arm's links touched nothing. The tip's torque on the seated bulb reached 150-263 mN m, and the bulb turned at
   most 0.26 deg with under 1 N on it (t4 seed 107).

   Four of these settings come from failures, measured with the press at 8 N while turning:
   - The IK's step. Each solve starts from the measured joints, and joint 7 lags its target by 0.1 rad per rad/s, so
     at 0.86 rad/s joint 7 needs about 0.13 rad a solve. With make_env's 0.15 rad the IK took the rest from joints
     1-3 and 5, which swung at 0.2-0.35 rad/s for 0.1 s, and a fingertip met the bulb with up to 62.8 N windowed (t4,
     seed 105). With 0.3 rad the same episode peaked at 10.1 N (hand centred) and 14.5 N (offset).
   - The offset. With the hand centred, both tips sat level 37-38 mm from the axis, and the press rocked from one to
     the other at the strokes' starts: the tip coming down met the bulb with 26.9 N windowed (t4, seed 115, the IK at
     0.3 rad). Offset 3 mm, the same episode peaked at 11.9 N.
   - The seat. With the command turning on at 10 deg/s once the bulb was seated, joint 7's lag came in against the
     stalled bulb: it took 0.43-0.47 N m, and the wrist 23-25 N (t2 seed 0, t3p5 seed 2). With the command sent back
     to the hand's yaw and the 3 deg/s turn, those episodes peaked at 13.5 and 14.0 N.
   - Joint 7's range. Three turns in the air whose command ran joint 7 into its limit lost the grasp point by
     187-358 mm, so each turn's command stops where joint 7 settles 0.09 and 0.07 rad inside its limits. That point
     comes from joint 7 plus the hand's yaw measured at rest, since while the hand turns the other joints take a few
     degrees of the turn and give them back after it stops.

   The start is the other bulbs' (`SWIVEL`). The IK puts joint 2 at 0.09-0.26 rad there, where joints 1 and 3 nearly
   line up, and over an episode it lets the arm drift along their counter-rotation while the hand barely moves: over
   the sweep's 215 episodes joint 1 moved by at most 2.17 rad (t2 seed 106), joints 1 and 3 counter-rotated at up to
   0.56 rad/s (t3p5 seed 2), and joint 2 stayed within -0.25 to 0.41 rad. In the strokes, once pressed, the press
   read at the wrist was under 0.4 of its command for at most 50 ms in a row (t2 seed 129) and fell to 2.3 N at the
   lowest (t3p5 seed 103). A start with the elbow swung out to the right (the IK guess (-1.4, 0.3, 1.4, -1.2), joint
   2 starting at 0.44-0.72 rad) was tried, with the press at 8 N, at t4 seeds 0-2 and 100-123, and not kept. With the
   socket 0.45 m or more in front of the robot, the counter-rotation stayed under 0.03 rad/s and the press over
   5.4 N. With it 0.39-0.42 m in front, joints 1 and 3 counter-rotated at up to 0.27 rad/s in the strokes. At those
   swings the press fell from 5.6 N to under 1 N within 40 ms while the bulb still turned at 1.0-1.15 rad/s (t4 seed
   102, seven times in its first stroke). Five of those seven episodes failed `turned_by_contact`, the bulb turning
   4.5-9.4 deg with under 1 N on it. Guessed with joint 2 higher, the IK swung joints 2, 5 and 6 by up to 0.75 rad in
   each turn back, and the hand met the bulb as it came down at their ends: from 0.71-0.73 rad (joint 2 guessed at
   0.6), with 58-81 N windowed (t4 seeds 0, 105, 115 and 123), and t3p5 seed 103 failed (2.2 deg of free turn); from
   0.94-0.96 rad (guessed at 1.0), with 33-73 N.

   The press while turning is 10 N because of the counter-rotation of joints 1 and 3. At 8 N, in the same 215
   episodes as the sweep above, t3p5 seed 103 swung joint 1 at up to 0.78 rad/s and joint 3 at up to 0.81 rad/s the
   other way, and the robot's contact force on the bulb fell to 0.79-0.98 N for 6 physics steps (12 ms). The frame's
   tip stayed on the bulb, 4.3-4.6 um deep, and still turned it at the hand's 1.01 rad/s: 0.69 deg of
   `turned_by_contact`'s 1 deg, 0.79 deg in all with the lifts'. No other episode reached 0.30 deg. At 10 N the same
   swing (joint 1 at up to 0.79 rad/s, joint 3 at up to 0.82 rad/s) left 2.34 N on the bulb at the lowest. Over the 8
   episodes with the five lowest presses, the two highest windowed and raw peaks and the most free turn in the lifts,
   10 N kept the press read at the wrist at 2.3 N or more, with no free turn in the strokes and windowed peaks
   1.0-3.9 N higher than at 8 N (28.0 N at most); 12 N kept it at 3.96 N or more, with peaks 2.1-5.9 N higher (30.4 N
   at most). Over the whole sweep, 10 N raised the windowed peak in 200 of the 215 episodes, by 1.7 N in the median
   and 3.9 N at most, and lowered it in 15, by up to 2.7 N. In the sweep at 10 N the strokes' free turn was at most
   0.0002 deg (t2p5 seed 1). The lifts' was larger, at most 0.264 deg (t4 seed 107): as the hand unloads and lifts,
   the press fades under 1 N over the last physics steps before the tip leaves the bulb, and the bulb keeps turning
   until the tip is off. In t4 seed 107 the tip touched with under 1 N for 2, 4, 0 and 6 physics steps of its four
   lifts, the bulb turning at 0.16-0.20 rad/s while the hand's yaw turned at 0.03-0.04 rad/s: 0.0435, 0.0884, 0 and
   0.1318 deg. The lifts' free turn is left as it is. The bulb did not coast. Traced physics step by physics step
   through their loads, strokes, unloads, lifts and tightening at 10 N, t2p5 seed 123, t3p5 seed 103 and t4 seed 107
   had the gripper off the bulb on 208, 263 and 366 steps, all in the lifts but for 30 of t2p5 seed 123's, which came
   one or two at a time in its strokes, and the bulb turned at most 0.0001 rad/s on any of them. Over the sweep the
   other phases, the turns back in the air among them, added at most 0.0010 deg of free turn (t3p5 seed 123).

The arm's IK error at the grasp point is integrated into the target every step (5 mm/s at most). The integration
freezes under a firm contact (8 N on the gripper) and bleeds back under a hard one (12 N), but in a bulb's stroke
it holds (step 3).

The thread experts keep make_env's default IK settings (bulb 3 at 90 mm excepted: step 6). Late in the long first
stroke that IK is up to 5 mm off its target, and the pads' admittance offset reaches its 6 mm cap. Two other settings
were tried on the seed-2 starts and not kept (measured):

- joint 7 free of the posture cost, the dial expert's `arm={"posture_cost": [0.1]*6 + [0.0]}`: one bulb
  over-tightened to 89 N of preload, and the other ran out of time on short strokes;
- a 4x lower posture cost on joint 7: the open hand sagged 9 mm while it swung back, caught the bulb and turned it
  off its thread.

## `cb_turn_dial_to_target_position` (website 31, paper 30)

Grammar:
`cb_turn_dial_to_target_position[-push|-standard|-snap][-flat|-round][-to45|-to60|-to90|-to120|-to135|-to180]`.
Tokens:

- "Object type": `push` (the kit's `dial_push_down_to_turn`: a continuous dial that must be pressed 3 mm to turn),
  `standard` (the kit's `dial`: a continuous dial with a six-pad brake that slips at 1.04 N.m), `snap` (the kit's
  `dial_snap_to_position`: a detent every 60 deg).
- "Object geometry": `flat` (a 10 mm wing bar), `round` (a 44 mm grip).
- "Target position": `to45` `to90` `to135` `to180` on the continuous dials (default `to90`); `to60` `to120` `to180`
  on the snap dial (default `to120`). The number is the target angle in degrees, counter-clockwise from the dial's 0.

Defaults are `push` and `flat`. A target named alone takes the first dial that has it. ContactBench allows any 15 deg
tick (the snap dial: its 60 deg positions); this set takes every third tick up to half a turn. 22 variants
((4 + 4 + 3) x 2).

Start (ContactBench's): the dial is at 0 deg, its centre in the 0.15 m square around (0.45, 0) m, yaw +-15 deg. The
open hand is around the knob's grip:

- the fingertips 5 mm above the grip's base, the pads 6 mm off it on each side;
- the flat knob gripped across its bar, at the bar yaw that leaves joint 7 the most room;
- joint 7 near its clockwise limit, for the counter-clockwise turn.

The finger drive is ContactBench's: 20000 N/m, capped at 70 N for the flat bar (form closure) or 45 N for the round
grip (friction). Three sets of the kit files' collision pieces are rebuilt in the task's copy of the dial file:

- the flat knob's grip, from its bar and fillet (`flat_knob_file`): the kit's one hull of the bar and the disc's top
  face is a wedge, so the pads met its slopes, not the bar's flats;
- the push-down knob's flange bridge (the outer ring over the peg's opening at 0 deg) as two hulls of its arc
  (`dial_file`). On the kit's five 4.4 deg pieces, the cover's tooth (four 5 deg pieces) sat over their seams at
  180 deg. There the springs lifted the knob 1 mm into the tooth, the contact pushing sideways. Measured: the knob
  set 3.2 mm down at 180 deg rose to 2.0 mm, and two of six expert episodes to 180 deg ended pressed 2.0 mm, under
  the 2.5 mm the hold-down check needs. With the two hulls it rests at 3.0 mm at 179-181 deg and still pops up at
  0 deg;
- the push-down knob's rim and notch floor and the cover's tooth (`dial_file`). Let go off 0 deg, the knob rests with
  the springs holding its flange up against the tooth and peg. At times the solver loses the flange's contacts with
  the plates or the gate for one physics step, and in that step the springs lift the knob up to 1 mm into the gate.
  Where a seam between two of the knob's pieces lay under a gate piece, the sliver of the gate piece over the next
  knob piece was pushed out sideways, and the knob turned. Measured over 419 expert runs: 0.25-0.87 deg with the
  sliver 0.25-0.46 deg wide (9 of 90 runs with it 0.2-0.5 deg), and 2.5 deg with it 1.9 deg wide (push-flat-to45,
  seed 102, past the 2 deg check); none of 41 with it under 0.2 deg or of 11 with it 0.5-1.5 deg, 1 of 276 with it
  1.5 deg or more. The kit files cut the rim every 26.3 deg from the window and the tooth every 5 deg. The rim is now
  cut at 30, 60, 75, 105, 120 and 150 deg and the same past 180 deg, so no seam lies under the gate at 45, 90 or
  135 deg (4.5 deg clear with the expert's 0.5 deg trim). The notch floor is one piece and the tooth three, so at
  180 deg the one seam under the gate is the bridge's, 2.7-3.3 deg inside the tooth's middle piece. Lifted 0.5 and
  1 mm at rest, ten times in each of 12 expert runs, the knob turned 0.37-10.8 deg in 10 of them before, at most
  0.0003 deg after. The new pieces are the same annular sectors (radii, heights and arc ends from the file's): the
  window, notch, tooth and peg keep their half angles (11.115, 10.925, 10.000 and 10.000 deg), and every rim piece's
  inner chord (21.72 mm at its narrowest) stays off the plates' bumps (out to 21.61 mm).
  With these pieces the round knob's raw press peak rose. On push-round-to90, seeds 0-2 and 100-114, it reached
  56.0 N (before: 48.3 N), with a median of 43.3 N (34.7 N), and 8 of the 18 runs rose by 5.2-19.1 N. The
  windowed peak stayed at 33.0 N (32.4 N). The spike comes as the knob passes 3.0 mm down, where the notch's wall
  (190.93 deg) leaves the tooth's end face (190 deg). That face now lies on a 6.67 deg piece instead of the kit's
  5 deg one. The alternative kept the kit's tooth end pieces and merged only the two middle ones (175-185 deg),
  which put the bridge's seam 4.4-5.0 deg inside. It held the knob as well: none of 10 runs at rest turned, and
  in three kick runs the knob turned at most 0.0003 deg. Its press peak was lower on five of the seven seeds
  compared (seed 0: 38.0 N against 53.1 N) and higher on two (seeds 121 and 138: 36.2 and 41.5 N against 32.1 and
  37.7 N). It changes no check's outcome and was not adopted.

Each dial body is its own root (`dial_file`) so that its touching pieces collide (see the shared-file note below).

Task: turn the dial counter-clockwise (seen from above) to the target, let go and move away.

Checks:

- `dial_at_target`: released, still for 1 s, and at the target. The continuous dials must be within half a 15 deg
  tick (7.5 deg). The snap dial must be within 3 deg, with its six pads back on the hub's flats (mean deflection
  within 0.15 mm of the start).
- `dial_stays_after_release`: under 2 deg peak to peak over the still window.
- Push-down only: `unpressed_try_blocked` (the hand twisted the unpressed knob at least 8 deg, and the knob turned
  under 3 deg) and `held_down_off_zero` (after the release it is still pressed at least 2.5 mm and turned more than
  15 deg).
- `finger_grasp_real`: the mean of both pads' summed force over 2 N while the knob turned.
- `released_and_clear`: no contact, the grasp point 40 mm from where it last touched, still under 1 mm/s for 1 s.

Stages: knob pinched, dial at the target, released and clear, stays at the target.

Expert (`turn_dial_to_target_position.py`, ContactBench's strategy):

1. **Close** at 20 mm/s of gap, the hand yielding along the closing axis so that it centres on the knob. Squeeze
   with the drive's cap over 0.5 s; the push-down dial gets 4 N per pad first.
2. **Push-down dial only.** Try a 12 deg twist and back without pressing: the gate holds the knob. Then press with
   the cap, servoing the hand's height on the measured knob press to 3.25 mm (between the gate clearing at 3.0 and
   the post stop at 3.5 mm), at most 3 mm/s. While the knob is pressed, the trim also takes the arm's height lag,
   whatever the contact force (the push-down catches below).
3. **Turn** the wrist about the measured knob axis, up to 30 deg/s ramped over 1 s (ContactBench: 45 deg/s). The turn
   pauses while it leads the measured knob by more than 8 deg; a pause of 0.5 s is taken as pad slip, and the turn
   goes that much further. A pressed push-down knob (past 3.1 mm) that turned under 0.5 deg over the pause is taken
   as stuck instead: the wrist turns back onto it over 0.3 s and holds there 0.3 s with the knob pressed to 3.45 mm,
   then the turn goes on (at most 6 times a turn). The snap dial's turn does not pause: a lead past 8 deg is taken
   as slip at once, and the wrist turns on (its round knob, below).
4. **Trim** on the measured knob angle (gain 0.2, at most 15 deg past the target) until it has held within 0.5 deg of
   the target for 0.2 s.
5. **Push-down dial only: unload.** Still squeezing, raise the hand at 0.3 mm/s until the springs' push on it is
   under 12 N (at most 3 s): the cover then holds the knob up.
6. **Release:** open 6 mm a side where the pads are, rise 60 mm and keep still for 4 s.

The push-down catches, measured on push-flat-to135, seeds 100-244, with the expert before the height trim, the
unstick and the unload (these are the expert's answers; the dial is unchanged):

- **The height lag.** The arm sags under the springs' 25 N push: 0.6 mm at the turn's start, up to 2 mm once the
  turn is at speed. On the measured press alone the servo fell behind. Once the knob had risen to the gate's
  underside (pressed 3.00 mm, where the gate clears), the error stayed at 0.25 mm and the command moved at most
  1.5 mm/s. The knob then rode on the gate at its 3.00 mm clearing height, and the flange's edges caught at the seams
  between the gate's 5 deg convex pieces (the knob at 6, 11 and 16 deg): an artifact of the pieces, not of the
  printed part. The knob stuck there while the hand turned on, the flat bar levered the pads open, and the knob
  snapped on. 10 knobs stuck there: 3 of those episodes failed and 7 passed over 40 N at 10 ms (raw up to 428 N).
  With the height lag trimmed out, the sag stays under 0.5 mm and the knob clear of the gate.
- **The plate jam.** Pressed past the gate, the knob still stuck at 113.5 deg on 3 of those seeds (2 failed, 1 passed
  at 84 N; seed 178 with the height trimmed: 154 N). There one of the knob's contacts with the springs' plates (the
  flange's core on one of a plate's six convex pieces) came out of the collision 30 deg off the vertical with 3185 N
  in it. The plate's slide and the knob's hinge held it, and the knob stayed jammed until the hand had wound up
  24-40 deg: again an artifact of the pieces. Turned back onto and pressed deeper (step 3), seed 178 came free within
  the hold (27.8 N at 10 ms).
- **The release spike.** Let go pressed 3.25 mm, the knob shot up within one physics step, bounced off the cover and
  struck the pad still on it (flat knob to180, seed 2: 196 N for one physics step, 39 N at 10 ms). Unloaded first
  (step 5), it rises with the hand.
- **The press.** At 4 mm/s, with the height lag trimmed, the hand pressed at 4.7 mm/s and the round knob's press peak
  rose from 33.7 to 34.8 N at 10 ms (seed 0); the press runs at 3 mm/s.

With these steps, push-flat-to135 over seeds 100-399: all 300 runs succeed, and no knob turns over 0.001 deg after
the release. The windowed peak is 27.6 N at the median and over 35 N on one run (seed 317: 37.5 N in the turn, both
pads and both finger frames on the bar at once, 264.5 N raw for one physics step). Four runs peak at the release, one
pad alone on the bar for one physics step: 150-159 N raw, 30.2-32.0 N windowed.

The snap dial's round knob slips under the pads over its detents' crests. Paused there, the arm caught up while the
knob held, and 3 of 8 `to180` runs (seeds 0-2 and 100-104) peaked in the pause, at 37.1-38.6 N windowed. Not paused
(step 3), the same seeds peak at 18.3-35.7 N, in 11.5-12.3 s instead of 13.4-17.2 s. What is left is the contact's
floor, traced per physics step on seeds 2 and 103. Each pad carries 20-40 N of the knob's torque at 43 N of squeeze,
near its friction limit, and the hand's tilt couple on the knob, about 27 N of vertical friction a pad, flips sign
every 18-30 ms. At each flip one pad is off the grip's 2.5 deg taper for one physics step. The wrist then takes the
other pad's 45-62 N alone, and the pad comes back at 75-89 N. Two or three such steps in a 10 ms window make 32-36 N.
A lighter squeeze, a stiffer closing axis, a tighter IK rotation tolerance, no vertical give, or 20 or 45 deg/s left
the largest at 32.2-40.8 N on those seeds.

The arm's IK settings are the expert's `ARM`, passed through `_common.make_env`'s opt-in `arm` argument:

- joint 7 free of the posture cost (`posture_cost: [0.1]*6 + [0.0]`). With the default posture cost, the IK pulled
  joint 7 back and turned the hand with the shoulder and elbow.
- a position tolerance of 0.05 mm (`pos_tol`; make_env's is 0.5 mm). The IK stops iterating once the wrist is within
  the tolerance of its target. At 0.5 mm the wrist's error built up over the turn's start and was then taken out at
  once. That tilted the hand about the pads stuck on the knob and put 40-65 N through the pinch for one control step:
  the flat-knob bursts, 0.5 s into every standard and snap flat-knob turn. At 0.05 mm the same seeds stay under 16 N
  (standard) and 23 N (snap) windowed. A 0.1 mrad rotation tolerance did not help (65.5 N) and raised the round snap
  dial's peak (55 N), so the rotation tolerance stays at make_env's 1 mrad.

The grasp point's tracking error is integrated into the target, as in the thread experts.

## Differences from ContactBench

- Robot and contacts: DexSuite's Franka + UMI and its IK. Genesis's no-slip pass replaces MuJoCo's impratio. The
  pads' torsional friction is the base's `PadTorsion`, an explicit spring-damper capped at MuJoCo's condim-4 limit.
  Unlike MuJoCo's, which is solved at the velocity level and keeps no twist, it keeps a wind-up while the part
  touches anything besides the gripper (above). Bulb 2's centre of mass is 2.2-4.5 mm above its equator; it is still
  pinched at the equator. Without torsion, pinching it 1-4 mm above its centre of mass put the pads' edges on the
  globe's shoulder, which was worse: measured on bulb 2's 2-revolution starts (seeds 0-2), tilts of 5-38 deg within 4
  s on most of them, against at most 1.4 deg at the equator.
- The thread start: the convex hulls plus the capture model (above). ContactBench's printed threads let the part drop
  onto the thread at the click. The thread phase at the start is random. The nut starts on the bolt's first thread,
  as in ContactBench.
- The nut's slide: the kit's 100 g armature top-up (for a rigid tool's drive) is taken off, and the slide is damped
  at 50 N s/m instead, against the bare nut's jumps on its helix (`cb_thread_nut_onto_screw` above).
- Bulb 3's 80 and 90 mm reflectors, which ContactBench's `measure_pair` rejects, are valid names. The 80 mm one is
  pinched with the hand tilted 15 deg. No pinch fits the 90 mm one. It starts on the socket's thread, and that start
  counts as its capture. Its expert screws it in by contact, a fingertip pressed on its top while the wrist turns,
  and `turned_by_contact` replaces the two grasp checks (`cb_install_light_bulb` above).
- The push-down knob's flange bridge and the flat knob's grip are rebuilt from the kit's geometry (above).
- Thread experts:
  - joint 7 starts at -2.80 rad and the IK guess has the elbow swung out;
  - the hand's tilt and roll are servoed on the part's measured lean;
  - a stroke waits for an engaged part that falls behind instead of turning the hand back with it;
  - bulb 3 at 80 mm: the tilted hand opens where it is and centres itself on the bulb before it backs off, trims
    only across its approach axis while it slides along it, comes in over the end of the swing back, turns on to
    joint 7's limit where that saves a regrasp, and leaves over 2 s;
  - a bulb is done only once it is down on its seat;
  - a free part is turned back at 20 deg/s (a pinched globe swings at 45 deg/s);
  - a free part stalled just short of the capture's window is lifted, turned on into the window and set down there,
    and after any rewind the hand regrips the engaged part where the first stroke started;
  - a free bulb stuck at the thread start is set down again where it is, its stroke stalls after 20 s near the
    thread start, and its yaw command turns back at most 30 deg in a stroke;
  - a free bulb cocked in the pinch is stood upright by the hand's roll past its limit before it is set down again,
    and one turned in the hand is first centred and its command moved onto the grasp point; its stroke's stuck clock
    stops while it is set down, and stuck again where it was set down it is turned on into the window;
  - the press is 0.5 N (ContactBench 1.5 N), because the pads creep down the part under a steady axial load.
- Dial expert:
  - the squeeze is the full drive cap, as in ContactBench (a lighter one stalled the snap dial's flat bar);
  - the turn rate is 30 deg/s ramped over 1 s (ContactBench 45 deg/s);
  - slip is accepted after a 0.5 s pause, and on the snap dial at once (its round knob slips over the detents'
    crests, and a pause put its peak at up to 38.6 N windowed);
  - joint 7 is free in the IK's posture task, and the IK's position tolerance is 0.05 mm;
  - the push-down knob: the press runs at 3 mm/s and takes the arm's height lag into the trim; a pressed knob that
    does not turn over a slip pause is turned back onto and pressed deeper; the hand rises until the cover holds the
    knob before it lets go (against artifacts of the dial's convex pieces and the knob's spring-up, above);
  - the final still hold is 4 s (joint 7 drifts in the null space after the rise).
- Shared-file finding (not changed): `rooted_file` puts a multi-body kit file under one root. Genesis then drops the
  touching pairs within that entity (its same-root neutral-collision filter), and MJCF contact masks apply only
  within an entity. The dial is therefore built from its own file with one root per body (`dial_file`), not with
  `add_part`.

## Verdicts

Every cap, dial and nut variant was run with its expert, one process per seed (`--seed k --episodes 1`): seeds 0-2,
and unseen seeds (100-101 for the dial, 100-104 for the caps, 100-109 for the nut), one episode each. The bulbs'
table is the final sweep's (seeds 0-2 and the held-out block). Success is every check of the task. The force
metric is the wrist's windowed peak (10 ms); the raw single-step peak is reported next to it (see "Raw peaks"
below).

Code versions:

- dial: seeds 0-2 are the final sweep's runs of the final dial expert on the final kit files. All 162 of that
  sweep's runs, held-out seeds included, succeeded, with windowed peaks of at most 33.0 N on the push dial, 37.3 and
  22.8 N on the snap dial's round and flat knobs and 24.3 N on the standard dial, and the arm's links touched
  nothing. Seeds 100-101 are runs of the same code; the standard dial's are from before the last changes, which left
  it as it was (its seeds 0-2 runs match the final sweep's exactly). Every run here with a raw peak over 40 N has the
  tracer's record (for "Raw peaks" below), and its peaks match its verdict's;
- caps: the final thread expert, all 3 bottles x 5 thread lengths, on the final kit files (their last change
  left the bottles' pairs as they were);
- bulbs: the final sweep's runs of the final thread expert, all 9 bulb sizes x 5 thread lengths;
- nut: the final thread expert on the same files, its slide run as built and damped (see
  `cb_thread_nut_onto_screw`).

The unseen seeds found five failures and the final sweep five more, and bulb 3 at 80 mm (7) and the snap dial's
round knob (8) had too little margin.
Each was fixed, and the affected variants were run again on every seed:

1. bulb 2 at 55 mm, t2, seed 101, leaned 1.2-1.7 deg across the closing axis and never engaged. The hand now also
   rolls about its closing axis (step 1 of the thread experts). Now it succeeds at 8.5 N windowed (89.7 s).
2. bulb 3 at 80 mm, t2 and t2p5, seed 101: on the release the lower pad hit the seated bulb (38 N). The tilted hand
   now centres itself on the bulb and opens where it is before it backs off (step 3). Now both succeed, at
   12.4 and 13.1 N windowed (88.9 and 75.2 s), the pads at least 1.13 mm off the bulb as they back off.
3. cap bottle 1, t3p5, seed 100: the pads slipped, and the stroke's lead bound turned the hand back with the cap and
   unscrewed it. An engaged part that falls behind is now waited for (step 3). Now it succeeds at 9.7 N windowed
   (117.9 s).
4. bulb 3 at 80 mm, t2, seed 102, stalled 0.65-0.72 mm under the helix, short of the capture's window, and never
   engaged. A part stalled there is now turned on in the air and set down in the window, and later strokes start from
   the first stroke's start (step 4). Now it succeeds at 13.5 N windowed (108.7 s).
5. the nut, found on held-out seeds in the final sweep: on some starts the pads slipped on the bare 0.95 g nut in
   the first stroke and it jumped along its slide. Of seeds 0-399, 3 starts failed the start's hold, and full
   episodes peaked at up to 60.1 N windowed (301 N raw). The slide is now damped (`SLIDE_DAMPING`): all 400
   starts hold, and the nut's runs here were run again.
6. the push-down dial's flat knob, found on held-out seeds in the final sweep: 3 of the first 7 episodes stopped
   short of the target, at 133-151 N windowed. On push-flat-to135, seeds 100-244, 5 of 145 runs failed and 14
   peaked over 35 N windowed (up to 216.7 N, 428.4 N raw): the knob caught at the gate's seams or jammed on a
   spring plate, and let go pressed, it struck the pad. The press now takes the arm's height lag into the trim, a
   pressed knob that does not turn is turned back onto and pressed deeper, and the hand unloads the springs before
   it lets go (the dial expert's steps 2, 3 and 5). Now push-flat-to135 over seeds 100-399: all 300 succeed, and
   one peaks over 35 N windowed (seed 317, 37.5 N; 264.5 N raw). This change leaves the snap and standard dials' runs
   as they were, step for step.
7. bulb 3 at 80 mm, on unseen seeds 100-121: the regrasp's back-off touched the seated bulb in 90 of 268 regrasps
   (up to 127 N raw, 32.4 N windowed), the slowest runs took 144-149 s of the 150 s, and 3 of 51 were done in the
   band above the seat. The tilted hand now opens where it is, trims only across its approach axis while it
   slides along it, comes in over the swing back, turns on where that saves a regrasp and leaves over 2 s, and a
   bulb is done only on its seat (steps 3 and 5). Now, on seeds 0-2 and 100-114 (75 runs), all succeed, no
   regrasp or release touches the bulb (the pads stay at least 0.64 mm off it), the slowest run takes 129.8 s, and
   the windowed peak is at most 17.1 N (20.2 N raw).
8. the snap dial's round knob, on unseen seeds: on `to180`, seeds 0-2 and 100-104, 3 of 8 runs peaked at
   37.1-38.6 N windowed, each while the turn paused on the knob's slip over a detent's crest. The snap dial's turn
   now takes that slip at once and turns on (the dial expert's step 3). Now, on seeds 0-2 and 100-114 (88 runs of
   the six snap variants), all succeed and no turn holds; the round knob's windowed peak is at most 35.6 N on seeds
   0-2 and 100-104 (seed 2) and 38.8 N on 105-114 (seed 112), the flat knob's 23.5 N. On top of it, a 20x stiffer
   closing axis (with or without the vertical give) or a 0.1 mrad IK rotation tolerance left the round knob's
   largest at 32.2-40.5 N on these seeds, as the levers in the dial expert's notes left it at 32.2-40.8 N.
9. the push-down dial, on unseen seeds: let go off 0 deg, 9 of 419 knobs turned 0.25-0.87 deg after the release,
   and on push-flat-to45, seed 102, 2.5 deg (`dial_stays_after_release` failed). At rest the solver at times lost
   the flange's contacts for one physics step, the springs lifted the knob into the gate, and a gate piece over a
   seam between the knob's collision pieces pushed it sideways. The knob's rim and notch floor and the cover's tooth
   are now cut so that no seam lies under the gate where the knob is let go (`cb_turn_dial_to_target_position`
   above). Now all 144 runs of the eight push variants on seeds 0-2 and 100-114 succeed. No knob turns over
   0.001 deg after the release, and the windowed peak is at most 33.0 N (the round knob's press; 32.4 N before).
   The ten runs that turned before (seeds 0, 100, 102, 105, 107 twice, 111, 119, 121 and 138) now turn 0.000 deg.
   The round knob's raw press peak rose by up to 19.1 N (`cb_turn_dial_to_target_position` above).
10. bulb 3 at 80 mm, t3, found on a held-out seed in the final sweep: the first stroke stalled about 13 deg on, so
    its swing back took only 0.25 s, and the come-in in it, 60 mm, left the arm 29 mm behind: a pad met the bulb at
    136 N raw (75.8 N windowed). The next regrasp's height reset, 7 mm in 0.3 s, then hit it at 93-99 N raw (82.1 N
    windowed). A swing back now takes at least 2 s, and a reset over 3 mm goes at 5 mm/s, giving sideways, with the
    pads closing once the hand is within 1 mm of its target (step 3 of the thread experts). With a test hook ending
    the first stroke 15 deg on (seeds 0 and 1), the runs peaked at 82.7 and 89.0 N windowed before and 19.4 and 18.3
    N now; with the first reset set 9 mm low, at 31.4 and 30.3 N before and 16.0 and 14.6 N now. No d80 run on seeds
    0-2 and 100-114 swings back less than 300 deg, and on seeds 0-2, 107 and 113, where the resets measure -2.3 to
    +1.5 mm, the runs are unchanged, step for step.
11. bulbs 2 and 3, found on held-out seeds in the final sweep: four runs ran out of the 150 s (bulb 2 at 45 and 50
    mm, t4; bulb 2 at 55 mm, t2; bulb 3 at 80 mm, t2). On dev starts such runs stuck at the socket's thread start:
    stalled just under the capture's window and turned back to stall there again, rocked through the holds, or were
    pushed off the axis past the window. A free bulb stuck there is now set down again where it is, its stroke stalls
    after 20 s near the thread start, and its yaw command turns back at most 30 deg in a stroke, which a hold's step
    back had run 164 deg back on bulb 3 at 70 mm (t4), throwing it off the thread start (197 N raw; step 4 of the
    thread experts). On 9 dev starts where these fire, run in full (seeds 2 and 100, the start's thread phase set or
    shifted): before, 6 succeeded in 109.2-132.6 s and 3 ran out of the 150 s; now all 9 succeed, the 6 in
    103.2-124.3 s and the 3 in 115.2-140.9 s, at up to 20.4 N windowed and 21.9 N raw. Runs where none fires are
    unchanged: on seeds 0 and 1 every pinched variant (80 runs, and 2 on seed 2) matches the final sweep's verdict
    exactly, steps and peaks included, and none fires there.
12. bulb 2 at 55 mm, t2, found on a held-out seed in the final sweep's re-run: the free bulb, tipped by its first
    contact and hanging about 1.2 deg tilted, was set down again and again at the thread start, and from 67.8 s,
    after it was turned on in the hand with its axis 2.4 mm off (7.95 mm off after the turn), it hung cocked about 11
    deg in the pinch and never engaged: the capture's tilt bound and its turning failed there. On dev starts the
    first contact can cock the bulb past what the hand's roll takes out, and a turn in the hand carries a free part
    off the axis by up to about 2 sin(a/2) times the grasp point's drift (step 4). In a scan of the start's thread
    phase at t2 (every 30 deg, bulb 2 at 55 mm every 15 deg; seeds 0-1, bulb 2 at 45 and 50 mm 0-2, at 55 mm 0-2 and
    101: 288 starts), 29 hung a free bulb in a reseat. It hung over 0.6 deg on 4: 0.63-0.66 deg on 2, which engaged
    at 15.9 and 25.6 s, and over 2 deg on the other 2, which never engaged. A cocked free bulb is now stood upright
    by the roll before it is lowered, a free part is centred and its command moved onto the grasp point before it is
    turned in the hand, the stroke's stuck clock stops while the part is set down, and a part stuck again where it
    was set down is turned on into the window (step 4). The 2 dev starts that were not done, bulb 2 at 55 mm (seed
    101, phase 90 deg) and bulb 1 at 55 mm (seed 0, phase 120 deg, engaged at 114 s), now succeed in 90.2 and 144.9
    s, at 8.1 and 8.3 N windowed (9.6 and 23.0 N raw; 23.0 N before too). Of the scan's 33 starts where a free bulb
    was reseated or turned in the hand, 27 run as before, step for step, as do 11 of the 13 dev starts where step 4's
    earlier rules fire. The other 4 of the scan's and 2 of those (bulb 3 at 80 mm, seed 2, the phase shifted 10 and
    20 deg) are now done 8-23 s sooner (73.8-117.6 s against 82.0-138.3 s), at up to 13.9 N windowed and 18.3 N raw
    (20.4 and 22.0 N before). Runs where none fires are unchanged: of the 120 pinched runs on seeds 0-2, 119 match
    the previous expert's verdicts exactly, steps and peaks included (the final sweep's where it has the run), and
    none fires on them. On the other, bulb 2 at 45 mm (t3, seed 2), stuck again where it was set down, the bulb is
    turned on into the window and done in 106.5 s (110.6 s before), at 10.1 N windowed (16.8 N before).

### Seeds 0-2: caps, dial and nut (114 runs, 114 succeeded)

| cap | t2 | t2p5 | t3 | t3p5 | t4 |
|---|---|---|---|---|---|
| bottle1 | 3/3 (11 / 12) | 3/3 (11 / 11) | 3/3 (13 / 13) | 3/3 (11 / 11) | 3/3 (12 / 13) |
| bottle2 | 3/3 (12 / 13) | 3/3 (12 / 13) | 3/3 (12 / 13) | 3/3 (12 / 13) | 3/3 (17 / 23) |
| bottle3 | 3/3 (12 / 15) | 3/3 (12 / 18) | 3/3 (14 / 17) | 3/3 (12 / 14) | 3/3 (12 / 16) |

| dial | to45 | to60 | to90 | to120 | to135 | to180 |
|---|---|---|---|---|---|---|
| push-flat | 3/3 (27 / 41) | - | 3/3 (27 / 41) | - | 3/3 (27 / 41) | 3/3 (27 / 41) |
| push-round | 3/3 (33 / 53) | - | 3/3 (33 / 53) | - | 3/3 (33 / 53) | 3/3 (33 / 53) |
| standard-flat | 3/3 (9 / 10) | - | 3/3 (9 / 10) | - | 3/3 (9 / 10) | 3/3 (16 / 16) |
| standard-round | 3/3 (9 / 16) | - | 3/3 (20 / 50) | - | 3/3 (10 / 16) | 3/3 (24 / 60) |
| snap-flat | - | 3/3 (8 / 9) | - | 3/3 (23 / 179) | - | 3/3 (23 / 179) |
| snap-round | - | 3/3 (12 / 18) | - | 3/3 (36 / 65) | - | 3/3 (36 / 105) |

Nut: 3/3 (14 / 14).

| group | runs | succeeded | windowed max / median (N) | raw max / median (N) |
|---|---|---|---|---|
| cap bottle1 | 15 | 15 | 12.5 / 10.1 | 12.9 / 10.4 |
| cap bottle2 | 15 | 15 | 16.7 / 10.1 | 22.9 / 10.6 |
| cap bottle3 | 15 | 15 | 14.0 / 11.5 | 18.3 / 14.1 |
| dial push-flat | 12 | 12 | 27.2 / 27.1 | 41.2 / 37.4 |
| dial push-round | 12 | 12 | 33.0 / 30.4 | 53.1 / 47.2 |
| dial snap-flat | 9 | 9 | 22.8 / 7.2 | 179.0 / 7.3 |
| dial snap-round | 9 | 9 | 35.6 / 18.3 | 104.5 / 54.9 |
| dial standard-flat | 12 | 12 | 15.6 / 7.8 | 16.4 / 8.9 |
| dial standard-round | 12 | 12 | 24.3 / 8.8 | 59.7 / 9.0 |
| nut | 3 | 3 | 13.6 / 9.8 | 13.8 / 9.8 |

Windowed peak over 30 N: `cb_turn_dial_to_target_position-push-round-to135` seeds 0 (33.0 / 53.1 N), 1 (30.4 / 38.3
N); `cb_turn_dial_to_target_position-push-round-to180` seeds 0 (33.0 / 53.1 N), 1 (30.4 / 38.3 N);
`cb_turn_dial_to_target_position-push-round-to45` seeds 0 (33.0 / 53.1 N), 1 (30.4 / 38.3 N);
`cb_turn_dial_to_target_position-push-round-to90` seeds 0 (33.0 / 53.1 N), 1 (30.4 / 38.3 N);
`cb_turn_dial_to_target_position-snap-round-to120` seed 2 (35.6 / 65.0 N);
`cb_turn_dial_to_target_position-snap-round-to180` seed 2 (35.6 / 63.4 N).

Raw peak at or over 40 N and over twice the windowed one: `cb_turn_dial_to_target_position-snap-flat-to120` seed 2
(22.8 / 179.0 N); `cb_turn_dial_to_target_position-snap-flat-to180` seed 2 (22.8 / 179.0 N);
`cb_turn_dial_to_target_position-snap-round-to120` seeds 0 (18.3 / 48.9 N), 1 (26.8 / 54.9 N);
`cb_turn_dial_to_target_position-snap-round-to180` seeds 0 (18.3 / 104.5 N), 1 (26.8 / 61.3 N);
`cb_turn_dial_to_target_position-standard-round-to180` seed 0 (24.3 / 59.7 N);
`cb_turn_dial_to_target_position-standard-round-to90` seed 2 (19.9 / 49.8 N).

Other failures: none.

### Unseen seeds: caps 100-104, dial 100-101, nut 100-109 (129 runs, 129 succeeded)

| cap | t2 | t2p5 | t3 | t3p5 | t4 |
|---|---|---|---|---|---|
| bottle1 | 5/5 (9 / 9) | 5/5 (12 / 12) | 5/5 (9 / 10) | 5/5 (10 / 10) | 5/5 (10 / 12) |
| bottle2 | 5/5 (10 / 11) | 5/5 (9 / 11) | 5/5 (11 / 13) | 5/5 (10 / 13) | 5/5 (11 / 16) |
| bottle3 | 5/5 (11 / 15) | 5/5 (12 / 17) | 5/5 (10 / 15) | 5/5 (10 / 15) | 5/5 (11 / 18) |

| dial | to45 | to60 | to90 | to120 | to135 | to180 |
|---|---|---|---|---|---|---|
| push-flat | 2/2 (28 / 45) | - | 2/2 (28 / 45) | - | 2/2 (28 / 45) | 2/2 (28 / 136) |
| push-round | 2/2 (32 / 49) | - | 2/2 (32 / 49) | - | 2/2 (32 / 49) | 2/2 (32 / 49) |
| standard-flat | 2/2 (7 / 7) | - | 2/2 (7 / 7) | - | 2/2 (7 / 7) | 2/2 (7 / 7) |
| standard-round | 2/2 (6 / 16) | - | 2/2 (6 / 16) | - | 2/2 (6 / 16) | 2/2 (6 / 16) |
| snap-flat | - | 2/2 (5 / 5) | - | 2/2 (5 / 5) | - | 2/2 (9 / 9) |
| snap-round | - | 2/2 (15 / 50) | - | 2/2 (25 / 63) | - | 2/2 (23 / 64) |

Nut: 10/10 (10 / 10).

| group | runs | succeeded | windowed max / median (N) | raw max / median (N) |
|---|---|---|---|---|
| cap bottle1 | 25 | 25 | 12.2 / 8.5 | 12.3 / 9.0 |
| cap bottle2 | 25 | 25 | 10.8 / 9.1 | 16.0 / 10.1 |
| cap bottle3 | 25 | 25 | 11.9 / 9.8 | 17.7 / 14.8 |
| dial push-flat | 8 | 8 | 28.3 / 28.3 | 135.7 / 45.3 |
| dial push-round | 8 | 8 | 31.8 / 31.0 | 48.6 / 41.4 |
| dial snap-flat | 6 | 6 | 8.9 / 5.0 | 9.2 / 5.3 |
| dial snap-round | 6 | 6 | 25.2 / 22.2 | 63.9 / 53.9 |
| dial standard-flat | 8 | 8 | 6.6 / 6.5 | 6.8 / 6.7 |
| dial standard-round | 8 | 8 | 6.3 / 6.2 | 15.5 / 11.7 |
| nut | 10 | 10 | 9.8 / 8.6 | 10.1 / 8.7 |

Windowed peak over 30 N: `cb_turn_dial_to_target_position-push-round-to135` seeds 100 (31.8 / 48.6 N), 101 (30.2 /
32.1 N); `cb_turn_dial_to_target_position-push-round-to180` seeds 100 (31.8 / 48.6 N), 101 (30.2 / 34.1 N);
`cb_turn_dial_to_target_position-push-round-to45` seeds 100 (31.8 / 48.6 N), 101 (30.2 / 31.8 N);
`cb_turn_dial_to_target_position-push-round-to90` seeds 100 (31.8 / 48.6 N), 101 (30.2 / 32.1 N).

Raw peak at or over 40 N and over twice the windowed one: `cb_turn_dial_to_target_position-push-flat-to180` seed 100
(28.3 / 135.7 N); `cb_turn_dial_to_target_position-snap-round-to120` seeds 100 (25.2 / 63.3 N), 101 (22.8 / 54.6 N);
`cb_turn_dial_to_target_position-snap-round-to180` seeds 100 (21.7 / 63.9 N), 101 (22.8 / 53.1 N);
`cb_turn_dial_to_target_position-snap-round-to60` seed 100 (14.7 / 49.7 N).

Other failures: none.

### Bulbs (the final sweep: seeds 0-2 and the held-out block)

Each cell is succeeded / runs (windowed max / raw max, N, rounded). Every size ran seeds 0-2 and six held-out seeds
per thread length; bulb 3 at 80 mm ran eleven held-out seeds, its fixes (7 and 10 above) having been checked on more.

| bulb | t2 | t2p5 | t3 | t3p5 | t4 |
|---|---|---|---|---|---|
| bulb 1, 55 mm | 9/9 (12 / 12) | 9/9 (10 / 14) | 9/9 (12 / 13) | 9/9 (11 / 14) | 9/9 (11 / 14) |
| bulb 1, 60 mm | 9/9 (10 / 12) | 9/9 (11 / 12) | 9/9 (11 / 13) | 9/9 (10 / 16) | 9/9 (12 / 13) |
| bulb 1, 65 mm | 9/9 (12 / 14) | 9/9 (10 / 15) | 9/9 (12 / 13) | 9/9 (12 / 13) | 9/9 (12 / 16) |
| bulb 2, 45 mm | 9/9 (10 / 10) | 9/9 (10 / 15) | 9/9 (10 / 10) | 9/9 (10 / 15) | 9/9 (11 / 12) |
| bulb 2, 50 mm | 9/9 (10 / 11) | 9/9 (11 / 12) | 9/9 (11 / 11) | 9/9 (11 / 15) | 9/9 (10 / 11) |
| bulb 2, 55 mm | 9/9 (11 / 12) | 9/9 (12 / 12) | 9/9 (21 / 21) | 9/9 (11 / 13) | 9/9 (11 / 13) |
| bulb 3, 70 mm | 9/9 (11 / 12) | 9/9 (11 / 12) | 9/9 (10 / 16) | 9/9 (11 / 13) | 9/9 (11 / 13) |
| bulb 3, 80 mm | 14/14 (14 / 18) | 14/14 (13 / 18) | 14/14 (15 / 19) | 14/14 (14 / 19) | 14/14 (15 / 18) |
| bulb 3, 90 mm | 9/9 (16 / 16) | 9/9 (20 / 34) | 9/9 (13 / 13) | 9/9 (16 / 23) | 9/9 (20 / 22) |

| group | runs | succeeded | windowed max / median (N) | raw max / median (N) | episode (s) |
|---|---|---|---|---|---|
| bulb 1, 55 mm | 45 | 45 | 12.3 / 9.1 | 14.4 / 10.6 | 55.5-116.9 |
| bulb 1, 60 mm | 45 | 45 | 12.0 / 9.0 | 15.5 / 10.9 | 55.9-122.3 |
| bulb 1, 65 mm | 45 | 45 | 12.4 / 9.4 | 15.7 / 12.3 | 55.8-120.2 |
| bulb 2, 45 mm | 45 | 45 | 10.9 / 8.5 | 15.2 / 8.9 | 55.8-117.2 |
| bulb 2, 50 mm | 45 | 45 | 11.2 / 8.8 | 14.7 / 10.1 | 55.7-107.0 |
| bulb 2, 55 mm | 45 | 45 | 20.7 / 9.2 | 20.7 / 11.2 | 55.7-105.7 |
| bulb 3, 70 mm | 45 | 45 | 11.4 / 8.9 | 16.0 / 11.2 | 55.8-120.5 |
| bulb 3, 80 mm | 70 | 70 | 15.2 / 13.0 | 19.2 / 15.1 | 52.2-129.8 |
| bulb 3, 90 mm | 45 | 45 | 19.9 / 14.1 | 33.7 / 14.5 | 23.2-57.2 |

All 430 runs succeeded. The windowed peak was at most 20.7 N (bulb 2 at 55 mm, `t3`) and the raw peak at most 33.7 N
(bulb 3 at 90 mm, `t2p5`), and the arm's links touched nothing. The longest episode took 129.8 s of the 150 s (bulb 3
at 80 mm).

Bulb 3 at 90 mm is screwed in by contact (`NoPinch`, step 6). Its 45 runs are those of the final sweep: the bulb
fixes since changed only the pinched path, and two of its runs repeated on the final files gave the same verdicts,
peaks and arm records.

### Raw peaks

The metric is the windowed peak: the wrist force averaged over 10 ms, at its largest. The raw peak is the largest
single physics step. The runs whose raw peak is at or over 40 N and over twice the windowed one are listed above,
with both. Every run with a raw peak over 40 N was run again with a tracer, and the rerun matched its verdict's
peaks. The tracer logs the stage and the hand's contacts at the raw peak's step. The forces below are those on the
hand's links. All raw peaks over 40 N are in these places:

- the snap dial's flat knob, 179.0 N raw against 22.8 N windowed (seed 2, `to120` and `to180`), in the turn. At about
  78 deg the detent lets go and the knob jumps 0.47 deg in one physics step. For the next two steps only one pad at a
  time touches the bar, alternating, with a large vertical friction force on each. At the peak, only the left pad
  touches the bar: 143 N up and 107 N sideways. The 10 ms window averages these three steps out;
- the push dial's flat bar on the release, 135.7 N raw at 28.3 N windowed (seed 100 `to180`). As the hand opens,
  one pad alone is on the bar, at 110 N down and 78 N sideways, for one step, and the 10 ms around it are the run's
  windowed peak;
- the push dial's round knob in the press, 47.2-53.1 N raw at 29.7-33.0 N windowed on seeds 0, 2 and 100 (12 of its
  20 runs, every target), the windowed peak 2-6 ms before the raw one. Both pads are on the knob (33-70 N on the more
  loaded one), and on seeds 0 and 100 one or both finger frames too (19-21 N);
- the snap dial's round knob, 48.9-104.5 N raw at 14.7-35.6 N windowed on its `to120` and `to180` runs and `to60`
  seed 100 (11 of 15), and the standard dial's round knob, 49.8 and 59.7 N raw at 19.9 and 24.3 N windowed (`to90`
  seed 2, `to180` seed 0). These come in the turn or the trim, with one pad alone on the knob (both on seed 2
  `to180`), at 22-80 N up or down and 39-67 N sideways. The windowed peak is not the same moment: on seed 2 it is
  35.6 N in the turn, both pads twisting the knob (60 and 50 N), and the raw peak, 65.0 N (`to120`), comes 0.09 s
  later in the trim on the left pad alone; on seed 0 `to180` the raw peak, 104.5 N, comes 2.5 s after the windowed
  one (18.3 N);
- the push dial's flat bar, 40.2-45.3 N raw at 26.2-28.3 N windowed, on 10 of its other 19 runs, in the turn (on
  three `to45` runs in the unload before the release). Both pads are on the bar, squeezing it at 72-75 N each (69-72
  N of it sideways, the pinch, which cancels); the net force is the pressed knob pushing the hand up (seed 0 `to90`:
  27.1 N windowed, 41.2 N at single steps).

The bulbs have none: the largest raw peak of their 430 final runs is 33.7 N (bulb 3 at 90 mm, pressed and turned),
and 20.7 N on the pinched sizes.
