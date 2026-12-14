# Door tasks (`dexsuite/environments/single/contactbench/doors.py`)

The kit's `door` lies flat on the table: the frame fixed, the leaf on its hinge (0 at the closed stop, the strike
edge lifting as it opens), a doorknob module (latch) and a lock module (deadbolt, key cylinder) on the leaf. The
door's centre is drawn uniformly in a 40 mm square around (0.50, -0.12) m and its yaw in 90 ± 5 deg. Nothing is
welded or kinematic: the spindle drives the latch and the key cylinder the deadbolt through the kit's gear
equalities, the springs are joint stiffness plus a preload (`dof_forces`), the lock's friction spring is dry
friction.

Shared physics:

- Locked is measured, not assumed: every episode opens with ContactBench's hidden lock probe, 1.5 N.m opening torque
  at the hinge from 0.05 to 0.45 s (about 3x the leaf's weight moment). `locked_at_start` passes when the leaf moved
  less than 0.6 deg by 0.55 s (1 deg on the key tasks: the deadbolt's free play, as ContactBench).
- The module a task does not use is parked as ContactBench's `hold_retracted`: the deadbolt withdrawn for the handle
  and knob tasks, the latch withdrawn (spindle held at its stop) for the key tasks. The park is applied after the
  door's preloads, whose force control would otherwise replace the park's hold.
- The UMI's elastomer pads use the base's pad model (`_base.py`): contact time constant 10 ms on the pads and on the
  finger frames they sit on (the kit's printed parts keep 4 ms), friction 1.4 (ContactBench's rubberized pads),
  Genesis's no-slip pass (40 iterations) in place of ContactBench's impratio 10, and torsional friction of 5 mm
  (ContactBench's condim 4). Measured on the 50 mm doorknob, pads pinching at 34-36 N each slip at 29.5-34 N per pad
  (39.9 N at the onset of slip), with the torsional friction or without it.
- Horizon: 500 steps (25 s) for the handle and knob tasks, 1200 (60 s, the paper's limit) for the key tasks, 8400
  (420 s) for C03 (its section says why).

## `cb_turn_door_handle` (website 30, paper 29)

Grammar: `cb_turn_door_handle[-handle1|-handle2][-s5|-s7p5|-s10][-u40|-u48|-u60|-u72|-u80]`; defaults `handle1`,
`s5`, `u60`. Tokens: the doorknob module's lever ("Door handle geometry": Handle 1, Handle 2), its printed return
spring ("Rotation force": 5, 7.5, 10 mm; K 0.48 / 0.67 / 0.78 N.m/rad, preload 0.15 / 0.25 / 0.31 N.m) and its
rotation to unlock ("Amount of rotation to unlock": 40 / 48 / 60 / 72 / 80 deg, the pinion that sets the stop). 30
variants.

Task: turn the lever until the latch is out of the strike, then open the leaf at least 5 deg.

Checks: `locked_at_start`; `unlocked_by_handle_then_opened` (the latch cleared the jamb before the leaf moved 1 deg,
tracked every physics step); `door_opened_5deg`. Stages: lever grasped, latch cleared, door opened 5 deg.

Expert (`turn_door_handle.py`, ContactBench's strategy): pinch the bar 85 mm from the spindle (where the springs were
measured), the fingertips 4 mm above the housing; sweep the lever on its own arc with the wrist yaw following, 6 deg
ahead of the measured lever angle at up to 30 deg/s, yielding along the bar and pressing the leaf onto its closed
stop with 3 N, until the measured lever is 0.5 deg past the jamb-clear angle; press the lever onto its stop (the 80
deg pinions stop it 1 deg past the jamb-clear angle); then lift the leaf on the hinge arc, the lever held on its stop
(once the leaf carries load the pads let it back, by about 1 deg on the 10 mm spring, so while the measured lever is
off its stop the command winds up, to at most 6 deg past it): the first 2 deg at 4 deg/s with a 4 mm lead, below 1.25
deg only while the measured latch is out of the strike, then with a 6 mm lead over the measured door angle. Before
the pads had torsional friction, with a 2 mm lead and no wind-up, Handle 2 on the 5 mm spring at 72 and 80 deg failed
4 of 6 episodes (in the two traced, the leaf rose 1.9 and 0.5 deg and sank back); with a 4 mm lead and no wind-up,
Handle 1 on the 10 mm spring at 80 deg moved the leaf past 1 deg with the latch still in the strike in 1 of 2
episodes.

## `cb_turn_doorknob` (website 29, paper 28)

Grammar: `cb_turn_doorknob[-knob1d50|-knob1d55|-knob1d60|-knob2d50|-knob2d55|-knob2d60][-s5|-s7p5|-s10]`
`[-u40|-u48|-u60|-u72|-u80]`; defaults `knob1d55`, `s5`, `u60`. The knob token is "Doorknob geometry" (doorknob 1 or
2 at 50 / 55 / 60 mm); spring and unlock tokens as above. 90 variants.

Task: turn the knob until the latch is out of the strike, then open the leaf at least 5 deg. Checks and stages as
for the handle (`unlocked_by_knob_then_opened`).

Expert (`turn_doorknob.py`): pads across the knob's widest section (knob 1's cylindrical band, knob 2's equator), the
fingertips 4 mm above the housing, closing axis 45 deg counter-clockwise of the home yaw so the wrist has room for 80
deg plus the lead; close fully (the task's 35 N finger cap: pad friction must carry up to 1.37 N.m, 27 N per pad on
the 50 mm knob); turn clockwise about the measured spindle, 25 deg ahead of the measured knob at up to 32 deg/s and
never back, the command capped at the knob's stop plus the measured wind-up (wrist turn less knob turn) so the wrist
never drives the knob into its stop, until the knob is 0.3 deg past the jamb-clear angle; then lift the leaf as
above. One stroke: a released knob springs back.

## `cb_turn_key` (website 28, paper 27)

Grammar: `cb_turn_key[-u90|-u180|-u270|-u360]`; default `u90`. The token is the lock's "Required rotation amount"
(the pinion: 16 / 8 / 5.33 / 4 mm of deadbolt per rad). 4 variants. The door is `s5-u60-knob1d55-<u>`.

Task: key 1 starts in the locked lock; turn it until the deadbolt is out of the strike, let go and move away.

Start state: key 1 is a free body set 0.2 mm above its seat at reset; it settles onto the keyway's floor. It turns
the plug only through the blade's contact with the keyway (6.5 deg of play). ContactBench welds it into the plug.

Checks: `start_locked_key_inserted` (the lock probe moved the leaf less than 1 deg and the key was in its seat at
0.55 s); `key_fully_turned` (the deadbolt drawn past the jamb face, 24.49 mm); `released_and_clear` (no robot
contact with the door or the key, under 0.05 N, for 1 s; the grasp point 80 mm from where it last touched them;
still, under 5 mm/s, for 1 s); `door_can_be_opened` (once released and clear, the task applies the 1.5 N.m opening
torque again, off at 8 deg or after 1.2 s; the leaf must lift at least 5 deg; any touch of the task objects resets
it). Stages: key grasped, deadbolt cleared, released and clear, door opened by the probe.

Expert (`turn_key.py`, ContactBench's strategy): hover above the bow with the closing axis across the bow plate
(of its two directions, the one nearer the hand's home yaw); descend until the fingertips are 3 mm above the lock's
cone; close (the 4000 N/m drives pinch the 2.5 mm bow with about 6 N per pad); turn clockwise about the measured plug
axis, 18 deg ahead of the measured plug at up to 35 deg/s, yielding across the axis to the measured hand force
(ContactBench's pad-balance servo: near joint 7's limit the arm drifts off its target and would push the key sideways
and pinch it lopsided), until the measured deadbolt is 0.3 mm past the jamb. When joint 7 has less than 12 deg left
(the 270 and 360 deg locks), regrasp: take the lead out (the hand back to the measured plug angle, the key inside its
play), open, rise until the fingertips are 8 mm above the bow, swing the open hand back 180 deg in 6 s (the bow
plate maps onto itself; the lock's friction spring holds the plug), come down and close. The swing is slow because
the arm's IK moves each joint at most 0.05 rad per step: ContactBench's 1 s swing made it turn the hand with the
shoulder as well and threw the hand 0.5 m off the lock into the door and the table (up to 471 N). At the end: take
the lead out, open, rise 120 mm and hold still.

## `cb_insert_key` (website 22, paper 21)

Grammar: `cb_insert_key` (no variations on the website). 1 variant. The door is `s5-u60-knob1d55-u90`, locked.

Task: key 1 starts pinched in the hand; insert it into the lock, let go and move away.

Start state: at the first physics step after the robot's reset the fingers are set touching the bow's faces and
their drives commanded closed (about 6 N per pad), and the key is placed between the pads at rest: blade along the
approach, its bitting turned the way the keyway takes it, the bow's end 18 mm above the pads' lower edge, with
offsets of ±1.5 mm along and across the pads and ±4 deg of tilt in the pinch plane drawn from the episode's rng.
From then on only the pads' contact holds it. The keyway is the kit's (the lock module's CAD section as convex
pieces): 3.0 x 9.5 mm, 25.5 mm deep, 0.25 mm of clearance on key 1's blade, nothing but contact guiding it.
ContactBench left this task out of its simulation: it puts the printed keyway's clearance at 0.01-0.13 mm, below
what its contact model resolves.

Checks: `key_inserted` (the key within 1 mm of its seat along the plug axis, its tip within 2 mm of the axis, its
blade within 5 deg of it); `released_and_clear` (as for turn key). Stages: key in the keyway, key inserted, released
and clear.

Expert (`insert_key.py`): every target is the key's own pose carried through the measured key-in-hand pose: carry
the key above the keyway with the wrist turning on the way; servo the measured tip onto the plug axis 3 mm above the
plug face (an integrator removes the arm's tracking error); lower it at 6 mm/s, the command at most 1.5 mm below the
measured depth (so the arm pushes no harder than that lead's stiffness), yielding sideways so the keyway's walls
centre the blade, until the key is within 0.3 mm of its seat; hold it there and open, yielding along the axis to
the measured force on the hand and rising 2 mm as the fingers open (the arm comes to rest a millimetre or two past
its last command: held there, it slid the pads down the seated key until the finger frames landed on the lock's
cone, and pressed them onto it with up to 48 N as the pinch let go); rise 100 mm and hold still.

## `cb_unlock_and_open_door` (website C03, paper C2.3)

Grammar: `cb_unlock_and_open_door` (no tokens: the website lists no variations of this task). 1 variant. The door is
the default `s5-u60-knob1d55-u90` with both modules live (nothing parked): the deadbolt and the latch each hold the
leaf. The doorknob module's knob, spring and unlock options exist as tokens of the knob task, but C03's page names
none of them, so none were added here.

Task: take the keychain off the hanging board, unlock the lock with key 1, turn the doorknob and open the door at
least 5 deg.

Physics: as the other scenes with the kit's keyring, each 2 ms step is split into two 1 ms substeps with the same
4 ms time constant (`pick_place.md`, shared physics): at 2 ms a part landing on the 2.5 mm band faster than about
0.7 m/s can pass through it. Two more rules keep the keychain's thin parts finite:
- the spin limit: after every physics step a free keychain part (the ring, a key, the fob) turning faster than
  100 rad/s has its angular velocity scaled back to 100 rad/s, its direction and its centre of mass's velocity kept.
  Genesis's integrator takes the gyroscopic term at the step's starting velocity, so a part this thin (key 1: 1.37 g,
  principal moments 32, 203 and 234 g.mm^2) tumbling in the air gains spin every step until the simulation blows up:
  parts that fell out of the hand were spun to 200-600 rad/s by their landing and diverged within 10-25 physics
  steps. From a state just before such a drop, jittered and released, 7 of 50 drops blew up without the limit and
  none of 40 with it. `info["spin_clamps"]` counts the clamps: an episode with none is, to the bit, the episode
  without the limit;
- until the arm or the hand first touches the ring or a key, every keychain part has extra damping (0.05 N.s/m on its
  translation, 5e-6 N.m.s/rad on its rotation); from that contact on, its damping is as built.

Start state: the kit's `hanging_board` (its hooks' collision rebuilt from their real 6 x 6 mm section, as in the
hanging tasks) stands beside the door at (0.60, 0.20) m +- 20 mm, its hooks pointing at the robot +- 10 deg. The
kit's `keyring` (its split ring as the CAD draws it: 21 mm bore, 26 mm outside, 2.5 mm square wire) hangs on one of
the three hooks, 10-18 mm along the bar from its root, turned at random in its plane. Key 1, key 2, key 3 and the
key fob, in a random order and each facing either way, are threaded on its band round its bottom: each part's ring
hole round the band (its edge towards the bow's end 0.3 mm inside it), its plate across the band, each part as close
to the last as the kit's collision hulls allow with 0.3 mm to spare. That state has no overlaps (a slow test checks
four random threadings at 0.2 mm, 0.02 mm against the ring). Then 1.5 s of physics with the arm at home: the parts
swing down and hang face to face under the hook, 14-23 deg apart round the band, held on by contact alone. The start
is handed over at rest: it runs on, the arm at home, until 2 s pass in which no point of the keychain moves more than
0.5 mm in any 0.5 s or 2 mm in all; a start not at rest within 10 s is drawn again (4 starts at most, then the one
closest to passing, flagged in `info`). The lock probe runs after it, so the episode starts with the leaf back on its
stop.

Checks: `locked_at_start` (the lock probe moves the leaf less than 1 deg); `keys_off_board` (the ring came off the
board: no hook's centre-line crosses its plane within its outer radius, with every key still on it, by linking
number); `unlocked_by_key_1` (the deadbolt drawn past the jamb with key 1 inserted, as `cb_insert_key` checks it);
`unlocked_then_opened` (the deadbolt and the latch both out of the strike before the leaf moved 1 deg);
`door_opened_5deg`; `keychain_intact` (no part's linking number with the ring changed during the episode,
checked after every physics step: no part can come off the CAD ring, so a change means the simulation passed one
through the band, and the episode ends there as a failure). Stages: keys off the board, key 1 in the lock,
deadbolt drawn by key 1, latch drawn by the knob, door opened 5 deg.

Horizon: 8400 steps (420 s). The paper times no C task, and the expert never succeeds, so there is no success time to
set it from; 420 s lets every development seed (0-20) reach its own failure point. The longest front half took
228.4 s (seed 17); `lay26` then takes 11.9 s and four re-lays 156.5 s (seed 8, which stops at 305.3 s): 396.8 s, with
23 s to spare.

Expert (`unlock_and_open_door.py`, its stages in `_unlock_stages.py`): it does not succeed. The arm's controller has
posture cost 0.1 on joints 1-6 (the default is 0.02 on all seven), so that the arm does not swing on the hand's tilts
and turns, and 0 on joint 7, which is left free to turn key 1. One episode from reset runs these stages (named as in
the code):
- front half, key 1 out of the keychain: `ring64` pinches the ring by its rim from above and lifts it off its hook
  along the hook's bar and over its tip; `lay64` carries the keychain over the table and lays it down with the chain
  dragged out behind it; `k1_hold` checks key 1 free of the other parts before every pinch (its blade and its face,
  at stations along it), recovers it when it is not (key 1, or the part beside it, picked up, hung and laid again),
  pinches it, tests the grip and lifts it until the chain hanging from it clears what lies under it;
- back half, key 1 to the lock: `lay26` lays key 1 again, face up with its tip towards the robot and the chain
  trailing; `relay30`, while key 1 is not free (on its edge, or its blade blocked), picks the chain up by the fob,
  carries it over a free spot and lays it again by a drag, up to four times; `dbow26` drags key 1 by its blade clear
  of the chain and pinches its bow from above; `pitch26` lifts it, turns it about the vertical and pitches it tip
  down, as the keyway lies; `lean23` carries it over the lock, puts its tip into the keyway, lets go and leans it
  home; `push25` turns it with a push on its bow, the fingers closed, until the deadbolt clears the jamb; `unwind18`
  unwinds the wrist on a joint path to over the knob; `knob` is the `cb_turn_doorknob` expert.

Every stage is guarded. A command that would put the hand into the table or the door is not sent; a stage stops when
the wrist's or an arm link's 10 ms force passes 30 N (the hand then rises 30 mm) or the grasp point falls 20 mm
behind its command (the hand then holds where it is). The front half's commands are paced to 0.08 m/s and 25 deg/s;
the back half's joint paths run at most 0.6 rad/s, and each of its actions is first checked on the controller's own
IK (the arm's links 30 mm off the door and 10 mm over the table). A failed stage ends the episode, except `lay26`:
`relay30` takes key 1 as it lies. In development, from three states saved with key 1 leant home in the keyway and the
chain hanging, `push25`, `unwind18` and `knob` unlocked the lock (the plug turned 89.1-89.6 deg) and met every check,
3 of 3; from reset, no seed has got key 1 that far.

`turn_safe`: `_doors.turn_toward(q0, q1, s)` turns q0 toward q1 by the axis and angle of R1 R0^T
(`_common.axis_angle`). When the same non-unit quaternion (float32 forward kinematics, |q| - 1 of -9.8e-9 to -5.2e-8)
comes in as both q0 and q1, R1 R0^T is exactly symmetric with its trace just under 3 (trace - 3 of -1.6e-7 to
-8.3e-7): the angle comes out at 4.0e-4 to 9.1e-4 rad while the axis is exactly zero, `axis_angle` divides 0 by 0,
and the NaN orientation goes to the arm's controller. Without `turn_safe` this happened from reset on seed 20 at
183.05 s, in a pick descent: the hand was thrown 73 mm in one step, then up to 324 mm, and the path guard ended
`k1_hold` (arm links 0 N); replayed from a state saved at its check 4, it happened at 170.50 s. `turn_safe` returns
q1 in exactly that case and `turn_toward`'s own result everywhere else; `_common` and `_doors` are unchanged. In the
shipped stages the turns of `fast_to`, `go`, `pacer` and `_leg` go through it. The evidence here ran with it at 8
call sites, 4 of which had no calls and are not in the shipped code. From reset it is identical, line for line in the
per-step trace, to the code without it on 4 development seeds (seed 13: 981 lines, 18: 760, 15: 2394, 16: 2079; 6214
lines, every summary line identical), with 0 firings in 5819 calls. On 2000 random quaternion pairs it differs from
`turn_toward` nowhere outside the zero-axis case. At the old NaN step (seed 20 from reset, `turn_safe` at the pacer
only) the run is identical for 2698 trace lines to 183.002 s, `turn_safe` fires at 183.05 s, and the run goes on to
hold key 1 at 194.7 s.

Key 1's separation, as shipped (the front half). `ring64` lifts the keychain by its ring, `lay64` drags it down flat
on the table, and `k1_hold` separates key 1 and holds it for `lay26`. `k1_hold` is a loop of checks. When key 1 has a
free tip-end pinch (vertical, or with the hand turned to its face), it is pinched and grip-tested: squeezed and
lifted a little, it must stay held and still in the hand. Otherwise one recovery is chosen from what is free:
`k1_route` (key 1 picked anywhere, the chain hung from it and laid with key 1 ahead), `e_route` (a band neighbour
picked by its far end, the row laid with key 1 on top), `ring_route` (the same from the ring), a sweep or a swing.
That is at most 4 recoveries, 2 more after a failed hold, and at most 2 holds. `hold_s` lifts key 1 until the chain
hanging from it clears what lies under it, holds it still and checks the pinch. The pad rule refuses a vertical pick
whose close leaves either elastomer pad under 0.02 N on key 1, and flies no vertical pick on that state until some
part has moved 10 mm. On the 21 development seeds (0-20, from reset, 1 ms physics) key 1 is held inside 200 s on 11:
seeds 4, 7, 8, 9, 10, 14, 15, 16, 18 and 19 (54.6 to 164.5 s), and 20 (194.7 s). Seed 1 is held at 217.6 s. `k1_hold`
ends by its own recovery budget, on every seed by 231.5 s (inside the 420 s horizon), with key 1 held on 12 of 21.
The other 9 fail in the front half: "key 1 not held after 4 recoveries" on seeds 0, 2, 6, 11, 12 and 13 (86.6 to
210.1 s); "goal not clear" on seed 5 (113.0 s); on seed 17 the last hold was set down (228.35 s); on seed 3 the arm
lost its path with joint 7 at its stop and the hand empty (231.5 s). The pad rule refused picks on seeds 1, 2, 3, 15,
17 and 20; on 1, 15 and 20 the loop went on to a two-pad hold. Arm links stayed at 0 N on every seed. The largest
10 ms mean of the gripper's contact force was 15.88 N (raw 16.87 N, seed 10). Provenance, by seed: on the 15 seeds
where no vertical close on key 1 reads a pad at no force, the results come from runs of an earlier version of the
front half, the shipped one without the pad rule, which takes the shipped front half's path there (identical line for
line in the per-step trace where checked: seeds 9, 16 and 18); on seeds 1, 2, 3 and 17, from runs of the shipped
front half before `turn_safe` was added; on 15 and 16, of the shipped front half; and on 20, of the shipped front
half with `turn_safe` at the pacer only.

Verdicts: the task's verdicts are the final runs of the shipped expert, from reset under the 420 s horizon: seeds 0-2
(`--seed N`) and a held-out block. Seeds 0-2: 0/3. Times in this section are the episode's clock from reset, which
includes the 0.6 s lock probe; the expert's printed `sim_time_s` counts from its first action, so it reads about
0.6 s less.
- seed 0: the front half ends at 129.6 s with key 1 not held after four recoveries. Key 1 was picked by its face
  twice (once the hold weakened as the chain came up and key 1 was set down, once the pick did not hold) and key 2
  was picked twice to clear it (laid once, set down once); no station on key 1 was free after them.
- seed 1: the front half holds key 1 at 217.6 s after four recoveries: key 2 was picked three times and the ring once
  to clear it, each time hung and laid again, and one vertical pinch was refused by the pad rule (one pad not on
  key 1). `lay26` then stops at 231.3 s, its next action taking joint 7 within 0.02 rad of its limit, and `relay30`
  stops on the same check at its first action.
- seed 2: the front half ends at 201.1 s with key 1 not held after four recoveries. Two vertical pinches were refused
  by the pad rule (one pad not on key 1); the fob could not be picked once, a swing moved key 1 0.9 mm, and the chain
  was laid again twice, hung from the fob and from the ring; at the last check the fob lay over key 1 and no station
  on it was free.

On seeds 0-2 the peak wrist force was 10.1-12.2 N (raw 10.1-12.7 N) and the arm links stayed at 0 N; no spin was
clamped and `turn_safe` did not fire. On the held-out block (three seeds) the shipped expert fails too: on two the
front half ends with key 1 not held after four recoveries (177.3 and 192.8 s), and on the third key 1 is held and
laid again, and `relay30` then finds no clear pick of the fob (142.6 s). There the peak wrist force was at most 13.4
N (raw 14.7 N), the arm links stayed at 0 N, no spin was clamped, `turn_safe` did not fire and the keychain stayed
intact.

Why key 1 does not reach the lock, and what was tried:
- Of the 12 development seeds whose front half holds key 1 (key 1's separation, above), the back half as shipped
  stops: on seed 1 at `lay26`'s IK check, its next action taking joint 7 within 0.02 rad of its limit (231.3 s); on
  seed 15 in `relay30`, with key 1 face down at the far site, the other parts 16-32 mm behind it and no pinch of the
  fob that clears them (189.0 s); and, from states saved at the start of `lay26`, in `relay30` on seeds 7 and 8
  (key 1 flat in front but not free after four re-lays; 191.4 and 305.3 s), 9 (four re-lays do not leave it flat;
  191.3 s), 14 (no pinch of the fob clears the other parts; 140.1 s) and 19 (the fob has clear pinches but none whose
  arm path passes the IK check; 131.2 s). Earlier versions of the back half, from the same holds, stopped on seed 10
  with the fob against the door (every pinch of it that clears the other parts brings the hand within 2 mm of the
  door), on seed 18 with key 1 flat in front but not free after four re-lays, on seed 4 with key 1 face down and no
  pinch of the fob that clears, and on seed 16 with no plan that turns key 1 tip down for the lock clear of the door
  and the table; seed 20's back half has been run only from an earlier hold, where the parts behind key 1's bow
  blocked the bow pinch at every opening. The peak wrist force in these runs was at most 19.1 N (raw 19.1 N), with no
  arm contact.
- The ring runs through key 1's bow hole, and keys 2 and 3 and the fob hang from the ring, so wherever key 1 is laid
  the others land within a ring's width of its bow. Over 19 replayed lays on seeds 7, 8 and 14, the other keys'
  origins ended 0.5-14.5 mm from key 1's, within a few degrees of its heading, their edges 0-0.5 mm from key 1's and
  often touching it. The blade pinch needs an open finger's width (3 mm) clear beside the blade at one of eight
  stations 4-25 mm from key 1's origin, or beside the bow.
- Laying again, up to four times: the fob picked up, the chain carried over a free spot, lowered and dragged so that
  key 1 tips onto its back, then let go. Over 13 such lays on seeds 3, 7, 8, 14 and 18, 8 left key 1 face up in the
  front half and none left it free. Stopping the lay when the hand's force passes 3 N (the put-down stop) changed
  where key 1 came to rest, not whether it was free (2 of 2 like-for-like lays).
- The lay varied, each variant from the same saved state: dragged 0 or 60 mm instead of 30, dragged across key 1
  either way, moved 30 mm sideways before the let-go, or let go with the fob 20 or 40 mm over the table instead of 8.
  On seeds 7, 8 and 14 none of the 19 variants left key 1 face up and free; on seed 18 one of 6 did.
- Pulling the held fob 30 or 50 mm along key 1's bow before the let-go: the chain is slack between the fob and key 1
  (0.07 N on the hand), and key 1 moved 3 mm.
- Pushing the fob with the closed hand off what it lies on, from 7 such states: 3 pushes were stopped on the way down
  by a touch or a rise in force, 3 moved the chain without separating the keys, and 1 (seed 8) freed key 1's blade.
  From that state key 1 was dragged 80 mm by its blade, twice, and its bow was still blocked: the fob and key 3,
  pulled along behind it by the ring, lay against both of the bow's edges. Two other runs of seed 8 and seed 7, and
  seed 20, stopped at the same place.
- The fob pick keeps the open hand 5 mm off the other parts on its way down (planned so, and guarded by touch and
  force). It changed no flown pick on the 12 relay starts. Over 12 saved re-pick states it changed the pick on 2: on
  one, two picks were refused before a third was flown; on the other, all 191 candidate picks passed within 5 mm of
  key 1 (1.9 mm under the open hand's path), so none was flown. It kept the pick on 5, and 5 had no pinch of the fob
  that clears the other parts at all.
- Planning the lay before the fob is picked was not built: on seeds 7, 8, 14 and 18 all 192 lay lines tried (12
  directions, 4 profiles) were clear of the parts on the table, and only the arm's check failed, on 5 of them.
- No fixed edge in the scene can hold key 1 with its bow overhanging, for a bow pinch in the air: key 1 (1.37 g) and
  the 6.40 g hanging from its hole balance 18.5 mm from its origin towards the bow, under the pads at every bow
  station, so on an edge that leaves the bow free all 7.8 g overhang by 17-25 mm and key 1 tips off as soon as the
  pads open (the table's own edges are beyond the arm's reach).
- Lowering key 1 into the keyway from a ring hold (the first version of the expert, on an earlier start rule): 0/5 on
  seeds 0-4. The four parts hang face to face, 0.3 mm apart, so a neighbour beside key 1 lands on the plug face
  before key 1's tip reaches it.

## Verdicts

Every variant on seeds 0-2 (`cb_insert_key` on seeds 0-8), one process per seed
(`python scripts/contactbench/experts/<task>.py <tokens> --seed N`), on the final base (the pad model with
torsional friction, 2026-12-09). Peak wrist force: the gripper's net contact force averaged over 10 ms (raw per-step
peak in brackets).

| Task | Episodes | Peak wrist force | Simulated time |
|---|---|---|---|
| `cb_turn_door_handle`, 30 variants | 90/90 | 14.8-27.4 N (18.6-35.6 N) | 9.1-12.6 s |
| `cb_turn_doorknob`, 90 variants | 270/270 | 4.6-7.4 N (5.2-7.4 N) | 8.5-10.0 s |
| `cb_turn_key`, 4 variants | 12/12 | 9.1-10.3 N (9.4-18.8 N) | 12.5-31.2 s |
| `cb_insert_key` | 9/9 | 10.2-13.0 N (10.6-20.2 N) | 12.9 s |

On the handle the stiffer spring takes more force: 14.8-21.8 N on the 5 mm spring, 16.3-24.4 N on 7.5 mm and
19.2-27.4 N on 10 mm (handle 1 up to 27.4 N, handle 2 up to 23.8 N). The knob's pinch carries the torque in the pads'
friction, so the wrist reads little of it at any spring. On the key, the 270 and 360 deg locks take a regrasp
(567-623 steps against 249-302), the 90 and 180 deg locks none. C03 is in its own section above.

## Differences from ContactBench

- Robot and contact model: DexSuite's Franka + UMI and its IK replace ContactBench's FR3 rig; Genesis's no-slip pass
  replaces MuJoCo's impratio 10; the pads and their finger frames get a 10 ms contact time constant (see above).
- `cb_turn_key`: the key is a free body turning the plug through contact (ContactBench welds it into the plug); the
  regrasp lifts the open hand off the bow and swings it in 6 s (ContactBench: at the grip height, in 1 s).
- `cb_insert_key`: simulated (not in ContactBench's simulation); the key starts in the hand, as the paper says.
- `cb_turn_doorknob`: the pads bear on the knob's widest section, not 15 mm below the equator; the turn command is
  capped at the knob's stop; the leaf is lifted to 15 deg (ContactBench: 45 deg; 5 deg is the criterion), as in the
  handle expert.
- `cb_unlock_and_open_door`: ContactBench does not simulate C03 ("not implemented as chained tasks"); the keychain's
  start is generated (threaded without overlaps, then settled until at rest) rather than placed by hand; the free
  keychain parts' spin is limited to 100 rad/s; the horizon is 420 s, not 60 s (the paper times no C task; above);
  the expert does not succeed (above).
