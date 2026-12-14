# Held-part tasks (`dexsuite/environments/single/contactbench/plugs.py`)

Three insertions and a placing whose part starts in the hand. Shared:

- Held in hand: after the robot's reset the task puts its free part between the UMI's pads at the task's grasp
  (with an in-hand offset and turn drawn from the episode's rng), sets the fingers on the part's faces and commands
  them 10 N per finger past it. That is the initial state, not an attachment: from the first step only contact and
  friction hold the part, and the policy's finger targets set the squeeze.
- Starts: the socket (outlet, USB slot, Ethernet shell, card holder) is drawn in the paper's 0.15 m square at
  (0.50, 0.00) m and turned up to ±20 deg (ContactBench's seeded starts).
- The tests of the result: the paper's criteria end with a test ("does not noticeably move when further pushed
  toward the slot", "can't be withdrawn by a light pull"). ContactBench's experts make it themselves before they let
  go, and so does the robot here on the USB stick (pushed by the closed fingertips on its back) and the Ethernet
  plug (pulled by the pads): the robot's test, `SocketTask`. With the part in place, touched by the robot, at rest
  (within 0.02 mm of one place for 0.5 s) and held lightly (its socket taking under 5 N against the test's
  direction), the env notes where the part rests. The test begins once the socket takes 5 N; the socket must then
  take 6 N or more for 0.5 s in all with the part in place, and the test ends when the robot has been off every task
  object for 0.1 s (a contact lost for a step does not end it). Over the test the part must not move along the
  test's direction by the task's limit from where it rested. The robot's last test counts. The Ethernet plug's pull
  is judged as ContactBench judges it instead: no rest first, and the rise measured from the seat (its checks
  below). The charger's push is an
  evaluator's, made by the env after the robot is done: once the block is in place, the robot has let go, moved 40 mm
  from where it let go and stood still and off every task object (under 0.05 N) for 0.5 s, and the block has stayed
  within 0.02 mm of one place for 0.5 s, an evaluator's fingertip pushes it along the insertion axis at its centre of
  mass. The fingertip moves on at 10 mm/s and pushes through a spring and a damper (1000 N/m, 5 N s/m) up to 8 N,
  holds it 0.5 s and lets go over 0.25 s; 0.25 s later the block must not have moved 0.3 mm or more along the push.
  A touch by the robot cancels it. Why the USB and Ethernet tests are the robot's: "Physics findings".
- Physics: the base's pad model (pads 1.4 friction and 10 ms, their finger frames 10 ms, torsional friction 5 mm,
  `_base.PadTorsion`) and its no-slip pass (40 iterations), unchanged. Seated and held parts are set at their rest
  poses.
- Horizon: 1200 steps (60 s, the paper's limit).

## `cb_plug_in_charger` (website 23, paper 22)

Grammar: `cb_plug_in_charger[-f0p4|-f0p7|-f0p85|-f1][-block1|-block2|-block3|-block4|-block5]`; defaults `f0p4`,
`block1`. Tokens: the outlet's printed spring ("Insertion force": 0.4 / 0.7 / 0.85 / 1 mm indent spring; the pads'
rate 28.0 / 36.7 / 41.0 / 45.3 N/mm) and the charging block ("Object geometry": charging block 1-5; block 5 is on the
website only). 20 variants.

Task: insert the charging block held in hand fully into the outlet, let go and move away.

Start state: the block pinched across the faces parallel to its blades, prongs down, the fingertips 4 mm above its
lowest face, in-hand offset up to ±1.5 / ±2 mm and ±3 deg. Masses: ContactBench's (the suite plug's 60 g scaled by
printed volume: 43 / 22 / 60 / 12 / 64 g).

The outlet pads' contacts carry a damping ratio of 3, as the USB slot's jaws do; with block 3 the pads' contacts
with its blades carry 5 (see "Physics findings").

Checks (ContactBench's): `fully_inserted` (within 0.5 mm of the seat, on its axis within 1 mm, within 3 deg of
upright); `no_motion_when_pushed` (the evaluator's 8 N push toward the outlet leaves it less than 0.3 mm deeper);
`stays_seated_after_release` (it did not come out more than 0.5 mm after the robot let go); `released_and_clear`.
Stages: prongs in the slots, fully inserted, released and clear, held when pushed.

Expert (`plug_in_charger.py`, on `_plugs.py`): see "Experts".

## `cb_plug_in_usb` (website 27, paper 26)

Grammar: `cb_plug_in_usb[-f0p2|-f0p4|-f0p6][-stick1|-stick2|-stick3|-stick4]`; defaults `f0p2`, `stick1`. Tokens:
the slot's printed spring ("Insertion force": 0.2 / 0.4 / 0.6 mm indent spring, 66 N/mm per jaw) and the stick
("Object geometry": USB stick 1-4). 12 variants.

Task: insert the USB stick held in hand fully into the slot, let go and move away.

Start state: the stick pinched across its thin axis, plug down and keyed to the slot, the pad tips 2.5 mm above the
slot's face once seated (ContactBench), in-hand offset up to 1.5 mm and ±3 deg; every stick carries ContactBench's
15 g conditioning mass. The plug has 0.175 mm of play per side in the mouth; two sprung jaws clamp its narrow sides.

The slot's jaw contacts carry a damping ratio of 3 (the kit's Ethernet latch conditions its lips the same way; see
"Physics findings").

Checks: as for the charger, with ContactBench's USB limits, but the push is the robot's (ContactBench's expert pushes
8 N before it lets go): `fully_inserted` (0.5 mm), `no_motion_when_pushed` (the robot's push test: the slot takes 6 N
or more for 0.5 s and the stick goes less than 0.3 mm deeper than where it rested), `stays_seated_after_release`
(0.3 mm), `released_and_clear`. Stages: plug in the mouth, fully inserted, held when pushed, released and clear.

## `cb_plug_in_ethernet` (website 26, paper 25)

Grammar: `cb_plug_in_ethernet` (no variations). 1 variant.

Task: insert the Ethernet plug held in hand until its latch catches, let go and move away.

Start state: the kit's 5-port shell on its side, ports up; the plug goes into port 5 (ContactBench's); the plug
pinched on its rear block's flanks, nose down, clear of its latch tab, the pad tips 2 mm above the shell's face once
seated. The tab is a hinge on the kit's estimated stiffness: the port's lips press it on the way in and it springs
back behind them 0.85 mm before the seat.

Checks (ContactBench's): `fully_inserted` (it went within 0.3 mm of the seat and is within the latch's 1.2 mm of
play); `latch_engaged` (the tab was pressed past 12 deg on the way in and is back below 8 deg); `light_pull_held`
(the robot's pull through its pads, as ContactBench's expert makes it, judged as ContactBench judges it,
`appendix_tasks/plug_in_ethernet.py` lines 520-522 and 552: once the plug has been home, the latch takes 6 N or more
for 0.5 s in all while the robot pulls, and the plug rises less than 1.5 mm from its seat; there is no rest first
and no bound on where the plug is while the pull counts, other than that rise); `stays_latched_after_release`;
`released_and_clear`. Stages: nose in the port, latched, held when pulled, released and clear.

Evaluator correction, found by a sweep on unseen seeds: the env first judged the pull as it judges the USB push,
the plug at rest under a light hold first (within 0.02 mm for 0.5 s, the port taking under 5 N), the pull counted
only within the 1.2 mm of `fully_inserted`, and the rise measured from where the plug rested. ContactBench asks
none of these. On the earlier expert's runs on seeds 0-2 and 100-159 the env's first criterion passed 56 of 63: in
5 no rest was noted (the tab's spring lifted the plug toward its catch at 0.1 to 0.25 mm/s all through the 3 s
light hold), in 1 the plug rose past 1.2 mm under the pull and it counted 0.40 s, and in 1 the plug crept out of the
pads. ContactBench's criterion, re-scored on the same runs, passed 62 of 63 (the one that crept, "Physics
findings"). With the current expert and ContactBench's criterion, 203 of 203 pass on seeds 0-2 and 100-299, the
plug rising at most 1.25 mm from its seat (the wrist's 10 ms peak 14.6 to 20.3 N, at most 40.8 s).

## `cb_place_card_into_holder` (website 24, paper 23)

Grammar: `cb_place_card_into_holder[-n1|-n2|-n3]`; default `n3`. The token is the website's "Number of objects":
the cards already in the holder (ContactBench simulates three). 3 variants.

Task: put the card held in hand into the holder in front of the cards already there, let go and move away.

Start state: the kit card holder in the square, its slot turned up to ±20 deg from the world's y axis; the deck laid
out as ContactBench's closed form (parallel cards leaning 12 deg away from the robot, their bottoms on the floor, the
rear card on the posts' top corner, faces 0.05 mm apart). With three cards the floor in front of the deck has 1.9 mm
left for the new 1.2 mm card. The new card starts pinched on its faces near its top edge, upright, the pad tips 5 mm
below the edge (ContactBench), offset up to ±5 mm along the edge and ±1.5 mm up or down, turned up to ±3 deg. The
cards are ContactBench's analytic box collider (85 x 55 x 1.2 mm) with a 20 ms contact time constant
(`pick_place.box_card`, `pick_place.soften`); the deck cards' contacts carry a damping ratio of 3 (`DECK_DAMPRATIO`,
see "Physics findings").

Checks (ContactBench's): `card_in_holder` (its four bottom corners inside the slot's walls within 0.3 mm, its lowest
point within 0.5 mm of the floor, its lean within 3 deg of the front card's, its face within 0.6 mm of the front
card's, at rest: every corner's drift under 2 mm/s); `existing_cards_remain` (each card moved under 3 mm and turned
under 3 deg, still in the slot on the floor, at rest); `released_and_clear` (the hand 50 mm from where it let go,
off the cards and the holder for 0.5 s); `robot_stopped`. Stages: card in the slot, card in the holder, released and
clear.

## Experts

All four drive the task through `make_env` and `Pilot`, close the loop on measured poses and the measured wrist
force, and never set scene state.

Plugs (`_plugs.py`, used by `plug_in_charger.py`, `plug_in_usb.py`, `plug_in_ethernet.py`):

1. Carry and align: the plug's measured pose in the measured wrist frame gives the grasp target that puts the plug
   on its approach pose; a servo on the measured plug pose (integral, 0.05 mm tolerance) removes the rest. The wrist
   turns so that the plug's own axes, as it sits in the pinch (±3 deg), match the seat's.
2. Enter: down the socket's axis at 3 mm/s on the pinch, the sideways servo on until the tip is in the mouth, then
   the socket guides it; stop when the axial force passes 2 N or the hand leads the plug by 1.2 mm.
3. Push home on the pinch: admittance along the axis (4e-5 m/N per step, at most 5 mm/s, 1.5 mm/s in the last
   1.5 mm). The force reference rises 25 N/s while the plug does not move, up to 38 N, and stays 6 N above the
   measured force while it does. The arm yields sideways (`Pilot.give`, zero force wanted) and the wrist turns at
   most 0.1 rad/s toward the seat's orientation (charger blocks 1 and 5, and block 3 on f0p4), or the hand moves
   sideways by the plug's measured tilt so that it stays square (charger blocks 3 and 4 through the entry). The
   squeeze follows the force: 8 x the push over the two pads' 0.6 x 1.4 holding share (the base's no-slip pass), 10
   to 38 N per finger.
4. Regrip when the plug creeps into the hand by the task's budget (USB 1.2 mm; charger per block): unload, open
   1 mm past the plug, move the pads back along it by what it crept, close on it with 10 N, push on.
5. Press home on the back (`press_home`): the hand unloads, lets go with the plug in the socket, rises until the
   fingertips clear the plug's top by 8 mm, closes its fingers and presses the plug's back with the same
   admittance, moving sideways by the plug's measured tilt times its lever so that the plug's axis stays on the
   socket's (`push(square=...)` does the same on the pinch). A plug tilted more than 2 deg is first pressed upright
   with at most 10 N.
6. Charger, per block: blocks 1 and 5 at the pads' entry unload, open 0.6 mm and take the pinch 3.5 mm further up the
   block (5 mm creep budget; through the stiff springs' entry they creep 4 mm into the hand), then go home on the
   pinch. Block 5 on f1 regrips after 4 mm: with 5 mm it crept 4.5 mm into the hand by the seat, and the fingertips
   met the face plate 0.35 mm before the seat and pressed it with up to 48 N as the push rose to its cap (seed 0:
   38.5 N at the wrist); with 4 mm it regrips first and peaks at 30.9 to 32.0 N (seeds 0-2). Block 2 is pressed home
   on its back from the pads' entry on f0p4 and f0p7 (it turns in the pinch under the
   stiffer springs). Block 4, block 3 on f0p7, f0p85 and f1, and block 2 on f0p85 and f1 go through the entry on the
   pinch, held square (the force reference rising 100 N/s, so that they creep less; they may creep 8 mm into the hand
   on the way), the hand lets go 10 mm before the seat (block 2: 9 mm; the pads now clamp the blades) and presses
   them home on their backs, up to 60 N. A push through that stalls past the pads' chamfer (10.9 mm or less from the
   seat) regrips and pushes again. Block 2's push through also yields sideways (`Pilot.give`): held rigidly sideways,
   on the base with torsional friction, it turned up to 10 deg in the pinch at the entry and stalled 10.4 to 10.9 mm
   before the seat through three regrips (f1 seed 0), and let go on the chamfer it took 53 N (87 N raw) to press
   home; pressed with at most 38 N it stalled there upright. Yielding, it went through in 6 runs of 6 on f0p85 and
   f1, at 20 to 31 N, but on f1 it leans 4 to 8 deg in the pinch through the entry (the hand yields with it), one
   blade up to 0.9 mm behind its middle (the blades are 13.3 mm apart). Let go 10 mm before the seat, it was pushed
   back onto the pads' chamfer as the hand unloaded in 3 runs of 10 (f1, seeds 100-109; the lagging blade 10.76 to
   10.87 mm from the seat, while at 10.66 mm or less the pads drew the block in) and tipped over in the open hand:
   pressed home from there it took 51 N (2 runs), or it lay 15 deg off and 7.4 mm off the slots' axis, the closed
   fingertips came down beside it and pressed the outlet with the 10 N of a tipped block, and it was not inserted in
   60 s (1 run). Let go 9 mm before the seat, the pads drew it in as the hand unloaded (26 runs of 26 on f0p85 and
   f1, seeds 0-2 and 100-109, at 18 to 31 N).
   Let go at the entry of f0p85 and f1, block 2 tipped 10 deg, and pressed upright again it wedged there 1 to 1.5 deg
   off and took 39 to 52 N. Block 3 on f1 goes through with its push capped (`ENTRY_CAP`): the hand holds the wrist
   force's magnitude (what the 40 N limit reads) at most 36 N and waits there for the pads to give, its target
   advancing at most 1 mm/s, the arm yielding sideways and the hand keeping the block square; then it yields sideways
   for 1.5 s and lets go. Held rigidly sideways at 1.6 mm/s the block needs 35.7 to 37.2 N to cross the pads' crest,
   and its 10 ms peaks reached 35.5 to 41.2 N (see "Physics findings"); capped, it leans up to 5.7 deg in the slots'
   play, the narrow pad holds it back less, and the entry takes 22 to 30 N over 200 ms (5.6 to 9.1 s; seeds 0-2 and
   100-109). The give's offset (at most 6 mm) runs out on the way and the square servo loads the block sideways, 12
   to 25 N at the wrist as the push ends: let go so, the block leaned up to 7.5 deg as the hand rose and was drawn
   back to 10.67 mm from the seat, 0.2 mm short of the pads' chamfer, and the let-go set 3 runs' peaks (30.8 to 36.1
   N). After the sideways yield the wrist reads 6 to 13 N across, the block stays 9.4 mm or less from the seat and
   leans at most 3.8 deg until the press, and the runs peak at 26.6 to 33.0 N (13 of 13 inserted). On f0p4 block 3
   (whose pads clamp it too lightly to hold it upright) goes home on the pinch (creep budget 3 mm); block 4 pushed
   home there on the pinch crept onto the fingertips and, in 1 seed of 3, tipped 4 deg at the seat under 50 N.
7. USB: pressed home on its back from the mouth (step 5), up to 38 N (f0p6: 60 N, its jaws' entry takes 46 N), held
   with 10 N at the seat. The press then bleeds at 40 N/s to ContactBench's 4 N and holds it until the measured stick
   has been still (within 0.01 mm for 0.6 s, at most 4 s; the env notes where it rests: a stick 4 held for a fixed
   1.5 s still settled 1.2 s into it, and its test was not made), rises at 10 N/s to 9 N, held to 1.2 s (the push
   test; ContactBench pushes 8 N), and the hand lifts 6 cm. On the pinch the stick turned in the pinch (up to 10 deg
   on f0p6, where it crept into the hand faster than the regrips won it back), the sideways servo then loaded the
   mouth with up to 20 N, and a stick 1 deg off stopped 0.26 mm out on one edge of its shoulder.
8. Release after a push on the pinch (the charger, the Ethernet plug): the hand opens the pads slowly with the
   seated part still pressed with 5 N, the press easing to zero as the squeeze goes (a press still on when the pads
   let go dropped the hand onto the socket: 42 to 65 N on the USB slot); after a push that stalled at its cap it
   first eases off to that press. Then it lifts 6 cm and stands still (8 s: the charger's evaluator's test starts
   once the robot and the block have been still for 0.5 s and takes 1.8 s).
9. Ethernet: the nose goes in on the pinch until the lips meet the latch tab (9 mm before the seat), then the tail is
   pressed home (step 5, its 33 mm lever) and held with 5 N at the seat. The hand rises 3 mm, opens, takes the plug's
   flanks again where the start grasp held them (from the measured plug pose) and closes. It holds the new pinch 1 s
   without force while it moves sideways to lean the plug 0.7 deg in the port, its back toward the shell's middle
   (kit -x), and keeps that lean through the pull (the pads' creep, "Physics findings"). The pull: the force
   reference falls at 10 N/s to -8 N (ContactBench caps its pull at 10 N; while the plug is more than 1.2 mm out of
   its seat it is held at -7 N and the hand backs off no further), and it ends once the wrist has pulled 6.5 N or
   more for 0.8 s, at most 2 s. If the plug creeps 2 mm out of the pads first, or the pull runs out of time, the
   hand eases off, opens, takes the plug again and pulls again, up to 3 pulls. Then it pushes the plug back onto the
   back wall on the pinch (up to 38 N, 4 s) and lets go (step 8). On seeds 0-2 and 100-299 the first pull held in
   180 runs of 203 and the second in the other 23; the latch took 6 N or more for 0.77 to 1.21 s, and the plug rose
   past 1.2 mm in 26 runs, at most 1.25 mm.

Card (`place_card_into_holder.py`): measures the deck's front card; the new card is to stand on the slot's floor
9 deg more upright than that card, its bottom-back edge 0.3 mm in front of that card's face, in the middle of the
slot's length. The expert carries the card 60 mm above that pose and lowers it straight down at 20 then 10 mm/s, the
measured card servoed onto the vertical line and the front card measured again at each step. It lets go once the
card is on the floor (or when it stops) and opens the pads 3 mm past the card, the hand moving toward the slot's open
side as they open so that the deck-side pad backs off the card by 0.3 mm only. It lets the card settle (the card
leans back onto the deck-side pad), retreats 40 mm up the deck's plane and 50 mm up, and stands still. Once the pads
leave the card's top edge, the card tips back onto the front card's top edge, leans the deck on by up to 0.5 deg and
rests within 0.1 mm of the front card's face and 0.25 deg of its lean. ContactBench's expert slides the card down the
front card's face and lets go above that card's top edge (see "Physics findings").

## Physics findings

- A pinched plug creeps along the pads under a steady axial load, and faster once it also bears on its socket (the
  socket's contacts share the no-slip pass with the pads): at the base's earlier 20 ms pads, block 1 pinched at
  38 N per finger held 40 N in the air without creeping, while in the outlet it crept about 0.1 mm/s per N of push
  from about 4 N at a third of that squeeze. The experts squeeze 8 x the push and regrip.
- The charger's entry (the blades on the outlet pads' chamfer) is the hard part: on f0p7 it takes 22 to 28 N over
  13.2 to 11 mm before the seat, then 2 to 15 N to slide home. Unloading on the chamfer lets the spring push the
  block back out, so a regrip there loses ground; hence the raised pinch for blocks 1 and 5.
- On the stiff springs the needed force reaches the wrist limit. The kit's rail probe (`probes_insertion.
  outlet_insert`, dt 2 ms, the pads conditioned as in the task): sliding force f0p7 19.8 to 20.2 N (model 20.5),
  f0p85 26.7 to 27.4 N (27.9), f1 34.6 to 35.9 N (36.3); entry peak over 10 ms 41.9 to 44.9 N (f0p7), 58.9 to
  60.6 N (f0p85), 77.8 to 79.0 N (f1), blocks 1 to 5 at the pads' ratio of 3 (block 3 at its own, below: 20.2,
  27.5 and 36.0 N; 43.0, 59.2 and 77.4 N). On f1 a block needs 36 N just to slide through the pads.
- Charger block 3's entry on f1, held rigidly sideways and pushed at the expert's 1.6 mm/s, needs 35.7 to 37.2 N at
  the wrist quasi-statically (over 200 ms; 33.9 to 35.4 N over 1 s), 34.4 to 35.4 N of pad force on the block,
  matching the kit's model (2 mu ke e = 36.2 N) within the rails' tolerance (10 %): the spring and the pads' lead-in.
  Along the axis the narrow pad holds the block back with up to 16 to 19.5 N 12.75 to 12.5 mm before the seat (0.4 to
  0.5 mm open), the wide pad with up to 22 to 25 N 12 to 11.5 mm before it (0.6 to 0.8 mm open), the two together up
  to 34.4 to 35.4 N (the pads' contact forces on the block, sampled every 50 ms, medians over 0.25 mm of depth; seeds
  0-2 and 105). Frictionless, a blade's corner on a pad's lead-in arc (radius r = 2.2 mm) needs at most
  `k ((e - r) tan t + r sin t)` along the axis, at `cos^3 t = (r - e) / r` (k the pad's rate, e its indent): 0.42 k e
  = 19.1 N per pad on f1 (38.2 N for both at once), 13.2 N on f0p85, 8.6 N on f0p7. The paper's printed outlets take
  8.04 to 29.26 N (Sec. IV-A, Fig. 5(c), the kit's 0.4 and 0.85 mm springs); the 1 mm spring's rate is ContactBench's
  extrapolation, so the paper has no figure for f1. The rigid push's 10 ms peaks there (35.5 to 41.2 N, seeds 0-2 and
  100-109) are this floor and the pads' lost contacts: in each step in which an open pad loses its blade and finds it
  again the outlet's force on the block falls to about 9 N, and it returns at about 50 N the next, which adds 3.4 to
  4.2 N to a 10 ms mean (seed 105: 41.2 N). Capped at 36 N, slower and yielding sideways ("Experts", step 6), the
  block leans up to 5.7 deg in the slots' play, the narrow pad holds it back with 6 to 14 N in 12 runs of 13 (the
  rigid push: 15.5 to 17.7 N; the pads' forces on the block every 50 ms, seeds 0-2 and 100-109), and the entry takes
  22 to 30 N over 200 ms.
- Wrist-force spikes: most peaks above 40 N are single 2 ms physics steps on one pad or finger frame (for example
  116 to 126 N on block 5's pad during an unload at a 25 N squeeze, with 2 N on the steps around it; 38 to 51 N on
  a frame for USB stick 3; 70 to 76 N for stick 2). Opening the pads with the seated block still pressed removed
  the unload spikes (block 5 on f0p7: 126 to 36 N).
- The USB "sink" (round 1: under the evaluator's 8 N push, a seated stick 2 or 3 sank 1.4 to 2.0 mm and stayed) is
  not a missing, soft or friction-only stop. Set on its stop, a stick moves 0.000 mm under 8 N. The expert's released
  stick hung 10 to 30 um above its stop on the jaws' friction (the stop carried 12 N in the seat hold, and the stick
  rebounded). Under the push both jaw contacts dropped out for one 2 ms step (a sliding contact's penetration under
  GJK's tolerance; the kit's table: up to 22 % of steps at dt 2 ms), and the 15 g stick fell freely: 5.3 N gave it
  0.68 m/s, 1.37 mm in that step, through its stop (stick 2 through the 1 mm top wall), where it jammed (65 to 650 N,
  a jaw at its 1.2 mm travel limit). Fix, the task's own variant of the slot (`plugs.py`, `USB_JAW_DAMPRATIO`; the
  asset files are unchanged): the jaws' contacts carry a damping ratio of 3 (their geoms 5 against the stick's 1; the
  kit's Ethernet latch conditions its lips with 3 for the same reason). The 5 failed round-1 cases then pass. Set
  0.02 mm off its stop in the f0p4 slot (state set directly), stick 2 sank 1.5 and 1.3 mm under the push in seeds 1
  and 2 at the kit's damping and moved under 0.002 mm at the task's (on the base before torsional friction; on the
  base with it, see the evaluator's force below). The kit's rail probe (`probes_insertion.usb_insert`, dt 2 ms, stick
  1; jaws at the kit's ratio -> conditioned): sliding force f0p2 10.28 -> 10.15 N (model 10.56), f0p4 19.29 -> 19.54
  N (21.12), f0p6 27.73 -> 29.86 N (31.68); 10 ms entry peak 14.8 -> 13.9, 28.8 -> 28.6, 45.9 -> 46.3 N; zero-force
  steps 15.7 -> 13.0 %, 12.5 -> 5.4 %, 10 -> 0 %; seated depth (12.0 mm) and jaw openings (0.2 / 0.4 / 0.6 mm) exact;
  stick 2 likewise; a flipped stick still stops on the key 1.5 mm in.
- The USB f0p6 entry takes more than the wrist limit: the kit's probe needs 46.3 N over 10 ms (ContactBench's own
  probe: a 43.6 N peak). On the pinch the stick turned up to 10 deg and crept into the hand faster than the regrips
  won it back (peaks 18 to 28 N, 0 of 4 seated).
- The same one-step fall hit the outlet: charger block 4 (12 g), held by the pads 0.065 mm off its stop with 25.5 N
  on each pad, lost both pad contacts in one step when the evaluator's push reached 8 N and fell 2.5 mm, through the
  2 mm face plate (it then jammed in the shell at 1100 to 1400 N, 3 deg off). With the pads' contacts at a damping
  ratio of 3, as for the USB jaws, seeds 0 to 2 held (before: 1 of 3).
- Charger block 3's pads lose their contact for single steps. Genesis's multi-contact points on its blades (prong 1
  is four convex pieces, about 17 points on its pad; prong 0 one piece, 4 or 5) share the pad's force at almost no
  penetration; when the deepest point's overlap reaches zero, the next step's detection finds no contact, the pad
  springs 0.1 to 0.24 mm into the blade within that step, and its return kicks the block. With the pads' contacts at
  a damping ratio of 3, on f0p7 an open pad lost its contact in 65 to 104 steps of a run (2 to 14 with the block
  seated), and the evaluator's push moved the seated block 0.3 mm or more in 3 runs of 40 (seeds 100-139; median
  0.045 mm, p90 0.166 mm). Fix, the pair's parameters (the pads touch only the inserted block's blades, and a contact
  takes the mean of its two geoms' parameters, Genesis's `collider/contact.py`): with block 3 the pads' geoms carry a
  damping ratio of 9 against the blades' 1, so that a pad-blade contact carries 5 (`plugs.py`,
  `BLOCK3_PAD_DAMPRATIO`), its time constant at Genesis's 4 ms floor (2 x dt) and its impedance at the kit's 0.99. At
  ratio 5 the contact's correction keeps its damping and has (3 / 5)^2 of its stiffness, and the pad's return no
  longer kicks the seated block: the pads still lose their contact for single steps (25 to 76 steps a run, 0 to 5
  seated), but the block held in 40 runs of 40 (median 0.011 mm, p90 0.077 mm, max 0.193 mm). The kit's probes on
  block 3 (dt 2 ms; ratio 3 -> 5): sliding force at 10, 2 and 1 mm/s f0p4 8.71 -> 8.78, 8.67 -> 8.68, 8.62 -> 8.64 N
  (model 8.96); f0p7 19.99 -> 20.22, 19.77 -> 19.92, 19.70 -> 19.79 N (20.55); f0p85 27.39 -> 27.51, 26.85 -> 27.13,
  26.80 -> 26.86 N (27.88); f1 35.57 -> 35.99, 34.91 -> 35.12, 34.79 -> 34.99 N (36.24); 10 ms entry peak -4 to +1 %;
  contact depth unchanged and the pads' openings within 0.007 of the indent's. The deviation: seated, the blades sink
  15 to 56 um into the pads (ratio 3: 3 to 14 um); the kit's holding probe (60 g) settles them 0.9617, 0.9536, 0.9508
  and 0.9445 of their indent open (before 0.9915, 0.9889, 0.9881 and 0.9857), outside its settle check's 1 +- 0.02
  (`test_free_plugs_settle`, on f0p85; it runs on the kit's assets as they are, and passes), and the pull-out rises 7
  to 9 %, toward the model 2 mu ke e (16 to 17 % under it; before 22 to 23 %). Rejected: an impedance of 0.999 on the
  pair held the sink at the kit's, but Genesis gives a contact's friction rows the normal's impedance, so it stiffens
  the friction too: at ratios 4 and 4.5 the f1 push through (held rigidly sideways) peaked at 39.7 to 42.3 N (seeds
  0-2 and 105), and at ratio 5 with 0.999 and 0.9995 the evaluator's push tipped the seated block about the pads'
  grip, 0.32 to 0.41 mm deeper on f0p4 (before: 0.004 mm). A soft contact skin (impedance 0.5 at no penetration, 0.99
  from 10 um) kept every contact, but for the same reason the sliding force at 1 to 2 mm/s fell 7 to 27 %, and on
  f0p4 the pads' creeping grip let the hand tip the block 3.3 deg as it unloaded. A stiffer contact at the same
  correction is out of reach: the pair's time constant is already at the floor. On f0p4 the lost contacts still let
  the evaluator's push move the seated block more than 0.20 mm in 3 runs of 40 (see "Known issues").
- The Ethernet latch does not hold a plug pulled at its centre of mass alone, however well seated. Seeds 4 and 5
  (round 1: pulled out 2.3 and 3.3 mm) were seated within 0.002 and 0.045 mm, the catch behind the lips (the ears
  0.88 mm from the catch faces), so the seating depth was not the cause. The kit's lips' catch faces lean 14.8 deg
  (y 13.81, z 22.22 to y 14.22, z 20.67 mm, kit frame: a pull cams the ears toward the plug's body) and bear 6.9 mm
  off the plug's axis, and the nose has 1.7 mm of headroom in the port. Pulled at its centre of mass, the plug tips
  about its nose by 3 to 5 deg and its ears ride over the lips at 5 to 6 N; held square (the kit's rail probe), it
  holds 10 and 30 N. Held square by an evaluator's grip (the moment of the port's reaction along the pull
  cancelled about the plug's centre of mass), the expert's plug held in seeds 0 to 5 on the base before torsional
  friction: under 10 N it rested on its catch 0.61 to 0.87 mm out (the latch's 0.85 mm of play), turned at most
  2.4 deg.
- The evaluator's force acts on the part alone, from the state of the last physics step, and on a light part that
  is fragile. On the base with torsional friction an expert's released USB stick, held 26 um off its stop by the
  jaws' friction (their contacts conditioned as above), fell 2.07 mm through its stop under the evaluator's 8 N push
  in the one step both jaw contacts dropped out (8 N on 15 g: 2.1 mm in a 2 ms step). The evaluator's grip that held
  the Ethernet plug square fed back on the plug in two of three expert runs: the cancelling moment ran away (to 90
  N m, then NaN), or the plug tipped 3.8 to 4.7 deg and came off its catch. The robot's push and pull act through
  the contact solver: the robot's push test passed in 6 of 6 USB runs (f0p2 to f0p6, sticks 1 to 4), and under the
  robot's pull through the pinch, as ContactBench's expert pulls, the latch took 6 N or more for 0.89 to 1.04 s,
  the plug rising 0.99 to 1.11 mm from its seat (seeds 0 to 2).
- The pads hold the Ethernet plug at their fingertips only, on a 4 to 5 mm strip of its rear block, and under the
  pull the plug can creep out of them. In 16 of the 63 runs of the earlier expert (seeds 0-2 and 100-159, square
  pull to 10 N) it crept 1.8 to 2.7 mm during the 2 s pull, the pull peaking at 7.0 to 10.7 N (seed 120: 7.0 N and
  0.15 s at 6 N or more, a fail); in the other 47 it crept under 1.2 mm and the pull reached 9.8 to 14.2 N. Whether
  it creeps follows how the plug leans in the port's play (its mean lean over the pull's first 0.6 s). Over 17
  pulls on 9 seeds (an 8 N pull, without a lean servo), the 5 with the plug leaning 0.6 to 1.2 deg with its back
  toward the shell's middle (kit -x) held; of the 4 at 0.2 to 0.4 deg, 3 held; the 4 square (under 0.15 deg) and
  the 4 leaning 0.65 to 1.3 deg the other way crept 1.7 to 2.1 mm, and a new pinch on the same plug crept again.
  With the hand leaning the plug 0.7 deg toward kit -x before the pull (and, in half the runs, through it), 12 of 12
  pulls on 6 seeds (4 that had crept) held at the first try, creeping under 0.2 mm, the plug rising 0.94 to 1.22 mm.
  A servo that held the plug square through the pull instead (the pinch 1.5 mm lower) failed 2 of 12 runs on seeds
  whose earlier pulls had held: the pull stalled at 5.7 N as the plug crept, or the plug turned in the pinch.
- Under the pull the latch can give for a moment. On seed 138 (the plug leaning 1.5 deg, past the servo's 0.7) the
  pull fell from 8 to 1.6 N as the plug slid out past 1.2 mm, and the hand, backing off at 2 mm/s to keep its 7 N,
  drew it to 1.42 mm from its seat (ContactBench's bound: 1.5 mm; next highest of 203 runs, 1.28 mm). Past 1.2 mm
  the hand now backs off no further: the same seed stopped at 1.24 mm, the pull back at 7 to 9 N, and over the 203
  runs the plug rose at most 1.25 mm.
- Charger block 3 let go with its blades on the pads' entry tips 26 deg about the pinch axis within 0.5 s (its
  centre of mass is 2.7 mm off the blades' axis; the face plate's 2 mm slots leave the blades 0.5 mm of play along
  their width); pressed upright again it took 50 to 60 N and stood 2.5 to 3.2 deg off. On f1 the entry pushed an
  unloaded block 3 back out by 1.1 mm and over: it fell out of the outlet. Block 4 tipped 14 to 16 deg on f0p4 and
  f0p85. Once the pads clamp the blades (past the entry) both stay upright, except on f0p4, whose pads
  clamp with 11 N (block 3 then leaned 2.7 deg in 5 s).
- Card release: on ContactBench's line (the card slid down the front card's face 0.5 mm off it), the hand has to let
  go above the front card's top edge, which the deck-side finger cannot pass, and the card then still has 7 to 10 mm
  to fall. Let go 4 mm above that edge, the card fell 8 to 10 mm and its landing bounce set the three-card deck
  chattering (cards turned over 3 deg; n3 succeeded in 1 of 3 seeds). At ContactBench's 2 mm, the pads opened about
  the hand's centre, the deck-side finger's frame met the rear card's top edge (0.15 N, 2 of 9 runs); with the hand
  moving off the deck as the pads open, 12 of 12 runs on seeds 0 to 5 passed, but on seeds 100 to 109 only 24 of 30.
  Held at the deck's lean, the card's centre of mass is 4.7 mm in front of the pinch, so as the pads open the card
  first swings toward hanging straight below them (2.5 deg in one control step, its bottom 2 mm toward the deck).
  Its bottom then met the front card's face and it landed sliding outward, and the 20 ms floor contact let it slide
  on 0.5 to 1.8 mm. It then leaned on the front card's top edge 0.75 to 1.05 mm off its face (the limit is 0.6 mm; 2
  runs), or, with three cards, its bottom caught on the slot's front wall and it pitched off the deck (2 runs; in
  one it threw the deck 8 mm). Dropped straight down 2 mm clear of the front card's face instead, the swing still
  brought its bottom onto that face, and it pitched forward up to 17 deg as it landed (7 of 8 runs passed). Set on
  the floor first, 9 deg more upright than the deck, the card neither falls nor swings. The deck-side finger is a
  wedge (2.2 mm behind its pad at the tip, 0.6 mm more per mm up), and with the card on the floor its tip is 4 to 8
  mm below the front card's top edge. At 6 deg more upright, the finger met that edge (0.1 to 0.5 N, 7 of 8 runs)
  and turned the deck up to 3.8 deg; at 9 deg it clears it by 3 mm. The only impact left is the card tipping back 9
  deg onto the front card's top edge, which leans the deck on by up to 0.5 deg.
- Card deck: at the kit's contact damping ratio (1), the deck rocked on its posts with nothing touching it, from its
  first steps or seconds later, and settled back onto the posts, its cards' bottoms sliding out. In 18 runs of the
  expert on two- and three-card decks, the front card ended 0.6 to 1.0 deg past its laid-out lean in 7. In 1, the
  whole deck slumped back 2.5 deg within 4 s, the front card's bottom sliding 1.9 mm out and leaving the new card no
  room. Whether a deck rocked depended on the robot's path far from it: the same seed's deck rested at 0.5 deg under
  the earlier expert's path. With the deck cards' contacts at a damping ratio of 3 (2 against the holder and the new
  card), the front card rests within 0.5 deg of its laid-out lean in 10 of 10 runs, and a deck left alone for 14 s
  stays where it settled.

## Differences from ContactBench

- The USB push and the Ethernet pull are the robot's, made before it lets go, as ContactBench's experts make them;
  the env reads the socket's contact force and the part's motion. The charger's push is an evaluator's, made by the
  env after the robot is clear, as the paper's words have it (ContactBench's charger expert pushes through its pads
  before it lets go, and its kit check pulls on a prismatic probe joint); it reads the block's lasting motion
  through a compliant fingertip.
- The USB slot's jaws and the outlet's pads: their contacts carry a damping ratio of 3 (set by the task on the kit's
  assets, which are unchanged), so that a light part held off its stop by friction does not fall through the stop in
  one step when both holding contacts drop out (see "Physics findings"; the kit's probes still give the validated
  insertion forces). With charger block 3 the pads' contacts with its blades carry 5, so that the pad's return after
  a lost contact does not kick the seated block (see "Physics findings"). Seated, its blades then sink 15 to 56 um
  into the pads: the kit's holding probe settles them 0.9445 to 0.9617 of their indent open (0.951 on f0p85), outside
  the kit's settle check (`test_free_plugs_settle`, 1 +- 0.02, on f0p85; on the kit's assets as they are it passes),
  while the kit's rail probe stays within its tolerances and the pull-out rises 7 to 9 %, toward the model.
- Cards: ContactBench's analytic box collider at 20 ms, the cards set at ContactBench's closed-form deck, 0.05 mm
  apart (ContactBench: 0.01 mm; at 0.5 mm the deck leaned 1.5 deg further onto its posts); the deck cards' contacts
  carry a damping ratio of 3 (the kit's 1 let a deck rock and slump with nothing touching it, see "Physics
  findings").
- Pads: the base's model (1.4, 10 ms, no-slip pass, 5 mm torsional friction as ContactBench's condim 4) in place
  of ContactBench's MuJoCo grasp settings (impratio 10).
- Expert: ContactBench's experts insert on the pinch with a fixed grip; here the squeeze follows the measured force,
  the plug regrips when it creeps, charger blocks 1 and 5 take a higher pinch at the entry, and the Ethernet plug,
  the USB sticks and charger blocks 2 to 4 (block 3 not on f0p4) are pressed home on their backs with the
  closed fingertips after the pinch has put them in; the Ethernet plug is pinched again for its pull, leaned 0.7 deg
  in its port and pulled with 8 N (ContactBench: up to 10 N), the pull made again from a new pinch if the plug
  creeps out of the pads;
  the card is set on the floor 9 deg more upright than the deck and let go there, its pads opened off the deck
  (ContactBench slides it down the front card's face, lets go 2 mm above that card's top edge and opens 1.5 mm a
  side about the hand's centre).

## Verdicts

Every variant on seeds 0-2, one process per seed (`python scripts/contactbench/experts/<task>.py <tokens> --seed N`),
on the final base (the pad model with torsional friction, 2026-12-09). 108 of 108 episodes succeed, every one with
the peak wrist force (the gripper's net contact force averaged over 10 ms) under 40 N.

| Task, variants | Episodes | Peak wrist force, 10 ms mean (raw per-step peak) | Simulated time |
|---|---|---|---|
| Charger, f0p4, blocks 1-5 | 15/15 | 8.9-13.8 N (12.0-17.9 N) | 22.5-31.4 s |
| Charger, f0p7, blocks 1-5 | 15/15 | 14.1-29.9 N (16.7-51.0 N) | 23.2-33.2 s |
| Charger, f0p85, blocks 1-5 | 15/15 | 18.1-34.8 N (18.9-46.5 N) | 24.0-33.0 s |
| Charger, f1, blocks 1-5 | 15/15 | 22.4-38.5 N (24.9-62.3 N) | 25.4-33.6 s |
| USB, f0p2, sticks 1-4 | 12/12 | 10.8-12.7 N (17.1-31.5 N) | 22.4-25.2 s |
| USB, f0p4, sticks 1-4 | 12/12 | 18.8-21.1 N (18.9-47.3 N) | 22.7-26.4 s |
| USB, f0p6, sticks 1-4 | 12/12 | 27.6-34.7 N (30.6-72.0 N) | 22.2-27.2 s |
| Ethernet | 3/3 | 15.6-17.0 N (19.1-21.5 N) | 32.1-34.2 s |
| Card, n1-n3 | 9/9; seeds 100-119: 60/60 | 0.08-0.10 N (0.09-0.10 N) | 12.5-12.8 s |

The highest peaks are on the stiffest springs: charger block 5 and block 3 on f1 (38.5 and 38.0 N) and USB stick 3
on f0p6 (34.7 N). ContactBench's own insertion probe peaks at 12.4, 27.6 and 43.6 N on the USB slot's f0p2, f0p4
and f0p6. The raw per-step peaks above 40 N are short spikes on a pad or a finger frame (most of them single 2 ms
steps, see "Physics findings"): averaged over 10 ms, as a wrist force/torque sensor reads them, every episode stays
under 40 N.

The card row is the expert that sets the card on the floor, with the deck's contact damping (2026-12-09 16:15, the
same base), on seeds 0-2 and on unseen seeds 100-119, one process per seed; its peak and time ranges cover all 69
episodes. The earlier expert, which let go above the front card's top edge, passed 9 of 9 on seeds 0-2 but 24 of
30 on seeds 100-109.

### Known issues

- Charger block 3 on f0p4 can fail the evaluator's push. Seated, block 3 rests on a 1.3 mm strip of the outlet's
  shell with its centre of mass beyond the strip, and the pads' grip on its blades holds it against tipping under the
  push. Genesis finds a pad's contact with a blade piece only while the two overlap somewhere (at a corner of the
  blade, 0.05 to 13 um deep; the narrow pad's blade is one piece, the wide pad's four); the other points it adds
  there carry the force with their own overlap or none, and when the corner's overlap runs out the next step finds no
  contact between them at all. Under the push two kinds of event move the block. Late in the push (6.4 to 8 N) the
  narrow pad loses its blade, the block turns a quarter of a degree about the pads and the wide pad loses its blade
  in the next step; held by nothing for that step, the block is driven 0.5 to 0.63 mm down and comes to rest 0.22 to
  0.40 mm deeper than its seat. The narrow pad's corner runs out as the pad is pushed open by 1 to 15 um. Earlier
  (0.6 to 4.3 N) the block slips along the pads while they stay put, the wide pad's deepest corner moves from one
  blade piece to the next, and the wide pad loses its blade for a step: at 0.6 to 1.8 N the block drops 0.1 to 0.15
  mm and ends about 0.05 mm deeper, at 3.4 to 4.3 N it drops 0.23 to 0.29 mm. On seeds 100-139 the push moved the
  seated block more than 0.20 mm in 3 runs of 40 and failed `no_motion_when_pushed` (0.3 mm) in 1, with the block-3
  conditioning as without it (0.218 to 0.357 mm; without: 0.260 to 0.396 mm); every other run with the conditioning
  moved 0.034 mm or less (median 0.005 mm). A dry friction of 0.2 N on the pads' slides took the runs over 0.20 mm to
  1 (0.315 mm, failing: the late kind) and is not applied. Cutting each pad's collision into two convex pieces across
  the blades (0.45 mm from the slots' centre) did not help: with the conditioning, on seeds 100-139, the push moved
  the seated block more than 0.20 mm in 3 runs of 40 (0.273 to 0.448 mm, the late kind) and failed 2 (one also
  `fully_inserted`: pushed 0.51 mm past its seat), it dropped one block 0.13 mm (the early kind), and it moved the
  other 36 at most 0.037 mm; the cut is not applied.
