# Pick-and-place tasks (`dexsuite/environments/single/contactbench/pick_place.py`)

Seven tasks on the kit's loose parts: cups, the platform, the card deck, the hanging board and the keyring.
Nothing is welded, kinematic or teleported. Every part is a free body on its kit colliders, and the platform, the
card holder and the hanging board are fixed to the table. Each start is drawn from the episode's seed.

Shared physics:

- Genesis 0.4.3, GJK collisions, joint limits, a 4 ms constraint time constant (2 dt), and the base's UMI pad model:
  pads and finger frames at 10 ms and mu 1.4, plus Genesis's no-slip pass at 40 iterations.
  - Without the pass (pads at 20 ms), a cup pinched across its rim at 2.7 N per pad slipped in the pads: 0.4 mm
    during a 70 mm lift and 1.4 mm by the end of a 150 mm carry, and it fell 3 s into the hold.
- The cards are softened to 20 ms (task 05); every other kit part keeps the 4 ms.
- The family raises Genesis's collision-pair budget (400; 600 for the deck) and its broad-phase multiplier (24),
  because the kit's parts are multi-hull.
- Horizon: 1200 steps (60 s, the paper's limit).
- The scenes with the kit's keyring (01 and 09's keychain) split each 2 ms step into two 1 ms substeps
  (`KEYRING_SUBSTEPS`), with the same 4 ms time constant, because at 2 ms a part can pass through the ring's thin
  band, which no real part can do. On the kit's 2.5 mm band, a keychain of four parts hanging still and dropped
  onto the table kept every part at up to 0.55 m/s (a 15 mm drop) and lost one at 0.71 m/s (25 mm). At 1 ms it
  kept every part up to 1.59 m/s (130 mm) and lost the first at 2.16 m/s (240 mm). These scenes take about 1.25
  times as long to run. C02's split ring, a 0.8 mm flat wire, stays at 2 ms: with 64-bit floats (`Sim.precision`)
  it kept a key hung on it and thrown down, along its axis or across it at up to 2.5 m/s there, and at 1 ms with
  the same time constant it let one through from 1.0 m/s. With 32-bit floats at 2 ms, 2 of 40 such throws went
  through (0.71 m/s down, 1.0 m/s across).

## `cb_grasp_target_key_from_keychain` (website 01, paper 1)

Skills: Grasping from Clutter, Grasping Thin or Small Objects.
Success criterion: "The robot movement stops with only the specified target key stably grasped within the robot
end-effector."  This task is not in ContactBench's simulation.  The checks follow the criterion in the style of
ContactBench's `pick_up_object_on_platform` and `hang_keychain` checks.

**Name grammar.** `cb_grasp_target_key_from_keychain[-<target>][-<count>]`.  The tokens may come in any order, and
a missing token takes its default.

| Axis (website variation) | Token | Meaning |
|---|---|---|
| Object geometry | `key1` (default) | the kit's `key_1` is the target |
| | `key2` | `key_2` |
| | `key3` | `key_3` |
| | `fob` | `key_fob`, the kit's key fob (38.5 x 31 x 6 mm) |
| Number of objects | `n4` (default) | the ring carries all four: the website's keychain |
| | `n2` | the ring carries key 1 and key 2, as many as ContactBench's simulated keychain (two keys) |

The website names both variations but lists no values for them.  The assets on its keychain are key 1, key 2,
key 3 and the fob.  A count takes the keys in the order key 1, key 2, key 3, fob, so `key3-n2` and `fob-n2` name a
target that is not on the ring.  `valid_combination` rejects them.  That leaves six variants: `key1-n2`,
`key1-n4`, `key2-n2`, `key2-n4`, `key3-n4` and `fob-n4`.  An unknown token (`key4`, `n3`) or two tokens on one axis
(`key1-key2`) raises a `ValueError`.

**Scene and start.**
- The parts are the kit's keyring and keys as free bodies.
- The keyring is the kit's split ring as its CAD draws it: one rigid body of 31 convex pieces, a 2.5 x 2.5 mm
  band, ID 21 / OD 26 mm.
- A key is on the ring when the band runs through the hole in its bow: the ring's centreline (72 points) and a
  loop round the hole have a Gauss linking number of +-1 (`linking_number`).  Contact alone holds that link, as
  in ContactBench's keychain.
- At reset the keychain lies at rest on the table in one of two rest poses per count (`KEYCHAIN_PILES`).  Each
  pose was made by dropping the chain with the ring level, the keys 90 or 180 deg apart and rolled 15-25 deg, and
  a 3-5 rad/s spin, then letting it settle for 4 s.  The keys fan out round the ring with their bows over each
  other.  The ring leans on them at 30-45 deg.  In the four-key piles one key stands on its edge against it.
- The pile is centred at (0.50, 0.00) m +- 75 mm in the robot base frame (the paper's 0.15 m square), at any yaw.
- At rest, the table carries the chain's weight and the parts press on each other with under three times that.
  For n4 the weight is 76 mN, the table carries 78-83 mN and the contacts between parts sum to 109-154 mN.

**Start at rest.** `cb_grasp_target_key_from_keychain` hands its start over at rest by the bin tasks' rule
(`START_REST`): the keychain is laid down from one of its count's two baked piles, the arm held at home, and the
scene runs until no point of any part (the vertices of the ring's and the keys' collision hulls) moved more than 0.5
mm in any of the last eight 0.5 s windows and those windows sum to less than 2 mm; at most 15 s per start and up to 5
starts drawn, then the closest one drawn again and flagged. The info reports `start_settle_s`, `start_tries`,
`start_sum_mm`, `start_window_mm`, `start_still` and `start_fallback`.

From the reset until the robot first touches the keychain, the ring's and every key's free joint carry extra damping,
0.05 N s/m on translation and 5e-6 N m s/rad on rotation (C03's keychain conditioning); the starts are drawn and
judged with it on. In a batch the damping and its switch are per env; a reset of some envs of a batch lays their
keychains without the settle (their info reports no start tried), conditioned from that reset until their robots
first touch them.

Measured on seeds 0-2 and 100-105 (18 starts: a seed draws the same start in every variant of its count), as the
largest motion of any hull vertex of any part in a 0.5 s window:

- As laid down, the arm at home, in the first 4 s: without the conditioning up to 0.60 mm in a window and 2.76 mm
  summed (over 0.5 mm in 3 of the 18 starts), with it up to 0.42 and 2.15 mm. Every start passed the rule on its
  first draw, after 4.0-5.5 s.
- In a 4 s hold right after the start, the arm at home (54 runs, every variant; a start's runs differ from variant to
  variant): with the conditioning at most 0.49 mm in a window (key3-n4 seed 2) and 2.08 mm summed (fob-n4 seed 2,
  over the rule's 2 mm); without it up to 0.55 mm (fob-n4 seed 1, the one run over 0.5 mm) and 2.49 mm (key3-n4
  seed 0). The conditioning does not hold the friction pyramid's slow creep (at 1 mm/s the damping is 50 uN): three
  of the four n4 runs of seed 2 moved 1.54-2.08 mm summed over the hold.
- Switched off at the end of that hold, as at a first touch: 0.001-0.46 mm in the next 0.5 s (key2-n2 seed 0 the
  most). key1-n2 seed 105, still until then, slipped 0.52 mm 1.0-1.5 s after the switch-off, as the keychain is
  built.

The expert (seeds 0-2 and 100-109 of every variant, 78 episodes) succeeded in all 78 with no arm contact, in
10.25-11.70 s of simulated time. Its peak wrist force was 0.04-1.10 N in 77 of them and 24.97 N on key3-n4 seed 106,
where both fingertips pressed the table at the bottom of the descent before the expert stepped up off it.

**Checks.**
- `target_stably_grasped`: over the last 1.5 s, both fingers bear on the target with more than 0.5 N in 95 % of
  the samples, and the target moves less than 2 mm relative to the grasp point.
- `only_target_in_hand`: no other key and not the ring touches the robot (0.05 N) in those 1.5 s.
- `target_lifted`: the target is 30 mm above where it lay and off the table, so it is held, not pinned.
- `keys_still_on_ring`: every key's linking number is +-1, so the chain was not pulled apart.
- `keychain_intact`: no key's linking number has changed since the episode started, checked after every physics
  step (a sign flip counts). No key can come off the CAD ring, so a change means the simulation passed a key
  through the band, and the episode ends there as a failure.
- `robot_stopped`.

Stages: the target pinched alone, then lifted, then held stably.

**Expert** (`scripts/contactbench/experts/grasp_target_key_from_keychain.py`).  The expert works on measured
poses and collision hulls only.
- **Pinch stations.** The expert pinches the target with level pads along its length.  The closing axis is level
  and square to the key's edges: across the blade of a key lying flat-ish, across the plate of a key on its edge.
  It tries the stations of `PINCH` along the key (the fob: across its widest part).
- **Why the stations sit where they do.**
  - They keep the pads' edges off the bow's shoulders.  Key 1 pinched at its shoulder rolled 15 deg in the pads
    and dropped.
  - The blades are not plain plates.  The bitting edge is a 1 mm web of the keyway, and the other edge is the
    full 2.5 mm.  On key 2 the pads also take the full-height bump at the root of the blade (5.69 mm out at
    x 4-6.3 mm).
  - Pinched on its web alone, key 2 rolled out of the pads 10-56 mm up with the ring and one or three keys
    hanging from it.  It did so at 3 N and at 6 N of squeeze, and at 12 and at 6 mm/s of lift.
  - Pads aligned with a tilted key's plate (approach along its normal) would have put the open fingertips 3-5 mm
    into the table in both key-2 piles, so they were dropped.
- **Picking a candidate.** Each candidate's two fingers (wedges 2.2 mm behind the pad at the tip, 25 deg outward
  above it) are swept from open to closed in 5 mm slices against every other part's hulls.  The fewest blocks win,
  then the longer edge stretch on the pads.
- **Close.** The fingers come down open 3 mm past the edges, with the fingertips 0.4 mm above the table.  At the
  bottom the expert holds 0.25 s; while a finger reads over 0.5 N, it comes up 0.5 mm and holds again
  (`touch_off`).  Then it closes and squeezes 3 N per finger.  The touch is read on the whole finger
  (`close_on_key`).  A 2.5 mm key meets the finger frames, which start below the pads, and may never load a pad.
  With the pads alone read, the drive would close at full force.
  - Why the touch-off: the arm can settle up to 0.4 mm under the bottom waypoint, which is all of the fingertips'
    clearance.  On `key3-n4` the grasp point settled 35.0 mm over the table on seed 106 and 35.1 mm on seed 0,
    against the planned 35.4 mm.  On seed 106 both finger frames came down on the table with 2.2 and 1.9 N.
    `close_on_key` took that for the key and squeezed at the open gap (9.2 mm on a 2.5 mm plate), so the lift
    took nothing.
- **Arm.** The arm's IK runs with posture costs of 0.1 on joints 1-6 and 0 on joint 7 (`ARM`: joint 7 free, the
  others held, as in the bins and tools experts).  Recorded episodes carry that controller config.
  - With `make_env`'s default (0.02 on every joint), joints 1 and 3 swung 1.5 and 1.9 rad over the hover on a
    long turn of the wrist (`key1-n2`, seed 108).  The arm settled 4.4 mm off its waypoint, and the pads closed on
    the bow's shoulder.  With `ARM`, joint 1 stays within 0.2 rad.
  - The expert still re-aims when the arm settles more than 2 mm off a waypoint (`settle`), as a safety net.  It
    did not fire in any of the 106 runs below.
- **Runs** (one process per seed, `ARM`).
  - Before the touch-off, every variant on seeds 0-2 and 100-109: 77 of 78.  The failure is `key3-n4` seed 106
    (above).
  - With the touch-off: `key3-n4` on seeds 0-2 and 100-109, 13 of 13, and the other five variants on seeds 0, 104
    and 108, 15 of 15.  The touch-off fired once, on `key3-n4` seed 106.
  - The peak gripper force is at most 0.94 N averaged over 10 ms (1.32 N raw), except `key3-n4` seed 106 at
    6.27 N (6.64 N raw): the frames on the table before the touch-off lifted them.  Episodes take 205-229 control
    steps.
- **Lift and hold.** It lifts 40 mm at 12 mm/s, so the target rises clear of the table with the ring and the
  other keys hanging from its bow or still resting on the table, then holds still for 4 s.  Lifted 60 mm, key 2 in
  one n4 pile slipped out at 51 mm, as the last of the chain left the table: each finger's force fell
  1.8 -> 1.0 -> 0 N.

## `cb_retrieve_top_cup_from_stack` (website 04, paper 4)

Grammar: `cb_retrieve_top_cup_from_stack[-n2|-n3|-n5]`, default `n3`. 3 variants.

The token is "Number of objects", which ContactBench does not enumerate:

| Token | Cups | Why |
|---|---|---|
| `n3` | three | ContactBench's simulated stack |
| `n2` | two | the smallest stack |
| `n5` | five | all of the kit's cups |

Task: lift the top cup out of a nested stack and set it upright on the table. The rest of the stack must stay
neat.

Start: the cups stand coaxially, each 6.85 mm above the one below. That is where Genesis's kit cups come to rest
when dropped into one another. The stack is at (0.50, 0.10) m ± 50 mm, at any yaw.

The cups are set at the nest step, not dropped onto it. Under the no-slip pass, cups that fell 0.1 mm into each other
wedged with 20.5 N and 21.8 N, and lifting the top cup lifted all three. Set at the step, they press with 1.95 N
and 2.38 N, and the top cup comes out alone.

Checks (ContactBench's):

- `top_cup_on_table`: its base within 1 mm of the table, upright within 3 deg, its axis more than 80 mm from the
  stack's.
- `stack_remains_neat`: the bottom cup within 3 mm of its start; each other cup on the one below, its axis within
  2 mm and its height within 1.5 mm of the nest step, upright.
- `real_grasp`: the top cup was lifted more than 60 mm, the fingers holding it with more than 0.5 N.
- `released_and_clear`: no robot contact with the cups for 1 s, and the grasp point 50 mm above the placed cup's rim.
- `robot_stopped`.

Stages: top cup gripped, lifted out, on the table, released and clear.

Expert (`retrieve_top_cup_from_stack.py`):

1. Pinch the measured top cup across its rim from outside, the pads centred on the rim within 0.15 mm. The
   fingertips go 3.5 mm under the rim top, above the rim of the cup below, and squeeze 3 N per finger.
2. Lift 2 mm and check the cup below stayed put. If it rose 0.5 mm with the top cup, the two are wedged together
   (the wall leans 12.6 deg, under the cups' friction angle): set them back, let go and pinch again with the
   closing axis turned 40 deg, three pinches at most.
3. Lift until its base is 20 mm above the rim below (70 mm at least).
4. Carry it 150 mm along the closing axis.
5. Lower it at 25 mm/s (5 mm/s for the last 4 mm) until its measured base is within 0.5 mm of the table.
6. Open and rise 70 mm.

ContactBench opens its fingers inside the cup. On the UMI, opened fingers bear on their 25 deg outer faces, which
push the rim down with 0.47 of the grip. The cup slid 5.6 mm in 0.5 s and dropped.

## `cb_retrieve_single_card_from_deck` (website 05, paper 5)

Grammar: `cb_retrieve_single_card_from_deck[-n2|-n4|-n6]`, default `n4`. 3 variants.

The token is "Number of objects", not enumerated by ContactBench:

| Token | Cards | Lean | Why |
|---|---|---|---|
| `n4` | four | 14.8 deg | ContactBench's deck |
| `n2` | two | 18.5 deg | the smallest deck |
| `n6` | six | 10.9 deg | the fullest deck that stands |

An eight-card deck would lean 7.1 deg, held only by a 0.2 mm rise of the front card's centre of mass. Its front card
stood up off the deck within 10 s.

Task: take one card out of the deck in the card holder and lay it on the table. The rest of the deck stays neat.

Start: the kit card holder at (0.50, 0.00) m ± 20 mm, its slot along the world's y axis ± 8 deg. The deck stands
in ContactBench's closed-form layout: parallel cards 0.02 mm apart, feet on the floor, the rear card on the posts'
top corner.

The cards' colliders:

- ContactBench's box. On the kit's 72-vertex hull, GJK threw a card resting on another off.
- Softened to 20 ms. At 4 ms a six-card deck's front card stood up within 4 s.
- Genesis's box-box detection between them. Under GJK a deck rocked 11 deg.

Checks (ContactBench's):

- `single_card_on_table`: one card flat on the table outside the holder.
- `deck_remains_neat`: every other card within 5 mm and 3 deg of its start, still in the slot.
- `released_and_clear`.
- `robot_stopped`.

Expert (`retrieve_single_card_from_deck.py`), the hand tilted to the deck's measured lean:

1. Press the near pad on the front card's face with 1.5 N, then slide it up the card plane until the card stands
   13 mm proud. A card that falls 10 mm back down the pad ends the try.
2. Sweep the far finger in over the pack and pinch the card's top edge with 3 N.
3. Draw it 15 mm up its plane. If it does not come along (its measured height), or never stood proud, open, back
   out and start again from 1 (3 tries).
4. Draw it out the rest of the 115 mm and carry it clear.
5. Set it on its edge 3 mm above the table and open. It tips over flat.
6. Rise 80 mm.

Once the pad's lower edge passes the top of the card behind, nothing backs the press. The card tips back over that
edge until its foot meets the slot's front wall (18 to 26 deg in 0.15 s), and the far finger needs 1.4 s to sweep
in. On one start in 15 (`n4`, seed 104) the card slid down the pad and fell back into the slot first: the press had
decayed from 3.3 to 0.5 N as the card leaned away. The second try on the same card succeeds.

Shortening that wait made the first try worse on `n4`:

- the far finger parked 4 mm behind the deck (a 0.25 s sweep) with a 3x stiffer press that follows the card: 0 of
  2 starts;
- also pressing 10 mm under the top edge: 1 of 4 (the card still tipped 5 deg);
- also turning the hand to the tipped card's measured lean before the pinch: 0 of 4.

ContactBench's sweep caught the card on the first try on 23 of 24 starts.

ContactBench presses with 4.5 N. The press is chosen to keep ContactBench's margin: the card behind is dragged with
0.35 times the press and held only by its own weight. ContactBench's card weight is 13 % of the drag on it, and on
the kit's lighter cards 1.5 N keeps that 13 %. At 4.5 N the three cards behind rode up 3.4, 7.2 and 14.4 mm.

## `cb_pick_up_object_from_platform` (website 06, paper 6)

Grammar: `cb_pick_up_object_from_platform[-card|-ruler|-key1|-nut|-allenkey]`, default `card`. 5 variants.

The token is the website's "Object type". ContactBench simulates only the card and a key.

Task: pick the thin or small object off the flat platform.

Start:

- The kit platform (its sheet 53.7 mm above the table) at (0.50, 0.06) m ± 20 mm, yaw ± 8 deg.
- The object flat on the sheet, within ± 30 / ± 20 mm of the sheet's centre and at least 50 mm from every edge.
- Elongated objects lie along the platform's y axis ± 5 deg; the nut at any yaw.
- The platform's printed frame rises 6.3 mm along the whole -y edge, while the middle 194 mm of the +y edge is
  open.

The card is the kit card with ContactBench's box collider, and its contacts are softened to 20 ms (see task 05).

Checks (ContactBench's):

- `starts_mid_platform`: more than 50 mm in from the edges.
- `lifted_off_platform`: its centre 30 mm above its start, and not touching the platform.
- `stably_grasped`: over the last 1.5 s, both fingers loaded in 95 % of samples, and less than 2 mm of motion
  relative to the grasp point.

Expert (`pick_up_object_from_platform.py`):

The card (1.2 mm), the ruler (2 mm) and key 1 (2.5 mm) are thinner than the 1.5 mm from fingertip to pad plus a
usable pinch, so they are slid toward the open +y edge, as ContactBench does:

1. Press the closed fingertips behind the object's centre with 6 N, coming down at 4 mm/s from 6 mm above it
   (an admittance on the measured force).
2. Drag it until its measured overhang is reached: 30 mm, 60 mm for the ruler (so the pinch is 24 mm from its
   centre of mass), 25 mm for key 1. If the fingertips reach the edge first, lift and press again, up to three
   strokes.
3. Pinch the overhang across its width from above, the fingertips 2.5 mm under the sheet.
4. Lift 50 mm.


The nut (7 mm) and the Allen key (5 mm) are pinched where they lie, the fingertips 1 mm above the sheet: the nut
across its flats, the key across its long leg.

ContactBench pinches the overhang from the side, with the closing axis vertical. The UMI is 204 mm long along its
closing axis and the sheet is 54 mm up, so here the overhang is pinched from above.

## `cb_hang_object` (website 09, paper 9)

**Grammar.** `cb_hang_object-<object>`, one axis ("Object type", the website's object geometry variation),
3 variants:

| token | object |
|---|---|
| `wrench` (default) | the kit wrench, 113 x 30 x 7.5 mm, 6.7 g, hung by its 10 mm hole 53 mm from its centre of mass |
| `ruler` | the kit ruler, 137 x 25 x 2 mm, 7.3 g, hung by its 10 mm hole 9.5 mm from one end |
| `keychain` | the kit keyring (OD 26 / ID 21 mm, 2.5 mm square band) with two copies of key 1 on it, hung by the ring |

**Task.** The object starts in the hand at the home pose, pinched between the pads at reset (an initial state, not a
weld). A plate is pinched across its handle at its centre of mass +- 5 mm, its normal along the approach, turned
+- 5 deg. The keyring is pinched on its band's flat faces at its side, with both keys hanging from its bottom. The
hanging board stands at (0.60, 0.00) m +- (30, 50) mm, with its hooks pointing at the robot +- 10 deg. The robot
must hang the object on any hook and let go.

**Collision.** The visual meshes are kept; the collision is rebuilt with `derived_variant`:
- Each hook is rebuilt from its real section: a 6 x 6 mm bar with 2 mm fillets, a 60 deg bend of 7 mm radius, a
  stub and a cap. It lies within a median 0.015 mm (max 0.44 mm) of the visual mesh. The kit fills the bend and
  stub with a single 14 x 8 mm hull that no hole fits over.
- Each plate's hole end is rebuilt from 24 convex sectors. The hole now leaves 4.93 mm free, against the kit's
  4.5 mm (wrench) and 4.2 mm (ruler).

**Checks.** These follow ContactBench's `_hang_plate.py` and `hang_keychain.py`, over the last 1 s:
- `hung_on_hook` (plates):
  - a hook's centre-line crosses the plate's mid-plane under 4 mm from the hole's centre, between the gusset and
    the tip;
  - the board carries the weight within 15 %;
  - the lowest point is more than 2 mm above the table;
  - the hole swings under 4 mm;
  - the plate is within 20 deg of vertical.
- `keychain_on_hook` (keychain): the same, but the crossing is under 9.5 mm from the ring's centre, the board
  carries the whole keychain, and the ring's normal satisfies |n·bar| >= 0.6.
- `keys_still_linked`: each key's slot and the ring's centre-line have linking number +-1.
- `keychain_intact` (keychain): neither key's linking number has changed since the episode started, checked after
  every physics step, as in task 01. A change ends the episode as a failure.
- `released_and_clear`: no robot contact for 1 s, and the grasp point is at least 50 mm from the object.
- `robot_stopped`.

ContactBench's `picked_up_from_bench` and `real_fingertip_grasp` are dropped: they check its pick from the bench,
and this start (the paper's object in hand) has no such pick.

**Expert** (`scripts/contactbench/experts/hang_object.py`, Pilot only, closed-loop on the measured hole or ring
centre).
- **Plates.**
  1. Squeeze to 4 N.
  2. Turn the plate about the vertical approach, then carry it to a hover 35 mm out along the stub's axis, tilted
     30 deg so that the hole's axis lies along the stub.
  3. Thread down the stub to 4 mm past the cap's centre. A rate-limited integral on the hole error drives this,
     with ContactBench's error and force gates.
  4. Open the pads. The plate slides down the stub and round the bend onto the bar under its own weight.
  5. Back the hand off and hold still.
- **Keychain.**
  1. Squeeze to 1.5 N.
  2. Turn until the ring faces along the hook.
  3. Hover 60 mm out, then let the keys settle.
  4. Slide the upright ring along the hook. Its inside clears the cap's top above 67.4 mm, and the keys' bows clear
     the bend's underside below 69.3-70.3 mm. That corridor is 2.9 mm wide at its narrowest. The bows' rounded rims
     were measured off key 1's mesh, and a 2 mm shift of each key in its slot is allowed for.
  5. Lower the ring over the bar, 18 mm from the wall, and open each pad 3 mm. The ring drops 7 mm onto the bar.
  6. Back the hand off and hold still.

**Differences from ContactBench.**
- *Where the plate is let go.* ContactBench carries a plate round the bend onto the bar before letting go, because
  in its simulation a thick plate let go on the stub wedged there. On the Franka with the UMI, that carry needs the
  hand horizontal with its flange 0.10 m above the table, which is outside the arm's joint limits: joint 5 runs onto
  its 2.90 rad stop. ContactBench met the same limit and moved its FR3 0.25 m to the side. Here the plates slide
  freely from the stub, so they are let go there.
- *How the ring is pinched.* ContactBench pinches the keyring radially, which the 26 mm UMI pads cannot do on a
  21 mm hole. The ring is pinched at its side instead.

## `cb_stack_cups` (website 25, paper 24)

Grammar: `cb_stack_cups[-n2|-n3|-n5]`, default `n3`. 3 variants.

The token is "Number of objects", not enumerated by ContactBench:

| Token | Cups | Why |
|---|---|---|
| `n3` | three | ContactBench's task |
| `n2` | two | the smallest stack |
| `n5` | five | all of the kit's cups |

Task: nest the scattered cups into one tight, upright stack.

Start: upright cups at any yaw, uniform in the paper's 0.15 m square about (0.50, 0.00) m, at least 75 mm apart.
For `n5` the square is 0.20 m: in 0.15 m, five cups fit in 0.02 % of draws.

Checks:

- `cups_stacked`: each cup on the axis of the one below within 2 mm, one nest step up within 1.5 mm, upright within
  3 deg.
- `stack_not_knocked`: the base cup moved less than 10 mm and is upright.
- `real_grasp`: every other cup was lifted more than 50 mm by the fingers.
- `released_and_clear` and `robot_stopped`, as in task 04.

Stages: 2, 3, ... n cups stacked, then released and clear.

Expert (`stack_cups.py`): the cup nearest the others' centroid is the base. Each other cup, nearest first:

1. Pinch the cup's wall: the hand tilted 12.6 deg along the wall, one finger inside and one outside. Of the rim
   azimuths whose outside finger clears the other cups by 10 mm (the clearest one if none does), take the one with
   the hand turned least from its home orientation.
2. Lift it clear and carry it over the stack's measured axis.
3. Lower it, servoing its measured axis onto the stack's, until it is within 0.8 mm of its nested height or
   presses the stack with 1 N. It goes at 50 mm/s, then 25 mm/s from 15 mm above the nest and 5 mm/s for the last
   4 mm. The speeds go by the commanded height, because the arm lags its command by about 0.15 s of travel.
4. Stop the hand where it is (measured) and 1 mm up, open, back out along the wall, and rise.

Every move to a cup, the lowering and the moves out are guarded on measured state. A gripper force 3 N over its
value at the move's start, or a grasp point 20 mm off the path commanded so far, stops the hand where it is, as it
is turned. Lagging along the path does not count. On the way to a cup the hand then backs off 15 mm and tries an
azimuth at least 20 deg away (3 tries per cup).

The azimuth used to be the clearest one alone. On seed 100 the clearest azimuths of two cups in a row put their
closing axes 95-100 deg apart (10 and -90 deg in `n3`, 55 and -40 deg in `n5`). On the turn between them the hand
fell off its path, 50 mm off its command and diving (in `n3` joint 6 reached its 3.75 rad limit), and swept the
stack over at 369 and 138 N. Turned least from home, the closing axis stays close to the cup's bearing from the
robot wherever there is room, so the turns between cups stay small.

The lowering's speeds used to go by the measured height. The command then led the hand by 5-9 mm when the cup
reached its nest, and the fingers opened at that command. The arm pressed the outer fingertip onto the rim below
at 211 and 146 N (`n3`, seeds 102 and 109; the episodes still succeeded). Stopping the hand where it is before
opening, and slowing by the commanded height, brought every start under 6 N, including `n5` seed 0 (77 N before)
and `n3` seed 101 (17 N). It costs about 0.5 s per cup: `n5` now takes 1059-1093 of its 1200 steps. The guard's
old 40 mm limit on the distance to the command also stopped the 0.25 m/s descent to a first cup near the robot,
which lags 42 mm (`n3` seed 109), and cost a second try.

The wrist turns to each new pinch gradually, over the 1.5 s move to it. Commanded at once, a 70 deg turn of the
folded arm swung the hand 200 mm off its path and into the table (870 N). The descent to the first cup is paced at
0.25 m/s: 310 mm in 0.5 s had lagged its command by 116 mm.

A pinch across the rim from outside needs both fingers between cups, and 6.4 mm between rims is too little.

## Verdicts

Tasks 01, 04, 05, 06, 09 and 25: every variant on seeds 0-2, one process per seed
(`python scripts/contactbench/experts/<task>.py <tokens> --seed N`), on the final base (the pad model with
torsional friction, 2026-12-09). 69 of 69 episodes succeed. The 01 rows are from the final 01 expert, and the 05
and 25 rows from the re-run after the fixes for seeds 100-109 (below). Each cell: success; the peak of the
gripper's net contact force averaged over 10 ms (`peak_wrist_force_N`) / the raw per-step peak
(`peak_wrist_force_raw_N`), N; control steps (20 Hz).

| variant                                     | seed 0 | seed 1 | seed 2 |
|---------------------------------------------|------------------------|------------------------|------------------------|
| `cb_grasp_target_key_from_keychain-fob-n4`  | yes, 0.31 / 0.55, 229  | yes, 0.08 / 0.14, 227  | yes, 0.14 / 0.37, 229  |
| `cb_grasp_target_key_from_keychain-key1-n2` | yes, 0.06 / 0.07, 214  | yes, 0.03 / 0.06, 211  | yes, 0.05 / 0.09, 214  |
| `cb_grasp_target_key_from_keychain-key1-n4` | yes, 0.32 / 0.35, 213  | yes, 0.23 / 0.26, 211  | yes, 0.30 / 0.61, 213  |
| `cb_grasp_target_key_from_keychain-key2-n2` | yes, 0.15 / 0.23, 211  | yes, 0.08 / 0.19, 211  | yes, 0.28 / 0.44, 211  |
| `cb_grasp_target_key_from_keychain-key2-n4` | yes, 0.24 / 0.50, 211  | yes, 0.45 / 0.57, 210  | yes, 0.13 / 0.16, 211  |
| `cb_grasp_target_key_from_keychain-key3-n4` | yes, 0.12 / 0.31, 207  | yes, 0.22 / 0.23, 208  | yes, 0.16 / 0.38, 206  |
| `cb_retrieve_top_cup_from_stack-n2`         | yes, 3.12 / 3.50, 371  | yes, 2.66 / 2.93, 367  | yes, 2.28 / 3.05, 366  |
| `cb_retrieve_top_cup_from_stack-n3`         | yes, 1.35 / 1.71, 377  | yes, 3.26 / 3.76, 564  | yes, 1.62 / 3.49, 372  |
| `cb_retrieve_top_cup_from_stack-n5`         | yes, 3.18 / 3.31, 389  | yes, 2.64 / 2.82, 384  | yes, 3.00 / 3.17, 383  |
| `cb_retrieve_single_card_from_deck-n2`      | yes, 6.29 / 6.49, 476  | yes, 6.30 / 6.48, 469  | yes, 6.21 / 6.40, 467  |
| `cb_retrieve_single_card_from_deck-n4`      | yes, 4.79 / 5.26, 474  | yes, 4.54 / 4.88, 475  | yes, 5.20 / 5.52, 473  |
| `cb_retrieve_single_card_from_deck-n6`      | yes, 4.04 / 4.38, 481  | yes, 3.95 / 4.35, 481  | yes, 4.52 / 4.81, 481  |
| `cb_pick_up_object_from_platform-allenkey`  | yes, 0.37 / 0.39, 108  | yes, 0.98 / 0.98, 103  | yes, 0.05 / 0.18, 106  |
| `cb_pick_up_object_from_platform-card`      | yes, 8.03 / 8.29, 442  | yes, 7.67 / 8.99, 469  | yes, 7.49 / 8.92, 448  |
| `cb_pick_up_object_from_platform-key1`      | yes, 17.60 / 30.23, 646 | yes, 15.70 / 26.65, 696 | yes, 10.86 / 16.28, 672 |
| `cb_pick_up_object_from_platform-nut`       | yes, 0.42 / 0.86, 110  | yes, 0.63 / 1.39, 111  | yes, 1.96 / 1.97, 115  |
| `cb_pick_up_object_from_platform-ruler`     | yes, 17.27 / 24.05, 437 | yes, 20.92 / 25.19, 458 | yes, 16.32 / 22.56, 444 |
| `cb_hang_object-keychain`                   | yes, 0.04 / 0.07, 508  | yes, 0.04 / 0.07, 508  | yes, 0.04 / 0.07, 508  |
| `cb_hang_object-ruler`                      | yes, 0.07 / 0.07, 269  | yes, 0.07 / 0.07, 269  | yes, 0.07 / 0.07, 269  |
| `cb_hang_object-wrench`                     | yes, 0.07 / 0.07, 269  | yes, 0.07 / 0.21, 269  | yes, 0.07 / 0.07, 269  |
| `cb_stack_cups-n2`                          | yes, 1.00 / 1.86, 282  | yes, 1.84 / 4.02, 282  | yes, 2.08 / 4.11, 286  |
| `cb_stack_cups-n3`                          | yes, 1.51 / 2.44, 545  | yes, 1.40 / 2.00, 537  | yes, 1.91 / 2.55, 551  |
| `cb_stack_cups-n5`                          | yes, 2.43 / 8.40, 1087 | yes, 2.59 / 3.72, 1080 | yes, 2.03 / 4.40, 1080 |

The highest forces are on the platform's flat parts, which the expert slides to the platform's edge before it
pinches them: the ruler (16.3-20.9 N) and key 1 (10.9-17.6 N; raw up to 30.2 N). The hanging and key tasks only
carry their part's weight (under 0.5 N).

Task 01 beyond seeds 0-2: `key3-n4` on seeds 100-109 and the other five variants on seeds 104 and 108 succeed,
20 of 20, so the final 01 expert has 38 of 38 runs. Its touch-off fired once (`key3-n4` seed 106: 6.27 / 6.64 N,
220 steps), after both finger frames had come down on the table. The re-aim never fired.

### Seeds 100-109: tasks 05 and 25

Seeds 100-104 found failures in two experts: the deck's `n4` seed 104 and the stack's `n3` and `n5` seed 100. A
second pass over seeds 100-109 found the stack's release pressing at up to 211 N while still succeeding. Both
experts changed (see their sections). They were then re-run on every variant over seeds 0-2 (the rows above) and
100-109, one process per seed. 60 of 60 succeed on seeds 100-109, and 78 of 78 with seeds 0-2. The peak gripper
force is 3.88-6.63 N for the deck (raw at most 6.85 N) and 0.52-5.65 N for the stack (raw at most 8.40 N). The
deck takes 467-690 steps; only `n4` seed 104 needs a second pinch (690 steps). The stack's `n5` takes 1059-1093 of
its 1200 steps.

`cb_stack_cups`:

| seed | `n2`                   | `n3`                   | `n5`                   |
|------|------------------------|------------------------|------------------------|
| 100  | yes, 1.50 / 1.59, 279  | yes, 5.65 / 5.66, 546  | yes, 2.47 / 3.27, 1061 |
| 101  | yes, 3.30 / 4.25, 284  | yes, 1.98 / 4.44, 560  | yes, 3.51 / 4.35, 1088 |
| 102  | yes, 2.38 / 4.71, 286  | yes, 2.23 / 4.14, 551  | yes, 2.41 / 3.40, 1069 |
| 103  | yes, 1.29 / 2.23, 283  | yes, 1.17 / 1.96, 542  | yes, 1.86 / 3.75, 1068 |
| 104  | yes, 1.34 / 1.87, 283  | yes, 2.13 / 2.89, 554  | yes, 3.65 / 4.34, 1093 |
| 105  | yes, 1.39 / 1.91, 299  | yes, 1.02 / 2.04, 554  | yes, 2.23 / 2.83, 1080 |
| 106  | yes, 2.10 / 2.53, 285  | yes, 1.95 / 2.74, 545  | yes, 3.82 / 4.93, 1076 |
| 107  | yes, 0.52 / 1.52, 333  | yes, 2.09 / 3.02, 538  | yes, 2.89 / 3.57, 1075 |
| 108  | yes, 1.01 / 2.18, 278  | yes, 2.09 / 4.28, 574  | yes, 1.95 / 4.04, 1059 |
| 109  | yes, 2.29 / 3.30, 283  | yes, 2.00 / 4.01, 556  | yes, 3.25 / 4.22, 1063 |

`cb_retrieve_single_card_from_deck`:

| seed | `n2`                   | `n4`                   | `n6`                   |
|------|------------------------|------------------------|------------------------|
| 100  | yes, 6.63 / 6.85, 479  | yes, 4.77 / 5.09, 474  | yes, 4.39 / 4.58, 474  |
| 101  | yes, 6.34 / 6.54, 479  | yes, 5.40 / 5.72, 474  | yes, 4.58 / 4.97, 479  |
| 102  | yes, 6.38 / 6.55, 467  | yes, 5.00 / 5.33, 475  | yes, 4.22 / 4.49, 483  |
| 103  | yes, 6.25 / 6.63, 476  | yes, 4.64 / 4.95, 477  | yes, 4.15 / 4.64, 483  |
| 104  | yes, 6.07 / 6.22, 479  | yes, 5.22 / 5.45, 690  | yes, 4.83 / 5.19, 478  |
| 105  | yes, 6.39 / 6.59, 468  | yes, 4.65 / 5.24, 475  | yes, 4.46 / 4.81, 478  |
| 106  | yes, 6.21 / 6.40, 479  | yes, 5.45 / 5.78, 471  | yes, 3.88 / 4.25, 479  |
| 107  | yes, 6.36 / 6.77, 474  | yes, 5.20 / 5.63, 477  | yes, 4.36 / 4.76, 481  |
| 108  | yes, 6.42 / 6.70, 478  | yes, 4.47 / 4.80, 475  | yes, 4.36 / 4.61, 478  |
| 109  | yes, 6.09 / 6.49, 476  | yes, 5.02 / 5.27, 473  | yes, 4.27 / 4.61, 479  |

## `cb_add_keys_to_keyring` (website C02, paper C2.2)

Skills: Grasping Thin or Small Objects, Insertion and Alignment.
Success criterion: "The robot movement stops after adding all loose keys to the keyring and placing the chained
keys onto the table. The robot should not remain in contact with the task objects."  This task is not in
ContactBench's simulation, and the paper reports no robot results for it.

**Name grammar.** `cb_add_keys_to_keyring` has no tokens, because the website lists no variations.  Any token
raises a `ValueError`.  The website's photo shows the keyring and four loose items: key 1, key 2, key 3 and the
key fob (the kit's `key_1`, `key_2`, `key_3`, `key_fob`).  Nothing is on the ring, so all four keys start loose.

**Precision.**  C02 needs `sim=SimOptions(precision="64")` (`dexsuite.options`) in a fresh process: Genesis's
precision is fixed per process, and the task refuses float32, at which the solve launched keys resting on the sheet
and broke holds of the ring (Conditioning, below).  The expert's command line starts Genesis so.

**Start.**  The paper's: "A keyring and several keys are scattered around the workspace."
- The four keys are scattered on the kit's platform (task 06's).  The platform stands on a plain box (the riser),
  so its sheet is 120 mm over the table, at (0.45, 0.30) m.  Its open edge (the middle 194 mm of one edge, without
  the printed frame) faces the robot's side.
- Each key has its own lane along that edge.  The lanes come in a random order, 6 mm apart and 5 mm inside the
  open stretch, and the slack is shared out at random.  Each key's blade points at the edge within 5 deg, its tip
  30-70 mm in from it, face up or face down.
- The riser is there for the hand.  A key on the sheet can only be taken by its overhang, pinched on its faces
  from the side with the closing axis vertical.  The hand's collision geometry reaches 100.4 / 104.0 mm either way
  along that axis, more than the kit's sheet stands over the table (53.7 mm).
- The ring is not scattered.  It starts in its holder (below), its coils closed and no key on it.

**The holder.**  *Why there is one.*  The paper's ring lies loose.  A split ring takes a key only between its
coils: the key's plate goes in under the top coil's free end and is pushed round the passage while something keeps
the ring still.  The key hangs on the ring only once it is past the bottom coil's end, which it cannot pass while
the ring lies on the table.  One parallel gripper, holding the key, can do neither.  The paper fixes objects with a
Velcro board (Sec. V-A):

> "To hold objects at their sampled poses, we use a 24 inch by 24 inch acrylic board covered with hook-side
> Velcro. We apply loop-side Velcro to task-relevant objects (assembly block with screws, outlet, door, storage bin
> with utensils, platform) so they can be fixed at any location on the board. This method of fixing objects in the
> workspace also lets a single robot arm perform tasks that would otherwise require a second arm to stabilize the
> object."

The keyring is not in that list.  The holder is the second hand, as the quote's last sentence has the board be.

*The pose.*  The holder is fixed to the base.
- The ring's centre is 150 mm over the table at (0.55, -0.10) m.
- Its axis points toward the robot's side: -x turned -65 deg about z, the heading uniform within 30 deg of that
  (-95 to -35 deg), and tilted 45 deg up, so the ring's face is up toward the hand.
- Ring angle 0, in the window, is at the bottom, where the keys hang.
- The pose is chosen so that a key's turn round the passage is mostly a turn of the arm's last joint.

*How it holds the ring.*  By contact alone, on the bottom coil, which it clamps across its width at both sides of
the ring.
- The jaws' arcs run 64-116 deg round the ring on one side and 244-312 deg on the other, each side two arcs end to
  end (64-90, 90-116, 244-278 and 278-312 deg).  On each arc a sprung jaw on the coil's outer edge presses in and one
  on its inner edge presses out: jaws 0-3 outside and 4-7 inside, in that order of arcs.
- Each jaw is on a radial slide whose rest is 1.2 mm inside the coil's edge.  A 24 deg jaw has stiffness 10 kN/m,
  mass 0.1 kg and damping 60 N s/m (about critical), and all three scale with a jaw's arc, so every seated jaw
  presses the coil with 0.5 N per deg of arc: 13 N on a 26 deg arc, 17 N on a 34 deg one.  A jaw off the coil
  stops 0.6 mm (inner) or 1.2 mm (outer) past the coil's edge, and can back away from it 1 mm.
- Each jaw is convex pieces at most 4 deg long along its arc.  The jaws' contacts are soft (about 0.12 mm per N),
  and a jaw of one piece sank 0.3-0.5 mm into the coil, where the contact's normal turned along the ring's axis and
  pushed the ring out.
- The jaws stop 0.3 mm short of the coils' meeting face, so a key's bow clears them in the passage.
- A back plate sits 0.3 mm behind the bottom coil, on pads, from the coil's end round the passage to 18 deg short
  of the free end.  None of it is within 56 deg of the ring's top, where the hand takes the ring at the end.
- A vertical post behind the ring stands on the table.  A bar joins it to the back plate behind the ring's centre.
- All of it is rubber-faced (friction 1.0).

*What it does, measured.*
- At the start (110 starts, seeds 0-109) the eight jaws press the coil with 114-118 N in all, and the ring sits
  within 0.05 mm and 0.05 deg of its pose.
- Nothing of the holder touches the wire's single strand (the window, below), so a hung key slides along it
  freely.
- The ring is a free body, but it does not come out of the jaws at every heading.  Pinched at its top and pulled
  out along its axis (6 mm steps, 18 mm at most, each stopping at 20 N), with the four keys hung on it:
  - at -95 deg the first pull moved it 3.2 mm (17.2 N at the hand) and the second freed it (13.0 N);
  - at -65 deg three pulls (16.0, 18.2 and 14.0 N) left it in the jaws, turned 34 deg in them;
  - at -35 deg three pulls (12.5, 7.7 and 4.9 N) left it in the jaws, turned 42 deg.
- Under the threading push the ring tilts in its holder until the seat lets go.  That is the expert's measured
  limit (below).

**The split ring.**
- The kit's keyring is a closed 2.5 x 2.5 mm band (ID 21.0, OD 26.0 mm) with an S-shaped slit narrower than any
  key's plate, so no key passes it.  It stands for a steel split ring: two coils of 2.5 x 0.8 mm flat wire, the
  top coil sprung onto the bottom one.  The task rebuilds it that way (a derived asset):
  - the bottom coil (from its end at 58 deg round to the crossover) and the crossover (climbing one wire
    thickness over -8..+8 deg) are the ring's body;
  - the top coil (from its root on the crossover round to its free end at 318 deg) is a child body on a slide
    along the ring's axis.
- The top coil's last 90 deg are bent up, as a ring opener leaves a split ring: a half cosine up to 4.8 mm at the
  free end, whose underside is bevelled.  The 34 deg between the free end and the crossover is the mouth, where a
  key goes in.
- The passage between the coils runs 260 deg, from the free end round to the bottom coil's end.  Past the bottom
  coil's end the wire is one strand back to the free end: the window, 100 deg, where keys hang.
- The coils keep the kit's friction (0.5).
- **The spring.**  The slide's stiffness is the top coil's end load over its lift.  It comes from Castigliano for a
  circular arc clamped at one end under an end load normal to its plane (bending about the wire's width, and
  torsion): R = 11.75 mm, phi = 310 deg (the top coil's arc), EI = 21 300 N mm^2, GJ = 27 300 N mm^2.  That gives
  1.276 N/mm, so the slide is 1275 N/m with no preload (the coils at rest just touch).  The coil's mass is one
  coil of steel (1.16 g), and its damping (5 N s/m) is about twice critical.
- **What the lumped slide leaves out.**  The slide lifts the whole top coil, one lift for every key on it.  A real
  coil bends instead, stiffer toward its root since less arc is left behind the load.  By the same formula its
  stiffness is 1.28 N/mm at the free end, 2.3 N/mm 120 deg into the passage, 5.0 at 180 deg, 12 at 220 deg and
  63 N/mm at the passage's end.  So the deep passage is far easier here than on a real ring.

**Checks** (measured state).
- The ring's wire is two closed loops: each coil over the passage, then the window's single strand.
- A key is on the ring when its hole links both loops (|linking number| 1 with each).  It then hangs on the whole
  wire, both coils or the window's strand, as a key on a keychain does.  A key still in the passage, its bridge
  between the coils, links only the top coil's loop.
- `all_keys_on_ring`.
- `ring_out_of_holder`: the ring and the keys touch nothing of the holder.
- `chain_resting_on_table`: the ring and every key at most 30 mm over the table and still (moved less than 1 mm
  and 2 deg, the robot off them) for 1 s.
- `released_and_clear`: the robot off every part for 1 s, its grasp point 50 mm from the ring's centre.
- `robot_stopped`.

Stages: one to four keys on the ring, the chain on the table, the robot clear.

Horizon: 15240 steps (762 s), 1.5 times the expert's time for the whole task, estimated from its parts, since no
run finishes it.  Key 1, slid, taken and threaded, took 107-108 s on the two dev seeds it threaded on, and
110-111 s with its let-go; the way home before each later key (step 6) took 4.3 s; the ring off took 51 s with
four keys hung.  Four keys and the ring off at that pace take about 506 s, at most 507.9 s (4 x 111 + 3 x 4.3 + 51).

**Conditioning (this task only).**  Three settings differ from the other pick-and-place tasks.  Each was measured.

1. **Genesis's multi-contact is off** in this task; every other task keeps it on.
2. **The fob's top plate is cut** into convex pieces at most 10.5 mm along its x and y.  Face down, the fob lies on
   that plate.  The pieces are the same solid, and the fob keeps the kit's mass and inertia.  The rule: a kit hull
   is cut only where one contact per pair of convex pieces fails a measured check, and only the fob's top plate
   does.  Keys 1-3 are the kit's.
3. **Genesis runs at float64** in this task (the class's `PRECISION`; Precision, above).  The task refuses a
   process running Genesis at float32.  Its observations are float32, as the spaces declare and as every other
   task gives them.

The measurements behind them:

*Resting.*  28 placements on the sheet (seeds 0-2 and 100-103, four keys each), the robot still for 120 steps.  A
key counts as launched if it rose more than 1 mm, moved 2 mm or turned 5 deg.

| setting | launched |
|---|---|
| multi-contact on, the sheet | 23 / 28 (rises up to 28 mm, flips) |
| multi-contact on, three sphere supports instead of the sheet | 8 / 28 (two fell off the supports) |
| multi-contact off, the kit's fob | 5 / 28 (every one the fob lying face down) |
| multi-contact off, the fob's top plate cut | 1 / 28 (key 1: a 2.1 mm hop) |
| the same, the holder's first design (four outer jaws) in the scene, float32 | 23 / 28 (rises up to 53 mm) |
| the same, float64 | 0 / 28 (the largest rise 0.0 mm) |

At float32 those launches are the solve's float32 floor: a key at rest under contacts of 0.002-0.04 N was sent to
5-320 rad/s in one 2 ms step.  The same floor blew up 9 of 72 holds of the ring (2-8 N on it, 24 directions at
three headings); at float64 all 72 held.  A step at float64 takes within 3 % of float32's wall time.

*The side face pinch in free air.*  A push of 3 N at the hole, along the key's normal and across it.  "held a/b" is
the largest turn (deg) and shift (mm); "lost F" means gone (over 20 deg or 8 mm) at F N.  The default station has
25 / 25 / 25 / 12 mm overhang; the stations near the hole have 28 / 31 / 29 / 14 mm (keys 1, 2, 3, fob).

| setting | key 1 | key 2 | key 3 | fob |
|---|---|---|---|---|
| mc on, default station | held 1.5 / lost 2.55 | held 1.3 / lost 2.85 | lost 2.55 / lost 1.5 | lost 1.35 / - |
| mc off, default station | not gripped / not gripped | held 4.9 / lost 2.4 | held 8.0 / lost 0.6 | lost 3.0 / lost 3.0 |
| mc on, near the hole | held 1.6 / held 1.05 | lost 1.2 / lost 1.05 | lost 1.35 / lost 2.4 | lost 3.0 / lost 3.0 |
| mc off, near the hole | held 0.3 / not gripped | lost 2.1 / lost 2.7 | lost 3.0 / - | held 2.0 / lost 2.55 |
| mc off, near the hole, 12 N squeeze | held 0.7 / held 0.5 | held 0.0 / held 0.0 | held 0.3 / held 1.4 | held 0.1 / held 4.8 |

The squeeze in the last row is the expert's (below): about 4.5 N per finger is what the shared finger command gives
on a 2.5 mm plate at the closed stop.

*Invalid constraint forces* ended about one run in five with multi-contact on (10 of some 45 grip and threading
runs), against 1 of 27 with it off.

Multi-contact off is the only setting in which the keys rest and the fob is held.  It costs nothing in the
threading: with multi-contact on, the push round the passage stalled at the same place or sooner.

**Expert** (`scripts/contactbench/experts/add_keys_to_keyring.py`).  It threads the keys one at a time (keys 1, 2
and 3, then the fob), then takes the ring off its holder.  For each key:
1. Slide the key over the platform's open edge, blade first, with task 06's `press_slide` until its measured
   overhang is the one wanted.  Then the hand goes up 50 mm and back to the pose the episode started in.
2. Plan the take from the arm's present joints:
   - the side face pinch, with either closing sign (closing axis vertical, the nearest fingertip corner 2 mm
     before the sheet's edge), square to the edge or turned 20 or 35 deg about the vertical with the hand's back
     away from the ring (for a key in a lane near the ring, the arm's last links are over the holder otherwise);
   - the way in to it, from beside the overhang or along the key.  The arm gets to the pose before the pinch
     along a straight line in joint space.  Driven along a straight line in space through the big wrist turn
     from the start pose, the controller's own IK folded the arm back, and link 2 met a finger at 500 N;
   - the lift, 60 mm up, then the first move that is clear of everything: 80 or 50 mm out along the edge's
     normal, 60 mm out and along the edge away from the ring, or 80 mm up;
   - the carry to the mouth, a straight line in joint space;
   - and the whole way round the ring, the key's face either way out.

   The arm's controller is run offline along the way in, the lift and the carry.  The arm must arrive with every
   joint 0.1 rad inside its limits, the hand and the key clear of everything, and the arm's links 2-6 at least 10
   mm off it.  The first plan that gets the whole way round with 0.15 rad to spare is taken, else the one that gets
   furthest.
3. Pinch the overhang: close until both fingers bear on it, then squeeze 1 N per finger from the touch.
   - If the weaker finger then reads under 0.5 N for 4 control steps in a row, the fingers' targets go 1 N inside
     their opening at the close, once, and never under the key's thickness less 1.4 mm.
   - The lift waits up to 0.7 s for a steady hold: the weaker finger over 0.5 N for 4 steps in a row.  Without one
     the pinch did not hold.
   - Lift the key 60 mm, carry it in front of the mouth, then in along the ring's axis to just over the bottom coil.
     Off the sheet, the weaker finger under 0.5 N while the key slides in the hand at over 1 mm/s, both for 0.2 s,
     is a pinch that did not hold: the hand flies the key back onto the sheet.
   - A pinch that did not hold is let go only with the key's centre of mass on the sheet; past the edge the hand
     stays closed on it and the attempt ends.  The key is then taken again, twice at most, never with the same yaw
     and roll; a regrip or a re-pinch never flies the same plan twice on the same state.
4. Slide it into the mouth at 5 deg/s and pinch it again deeper.  From then on the fingers squeeze 12 N each.  Push
   it round the passage at 10 deg/s, 10 deg per station, to 8 deg past the bottom coil's end.  The hand drives the
   key's leading face round and floats along the ring's axis; the coils carry the key.  The push's hand targets
   are set in the ring's frame as measured at the start of the episode, not as the ring stands now.
   - A push stops at 2 N in the key's plane (10 ms filtered), at 8 N along its normal, or on a slip.  A slip is the
     key turned 8 deg in the hand since its last re-pinch, or its turn growing 2 deg/s over 0.3 s while the load
     stays within 0.3 N and at 0.5 N or more.  The pads' stick deflects 0-3 deg with the load and holds at a steady
     one, so that is not a slip.  Unloaded, in the mouth, the measured turn wavers by up to 0.8 deg in 0.3 s, so
     the rate is not read there.  After a stop the hand backs off 3 deg, re-aligns the key on its measured pose and
     goes on at half speed.
   - The slide goes on, 5 deg at a time, until the coils hold the key: it has lifted the top coil 0.2 mm.  Once they
     do, a slip ends the push.  The hand opens and closes on the key where it is (a regrip), or pinches it again
     from 50 mm out (a re-pinch).  Re-pinches also keep joint 7 in range: a pinch rolled by 180 deg is the same
     grasp with joint 7 moved by pi.  A key gets at most 8 re-pinches and 40 regrips.
5. Let go and back off along the key.  It drops past the bottom coil's end and hangs on the ring.
6. Before the next key's slide, go back to the pose the episode started in, so that every slide starts where key
   1's did.  The slide's first move takes the slide's orientation at once (task 06's `press_slide`).  From where
   key 1 was let go (seed 0), that turned the hand within 0.6 s:
   - the gripper's body came down onto the platform at 1.2 m/s: 3991 N on its first 2 ms step, 944 N over 10 ms;
   - riding over the sheet, it pinned the fob against it and launched it, and the simulation blew up;
   - meanwhile the elbow folded until link 5 was 32 and 33 mm off links 1 and 2, with joint 4 0.13 rad off its limit.

   On seed 107 that turn was 133.7 deg: link 5 met links 1 and 2 (up to 3534 N on a 2 ms step, 1223 N over 10 ms),
   and the gripper's body met the platform (the wrist at 982 N over 10 ms).

   The way back is a straight line in joint space to the start's joints, or else straight up 50 mm with the wrist
   held, then that line.  The arm's controller is run offline along it, and at every control step:
   - the arm's links 2-6 stay 10 mm off everything;
   - any two arm links three or more apart in its chain stay 40 mm apart (task 02's value);
   - the hand stays 10 mm off the ring and its keys, the holder, the platform, the riser, the keys on the sheet and
     the table.

   With neither way clear the expert stops.  On the way, the move also stops once the arm's measured
   self-clearance is under 40 mm and closing.  Driven along the line's poses, the controller arrives at the start's
   pose with the elbow turned as its own redundancy leaves it (seed 0: joint 1 at 1.0 rad, not 0).

Then the ring:
- Pinch it across its top through the holder's top gap, 12 N per finger.  The pinch is turned 0, 15 or 30 deg
  about the ring's tangent there, the first the arm reaches.
- Pull it out of the jaws along its axis, 6 mm at a time until it is off the holder, 18 mm at most (the pull stops
  at 20 N).  Pulled at its top, the ring may first turn about the jaws' line, the band rolling in the pads.
- Carry it 50 mm on along its axis, clear of the holder (the held parts grown 1 mm on this way, not 2: off the
  jaws, the keys hang against the holder's base).  Then lift it 25, 50, 80 or 110 mm, the first whose way over the
  table is clear and in reach, and carry it over the table at x = 0.45 m.  At -35 deg the way back passes over the
  holder, and at 25 mm the held parts met it.
- On the way over, turn the hand about the ring's top tangent until the ring's axis is 10 deg over level, nearly
  plumb.  The pads hold the ring like a hinge about that tangent.  Set down at the holder's tilt, the keys landing
  under the ring pushed up on it by 0.2-0.4 N and turned it 40 deg in the pads, and out of them.  Hung nearly
  plumb, it takes their push through the pinch.
- Lower it at 30 mm/s until the keys are 15 mm over the table, then at 4 mm/s until they are 3 mm over it.  At
  30 mm/s all the way, the touch peaked at 142 N (10 ms) before the stop.
- Lay the keys down.  The hand is drawn 90 mm away from the robot (the way the ring leans) at 5 mm/s.  It goes
  down at 4 mm/s at most, slower the more it is pushed up, and not at all from 0.35 N (0.3 N of that is the keys'
  weight on the table).  The keys standing on the table are drawn along on their tips and lie down; pushed along
  their length, a key turns the ring in the pads.  The ring's lowest point stays 10 mm over the table.  Lower, the
  ring pushed the laid keys' holes along the wire and stood them up again: from 12 to 7 mm, leans of 76-85 deg from
  the vertical went back to 43-72 deg.
- The hand's lowest point stays 3 mm over the table all the way down.  Each part stops when the force at the hand
  changes by 2 N, the lay also when the ring has turned 20 deg in the pads.  The hand's target then goes back up to
  where the hand is, 2 mm over it: the arm lags its target, and a target held where it stopped pressed the chain
  into the table at 100 N.
- Let go, back out 15 mm the way the hand came in, go up, and hold still for 8 s.  Let go nearly plumb, the ring
  lands on the keys' bows and may settle for 5 s, propped on them.

Guards, throughout the episode:
- *The ring guard.*  Every guarded move stops when the ring has moved 2 mm or turned 3 deg in its holder (measured
  against its pose at the start).  That key's threading then ends, with no re-pinch.
- *Return.*  After each slide the hand goes back to the start pose before it plans the take, and after each
  let-go before the next slide (step 6).
- *Clearance and force.*  Every move is planned for reach and checked for clearance before it starts: the hand
  and what it holds against the scene, the arm's links 2-6 against the scene and the table, and links 2-4
  against the hand (on one way to the pinch the arm folded back and link 2 met a finger).  Every move is also
  force-guarded: 1.5 N at the hand in free space, 0.5 N of the robot on the ring or the holder except through the
  key it holds, 2 N on a key it does not hold.
- *The arm.*  Every run reports the largest contact on any arm link (link 1 to link 7), 10 ms filtered and raw,
  with its phase, next to the wrist peaks.  A link over 5 N is a bug.
- If a step cannot be done, the expert says which and holds still, and the episode fails its checks.

The arm's posture cost is off for joint 7, because a key's push turns the wrist about 290 deg about the key's
axis.

*Seed 106, key 1: a measured limit.*  Of the take's plans, only the side pinch turned 20 deg (roll -1) gets the
whole way round, 31 of 31 stations.  Its pinch did not hold on the sheet.  After the floor the weaker finger read
0.04-0.11 N (one step 2.07 N) while the key slid out at 3.1-3.4 mm/s.  The take ended 0.45 s after the close, with
the key's centre of mass 0.58 mm on the sheet.  The hand let go there and the key stayed on the sheet.  Planned
again from there, with yaws of 20-35 deg in 2.5 deg steps and both rolls:
- roll +1 has no IK at the way in, at any yaw;
- with roll -1, 20 deg still gets the whole way round;
- 22.5 deg gets 30 of 31 stations (at the last, joint 7 is 0.006 rad inside its limit against the 0.03 needed);
- 25 deg gets 25 of 31 (IK 9.7 mm off, joint 6 at its limit), and 27.5-35 deg 4-7 of 32.
The one plan that gets round is the one that did not hold, and a pinch that did not hold is not flown again, so
the attempt stops with the key on the sheet.  (Flown anyway, the 22.5 deg re-take did not hold either: no steady
hold in 0.7 s, by which time the centre of mass was 1.2 mm past the edge, so the hand stayed closed on it.)

*Tried and not kept: taking the load off before a regrip.*  In 17 regrips on ten seeds the hand opened on a key
loaded 1.0-5.8 N in its plane (10 ms filtered).  Kept closed first, its target yielding to that load (less the
key's weight) in the key's plane, the hand brought it under 1 N in 0.05-0.8 s each time (0.28-0.96 N left).  No
seed's outcome changed, and without it no open had tripped the ring guard either.  While the hand yielded, the key
went on round the ring, in 7 of the 17 by 2.5-7.6 deg.  Seed 109's run went another way from there, and the ring
guard stopped its key at 145 deg round the passage instead of 166 deg.

*Tried and not kept: turning the push with the key's turn in the pads* (with the load taken off before each regrip,
as above).  The push's target for the key turned with the key's measured turn in the pads, either letting that turn
stand or turning it back twice as hard.  From seed 108's re-pinch at 40 deg, letting it stand took the key to 75.7
deg instead of 66.4 deg, but the ring guard still stopped it, 14.5 s later; turning it back stopped the key at 64.5
deg, on a back-off.  From seed 1's stall at 131.5 deg, both stopped with the re-pinch out of reach, the key no
deeper than 159 deg (168 deg without).

*Tried and not kept: holding the key's pose in the hand over the jaws.*  Re-measured every step, a turn of the key
in the pads pulled the push's hand target inward and turned the key further.  So over the jaws of the 244-312 deg
arcs (from about 38 deg into the passage), after the first re-pinch, the targets used the key's pose in the hand as
measured where it came over them, again after each regrip or re-pinch.  On seeds 104 and 108 the key's turn in the
hand there fell from 0.34 to 0.14-0.15 deg per deg of push, but no outcome got better.  Seed 107 threaded either way.
On 108 the ring guard still stopped the key, 8 s later.  On 104 a back-off ended with the ring 12.6 mm and 10.8 deg
out of its pose, against the ring guard's stop at 3.9 deg without it.

*Tried and not kept: leaning the hand against the ring's turn.*  The push's hand turned 2 deg top out about the
jaws' line, through the key, over 40-128 deg of the passage.  Each degree adds +1.1 N mm against the key's drag
moment on the top coil (-4.7 N mm at 60-80 deg), and 2.35 deg tipped the key.  On the 13 dev seeds threads fell
from 2 to 1, ring-guard stops rose from 6 to 7, and on one seed the hand touched the ring at 0.98 N.

*Tried and not kept: the holder clearance rules.*  A re-pinch's way out planned 2 mm clear of the holder, moves
within 5 mm of a jaw or the ring slowed to 10 mm/s, and a tripped move backed off from the measured pose.  On the
dev seeds the hand met the holder once, at 0.03 N, so they had nothing to fix, and they would change every run
that reaches the ring.

*Tried and not kept: drawing the key out against the ring's tilt.*  Over 50-110 deg of the passage the hand drew
the key out of the holder along the ring's axis with 0.5, 1.0 or 1.5 N.  On seed 100 that took the moment about the
jaws' line at 60-80 deg from -4.4 N mm to -3.3, -1.5 and +0.8 N mm, but the ring guard still stopped every run (at
71.2, 78.2 and 74.2 s, against 72.3 s).  Jaw 0 still left the coil at 1.1-1.2 deg of tilt whatever the pull, and
jaws 3 and 7 let go at about 2.2 deg, at 1.5 N with the moment at +6 to +9 N mm.  The pull also took the key's
bearing on the bottom coil down to 0.04-0.06 N.

**The measured limit: the ring's seat.**  With this holder the push round the passage tilts the ring in its holder
until the seat lets go.  The key's drag on the top coil turns the ring about the jaws' line.  An end jaw of the
64-90 deg arc (jaw 0 or 4) leaves the coil at about 1.1 deg of tilt.  Then, at about 2.2 deg, jaws 3 and 7 (the
278-312 deg arc) let go together, and the ring guard stops the key.
- At 60-80 deg into the passage the top coil's drag on the key (1.80 N along the wire, 3.5 mm off the coils'
  meeting face, on a 3.37 N bearing) is -5.9 N mm about the jaws' line.  The key's axial pair and radial loads add
  +1.2, so -4.7 N mm in all.  At 80-100 deg it is -5.4 N mm (drag -3.9, pair -1.3).
- Every run the guard stopped had first lost jaw 0 or 4 (its slide moving over 0.3 mm), at 0.9-1.4 deg of tilt.
  No run that kept every jaw seated reached the guard: seed 0 threaded with every jaw on, the tilt at most 1.2 deg.
- On seeds 2, 100, 101 and 102 the last 1.1-2.3 deg came within 0.2 s, from 2.0-2.25 deg.

Key 1 on the 13 dev seeds (the episode stops at the first key that does not go on; wrist peaks over key 1, 10 ms /
raw, N).  No arm link touched anything, the hand met the holder once (0.03 N, seed 103) and the ring at 0.48 N at
most.

| seed | key 1 | time (s) | wrist (N) |
|---|---|---|---|
| 0 | threaded (292.5 deg) | 107.8 | 8.6 / 9.7 |
| 107 | threaded (297.4 deg) | 107.4 | 7.4 / 8.4 |
| 2 | ring guard at 107.4 deg (4.7 deg of tilt) | 93.1 | 12.3 / 17.6 |
| 100 | ring guard at 64.0 deg (3.6) | 72.3 | 7.0 / 7.9 |
| 101 | ring guard at 70.3 deg (3.7) | 76.7 | 10.2 / 11.3 |
| 102 | ring guard at 79.4 deg (3.2) | 73.1 | 9.3 / 9.9 |
| 108 | ring guard at 69.4 deg (3.4) | 74.1 | 8.3 / 10.3 |
| 109 | ring guard at 155.7 deg (3.1) | 108.5 | 8.4 / 11.2 |
| 1 | the push's way out of reach at 161 deg | 117.5 | 11.7 / 24.5 |
| 103 | the key slid back out of the coils after a 5.8 N back-off at 59 deg, not taken again | 98.1 | 10.8 / 22.2 |
| 104 | going in, the key turned 8 deg in the hand | 51.3 | 12.9 / 17.9 |
| 105 | going in, the key turned 9 deg in the hand | 48.6 | 13.7 / 21.0 |
| 106 | the take's pinch did not hold on the sheet (above) | 36.3 | 11.2 / 22.7 |

Key 1 threads on 2 of the 13 seeds, and the ring guard stops it on 6: with this holder the seat is the limit.

On those two seeds key 2 went on after the way home (step 6): it was slid, taken and pushed round the passage until
the ring guard stopped it.  On seed 0 that was at 62.8 deg (3.8 deg of tilt).  On seed 107 the key was on the ring
from about 270 deg, and at 271.7 deg the ring's tilt went from 2.3 to 17.7 deg (4.3 mm) within 0.1 s.  The wrist
peaked at 10.04 / 21.14 N and 8.55 / 9.81 N over those episodes (10 ms / raw), and no arm link touched anything.

**Open problems: key 2.**  In the final runs no arm link touched anything, and the wrist peaked at 18.78 N (10 ms)
and 29.0 N (raw).  Seven of them went on to key 2, after key 1 went on the ring and the way home (step 6).  In 4 the
ring guard stopped the push round the passage: the ring had moved 0.5-5.3 mm and turned 3.3-29.5 deg in its holder,
5.3 mm and 29.5 deg at the largest.  In one the carry was out of reach: of its 8 candidates, 6 had the hand meeting
key 1, already hanging on the ring, at pose 21-26 of the carry's 24-30, and 2 had no IK at the mouth.  In one the
push stopped 7 times at 35 deg round the passage, and the key had turned 10.0 deg in the hand.  In the last, key 2
went on the ring, and then key 3 stopped with 2 keys on: the hand would meet the ring going in.  Of the 32 final runs
that stopped at key 1, 19 ended on the ring guard (14 directly, 2 after backing off and closing again, 2 after a slip
and a re-close, 1 after 7 stops at 112 deg), 9 on a pinch that did not hold (6 at the lift, 1 in the carry, 2 on the
sheet), 1 with the key leaving the hand at the lift, and 3 with the push's re-pinch out of reach at 161-171 deg.
