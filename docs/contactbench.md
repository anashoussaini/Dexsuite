# ContactBench assets in DexSuite

DexSuite carries the printable kit of [ContactBench 1.0](https://jingyi-xiang.github.io/contactbench/) (Xiang, Wang,
Bohg, Yuan; arXiv:2610.24512): 50 printed assets with 242 variants (springs, unlock angles, grips, thread lengths)
whose spring forces were matched to measurements of the printed parts. The assets are generated from a
[contactbench-sim](https://github.com/Michaelwyx/contactbench-sim) checkout (MIT) and re-modelled for Genesis 0.4.3.
Charging block 5 is on the website but not in the sim kit; it is built from the website's STL, vendored in
`scripts/assets/contactbench/kit_extra/` (its URL and SHA-256 are under `source` in `manifest.json`).
ContactBench's 36 tasks are built on these assets: [contactbench_tasks/](contactbench_tasks/) has each task's
environment, variants, checks, expert and results.

The experts make their tasks with `make_env` (`scripts/contactbench/experts/_common.py`): absolute wrist poses
(`osc_pose_abs_quat`, its IK with posture cost 0.02 on every joint, 0.5 mm position tolerance and at most 0.15 rad
per joint per solve) and raw finger targets. Some experts change the arm's settings, and an episode recorded from an
expert runs with them:

| Experts (website numbers) | Arm settings changed |
|---|---|
| 01, 02, 03, 07, 08, 10, 11-18, C01-C05 | posture cost 0.1 on joints 1-6 and 0 on joint 7 |
| 31 | as above, and 0.05 mm position tolerance |
| 32, the `d90` bulbs only | as 31, and at most 0.3 rad per joint per solve |
| 04-06, 09, 19, 21-30, and 32's other bulbs | none |

```bash
CONTACTBENCH_ROOT=/path/to/contactbench-sim python -m scripts.assets.contactbench.build      # write the assets
python -m scripts.assets.contactbench.check --jobs 32                                         # load + settle all
python -m pytest tests/contactbench                                                            # force checks
```

The generator and the mechanisms' force checks read ContactBench's kit from a contactbench-sim checkout:
`../contactbench-sim` beside this repository, or the directory in `CONTACTBENCH_ROOT`. Where there is none, the
tests that read the kit are skipped. The tasks, the experts and their tests need only the built assets.

## Names

Every asset has a **slug** (its ContactBench key with `-` replaced by `_`) and every variant a **variant slug**: one
**token** per variation axis, joined by `-` in the asset's axis order. A token is the axis letter followed by the
value, with `.` written as `p`. An asset without variants has the empty variant slug.

| letter | axis (ContactBench / website name) | value | example | assets |
|---|---|---|---|---|
| `f` | Insertion force | indent of the printed spring, mm | `f0p85` = 0.85 mm indent | outlet, usb_slot |
| `s` | Rotation force | printed return spring, mm | `s7p5` = 7.5 mm spring | doorknob_module |
| `u` | Amount of rotation to unlock | degrees | `u72` | doorknob_module, lock_module |
| `t` | Amount of rotation to tighten | revolutions | `t2p5` = 2.5 revolutions | bottle_1..3, lightbulb_*, lightbulb_slot |
| `d` | Lightbulb geometry | diameter, mm | `d60` | lightbulb_1..3 |
| `l` | Screw length / Bolt length | revolutions of thread, or `long` | `l7p5`, `llong` | screw, bolt |
| | Door handle / Doorknob geometry | `handle1` `handle2` `knob1d50` ... `knob2d60` (knob 1 or 2, diameter) | `knob2d55` | doorknob_module |
| | Knob geometry | `flat` `round` | `round` | dial, dial_push_down_to_turn, dial_snap_to_position |

Files follow the names: `dexsuite/models/objects/contactbench/<asset>/<variant>.xml` (an asset without variants:
`<asset>/<asset>.xml`; the parts of an assembly: `<asset>/<variant>.<role>.xml`, e.g. `bottle_1/t2p5.cap.xml`; a
threaded pair installed on its static part: `<static asset>/<variant>.installed[-<moving part>-<its variant>].xml`,
e.g. `lightbulb_slot/t2.installed-lightbulb_1-d55.xml`, see [Threaded pairs](#threaded-pairs-caps-bulbs-nut-screw)).
`manifest.json` in that folder lists every variant with its files, bodies, joints and physical parameters, and the
provenance of each value (measured, fitted, estimated, conditioning).

```python
from dexsuite.utils import contactbench as cb

v = cb.variant("doorknob_module", "s10-u72-handle2")   # or a partial slug: "u72" takes the other defaults
v.params["K_Nm_per_rad"], v.params["stop_deg"]         # 0.78, 70.8
```

### Environment names

ContactBench tasks are registered with the variant in the name (no variant keyword):
`cb_<task>` for the task's default, `cb_<task>-<token>-<token>...` for a variant, the tokens as above plus the
task's own axes (to be fixed with the task list: e.g. which charging block or USB stick, the dial's target
position). Example: `cb_turn_door_handle-handle2-s10-u72` is *Turn door handle to open door* with handle 2, the
10 mm return spring and a latch that clears the jamb after 72 deg of rotation.

## Physics in Genesis 0.4.3

ContactBench runs Newton + MuJoCo Warp at 1/1920 s with SDF mesh contacts; Genesis 0.4.3 collides convex shapes and
runs DexSuite's own tasks at 5-10 ms and the ContactBench tasks at 2 ms (1 ms in the scenes with the kit's keyring,
where a key could otherwise pass through the ring's 2.5 mm band). What changes, and what the checks measure:

* **Collision geometry.** Every printed part collides as CoACD convex pieces of its mesh
  (`IMPORT_REPORT.txt` lists the pieces, their coverage and how far they bulge out of the part). The fingers of the
  doorknob module touch convex hulls of the grip's graspable portion, as in ContactBench. Clearance-critical
  features (slots, mouths, threads) are rebuilt from primitives measured on the CAD, or modelled by joints.
* **Springs and stops.** Printed springs are joint stiffness (`stiffness=K`), their preload a constant joint force
  applied at run time (`manifest.json` `dof_forces`, `cb.apply_dof_forces`; Genesis 0.4.3 ignores `springref`),
  printed stops are joint limits, gear pairs are joint equalities (`polycoef`).
* **Contact impedance.** Collision geoms carry `solimp="0.99 0.99 0.001 0.5 2"`. With Genesis's default
  (0.9, 0.95) sliding friction is soft at slow slip: the door handle pushed at 10 mm/s got an effective friction of
  0.14-0.41 instead of its mu = 0.6, and read 7-12 % below ContactBench. A contact uses the mean of its two
  geoms' values, so tasks set the robot's fingers to the same value (`cb.stiffen(robot_entity)`).
* **Instantaneous contact forces chatter; their means are right.** At Genesis's default contact time constant
  (2 dt) a light sprung part pushed by a stiff tip makes and breaks contact: on the door handle the raw force
  scatters 20-50 % RMS about its mean, and a 9-sample running median is what matches ContactBench (its reference is
  smoothed the same way). A longer time constant smooths it (4-5 ms at dt 1 ms: 3-21 % RMS) at the cost of a softer
  contact (8 ms: the 10 mm spring's force 5-6 % low); per geom it is `solref="<timeconst> 1"`, which a contact
  averages with the other geom's. The assets keep the default; a force-sensing task can tune it.

#### Genesis 0.4.3 pitfalls the importer handles (and tasks should know)

* `gs.morphs.MJCF` gives every hinge or slide joint without an `armature` attribute **armature 0.1** (its
  `default_armature`; free joints are exempt). Every generated file states each joint's armature explicitly; the
  mechanisms set theirs with provenance, and joints that do not are written with Genesis's 0.1.
* With `<contact><exclude>` in a file Genesis re-derives contype/conaffinity with a solver, and may zero a body's
  masks and then fail to load it (`KeyError: 'vmesh'`). The importer writes excluded pairs as explicit bits
  (`mjcf.Model.exclude`). Masks act only inside an entity: other entities (the robot) always collide with it.
* `springref` is ignored (spring force = -K (q - qpos0)): preloads are run-time joint forces (`dof_forces`).
* Joint `frictionloss` acts as dry friction only with `solimplimit="0.99 ..."`; with the default it is viscous.
* The constraint time constant is clamped to >= 2 dt, so an equality (a gear) slips under load as dt^2: loaded
  gears use `solimp 0.999` (the lock, the door's latch gear).
* GJK drops contacts that settle below about 1 um of penetration, and the pyramidal friction cone lets a stiff
  sliding contact lift off: both make single-step force dropouts (see the ethernet latch).
* A joint equality (`polycoef`) is regularised with the sum of its two joints' inverse weights, whatever its
  slope. A steep coupling must name the joint that moves most as `joint1`: the thread helix is written
  hinge = (2 pi / lead) x slide. Written the other way round it was about 4000x softer and slipped. The doorknob's
  and lock's gears, written slide-first, lose only about 2x through this; their ratios measure within 0.15 %.
* `get_dofs_control_force()` evaluates the PD law on the current state: read it before `scene.step()`.
* Mesh collision geoms above 500 faces are simplified at load (`decimate`); the importer keeps its hulls below that.
* A body on one slide along a frame axis with its inertial at the body origin (MuJoCo's `body_simple`) gets 3x the
  contact regularisation (softer contacts, faster friction creep); sprung pads put their inertial at the pad centre.

### Measured against ContactBench

Door handle (paper Fig. 7: a 5 mm sphere pushes the lever 62 mm at 10 mm/s, 85 mm from the spindle; force along
the push), Genesis 0.4.3 vs ContactBench's own simulation of the same model, mean / worst deviation over 10-60 mm
of the 9-sample running median:

| spring | ContactBench at 60 mm | default solimp, dt 0.5 ms | solimp 0.99, dt 0.5 ms | dt 1 ms | dt 2 ms |
|---|---|---|---|---|---|
| 5 mm | 5.21 N | -4.9 % / 7.8 % | -1.2 % / 3.6 % | -1.2 % / 4.5 % | -1.7 % / 3.0 % |
| 7.5 mm | 7.57 N | | +5.4 % / 79 % (one stick-slip burst at 50 mm) | -1.4 % / 3.2 % | -2.2 % / 8.7 % |
| 10 mm | 9.02 N | -7.0 % / 10.9 % | -1.8 % / 3.9 % | -1.8 % / 4.9 % | -2.2 % / 3.6 % |

The paper's printed handles: 5.01 N (5 mm spring) to 9.54 N (10 mm spring); Genesis at 60 mm: 4.98-5.05 N and
8.90-9.06 N.

The spring law itself (torque on the spindle, no contact; `probes.door_spindle`) is exact at every timestep from
1 to 5 ms: K within 0.14 %, tau0 within 0.3 %, the stop within 0.12 deg, the gear ratio within 0.01 %. All 120
doorknob variants load and hold their rest pose under the preload (knob within 0.008 deg, latch within 3 um).

## Door, lock module and keys

`door` is the kit's door as ContactBench's tasks use it, lying flat: the frame is static and the leaf turns on a
hinge about the frame's x axis (opening lifts the strike edge: a negative `hinge` angle, 0 the closed stop). The
doorknob module and the lock module ride on the leaf. Its files are ContactBench's door-task configurations, named
`<doorknob variant>-<lock variant>`: every doorknob variant with the 90 deg lock (`s7p5-u72-handle2-u90`) and the
default doorknob with the 180, 270 and 360 deg locks (`s5-u60-knob1d55-u270`); the default is
`s5-u60-knob1d55-u90`. The manifest registers the default, whose `door_variants` table lists the other files
(`door/<slug>.xml`); `probes_door.door_variant("u270")` resolves a partial slug. Joints: `hinge`, `knob` and
`latch` (doorknob), `plug` and `deadbolt` (lock); `cb.apply_dof_forces` applies the knob spring's preload, and
`info["park"]` gives the joint positions and hold that park the module a task does not use.

`lock_module` (`u90` ... `u360`: the turn that unlocks) is the lock alone. Turning the plug draws the deadbolt in
through the printed rack and pinion (16 / 8 / 5.33 / 4 mm per radian) against the printed friction spring's 1.25 N
of dry friction (ContactBench's estimate), so the bolt stays where it is left. The keyway is the CAD's: `key_1`,
whose blade collides as CAD-exact convex pieces, slides in with 0.25 mm of clearance and turns the plug through
contact with the CAD's 6.5 deg of play; `key_2` and `key_3` do not fit, as in the printed kit. ContactBench welds
the seated key into the plug; here the key stays free, so a hand must hold it in while turning
(`info["key_seat"]` is its seated pose).

Measured at dt 1 and 2 ms (`probes_door`, `tests/contactbench/test_door.py`): the lock's ratio, stop, jamb-clear
angle and friction torque within 0.15 %; turned by key 1, the friction torque within 0.3 % and the play within
0.1 %; the leaf's weight moment within 0.03 %, the hinge damping within 0.5 %; a thrown bolt holds 1.5 N m and the
bolts release within 0.5 % of ContactBench's jamb-clear angles; ContactBench's door probe and key task pass for
every lock; all 123 doors load and settle. Turning the key back at dt <= 1 ms its contact chatters (the mean
torque is right).

## Ethernet plug and slot

`ethernet_plug_and_slot` (task 25) has two files: `.slot.xml`, the 5-port shell with its inserts (static;
`cb.morph(v, "slot", pos=...)`), and `.plug.xml`, a free plug whose latch tab is a hinged body (joint `tab`,
0.72 N m/rad: ContactBench's FEM estimate of the printed flexure; stop 19.8 deg; positive presses the tab to
release). `info` gives each port's seated plug pose (`seat_plug_pos`), the mouths, the insertion axis (-y) and the
plug's grasp block. All its collision geometry is convex hulls of the CAD (no CoACD); the lips, roof ramp and tab
are exact to 0.001 mm.

Against ContactBench's probe at dt 0.5-2 ms (`probes_ethernet`: in at 5 mm/s, 10 and 30 N pulls, press and pull
out, re-insert; ContactBench in parentheses): the latch engages 9.9 mm before the seat and snaps 0.85 mm before it
(0.86); the tab peaks at 15.2 deg (14.8) and seats at 5.0 deg (4.95); 10 and 30 N pulls are held at 0.87 mm of
rise (0.93, 0.97); the pressed plug pulls out and re-latches. The insertion force along the stroke is within
-13 ... +15 % of ContactBench's (mean +1 %); its peak is 15.9 N (14.05 N, +13 %: Genesis presses the tab along the
exact CAD kinematics, ContactBench's compliant contact lets it lag 0.8 deg). The tab-lip contact drops out for
single steps over 1-2.5 % of the stroke, so forces are right averaged over a 60 Hz frame. A plug left seated
creeps for 2-5 s onto its catch and rests 0.745 mm out (0.771).

## Outlet and USB slot

`outlet` (`f0p4` `f0p7` `f0p85` `f1`: the indent of the printed contact spring; default `f0p4`) and `usb_slot`
(`f0p2` `f0p4` `f0p6`; default `f0p2`) are static shells in their CAD frame with the mouth on top: a plug goes in
straight down (`info["insert_axis"]`). The shells collide as primitives and hulls measured on the CAD, so the
outlet's blades keep their 0.25 mm of play per side and the USB plug its 0.175 mm. The printed spring is one sprung
body per contact:
* the outlet's pads `pad_wide` and `pad_narrow`, one per blade slot, with 3 mm of travel. ContactBench's rates:
  28 000 N/m (0.4 mm, fitted to the printed outlet), 36 700 (0.7 mm, interpolated), 41 000 (0.85 mm, fitted) and
  45 300 (1 mm, extrapolated);
* the USB slot's jaws `jaw_right` and `jaw_left`, 66 kN/m each (ContactBench's FEM estimate of the printed flexure,
  not measured), whose interference equals the indent.

The plugs `charging_block_1` ... `charging_block_5` and `usb_stick_1` ... `usb_stick_4` are free parts. Their prongs
and plug tube collide as convex pieces within 0.02 mm of the CAD. `info["seats"]` gives each plug's approach and
seated pose. A USB stick turned over (`flipped_approach`) stops on the key 1.5 mm in, as the printed one does.
Block 5 (from the website) has block 1's two non-polarised 6 x 2 mm blades, 16 mm long, on a larger body (57.5 x 42.5
x 27.5 mm overall; 17.5 g as printed, estimated from the CAD, block 1: 12.7 g) and seats as block 1 does.

Against ContactBench's probes at dt 0.5-2 ms (`probes_insertion`, `tests/contactbench/test_insertion.py`; the plug
pushed in on a rail at 10 mm/s into the outlet, 5 mm/s into the USB slot):

| what | result vs reference |
|---|---|
| pad and jaw spring rates | within 1.1 % and 1.7 % |
| seated depths | exact |
| outlet steady insertion force vs ContactBench's model (2 mu ke indent), block 3 | -7.5 ... +0.2 % at dt 0.5-1 ms, -2.7 ... -7.4 % at 2 ms |
| the same, block 5 | -7.6 ... +0.1 % at dt 0.5-1 ms, -3.1 ... -7.6 % at 2 ms |
| outlet vs the paper's printed outlet (8.04 N at 0.4 mm, 29.26 N at 0.85 mm), block 3 | +8.5 ... +11.7 % and -6.3 ... -11.5 % (ContactBench's model: +11 % and -5 %) |
| the same, block 5 | +4.3 ... +11.6 % and -6.4 ... -11.6 % |
| USB steady insertion force vs ContactBench's probe | -9.4 ... +0.5 % |
| entry peak | differs; not a measured property |
| sliding contact | drops out for single steps, up to 22 % of steps at dt 2 ms |

ContactBench's own curve overshoots on entry, a simulation effect it notes itself. Here the entry peak is about 30 %
lower than ContactBench's for the 0.85 and 1 mm outlet springs, and 5-20 % higher for the other variants (10 ms
means). Because of the single-step dropouts, the forces are right averaged over a 60 Hz frame and chatter raw.

What a task needs to know:
* **Insertion speed.** Each pad and jaw carries a conditioning armature (omega dt = 0.4 at dt 2 ms) and near-critical
  damping (Genesis drops a sliding contact for a step, and a light fast pad then hits the plug). So a plug pushed
  faster also meets a damping force while it opens them: per outlet pad about 1.7 N at 10 mm/s and 8 N at 50 mm/s;
  in the USB slot about 2 N at 5 mm/s and 20 N at 50 mm/s (ContactBench: a tenth of that). The forces match at
  ContactBench's probe speeds.
* **Holding force.** A free plug seated and then pulled out holds less than 2 mu ke indent: 15-25 % less for a USB
  stick of 15 g or more, 23-36 % less for charging block 3, 3-45 % less for block 5 (5-45 % at its own 17.5 g, 3-26 %
  at 60 g). The printed 1.5 g USB stick sinks into the stiff jaws (a contact's stiffness scales with the mass it acts
  on) and holds 30-70 % less at dt 1-2 ms. A task with a free stick should give it a conditioning mass; ContactBench
  uses 15 g.

## Threaded pairs: caps, bulbs, nut, screw

ContactBench screws its threads together through contact on the real helix. Genesis 0.4.3 collides convex shapes,
so a thread cannot be screwed through contact here. The rigid files of the threaded parts (`bottle_1/t2p5.cap.xml`,
`lightbulb_1/d55-t2.xml`, `nut/nut.xml`, ...) stay free parts for pick-and-place. For turning tasks, every pair also
has an **installed** file next to its static part:
* the static part is fixed;
* the moving part sits seated on a slide along the thread axis and a hinge about it, coupled by a joint equality
  at the thread's lead (all right-handed; leads measured on the CAD).

| pair | file | files |
|---|---|---|
| cap on bottle | `bottle_<n>/<t>.installed.xml` | 15 |
| bulb in the slot (the bulb with the slot's thread) | `lightbulb_slot/<t>.installed-lightbulb_<n>-d<d>.xml` | 45 |
| nut on bolt, seated on the head | `bolt/<l>.installed-nut.xml` (`l7` `l8` `l9`) | 3 |
| long bolt and nut in the toy block | `toy_assembly_block/toy_assembly_block.installed-bolt-llong-nut.xml` | 1 |
| screw in the toy block | `toy_assembly_block/toy_assembly_block.installed-screw-l6p5.xml`, `-l7p5` | 2 |

```python
p = cb.installed("bottle_1", "t2p5")            # or cb.installed("lightbulb_slot", "t2", "lightbulb_1-d55")
ent = scene.add_entity(cb.morph(p, pos=(0.5, 0.0, 0.0)))
scene.build()
hook = cb.ThreadFriction(scene, ent, p)          # the thread's friction, set every step
cb.set_turns(ent, p, 1.0)                        # one turn off the seat (0 = seated)
for _ in range(n):
    hook.pre_step(); scene.step(); hook.post_step()
hook.seated, hook.disengaged                     # per env
```

The joints are `p.joints["slide"]` and `p.joints["hinge"]`; qpos 0 is seated (the slide's lower limit). The
slide's upper limit is the end of the thread (`p.thread["disengage_turns"]`). There the part is free to come off,
and a task that lifts it away swaps in the rigid file, which has the same body frame.

**Friction.** The friction is Coulomb and grows with the load, as on the printed thread: mu r_m / cos(beta) per
newton of axial load on the flanks, plus mu r_seat on the seat (mu 0.5 for PLA, 0.3 for the nut, as ContactBench).
Genesis has no load-dependent joint friction, so `ThreadFriction` sets the hinge's friction each step from the
thread or seat load. It remembers a tightened part's preload until the part is turned back 10 deg (ContactBench's
release angle). The screws use ContactBench's own screw model: 1.5 mN m + 1.5 mN m per N of running friction,
breakaway 0.7 x the seating torque, preload 8-40 mN m. With `n_envs > 0` the scene needs
`gs.options.RigidOptions(batch_dofs_info=True)`.

Measured against the CAD and ContactBench at dt 0.5-2 ms (`probes_thread`, `tests/contactbench/test_thread.py`):

| what | result |
|---|---|
| travel per turn vs the CAD lead | within 0.0001 % |
| turns from seat to thread end vs the CAD | within 0.07 % |
| turns vs the kit's label | caps +3.1 ... +5.6 %, bulbs +2.7 ... +4.4 % |
| leads for 2 / 2.5 / 3 / 3.5 / 4 revolutions | 4.66 / 3.73 / 3.11 / 2.67 / 2.33 mm per turn (ContactBench 4.665 / 3.75 / 3.13 / 2.68 / 2.34) |
| leads of the bolt and screw | 2.333 and 2.338 mm per turn (ContactBench 2.333, 2.34) |
| nut on the 7 / 8 / 9 revolution bolt | 6.50 / 7.51 / 8.51 turns from the head to the thread end |
| breakaway of a seated part vs the friction law | within 1-8 % |
| screw breakaway vs ContactBench's screw model | within 3 % |
| running friction under the part's own weight | within 0.5-3 % |

On the label: the CAD's full-depth threads overlap a little more than it says. ContactBench's own contact
simulation gives 2-4 % fewer turns than the label.

Known differences:
* **Bottle 1's "3 revolutions" files** carry the 2.5-revolution thread (3.73 mm lead, an error in the kit's
  export), so that cap comes off after 2.59 turns. It is modelled as printed and flagged in the manifest.
* **Free turning at the seat.** ContactBench's printed threads let a seated part turn freely through their play
  (224 deg at 2 revolutions, 92 at 4); here the part follows the nominal helix, and `take_up_deg` records the
  play.
* **Screw engagement.** The screw threads into the nut held captive in the block, for its last 0.63 turns
  (`l6p5`) or 1.63 turns (`l7p5`): the CAD's overlap. ContactBench's model engages it 4 mm (1.71 turns) above the
  seat, a simplification it notes.
* **The screw and nut slides carry armature.** In float32 (Genesis's default precision) the thread's joint
  equality on a 1-2 g part driven by a rigid tool let go for a few steps at a time: pressed by the Allen key's
  socket at 0.1-0.3 N, the 1.7 g screw shot 25.6 mm up its slide at 12.8 m/s in one 2 ms step and into the pads,
  and a 0.95 g nut under the wrench slipped up to 68 times in one episode (1.1 m/s, 2.2 mm off the helix). The
  slide of every screw and nut pair is therefore topped up to 100 g with armature (`conditioning.slide_armature` in
  the manifest; ContactBench rides its own screw on a 10 g carrier, which still let the nut slip 25 times). In the
  same episodes nothing runs away, and the nut slips at most 5 times, at 0.12 m/s and 0.23 mm. The armature adds
  1.2 % to the part's turning inertia. The slide's limits get their own solimp, timeconst and dampratio
  (`conditioning.seat`), because Genesis regularises a limit by the joint's inverse weight: left as built, 100 g on
  the slide gives the seat 1000 kg of virtual mass instead of 9.5 kg, and the nut's preload came out 7 % and its
  breakaway 9 % above the friction law. With the limits set from the mass ratio, the seat's stiffness, damping,
  virtual mass and ratchet time are the as-built ones: the probes' preload, breakaway and ratchet match the
  as-built files within 0.01 points.
  In float64 the helix holds within 15 um with or without the armature. Caps and bulbs, held by the pads, show no
  slips and carry none.
* **Holding a torque raises the preload.** A seated part that keeps being driven slowly gains preload, because
  Genesis's friction creeps: about 3 N/s for a cap at 50 mN m (6 N/s at 4 revolutions), 0.7 N/s for the nut and
  1.6 N/s for the screw. Tightened and released, a cap or bulb takes 17-26 % more torque to loosen than the law
  gives, the nut 4 %, the screw the same. A task that tightens should stop driving once the part is seated
  (`hook.seated`).

## Dials

`dial`, `dial_snap_to_position` and `dial_push_down_to_turn` (variants `flat`, `round`: the knob's grip; default
`flat`) are fixed modules in their CAD frame: the dial axis is +z through the origin, the housing's bottom at z = 0.
The knob turns on the hinge `knob` (0 with the arrow on "0", counter-clockwise positive seen from above). A robot
touches the knob's grip above its flange (z >= 24.1 mm) and the housing; the sprung parts inside are internal.
After `scene.build()` call `cb.stiffen(entity)` and `cb.apply_dof_forces(entity, v)` (the pad preload of the
standard and snap dials).

* **Standard dial**: a friction brake. Six sprung pads (29 kN/m, 21.75 N each) press its round hub; the knob takes
  1.03-1.06 N m to start (ContactBench 1.04), turns at about 1 N m with some stick-slip, and stays where it is let
  go. ContactBench's own turning figure for the flat knob (0.72 N m) is the stick-slip of a much lighter knob, 25 %
  below its Coulomb estimate; here the knob carries 1e-4 kg m^2 of conditioning armature and turns at about
  Coulomb.
* **Snap dial**: the hub is a rounded hexagon, six detents 59-60 deg apart; about 0.6 N m to leave one (0.58) and up
  to 1.7 N m over a corner (1.65, 20 ms mean). Friction keeps the knob where it is let go: it does not self-centre.
* **Push-down dial**: locked by a key tooth and peg (0.95 deg of play). Pressed 3.0 mm down (about 24 N against two
  3.94 kN/m springs; 3.5 mm stroke) it turns at about 0.27 N m (ContactBench 0.19, below its own Coulomb 0.28). Let
  go away from 0 deg it stays down and keeps its angle; turned back to 0 deg it pops up.

Joints: `knob`; `pad_0` ... `pad_5` (standard and snap); `knob_press` (0 up, negative pressed), `plate_mx`,
`plate_px` (push). The pad mass, plate armature and knob armatures are conditioning values for Genesis at
dt <= 2 ms; `manifest.json` gives every value with its provenance. Probes:
`python -m scripts.assets.contactbench.probes_dial {hub,push,law}`; tests: `tests/contactbench/test_dial.py`.
