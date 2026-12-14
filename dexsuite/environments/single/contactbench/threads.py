"""ContactBench thread tasks: a cap screwed onto its bottle, a light bulb into its socket, a nut onto the toy block's
bolt; and the dial turned to a target position.

``cb_put_bottle_cap_onto_bottle``  Put bottle cap onto bottle (website task 19, paper task 19).

    The cap starts held in the hand above the open bottle; screw it on and tighten it, let go and move away.
    Success: the cap is tightened and stays still under a small torque (10 mN m each way, applied once the hand has
    gone), and the robot has stopped clear of it.

    Name tokens: the bottle ``bottle1`` (default) ``bottle2`` ``bottle3``; the revolutions to tighten ``t2``
    (default) ``t2p5`` ``t3`` ``t3p5`` ``t4`` (the kit's thread tokens): ``cb_put_bottle_cap_onto_bottle-bottle3-t4``.

``cb_install_light_bulb``  Install light bulb (website task 32, paper task 31).

    The bulb starts held in the hand above the socket; screw it in and tighten it, let go and move away.  Success as
    for the cap.

    Name tokens: the bulb ``bulb1`` (default) ``bulb2`` ``bulb3``; its diameter (the kit's tokens) ``d55`` ``d60``
    ``d65`` for bulb 1, ``d45`` ``d50`` ``d55`` for bulb 2, ``d70`` ``d80`` ``d90`` for bulb 3 (a bulb named alone
    takes ContactBench's diameter: 55, 50 and 70 mm; a diameter named alone takes the first bulb that has it); the
    revolutions to tighten ``t2`` ... ``t4``: ``cb_install_light_bulb-bulb2-d45-t3``.  Bulb 3's 80 mm reflector
    (79.03 mm across; the UMI opens 79.4 mm) is pinched with the hand tilted 15 deg.  No pinch of the UMI fits its
    90 mm one: that bulb starts half a turn onto the socket's thread with the open hand above it, and it is screwed
    in without a grasp, by contact (its checks: ``InstallLightBulb``).  ContactBench's measure_pair rejects both.

``cb_thread_nut_onto_screw``  Thread nut onto screw (website task 21, paper task 20).

    The nut starts held in the hand on the bolt standing in the toy assembly block, its bottom 1.5 mm (0.6 turn) onto
    the bolt's first thread: ContactBench's start, the state right after a nut is started by feel (ContactBench does
    not start it off the bolt).  Turn it on until its threads are fully engaged, let go and move away.  Success: the
    whole nut is on the bolt's full thread, it stays put after the release, and the robot has stopped clear of it.  No
    name tokens (the website lists no variations).

``cb_turn_dial_to_target_position``  Turn dial to target position (website task 31, paper task 30).

    One of the kit's three dials stands on the table at 0 deg, the open hand around its knob's grip; turn it to the
    target (counter-clockwise seen from above), let go and move away.  Success: the dial is at the target (the
    continuous dials within half their 15 deg tick, 7.5 deg; the snap dial in the target detent, within 3 deg with its
    pads back on the hub's flats), it stays there, and the robot has stopped clear of it; the push-down dial also
    held its knob against a twist before it was pressed, and holds it pressed down off 0 deg after the release.

    Name tokens: the dial ``push`` (default: pressed down 3 mm to turn) ``standard`` ``snap`` (a detent every 60 deg);
    the knob ``flat`` (default: a 10 mm wing bar) ``round`` (a 44 mm grip); the target ``to45`` ``to90`` (default)
    ``to135`` ``to180`` on the continuous dials, ``to60`` ``to120`` (default) ``to180`` on the snap dial (a target
    named alone takes the first dial that has it): ``cb_turn_dial_to_target_position-snap-round-to60``.

THE PAIRS are the kit's installed threaded pairs (``cb.installed``): the static part (the bottle, the socket, the toy
block with the long bolt captive in it) fixed on the table, the moving part on the kit's helical joint, its friction
set every physics step by ``cb.ThreadFriction`` (load-dependent Coulomb friction; the preload is kept after
tightening, so a tightened part holds by thread friction alone).  The start is ContactBench's in-hand start: the
static part's thread axis drawn uniformly in the paper's 0.15 x 0.15 m square, the part pinched between the pads
above it, coaxial within 1 mm, its lowest point 4 mm above the static part's top, at a random thread phase; the
fingers are closed on it at reset.

STARTING THE THREAD (a documented mechanism, the brief's exception for the thread start).  Genesis's convex collision
pieces cannot follow a thread start: lowered coaxially onto the static part, the free part's pieces come to rest on
the static part's up to 2.8 mm above the CAD thread end (``disengage_rise``), at every phase, because the hulls fill
the grooves (measured on every pair from its collision pieces; ContactBench's printed threads let the part drop onto
the thread at the click instead).  So the scene holds three copies built from the installed file: the static part
alone (fixed), the moving part free (the same body, collision pieces and inertia, on a free joint), and the installed
pair, parked off the table.  After each physics step the free part is switched onto the installed joint when it

* sits on the thread start: the static part carries at least half its weight;
* is coaxial within the thread's tolerances: its axis within the pair's radial clearance (0.29-0.31 mm) of the thread
  axis, tilted by less than 0.75 deg, its lowest thread height at most 5 mm above the CAD thread end;
* is turned the engaging way, clockwise seen from its free end, at 0.05 rad/s or more;
* and the helix meets it: the installed joint at the part's yaw (on the nearest turn) puts it at most 0.3 mm lower
  or 0.45 mm higher than it, and its axis offset and that height mismatch together are at most 0.48 mm (the brief
  bounds the switch's move at 0.5 mm).  A part resting on the thread start meets the helix once a turn as it turns; a
  part already following the thread on the hull pieces (turning and sinking with the lead) runs up to 0.46 mm below
  the CAD helix (the kit's thread has 2.9 mm of axial play), and meets it within the window as it turns on.  Measured
  on the seed-2 starts of the 2-revolution pairs: with the helix at most 0.05 mm higher none of them engaged, and at
  0.3 mm bulb 1 at 55 mm and bulb 2 at 45 mm still did not; they followed the thread 0.35-0.46 mm below the helix.

Then the installed pair takes the static part's place (the same frame), the static copy is parked with the free part
resting on it as it was, and the installed joint is set to the part's yaw and height with its turning speed.  The
part's pose changes by its axis offset and the height mismatch (at most 0.48 mm together) and by its tilt (under
0.75 deg); the pads hold it through the switch (the same geometry in the same place).  The installed slide's upper
limit is raised from the CAD thread end to 5 mm above it so that the helix reaches the height where the free part
rests; the lead, the seat and the friction are the kit's.  A slide the kit tops up with armature for a rigid tool's
drive (the toy block's long-bolt nut: 100 g) runs as built, since here the pads turn the part (``as_built_slide``:
with the nut's 100 g the pads went uneven in a stroke and the wrist force rose to 11 N, which slowed the turn to a
fifth), and damped (``SLIDE_DAMPING``: bare, the nut's 0.95 g jumped along the helix when the pads slipped on it).
Turned back 5 deg past the point of capture, the part comes off the thread: the free copy takes the installed part's
pose.  What the model costs: from the capture to the seat the part turns up to half a turn more than from the CAD
thread end (the rest height above it, over the lead).

THE HOLDING PROBE is ContactBench's: once the part is seated and the robot has been clear (no contact; the grasp point
50 mm above where it last touched anything) and still (under 1 mm/s) for 0.4 s, 10 mN m about the thread axis the
loosening way for 1 s, then the tightening way for 1 s; the part must turn less than 1 deg peak to peak in each.
"""

from __future__ import annotations

import functools
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import (
    _CACHE, TABLE_Z, Axis, ContactBenchEnv, Part, parse_variant, register_cb_task, yaw_quat)
from dexsuite.utils import contactbench as cb

DEG = math.pi / 180.0
MM = 1e-3
G = 9.81

# ── the thread start (module docstring) ──────────────────────────────────────────────────────────────────────────
START_BAND = 5.0 * MM        # the installed slide reaches this far above the CAD thread end (rest lift <= 2.8 mm)
TILT_TOL = 0.75 * DEG        # coaxial: tilt (the switch stands the part upright; the pose bound is 1 deg)
SIT_FRAC = 0.5               # sits on the thread start: the static part carries this fraction of its weight
OMEGA_ENGAGE = 0.05          # rad/s clockwise: turned the engaging way
DROP_TOL = 0.30 * MM         # the helix meets the part: at most this much lower ...
RISE_TOL = 0.45 * MM         # ... or higher than the part (following the thread on the hull pieces, a part runs up to
                             # 0.46 mm below the CAD helix: at 0.05 mm the seed-2 starts of the 2-revolution pairs
                             # never met it, at 0.30 mm two of them, 0.35-0.46 mm below it, did not; measured) ...
JUMP_MAX = 0.48 * MM         # ... and the switch moves it at most this far, axis offset and height mismatch together
                             # (the brief's bound on the switch's move: 0.5 mm)
RELEASE_HYST = 5.0 * DEG     # turned back past the point of capture this far, the part comes off the thread
SLIDE_DAMPING = 50.0         # N s/m on a slide run as built (``as_built_slide``: the nut's).  Bare, the nut's 0.95 g
                             # jumped along the soft helix when the pads began to slip on it (the hand at 10-11 N, the
                             # arm's lag pushing it sideways): 0.5-1.6 mm in one physics step, as a 0.3 N residual
                             # moves it, then 60-200 N on the pads (seeds 0-399, the first 0.7 s: 21 starts over 15 N,
                             # 3 dropped past the start's hold).  Genesis takes it implicitly, adding c SIM_DT = 0.1 kg
                             # (the kit's M_min) to the slide's mass in a step: none jumped.  5 N s/m or 10 g of
                             # armature still did (seed 157).  It costs 13 mN at the screwing speed (0.26 mm/s)
PARK_PAIR = (-1.0, 0.6, -0.40)     # the copies not in use: off the table, behind the robot, out of its reach (m)
PARK_STATIC = (-1.0, -0.6, -0.40)

# ── the start (ContactBench _kit_thread: AXIS_PLACE, START_ABOVE) ───────────────────────────────────────────────────
THREAD_XY = (0.45, 0.0)      # the board centre in front of the robot (m)
XY_BAND = 0.075              # the paper's 0.15 x 0.15 m square
START_ABOVE = 4.0 * MM       # the part's lowest point above the static part's top
START_OFFSET = 1.0 * MM      # the part's axis within this of the thread axis (the hand's placement)
Q7_START = -2.80             # rad: the wrist starts near its counter-clockwise limit (-2.90), for a long first stroke
                             # (measured: from here one free-space stroke turns the hand 362 deg, within 0.34 mm)
# the arm starts with its elbow swung out to the left: the IK's start guess for joints 1 (added to the part's
# azimuth), 2, 3 and 5.  The planar solution over the part has joint 2 near 0, where joints 1 and 3 line up, and the
# IK then swings the arm through a 1.6 rad swivel in the first clockwise stroke (12.6 mm off the grasp point); from
# the swung-out start the IK tracks strokes and swings back within 0.2 mm (measured: free-space strokes at 40 deg/s)
SWIVEL = (1.4, 1.0, -1.5, 1.2)
SQUEEZE = 4.0 * MM           # finger targets inside the touch at reset (m of gap): the UMI's soft pads give way,
                             # so at 5000 N/m this holds with 2.5-7 N per pad (measured at 3.5 mm: the nut's
                             # flats 2.2-2.6 N, the caps 6.0-6.6 N, the bulbs 4.3-6.2 N; at 1.2 mm 0.9-2.1 N)
PAD_CLEAR = 0.05 * MM        # the pads this far off the part at reset (they close onto it in the first steps)

# ── checks (ContactBench _kit_thread / screw_nut_onto_screw) ────────────────────────────────────────────────────────
HOLD_WINDOW = 0.5            # s: held_in_hand_at_start window
HOLD_PAD_N = 2.0             # N, mean pad force of each finger over it
NUT_HOLD_WINDOW = 0.7        # s, the nut's (screw_nut_onto_screw: the grip's first T_GRIP0 + 0.3 s) ...
NUT_HOLD_PAD_N = 1.0         # N, ... and the largest pad force of each finger over it
HOLD_DROP = 1.0 * MM         # the part's largest drop over it
GRASP_PAD_N = 1.0            # N, mean pad force of each finger while turning the part (real_finger_grasp)
TURNING = 0.1                # rad/s: the part is being turned
MIN_TURNS_FRAC = 0.5         # turns on the thread >= this x the kit's revolutions (ContactBench MIN_TURNS_FRAC)
PRELOAD_MIN = 1.0            # N of thread preload after the release (seated_and_tightened)
PROBE_TAU = 0.010            # N m, the "small force"
T_PROBE = 1.0                # s each way
STATIONARY = 1.0 * DEG       # peak to peak in each probe window
CONTACT_CLEAR = 0.05         # N: the robot touches nothing (ContactBench's released_and_clear: < 0.05 N)
RISE_CLEAR = 0.050           # m: the grasp point this far above where the robot last touched anything
STILL_SPEED = 0.001          # m/s: the robot has stopped (ContactBench: hand speed < 1 mm/s)
T_STILL = 0.4                # s still before the probe (ContactBench: the probe follows the still hold)
T_NUT_STILL = 1.2            # s still after the release (screw_nut_onto_screw T_STILL)
NUT_STAYS_Z = 0.3 * MM       # nut_stays_put_after_release
NUT_STAYS_YAW = 5.0 * DEG
NUT_START_TURNS = 0.6        # the nut starts this far onto the bolt's thread: its bottom 1.5 mm onto the first thread
                             # (ContactBench screw_nut_onto_screw Z_START)
# the whole nut on the bolt's full thread: its top face at or below the bolt's full-crest top (ContactBench
# _nut_table_scene: full-crest top z 42.20 mm, block top 20.0 mm, nut 7.023 mm): rise above the seat <= 15.18 mm
NUT_FULL_RISE = (42.20 - 20.0 - 7.023) * MM

THREAD_SKILLS = ("Insertion and Alignment", "Articulated Object Manipulation")
TURNS = Axis("Amount of rotation to tighten", {"t2": "t2", "t2p5": "t2p5", "t3": "t3", "t3p5": "t3p5", "t4": "t4"},
             "t2", {"t2": "2 revolutions", "t2p5": "2.5 revolutions", "t3": "3 revolutions",
                    "t3p5": "3.5 revolutions", "t4": "4 revolutions"})
BOTTLES = Axis("Object geometry", {"bottle1": "bottle_1", "bottle2": "bottle_2", "bottle3": "bottle_3"}, "bottle1",
               {"bottle1": "Bottle 1", "bottle2": "Bottle 2", "bottle3": "Bottle 3"})
BULBS = Axis("Object geometry", {"bulb1": "lightbulb_1", "bulb2": "lightbulb_2", "bulb3": "lightbulb_3"}, "bulb1",
             {"bulb1": "Lightbulb 1", "bulb2": "Lightbulb 2", "bulb3": "Lightbulb 3"})
BULB_D = Axis("Lightbulb geometry", {f"d{d}": f"d{d}" for d in (45, 50, 55, 60, 65, 70, 80, 90)}, "d55",
              {f"d{d}": f"{d}mm diameter" for d in (45, 50, 55, 60, 65, 70, 80, 90)})
BULB_DIAMETERS = {"bulb1": ("d55", "d60", "d65"), "bulb2": ("d45", "d50", "d55"), "bulb3": ("d70", "d80", "d90")}
BULB_DEFAULT_D = {"bulb1": "d55", "bulb2": "d50", "bulb3": "d70"}   # ContactBench's rows (_2_50mm, _3_70mm)
# bulb 3's 80 mm reflector (rim r 39.52 mm: 79.03 mm across, the UMI opens 79.4 mm, which leaves 0.2 mm a side to
# open between strokes) is pinched with the hand tilted this far about the axis across its closing axis: along the
# tilted closing axis it is 76.88 mm across, the lower pad on the reflector 9 mm below the rim and the upper one on
# the rim (the reflector's convex hull; 77.95 mm at 10 deg, 76.37 mm at 20 deg).  At 10 deg the bulb was seated
# with a 29.6 N peak, at 15 deg with 10.6 N (measured, t2, seed 0)
BULB_LEAN = {"d80": 15.0 * DEG}
# no pinch of the UMI fits bulb 3's 90 mm reflector (rim r 44.36 mm).  Through its axis it is 82.97 mm across at the
# best tilt (35 deg; level 88.71 mm).  Off the axis the pads would meet the rim with their inner edges, and the
# finger frames' hulls (0.25 mm behind the pad faces, 2 mm wider than the pads at mid-pad) reach it first (a 75 mm
# chord: the frames took 15.9 and 16.4 N at reset, the pads none, and the bulb was knocked over).  It starts free,
# NO_PINCH_TURNS onto the socket's thread (dropped onto the thread start it lay down within 0.5 s), the open hand's
# fingertips NO_PINCH_ABOVE above its top
BULB_NO_PINCH = ("d90",)
NO_PINCH_TURNS = 0.5
NO_PINCH_ABOVE = 5.0 * MM
# a bulb no pinch fits is turned by contact (``turned_by_contact``, in place of held_in_hand_at_start and
# real_finger_grasp): turned the tightening way with the robot's contacts on it summing PRESS_N or more, at least the
# turns bulb_threaded_in asks for, and turned at most STATIONARY (1 deg) in all while they summed less (the holding
# probe's windows aside: the probe checks those)
PRESS_N = 1.0                # N

# ── the dial (ContactBench appendix_tasks/turn_dial_to_target.py) ────────────────────────────────────────────────────
DIAL_XY = THREAD_XY          # the dial's centre: the board centre in front of the robot (m)
DIAL_YAW_BAND = 15.0 * DEG   # its yaw on the board (ContactBench DIAL_DYAW_DEG)
GRIP_BASE = 28.0 * MM        # the knob's grip starts above its hub step (CAD z in the knob's frame, all six knobs)
TIP_ABOVE_GRIP = 5.0 * MM    # the open hand's fingertips this far above the grip's base
GRIP_BAND = 18.0 * MM        # the pads' band up from there: the grip's half width is its widest over it
OPEN_CLEAR = 6.0 * MM        # the open pads this far off the grip on each side
DIAL_SQUEEZE = {"flat": 70.0, "round": 45.0}   # N per finger, the finger drive's cap (ContactBench SQUEEZE: the
                                               # Franka Hand's 70 N turns the bar by form closure; the round grip
                                               # turns by friction at r 22 mm)
Q7_DIAL = 2.45               # rad: the wrist starts near its clockwise limit (+2.90): the knob turns counter-clockwise
# the IK's start guess mirrored for the counter-clockwise turn (SWIVEL; measured: free-space counter-clockwise strokes
# at 40 deg/s within 0.2 mm of the grasp point, the swing back within 1.7 mm; 12.4 mm off from the planar start)
SWIVEL_DIAL = (-1.4, 1.0, 1.5, -1.2)
J7_START_MAX = 2.75          # rad: the flat knob is gripped across its bar (every 180 deg): joint 7 starts at most here
J7_DIAL_LOW = -2.85          # rad ... and stays above this through the turn and the expert's trim
DIAL_TRIM = 15.0 * DEG       # the expert's trim past the target at most (ContactBench EXPERT_TRIM_CLAMP)
BAR_SPLIT = (28.10 * MM, 30.0 * MM)   # the flat knob's rebuilt collision (flat_knob_file): fillet / bar
BRIDGE_HALVES = 2            # the push-down knob's flange bridge rebuilt in this many hulls (dial_file) ...
BRIDGE_ARC_STEP = 1.5 * DEG  # ... each sampled this finely along its arcs
RIM_CUTS = (30.0, 60.0, 75.0, 105.0, 120.0, 150.0, 210.0, 240.0, 255.0, 285.0, 300.0, 330.0)   # deg: the push-down
                             # knob's rim rebuilt in pieces cut here (dial_file), none under the gate at 45, 90 or 135
                             # deg (4.5 deg clear with the expert's 0.5 deg trim) nor wider than 30 deg ...
TOOTH_PIECES = 3             # ... and the gate's tooth in this many: the bridge's seam (180 deg) mid-piece
RIM_ARC_STEP = 3.3 * DEG     # the rebuilt pieces sampled this finely along their arcs: the rim, the notch floor and
NOTCH_ARC_STEP = 1.37 * DEG  # the tooth as the kit build sampled them (8, 8 and 6 points on its 26.3, 10.93 and
TOOTH_ARC_STEP = 0.834 * DEG  # 5 deg pieces)
HALF_TICK = 7.5 * DEG        # continuous dials: within half the 15 deg tick interval
SNAP_TOL = 3.0 * DEG         # the snap dial: in the target detent ...
SNAP_SEAT = 0.15 * MM        # ... its six pads back on the hub's flats (mean deflection within this of the start)
PAD_WINDOW = 0.2             # s: the snap pads' start deflection is their mean over this
DRIFT_MAX = 2.0 * DEG        # dial_stays_after_release: peak to peak over the still window
TRY_MAX = 3.0 * DEG          # unpressed_try_blocked: the push dial's knob turned less than this before it was pressed
TRY_TWIST = 8.0 * DEG        # ... while the hand twisted it by at least this (ContactBench's try: 12 deg)
PRESSED = 2.0 * MM           # the push dial's knob pressed this far: past the try (the gate clears at 3.0 mm)
HELD_DOWN = 2.5 * MM         # held_down_off_zero: the knob still pressed this far after the release ...
OFF_ZERO = 15.0 * DEG        # ... and turned more than this
PINCH_N = 1.0                # N on each pad: the knob is pinched
DIAL_GRASP_N = 2.0           # finger_grasp_real: the mean of both pads' summed force while the knob turns (N)
KNOB_TURNING = 0.1           # rad/s
MOVE_AWAY = 0.040            # m: the grasp point this far from where the robot last touched anything
T_DIAL_STILL = 1.0           # s still (ContactBench's still phase)

DIAL_TYPES = Axis("Object type", {"push": "dial_push_down_to_turn", "standard": "dial",
                                  "snap": "dial_snap_to_position"}, "push",
                  {"push": "Continuous dial that requires pressing down to turn",
                   "standard": "Standard continuous dial", "snap": "Snap-to-position dial"})
KNOB_GEOMETRY = Axis("Object geometry", {"flat": "flat", "round": "round"}, "flat",
                     {"flat": "Flat knob", "round": "Round knob"})
TARGETS = Axis("Target position", {f"to{d}": float(d) for d in (45, 60, 90, 120, 135, 180)}, "to90",
               {f"to{d}": f"{d} deg" for d in (45, 60, 90, 120, 135, 180)})
# ContactBench's targets: any 15 deg tick (the snap dial: its 60 deg positions), default 90 deg (snap: 120 deg).  The
# set here: every third tick up to half a turn on the continuous dials, every position up to half a turn on the snap
DIAL_TARGETS = {"push": ("to45", "to90", "to135", "to180"), "standard": ("to45", "to90", "to135", "to180"),
                "snap": ("to60", "to120", "to180")}
DIAL_DEFAULT_TARGET = {"push": "to90", "standard": "to90", "snap": "to120"}


# ── rotations (numpy, wxyz, batched over leading axes) ────────────────────────────────────────────────────────────
def qmat(q) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(*R.shape[:-1], 3, 3)


def mat_q(R) -> np.ndarray:
    """wxyz of rotation matrices (..., 3, 3), w >= 0."""
    R = np.asarray(R, float)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for n, m in enumerate(flat):
        t = np.trace(m)
        if t > 0:
            s = 2.0 * math.sqrt(t + 1.0)
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        else:
            i = int(np.argmax(np.diag(m)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
            q = [0.0] * 4
            q[0] = (m[k, j] - m[j, k]) / s
            q[1 + i] = 0.25 * s
            q[1 + j] = (m[j, i] + m[i, j]) / s
            q[1 + k] = (m[k, i] + m[i, k]) / s
        q = np.asarray(q) / np.linalg.norm(q)
        out[n] = q if q[0] >= 0 else -q
    return out.reshape(*R.shape[:-2], 4)


def rz(a) -> np.ndarray:
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([c, -s, z, s, c, z, z, z, o], axis=-1).reshape(*a.shape, 3, 3)


def rot_angle(R) -> np.ndarray:
    R = np.asarray(R, float)
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))


def tilt_yaw(R) -> tuple[np.ndarray, np.ndarray]:
    """Tilt of the z axis and the twist about it (rad) of rotation matrices (..., 3, 3)."""
    R = np.asarray(R, float)
    return (np.arccos(np.clip(R[..., 2, 2], -1.0, 1.0)),
            np.arctan2(R[..., 1, 0] - R[..., 0, 1], R[..., 0, 0] + R[..., 1, 1]))


def to_np(t) -> np.ndarray:
    return np.asarray(t.detach().cpu() if torch.is_tensor(t) else t, float)


def _floats(s: str | None, default: str) -> list[float]:
    return [float(v) for v in (s or default).split()]


# ── the copies of a pair ─────────────────────────────────────────────────────────────────────────────────────────
def as_built_slide(entry: dict) -> tuple[str, str] | None:
    """The slide limits' ``solimplimit`` and ``solreflimit`` as built, for a pair whose slide the kit tops up with
    armature (the toy block's long-bolt nut: to 100 g, for a rigid tool's drive), or None.  The top-up keeps the seat's
    stiffness and damping by changing the limits (``conditioning.seat``): d = d0 / (d0 + (1 - d0) m_z / m), tc =
    tc0 d0 / d, dampratio sqrt(d / d0).  Inverted, d0 = d / dampratio^2 and tc0 = tc dampratio^2; the restored d0 must
    be the kit's (0.9999), and the restored limits on the part's own mass must give the seat's stiffness, so the
    thread friction's seat load is unchanged."""
    c = entry.get("conditioning", {})
    if not c.get("slide_armature"):
        return None
    seat, imp = c["seat"], c["seat"]["solimp"].split()
    dr = float(seat["dampratio"])
    d0, tc0 = f"{float(imp[0]) / dr ** 2:.4g}", f"{float(seat['timeconst_s']) * dr ** 2:.4g}"
    m = next(float(b["mass"]) for b in entry["bodies"].values() if not b["fixed"])
    k = m / ((1.0 - float(d0)) * float(tc0) ** 2)
    if d0 != c["solimp"].split()[0] or abs(k / float(seat["k_N_per_m"]) - 1.0) > 1e-3:
        raise ValueError(f"the slide's as-built limits ({d0}, {tc0} s: {k:.6g} N/m) do not match the kit's"
                         f" ({c['solimp']}; seat {seat['k_N_per_m']:.6g} N/m)")
    return " ".join([d0, d0, *imp[2:]]), f"{tc0} 1"


@functools.lru_cache(maxsize=None)
def pair_copies(src: str, z_top: float, slide: tuple[str, str] | None = None) -> dict[str, str]:
    """The three copies of an installed pair file (module docstring), written to the base's cache: ``static`` (the
    static body alone), ``free`` (the moving body on a free joint, colliding with everything) and ``installed`` (the
    pair, its slide's upper limit raised to ``z_top``; given ``slide`` (``as_built_slide``), its armature taken off,
    its limits' solimp and solref set to those and its damping to ``SLIDE_DAMPING``)."""
    src_p = Path(src).resolve()
    out = {}
    for kind in ("static", "free", "installed"):
        root = ET.parse(src_p).getroot()
        comp = root.find("compiler")
        for key in ("meshdir", "texturedir"):
            if comp.get(key) is not None or key == "meshdir":
                comp.set(key, str((src_p.parent / comp.get(key, "")).resolve()))
        wb = root.find("worldbody")
        sb = wb.find("body")
        mb = sb.find("body")
        eq = root.find("equality")
        if kind == "static":
            sb.remove(mb)
            if eq is not None:
                root.remove(eq)
        elif kind == "free":
            wb.remove(sb)
            if eq is not None:
                root.remove(eq)
            for j in mb.findall("joint"):
                mb.remove(j)
            mb.set("pos", "0 0 0")
            mb.set("quat", "1 0 0 0")
            mb.insert(0, ET.Element("freejoint", {"name": f"{mb.get('name')}_free"}))
            for g in mb.findall("geom"):
                if g.get("contype") not in (None, "0"):          # the collision pieces collide with everything
                    g.set("contype", "1")
                    g.set("conaffinity", "1")
            wb.append(mb)
        else:
            for j in mb.findall("joint"):
                if j.get("type") == "slide":
                    j.set("range", f"{_floats(j.get('range'), '0 0')[0]:.9g} {z_top:.9g}")
                    if slide is not None:
                        j.set("armature", "0")
                        j.set("damping", f"{SLIDE_DAMPING:g}")
                        j.set("solimplimit", slide[0])
                        j.set("solreflimit", slide[1])
        dst = _CACHE / "threads" / src_p.parent.name / f"{src_p.stem}.{kind}.xml"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        ET.ElementTree(root).write(tmp)
        os.replace(tmp, dst)
        out[kind] = str(dst)
    return out


@dataclass(frozen=True)
class PairCopy:
    """One copy of an installed pair, for ``add_part``: the pair's manifest entry with one of its derived files."""

    pair: cb.Installed
    path: str

    def file(self, role: str | None = None) -> Path:
        return Path(self.path)

    @property
    def entry(self) -> dict:
        return self.pair.entry

    @property
    def joints(self) -> dict[str, str]:
        return self.pair.joints

    @property
    def thread(self) -> dict:
        return self.pair.thread

    @property
    def dof_forces(self) -> dict[str, float]:
        return {}


@functools.lru_cache(maxsize=None)
def flat_knob_file(src: str) -> str:
    """A flat-knob dial file with the wing bar's collision rebuilt from the knob's visual mesh, written to the base's
    cache.  The kit's second grip piece is one convex hull of the bar and the disc's top face (z 28.0 mm): a wedge
    20.1 mm wide (half) at z 30 mm and 6.2 mm at z 50 mm round a bar 5.0 mm thick (half), so pads closing on the bar
    met the wedge's slopes, not the bar's flats.  Here it is two hulls of the visual mesh: the bar above z 30 mm (5.0
    mm at every height) and its root fillet over the disc (z 28.1-30 mm)."""
    import trimesh

    src_p = Path(src).resolve()
    root = ET.parse(src_p).getroot()
    comp = root.find("compiler")
    meshdir = (src_p.parent / comp.get("meshdir", "")).resolve()
    comp.set("meshdir", str(meshdir))
    asset = root.find("asset")
    files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
    knob = next(b for b in root.iter("body") if b.get("name") == "knob")
    vis = next(g for g in knob.findall("geom") if g.get("contype") == "0" and "knob" in (g.get("mesh") or ""))
    V = np.asarray(trimesh.load(meshdir / files[vis.get("mesh")], force="mesh").vertices)
    bar = next(g for g in knob.findall("geom") if g.get("name") == "grip_hull_1")
    out = _CACHE / "threads" / "dial_bar" / src_p.parent.name
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = BAR_SPLIT
    for k, (name, pts) in enumerate((("bar", V[V[:, 2] >= hi]), ("fillet", V[(V[:, 2] >= lo) & (V[:, 2] <= hi)]))):
        f = out / f"{src_p.stem}_{name}.obj"
        tmp = f.with_suffix(f".{os.getpid()}.obj")
        trimesh.convex.convex_hull(pts).export(tmp)
        os.replace(tmp, f)
        ET.SubElement(asset, "mesh", {"name": f"c_knob_{name}", "file": str(f)})
        g = bar if k == 0 else ET.Element("geom", dict(bar.attrib, name="grip_hull_2"))
        g.set("mesh", f"c_knob_{name}")
        if k:
            knob.insert(list(knob).index(bar) + 1, g)
    dst = out / f"{src_p.stem}_bar.xml"
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp)
    os.replace(tmp, dst)
    return str(dst)


@functools.lru_cache(maxsize=None)
def dial_file(src: str) -> str:
    """The dial's file with each of its top-level bodies under a fixed root of its own (``fixture_root_<k>``, at the
    file's origin), written to the base's cache; the task places the dial per episode by these roots.  Under one root
    for all (the base's ``rooted_file``) Genesis drops the collision pairs of links that share a root and touch in
    the file's pose (its self-collision check at qpos 0): the hub's with four of the six brake pads (the standard
    dial's brake then slipped at 0.4 N m, the kit's 1.04 N m) and six of the gate's with the knob (the push-down knob
    turned 5.9 deg unpressed, the kit's 0.95 deg).  With a root per body, as in the kit's file, the pairs are the kit
    file's (measured), and the file's contype/conaffinity masks still hold between its bodies: Genesis applies them
    within an entity only, so the dial stays one entity.

    The push-down knob's flange bridge (the outer ring over the peg's opening at 0 deg, 22 deg of arc) is rebuilt as
    BRIDGE_HALVES hulls of its arc (:func:`_merge_bridge`): the kit's five 4.4 deg pieces left the cover's tooth (four
    5 deg pieces) over their seams once the knob was turned to 180 deg, and there the springs lifted the knob into
    the tooth by 1 mm, the contact pushing sideways (measured: the knob set 3.2 mm down at 180 deg rose to 2.05 mm,
    and two of six expert episodes to 180 deg ended pressed 2.0 mm, under the 2.5 mm the hold-down check needs).

    The push-down knob's rim and notch floor and the gate's tooth are rebuilt as well (:func:`_rebuild_push`).  Let
    go off 0 deg, the knob rests with the springs holding its flange up against the tooth and peg; at times the solver
    then loses the flange's contacts with the plates or the gate for one physics step, and in that step the springs
    lift the knob up to 1 mm into the gate.  Where a seam between two of the knob's pieces lay under a gate piece, the
    sliver of that gate piece over the next knob piece was pushed out sideways, and the knob turned: 0.25-0.87 deg
    with the narrowest such sliver 0.25-0.46 deg wide (9 of 90 runs with it 0.2-0.5 deg), 2.5 deg with it 1.9 deg
    (push-flat-to45 seed 102, past DRIFT_MAX); none of 41 with it under 0.2 deg nor of 11 with it 0.5-1.5 deg, 1 of
    276 with it 1.5 deg or more (418 expert runs with a seam under the gate, measured).  Lifted at rest by 0.5 and
    1 mm as a dropout does (ten lifts in each of 12 expert runs), the knob turned 0.37-0.57 deg (0.5 mm) or 0.9-10.8
    deg (1 mm) in 10 of the 12 before the rebuild, at most 0.0003 deg after.  The kit build cut the rim every 26.3
    deg from the window.
    Cut at RIM_CUTS, no seam lies under the gate at 45, 90 or 135 deg; at 180 deg the peg stands over the notch floor
    (in one piece) and the tooth over the bridge, whose seam is mid-piece of the tooth's TOOTH_PIECES.  The pieces are
    the same annular sectors (radii, heights and arcs from the file's): the window, notch, tooth and peg keep their
    half angles (11.115, 10.925, 10.000, 10.000 deg), and the rim's pieces stay off the plates' bumps (the inner
    chord of a 30 deg piece at 21.72 mm, the bumps to 21.61 mm)."""
    src_p = Path(src).resolve()
    root = ET.parse(src_p).getroot()
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    for key in ("meshdir", "texturedir"):
        if comp.get(key) is not None or key == "meshdir":
            comp.set(key, str((src_p.parent / comp.get(key, "")).resolve()))
    _merge_bridge(root, Path(comp.get("meshdir")), _CACHE / "threads" / "dial_bridge" / src_p.parent.name, src_p.stem)
    _rebuild_push(root, Path(comp.get("meshdir")), _CACHE / "threads" / "dial_push" / src_p.parent.name, src_p.stem)
    wb = root.find("worldbody")
    for k, b in enumerate(wb.findall("body")):
        i = list(wb).index(b)
        wb.remove(b)
        wrap = ET.Element("body", {"name": f"fixture_root_{k}", "pos": "0 0 0"})
        wrap.append(b)
        wb.insert(i, wrap)
    dst = _CACHE / "threads" / "dial_files" / src_p.parent.name / f"{src_p.stem}.xml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp)
    os.replace(tmp, dst)
    return str(dst)


def _merge_bridge(root, meshdir: Path, out: Path, stem: str) -> None:
    """Replace the knob's ``flange_bridge_*`` collision pieces (if any) by BRIDGE_HALVES convex hulls of the same
    annular sector (their radii, heights and arc), the meshes written to ``out`` (dial_file's docstring)."""
    import trimesh

    knob = next((b for b in root.iter("body") if b.get("name") == "knob"), None)
    pieces = [] if knob is None else [g for g in knob.findall("geom")
                                      if (g.get("name") or "").startswith("flange_bridge")]
    if not pieces:
        return
    asset = root.find("asset")
    files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
    V = np.concatenate([np.asarray(trimesh.load(meshdir / files[g.get("mesh")], force="mesh").vertices)
                        for g in pieces])
    ang, rad = np.arctan2(V[:, 1], V[:, 0]), np.hypot(V[:, 0], V[:, 1])
    edges = np.linspace(ang.min(), ang.max(), BRIDGE_HALVES + 1)
    out.mkdir(parents=True, exist_ok=True)
    at = list(knob).index(pieces[0])
    for g in pieces:
        knob.remove(g)
    for k in range(BRIDGE_HALVES):
        a = np.linspace(edges[k], edges[k + 1], max(2, int(np.ceil((edges[k + 1] - edges[k]) / BRIDGE_ARC_STEP)) + 1))
        pts = np.array([(r * math.cos(t), r * math.sin(t), z) for r in (rad.min(), rad.max()) for t in a
                        for z in (V[:, 2].min(), V[:, 2].max())])
        f = out / f"{stem}_bridge_{k}.obj"
        tmp = f.with_suffix(f".{os.getpid()}.obj")
        trimesh.convex.convex_hull(pts).export(tmp)
        os.replace(tmp, f)
        ET.SubElement(asset, "mesh", {"name": f"c_flange_bridge_half_{k}", "file": str(f)})
        knob.insert(at + k, ET.Element("geom", dict(pieces[0].attrib, name=f"flange_bridge_half_{k}",
                                                    mesh=f"c_flange_bridge_half_{k}")))


def _rebuild_push(root, meshdir: Path, out: Path, stem: str) -> None:
    """Rebuild the push-down knob's rim pieces cut at RIM_CUTS, its notch floor in one piece and the gate's tooth in
    TOOTH_PIECES (if the file has them: dial_file's docstring), each the convex hull of its annular sector's arcs
    (the radii, heights and arc ends of the pieces it replaces), the meshes written to ``out``."""
    import trimesh

    bodies = {b.get("name"): b for b in root.iter("body")}
    if "gate" not in bodies or "knob" not in bodies:
        return
    asset = root.find("asset")
    files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
    out.mkdir(parents=True, exist_ok=True)

    def sector(gs_, centre):
        """(r_in, r_out, a0, a1, z0, z1) of the pieces' vertices, the angles about ``centre`` (rad)."""
        V = np.concatenate([np.asarray(trimesh.load(meshdir / files[g.get("mesh")], force="mesh").vertices)
                            for g in gs_])
        a = np.remainder(np.arctan2(V[:, 1], V[:, 0]) - centre + math.pi, 2 * math.pi) - math.pi
        r = np.hypot(V[:, 0], V[:, 1])
        return r.min(), r.max(), a.min() + centre, a.max() + centre, V[:, 2].min(), V[:, 2].max()

    def rebuild(body, prefix, centre, cuts, step):
        """Replace ``body``'s geoms named ``prefix``* by hulls of their sector cut at ``cuts`` (rad; None: the tooth,
        in TOOTH_PIECES equal pieces over its +-10 deg)."""
        gs_ = [g for g in body.findall("geom") if (g.get("name") or "").startswith(prefix)]
        r0, r1, a0, a1, z0, z1 = sector(gs_, centre)
        edges = [a0, *cuts, a1] if cuts is not None else \
            [centre + math.radians((2 * k - TOOTH_PIECES) * 10.0 / TOOTH_PIECES) for k in range(TOOTH_PIECES + 1)]
        at = list(body).index(gs_[0])
        for g in gs_:
            body.remove(g)
        for k, (b0, b1) in enumerate(zip(edges[:-1], edges[1:])):
            t = np.linspace(b0, b1, max(2, int(math.ceil((b1 - b0) / step - 1e-9)) + 1))
            pts = np.array([(r * math.cos(x), r * math.sin(x), z) for r in (r0, r1) for x in t for z in (z0, z1)])
            name = f"{prefix}geo{k}"
            f = out / f"{stem}_{name}.obj"
            tmp = f.with_suffix(f".{os.getpid()}.obj")
            trimesh.convex.convex_hull(pts).export(tmp)
            os.replace(tmp, f)
            ET.SubElement(asset, "mesh", {"name": f"c_{name}", "file": str(f)})
            body.insert(at + k, ET.Element("geom", dict(gs_[0].attrib, name=name, mesh=f"c_{name}")))

    knob, gate = bodies["knob"], bodies["gate"]
    for prefix, centre, lo, hi in (("flange_rim_0", 90.095, 0.0, 180.0), ("flange_rim_1", 269.905, 180.0, 360.0)):
        rebuild(knob, prefix, math.radians(centre), [math.radians(c) for c in RIM_CUTS if lo < c < hi], RIM_ARC_STEP)
    rebuild(knob, "flange_notch", math.pi, [], NOTCH_ARC_STEP)
    rebuild(gate, "gate_tooth_", math.pi, None, TOOTH_ARC_STEP)


@dataclass(frozen=True)
class PairGeometry:
    """What the thread start and the grasp need from the installed file: the moving body's seated pose in the static
    body's frame, the thread axis point in the moving body's frame, its mass, its collision vertices (its frame) and
    the static body's highest collision point (its frame)."""

    role: str
    seat_pos: tuple[float, float, float]
    seat_quat: tuple[float, float, float, float]
    axis_point: tuple[float, float, float]
    mass: float
    verts: np.ndarray
    static_top: float

    @classmethod
    @functools.lru_cache(maxsize=None)
    def of(cls, src: str) -> PairGeometry:
        import trimesh

        src_p = Path(src).resolve()
        root = ET.parse(src_p).getroot()
        meshdir = src_p.parent / root.find("compiler").get("meshdir", "")
        meshes = {m.get("name"): m.get("file") for m in root.find("asset").findall("mesh")}
        sb = root.find("worldbody").find("body")
        mb = sb.find("body")
        slide = next(j for j in mb.findall("joint") if j.get("type") == "slide")

        def pieces(body) -> np.ndarray:
            out = []
            for g in body.findall("geom"):
                if g.get("contype") == "0" or g.get("mesh") is None:
                    continue
                tm = trimesh.load(meshdir / meshes[g.get("mesh")], force="mesh")
                R = qmat(_floats(g.get("quat"), "1 0 0 0"))
                out.append(np.asarray(tm.vertices) @ R.T + np.array(_floats(g.get("pos"), "0 0 0")))
            return np.concatenate(out)

        return cls(role=mb.get("name"), seat_pos=tuple(_floats(mb.get("pos"), "0 0 0")),
                   seat_quat=tuple(_floats(mb.get("quat"), "1 0 0 0")),
                   axis_point=tuple(_floats(slide.get("pos"), "0 0 0")), mass=float(mb.find("inertial").get("mass")),
                   verts=pieces(mb), static_top=float(pieces(sb)[:, 2].max()))


class ThreadStart:
    """The thread start of one task (module docstring): reads the part after every physics step (``st``), switches
    the free part onto the installed joint (``engage``) or back (``release``), and applies the holding probe's torque
    (``probe_tau``) to the installed part."""

    def __init__(self, env: ContactBenchEnv, static: Part, free: Part, pair: Part, hook: cb.ThreadFriction,
                 geo: PairGeometry):
        self.env, self.static, self.free, self.pair, self.hook, self.geo = env, static, free, pair, hook, geo
        th = pair.v.thread
        self.L = float(th["L_m_per_rad"])
        self.lead = 2 * math.pi * self.L
        self.z_dis = float(th["disengage_rise_mm"]) * MM
        self.z_top = self.z_dis + START_BAND
        self.r_tol = float(th["radial_clearance_mm"]) * MM
        self.weight = geo.mass * G
        ent = pair.entity
        self.jz = ent.get_joint(pair.v.joints["slide"]).dofs_idx_local[0]
        self.jq = ent.get_joint(pair.v.joints["hinge"]).dofs_idx_local[0]
        self.link = ent.get_link(geo.role)
        B = self.B = env._B
        self.batched = env.n_envs > 1
        self.seat_p, self.seat_R = np.array(geo.seat_pos), qmat(geo.seat_quat)
        self.a = np.array(geo.axis_point)
        self.S_pos, self.S_quat = np.zeros((B, 3)), np.tile([1.0, 0.0, 0.0, 0.0], (B, 1))
        self.pW, self.RW = np.zeros((B, 3)), np.tile(np.eye(3), (B, 1, 1))
        self.axis_p, self.axis_d = np.zeros((B, 3)), np.tile([0.0, 0.0, 1.0], (B, 1))
        self.engaged = np.zeros(B, bool)
        self.z_capture, self.q_capture = np.full(B, self.z_top), np.zeros(B)
        self.captures, self.releases = np.zeros(B, int), np.zeros(B, int)
        self.jump_mm, self.jump_deg = np.zeros(B), np.zeros(B)
        self.probe_tau = np.zeros(B)
        self._tau_on = False
        self.st: dict[str, np.ndarray] = {}

    # ── Genesis I/O ──
    def _ei(self, idx: np.ndarray):
        return torch.as_tensor(idx, dtype=torch.long, device=self.env.device) if self.batched else None

    def _t(self, x) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(x, float), dtype=torch.float32, device=self.env.device)
        return t if self.batched else t[0]

    def set_pose(self, ent, pos, quat, idx: np.ndarray) -> None:
        ent.set_pos(self._t(pos), envs_idx=self._ei(idx), zero_velocity=True)
        ent.set_quat(self._t(quat), envs_idx=self._ei(idx), zero_velocity=True)

    def set_q(self, q, idx: np.ndarray, qd=None) -> None:
        """The installed joint on the helix: hinge q, slide L q (and speeds)."""
        q = np.asarray(q, float).reshape(-1)
        qd = np.zeros_like(q) if qd is None else np.asarray(qd, float).reshape(-1)
        ent = self.pair.entity
        ent.set_dofs_position(self._t(np.stack([self.L * q, q], -1)), [self.jz, self.jq], envs_idx=self._ei(idx),
                              zero_velocity=True)
        ent.set_dofs_velocity(self._t(np.stack([self.L * qd, qd], -1)), [self.jz, self.jq], envs_idx=self._ei(idx))

    # ── frames ──
    def set_fixture(self, idx: np.ndarray, pos, quat) -> None:
        """The static part's pose (its body frame) for the envs ``idx``."""
        pos, quat = np.asarray(pos, float).reshape(-1, 3), np.asarray(quat, float).reshape(-1, 4)
        RS = qmat(quat)
        self.S_pos[idx], self.S_quat[idx] = pos, quat
        self.pW[idx] = pos + RS @ self.seat_p
        self.RW[idx] = RS @ self.seat_R
        self.axis_p[idx] = self.pW[idx] + self.RW[idx] @ self.a
        self.axis_d[idx] = self.RW[idx][:, :, 2]

    def relative(self, pos, quat) -> dict[str, np.ndarray]:
        """A pose of the moving part in its seated frame: rise ``z`` along the thread axis, axis offset ``radial``
        (and ``offset``, the world vector), ``tilt`` and ``yaw`` (twist about the axis), ``R`` (the rotation)."""
        RWt = np.swapaxes(self.RW, -1, -2)
        R = RWt @ qmat(quat)
        d = R @ self.a + (RWt @ (np.asarray(pos, float) - self.pW)[..., None])[..., 0] - self.a
        tilt, yaw = tilt_yaw(R)
        off = d.copy()
        off[:, 2] = 0.0
        return {"z": d[:, 2], "radial": np.hypot(d[:, 0], d[:, 1]), "offset": (self.RW @ off[..., None])[..., 0],
                "tilt": tilt, "yaw": yaw, "R": R}

    def installed_pose(self, z, q) -> tuple[np.ndarray, np.ndarray]:
        """World pose of the moving part on the installed joint at slide z, hinge q."""
        Rq = rz(q)
        p = self.a + np.stack([np.zeros_like(z), np.zeros_like(z), z], -1) - (Rq @ self.a)
        return self.pW + (self.RW @ p[..., None])[..., 0], mat_q(self.RW @ Rq)

    # ── every physics step ──
    def read(self) -> None:
        """The part's state after a physics step, whichever copy is in use (``st``)."""
        B, eng = self.B, self.engaged
        fe, pe = self.free.entity, self.pair.entity
        fp, fq = to_np(fe.get_pos()).reshape(B, 3), to_np(fe.get_quat()).reshape(B, 4)
        zq = to_np(pe.get_dofs_position([self.jz, self.jq])).reshape(B, 2)
        qd = to_np(pe.get_dofs_velocity([self.jq])).reshape(B)
        rel = self.relative(fp, fq)
        w = (to_np(fe.get_ang()).reshape(B, 3) * self.axis_d).sum(-1) if not eng.all() else np.zeros(B)
        st = {"free_pos": fp, "free_quat": fq, "rel": rel, "free_omega": w, "pair_z": zq[:, 0], "pair_q": zq[:, 1],
              "pair_qd": qd}
        if eng.any():
            lp, lq = to_np(self.link.get_pos()).reshape(B, 3), to_np(self.link.get_quat()).reshape(B, 4)
        else:
            lp, lq = fp, fq
        e2 = eng[:, None]
        st.update(link_pos=lp, link_quat=lq, part_pos=np.where(e2, lp, fp), part_quat=np.where(e2, lq, fq),
                  lift=np.where(eng, zq[:, 0], rel["z"]), yaw=np.where(eng, zq[:, 1], rel["yaw"]),
                  omega=np.where(eng, qd, w), radial=np.where(eng, 0.0, rel["radial"]),
                  tilt=np.where(eng, 0.0, rel["tilt"]), offset=np.where(e2, 0.0, rel["offset"]),
                  turns=np.where(eng, zq[:, 1], rel["z"] / self.L) / (2 * math.pi))
        self.st = st

    def capture_conditions(self) -> dict[str, np.ndarray]:
        """(B,) the conditions for switching the free part onto the thread (module docstring) from ``st``."""
        st, r = self.st, self.st["rel"]
        k = np.round((r["z"] / self.L - r["yaw"]) / (2 * math.pi))
        q_star = r["yaw"] + 2 * math.pi * k
        e = r["z"] - self.L * q_star                  # > 0: the helix is below the part (it drops onto it)
        coaxial = (r["radial"] <= self.r_tol) & (r["tilt"] <= TILT_TOL) & (r["z"] >= self.z_dis - DROP_TOL) \
            & (r["z"] <= self.z_top)
        turning = st["free_omega"] <= -OMEGA_ENGAGE
        helix = (e <= DROP_TOL) & (e >= -RISE_TOL) & (np.hypot(r["radial"], e) <= JUMP_MAX) \
            & (self.L * q_star <= self.z_top) & (q_star >= 0)
        geo_ok = ~self.engaged & coaxial & turning & helix
        sits = self.sit_force() >= SIT_FRAC * self.weight if geo_ok.any() else np.zeros(self.B, bool)
        return {"coaxial": coaxial, "turning": turning, "helix": helix, "sits": sits, "all": geo_ok & sits,
                "q_star": q_star, "e": e}

    def sit_force(self) -> np.ndarray:
        """(B,) the static copy's force on the free part along the thread axis (N)."""
        c = self.free.entity.get_contacts(with_entity=self.static.entity)
        out = np.zeros(self.B)
        if not c or c["force_a"].numel() == 0:
            return out
        fe = self.free.entity
        ga = to_np(c["geom_a"])
        on_a = (ga >= fe.geom_start) & (ga < fe.geom_end)
        f = np.where(on_a[..., None], to_np(c["force_a"]), to_np(c["force_b"])).reshape(self.B, -1, 3)
        if "valid_mask" in c:
            f = f * to_np(c["valid_mask"]).reshape(self.B, -1, 1)
        return (f.sum(1) * self.axis_d).sum(-1)

    def pre_step(self) -> None:
        if self._tau_on or self.probe_tau.any():
            tau = self.probe_tau * self.engaged
            self.pair.entity.control_dofs_force(self._t(tau.reshape(-1, 1)), [self.jq])
            self._tau_on = bool(tau.any())

    def post_step(self) -> None:
        self.read()
        if not self.engaged.all():
            c = self.capture_conditions()
            if c["all"].any():
                self.engage(c["all"], c["q_star"])
                self.read()
        if self.engaged.any():
            st = self.st
            off = self.engaged & (st["pair_z"] >= np.minimum(self.z_capture + self.L * RELEASE_HYST,
                                                               self.z_top - 1e-5))
            if off.any():
                self.release(off)
                self.read()

    # ── the switches ──
    def engage(self, mask: np.ndarray, q_star: np.ndarray) -> None:
        """Switch the free part onto the installed joint where ``mask`` holds (module docstring)."""
        idx = np.flatnonzero(mask)
        st, r = self.st, self.st["rel"]
        n = len(idx)
        self.set_pose(self.pair.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_q(q_star[idx], idx, st["free_omega"][idx])
        park = np.tile(PARK_STATIC, (n, 1))
        self.set_pose(self.static.entity, park, self.S_quat[idx], idx)
        self.set_pose(self.free.entity, st["free_pos"][idx] - self.S_pos[idx] + park, st["free_quat"][idx], idx)
        self.hook.reset(envs_idx=idx if self.batched else None)
        e = r["z"][idx] - self.L * q_star[idx]
        self.jump_mm[idx] = np.hypot(r["radial"][idx], e) / MM
        self.jump_deg[idx] = rot_angle(np.swapaxes(rz(q_star[idx]), -1, -2) @ r["R"][idx]) / DEG
        self.engaged[idx] = True
        self.z_capture[idx] = self.L * q_star[idx]
        self.q_capture[idx] = q_star[idx]
        self.captures[idx] += 1

    def release(self, mask: np.ndarray) -> None:
        """The reverse switch where ``mask`` holds: the free part takes the installed part's pose and speed."""
        idx = np.flatnonzero(mask)
        st = self.st
        n = len(idx)
        self.set_pose(self.free.entity, st["link_pos"][idx], st["link_quat"][idx], idx)
        qd, d = st["pair_qd"][idx], self.axis_d[idx]
        v = np.concatenate([d * (self.L * qd)[:, None], d * qd[:, None]], -1)
        self.free.entity.set_dofs_velocity(self._t(v), list(range(6)), envs_idx=self._ei(idx))
        self.set_pose(self.static.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_pose(self.pair.entity, np.tile(PARK_PAIR, (n, 1)), self.S_quat[idx], idx)
        self.set_q(np.zeros(n), idx)
        self.hook.reset(envs_idx=idx if self.batched else None)
        self.engaged[idx] = False
        self.z_capture[idx] = self.z_top
        self.releases[idx] += 1

    # ── per episode ──
    def start_on_thread(self, idx: np.ndarray, q0: float, free_pos, free_quat) -> tuple[np.ndarray, np.ndarray]:
        """After ``reset``, for a part that starts on the thread (the nut): the installed pair in the static part's
        place, its joint at hinge ``q0``; the static copy parked with the free copy at ``free_pos, free_quat``
        relative to it (above its thread start).  Returns the part's world pose (positions, rotations)."""
        n = len(idx)
        self.set_pose(self.pair.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_q(np.full(n, q0), idx)
        park = np.tile(PARK_STATIC, (n, 1))
        self.set_pose(self.static.entity, park, self.S_quat[idx], idx)
        self.set_pose(self.free.entity, np.asarray(free_pos, float) - self.S_pos[idx] + park, free_quat, idx)
        self.engaged[idx] = True
        self.z_capture[idx], self.q_capture[idx] = self.z_dis, self.z_dis / self.L
        p, q = self.installed_pose(np.full(self.B, self.L * q0), np.full(self.B, q0))
        return p[idx], qmat(q[idx])

    def reset(self, idx: np.ndarray, pos, quat) -> None:
        """Start an episode with the part free: the static copy at (pos, quat), the installed pair parked, seated."""
        self.set_fixture(idx, pos, quat)
        self.engaged[idx] = False
        self.z_capture[idx], self.q_capture[idx] = self.z_top, 0.0
        self.captures[idx], self.releases[idx] = 0, 0
        self.jump_mm[idx], self.jump_deg[idx] = 0.0, 0.0
        self.probe_tau[idx] = 0.0
        self.set_pose(self.pair.entity, np.tile(PARK_PAIR, (len(idx), 1)), self.S_quat[idx], idx)
        self.set_pose(self.static.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_q(np.zeros(len(idx)), idx)


class _StartPose:
    """Physics-step hook that finishes a reset with the hand placed by IK: the robot's reset puts the arm at its home
    pose, so the first physics step of the episode puts the arm and the fingers where the task placed them and sets
    the fingers' targets (inside a held part, or open around a knob)."""

    def __init__(self, env: HandStart):
        self.env = env
        self.pending: np.ndarray | None = None

    def pre_step(self) -> None:
        if self.pending is None:
            return
        e, idx = self.env, self.pending
        self.pending = None
        arm, hand = e.robot.arm_ent, e.robot.hand_ent
        ad, fd = list(range(arm.n_dofs)), list(range(hand.n_dofs))[-2:]
        qa, qf, qt = e._tensor(e._start_arm[idx]), e._tensor(e._start_fingers[idx]), e._tensor(e._start_targets[idx])
        arm.set_dofs_position(qa, ad, envs_idx=e._ei(idx), zero_velocity=True)
        arm.control_dofs_position(qa, ad, envs_idx=e._ei(idx))
        hand.set_dofs_position(qf, fd, envs_idx=e._ei(idx), zero_velocity=True)
        hand.control_dofs_position(qt, fd, envs_idx=e._ei(idx))

    def post_step(self) -> None:
        pass


class HandStart(ContactBenchEnv):
    """A task whose episode starts with the hand placed by IK, pointing down (a part held in the pinch, or the open
    hand around a knob): the gripper's geometry in the wrist frame, the arm's start pose and the hook that puts the
    arm and the fingers there."""

    def _hand_start_build(self) -> None:
        """In ``_after_build``: the start hook first, the pads' link indices, the gripper's geometry, the start
        buffers."""
        self._start_hook = _StartPose(self)
        self._hooks[:0] = [self._start_hook]
        hand = self.robot.hand_ent
        self._pad_ix = [[l.name for l in hand.links].index(n) for n in self.robot.gripper.tactile_links]
        self._calibrate_hand()
        n = self.robot.arm_ent.n_dofs
        self._start_arm, self._start_fingers, self._start_targets = (np.zeros((self._B, k)) for k in (n, 2, 2))

    def _ei(self, idx: np.ndarray):
        return torch.as_tensor(idx, dtype=torch.long, device=self.device) if self.n_envs > 1 else None

    def _tensor(self, x) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(x, float), dtype=torch.float32, device=self.device)
        return t if self.n_envs > 1 else t[0]

    def _calibrate_hand(self) -> None:
        """The gripper's geometry in the wrist frame (as Pilot.calibrate, from the collision vertices, so at any
        pose): the grasp point between the pad centres, the approach and closing axes, the pad thickness ``pad_t``
        and the finger drive -> pad gap relation (gap = 2 q + q_c - pad_t), the fingertips' reach past the grasp
        point."""
        link = self.robot.arm_ctrl._link
        p = to_np(link.get_pos()).reshape(-1, 3)[0]
        R = qmat(to_np(link.get_quat()).reshape(-1, 4)[0])
        hand = self.robot.hand_ent

        def verts(lk) -> np.ndarray:
            vs = [to_np(g.get_verts()).reshape(-1, 3) for g in lk.geoms]
            return np.concatenate(vs) if vs else np.zeros((0, 3))

        pads = [verts(hand.get_link(n)) for n in self.robot.gripper.tactile_links]
        left, right = (0.5 * (v.min(0) + v.max(0)) for v in pads)
        gp = 0.5 * (left + right)
        a_w = R.T @ (gp - p)
        a_w /= np.linalg.norm(a_w)
        c_w = R.T @ (right - left)
        c_w -= a_w * (c_w @ a_w)
        c_w /= np.linalg.norm(c_w)
        self._grasp_w, self._approach_w, self._closing_w = R.T @ (gp - p), a_w, c_w
        c, a = R @ c_w, R @ a_w
        self.pad_t = float(min(np.ptp(v @ c) for v in pads))
        faces = [float((v @ c).max()) for v in pads[:1]] + [float((v @ c).min()) for v in pads[1:]]
        q_now = np.abs(to_np(hand.get_dofs_position()).reshape(-1)[-2:]).mean()
        self._q_c = float(faces[1] - faces[0] + self.pad_t - 2 * q_now)
        self.tip_reach = max(float(((verts(lk) - gp) @ a).max(initial=0.0)) for lk in hand.links)

    def _arm_ik(self, i: int, gp: np.ndarray, psi: float, q0: np.ndarray, lean: float = 0.0) -> np.ndarray:
        """The arm's joints (IK from ``q0``) for the grasp point at ``gp``, pointing down, the closing axis at yaw
        ``psi``, tilted ``lean`` about the axis across the closing axis (the fingertips toward -closing, as the thread
        expert's ``Screwing.quat``)."""
        arm, link = self.robot.arm_ent, self.robot.arm_ctrl._link
        Rw = np.stack([self._approach_w, self._closing_w, np.cross(self._approach_w, self._closing_w)], axis=1)
        down, c = np.array([0.0, 0.0, -1.0]), np.array([math.cos(psi), math.sin(psi), 0.0])
        approach, c = down * math.cos(lean) - c * math.sin(lean), c * math.cos(lean) + down * math.sin(lean)
        R_wrist = np.stack([approach, c, np.cross(approach, c)], axis=1) @ Rw.T
        rows = (lambda x: x[None]) if self.n_envs > 1 else (lambda x: x)
        q = arm.inverse_kinematics(
            link=link, pos=torch.as_tensor(rows(gp - R_wrist @ self._grasp_w), dtype=torch.float32),
            quat=torch.as_tensor(rows(mat_q(R_wrist)), dtype=torch.float32),
            init_qpos=torch.as_tensor(rows(q0), dtype=torch.float32), max_samples=1, max_solver_iters=60,
            envs_idx=[i] if self.n_envs > 1 else None)
        return to_np(q).reshape(-1)[:arm.n_dofs]

    def _start_pose(self, i: int, gp: np.ndarray, q7: float, swivel: tuple[float, float, float, float],
                    snap=None) -> float:
        """The arm's start for env ``i`` (``_start_arm``): the grasp point at ``gp``, the hand pointing down, joint 7
        at ``q7``, from the IK guess ``swivel`` (joints 1, added to the grasp point's azimuth, 2, 3 and 5); ``snap``
        maps a yaw to the nearest one the grip allows (once joint 7 is placed).  Returns the closing axis's yaw."""
        home = to_np(self.robot.arm_ctrl.home_q).reshape(-1)
        q1 = math.atan2(gp[1], gp[0])
        q = home.copy()
        q[[0, 1, 2, 4, 6]] = q1 + swivel[0], swivel[1], swivel[2], swivel[3], q7
        yaw = q1 - (q7 - home[6])
        for _ in range(2):
            q = self._arm_ik(i, gp, yaw, q)
            yaw += float(q[6]) - q7             # joint 7 rises as the yaw turns clockwise
            q[6] = q7
        if snap is not None:
            y = snap(yaw)
            q[6] += yaw - y                     # the IK's guess for joint 7 at the snapped yaw
            yaw = y
        self._start_arm[i] = self._arm_ik(i, gp, yaw, q)
        return yaw

    def _start_fingers_at(self, i: int, half: float, squeeze: float) -> None:
        """The fingers for env ``i``: the pad faces ``half`` from the grasp point, their targets ``squeeze`` (m of gap)
        inside that."""
        q_f = (2 * half + self.pad_t - self._q_c) / 2
        q_t = max(0.0, q_f - squeeze / 2)
        self._start_fingers[i] = (q_f, -q_f)
        self._start_targets[i] = (q_t, -q_t)

    def pad_centres(self) -> np.ndarray:
        """(B, 3) the grasp point (between the pad centres)."""
        hand = self.robot.hand_ent
        c = [to_np(hand.get_link(n).get_AABB()).reshape(self._B, 2, 3).mean(1)
             for n in self.robot.gripper.tactile_links]
        return 0.5 * (c[0] + c[1])

    def pad_forces(self) -> np.ndarray:
        """(B, 2) the contact force magnitude on each pad (N), and (B,) the largest on any gripper link."""
        fn = np.linalg.norm(to_np(self.robot.hand_ent.get_links_net_contact_force()).reshape(self._B, -1, 3), axis=-1)
        return fn[:, self._pad_ix], fn.max(1)


class ThreadTask(HandStart):
    """A thread task: the static part on the table, the part held in the hand above it, the thread start."""

    SKILLS = THREAD_SKILLS
    HORIZON = 3000               # control steps: 150 s at 20 Hz (ContactBench's time cap, _kit_thread.py)
    BATCH_DOFS_INFO = True       # the thread friction is per env
    GRIP_KP, GRIP_FORCE = 5000.0, 40.0
    YAW_BAND = 0.0               # rad: the static part's yaw on the board (round parts: none)
    FLATS: int = 0               # the part's grip has a flat every 360/FLATS deg (the nut's hexagon); 0 = round
    GRIP_BELOW = 1.0 * MM        # the fingertips this far above the part's lowest point
    PAD_SPAN = 0.066             # m: the UMI pad's length along the approach
    PROBE = True                 # ContactBench's holding probe
    PART = "part"                # the criterion's name for the part
    START_TURNS = 0.0            # the part starts this far onto the thread (0: above the thread start)
    HOLD = (HOLD_WINDOW, HOLD_PAD_N, False)   # held_in_hand_at_start: window (s), pad force (N), peak (else mean)

    def installed_pair(self) -> cb.Installed:
        raise NotImplementedError

    def tip_height(self) -> float:
        """The fingertips' height in the part's frame (m)."""
        return float(self.geo.verts[:, 2].min()) + self.GRIP_BELOW

    # ── the scene ──
    def _build_scene(self) -> None:
        self.pair_v = self.installed_pair()
        src = str(self.pair_v.file())
        self.geo = PairGeometry.of(src)
        files = pair_copies(src, float(self.pair_v.thread["disengage_rise_mm"]) * MM + START_BAND,
                            as_built_slide(self.pair_v.entry))
        x0, y0 = THREAD_XY
        # the same collision pieces in every copy: Genesis merges the pieces of a jointless or free body and
        # re-decomposes them (CoACD) where one is not convex; a jointed body keeps each piece's convex hull
        same = dict(decompose_object_error_threshold=float("inf"))
        self.static = self.add_part(PairCopy(self.pair_v, files["static"]), pos=(x0, y0, 0.0),
                                    batch_fixed_verts=True, **same)
        self.free = self.add_part(PairCopy(self.pair_v, files["free"]), pos=(x0, y0, 0.3), fixed=False, **same)
        self.pair = self.add_part(PairCopy(self.pair_v, files["installed"]), pos=PARK_PAIR, batch_fixed_verts=True)

    def _after_build(self) -> None:
        super()._after_build()
        self.hook = cb.ThreadFriction(self.scene, self.pair.entity, self.pair.v)
        self.pair.hooks.append(self.hook)
        self.start = ThreadStart(self, self.static, self.free, self.pair, self.hook, self.geo)
        # the thread start after the friction's post-step (it resets the friction's state)
        self._hooks += [self.hook, self.start]
        self._hand_start_build()
        self._reset_tracking(np.arange(self._B))

    # ── reset ──
    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        idx = np.arange(self._B) if envs_idx is None else np.asarray(torch.as_tensor(envs_idx).cpu()).reshape(-1)
        n = len(idx)
        x0, y0 = THREAD_XY
        xy = np.stack([x0 + r.uniform(-XY_BAND, XY_BAND, n), y0 + r.uniform(-XY_BAND, XY_BAND, n)], axis=1)
        yaw = r.uniform(-self.YAW_BAND, self.YAW_BAND, n) if self.YAW_BAND else np.zeros(n)
        S_pos = np.c_[xy, np.full(n, TABLE_Z - self.static.z_lo)]
        S_quat = np.array([yaw_quat(float(y)) for y in yaw])
        S = self.start
        S.reset(idx, S_pos, S_quat)
        # the part above the thread start: coaxial within START_OFFSET, its lowest point START_ABOVE above the static
        # part's top, at a random thread phase
        lift = self.geo.static_top - (self.geo.seat_pos[2] + float(self.geo.verts[:, 2].min())) + START_ABOVE
        phase = r.uniform(-math.pi, math.pi, n)
        ang, rad = r.uniform(-math.pi, math.pi, n), START_OFFSET * np.sqrt(r.uniform(0.0, 1.0, n))
        off = np.c_[rad * np.cos(ang), rad * np.sin(ang), np.full(n, lift)]
        Rp = S.RW[idx] @ rz(phase)
        ppos = S.pW[idx] + (S.RW[idx] @ (S.a + off)[..., None])[..., 0] - (Rp @ S.a[:, None])[..., 0]
        if self.START_TURNS:
            ppos, Rp = S.start_on_thread(idx, (S.z_dis - self.START_TURNS * S.lead) / S.L, ppos, mat_q(Rp))
        else:
            S.set_pose(self.free.entity, ppos, mat_q(Rp), idx)
        self._place_hand(idx, ppos, Rp)
        self._reset_tracking(idx)

    def _closing_yaw(self, part_R: np.ndarray, ideal: float, below: bool = False) -> float:
        """World yaw of the closing axis nearest ``ideal`` (``below``: at or clockwise of it) that suits the part's
        grip (across two flats)."""
        if not self.FLATS:
            return ideal
        step = 2 * math.pi / self.FLATS
        base = math.atan2(part_R[1, 0], part_R[0, 0]) + self.flat_normal_yaw()
        k = (ideal - base) / step
        return base + step * (math.floor(k + 1e-9) if below else round(k))

    def flat_normal_yaw(self) -> float:
        """Yaw of a flat's normal in the part's frame (rad), for parts with flats."""
        return 0.0

    def grip_half_width(self, closing_local: np.ndarray) -> float:
        """Half the part's width along a direction of its frame, over the pads' span from the fingertips up."""
        v = self.geo.verts
        z0 = self.tip_height()
        band = v[(v[:, 2] >= z0) & (v[:, 2] <= z0 + self.PAD_SPAN)]
        return float(np.abs(band[:, :2] @ closing_local[:2]).max())

    def _place_hand(self, idx: np.ndarray, ppos: np.ndarray, pR: np.ndarray) -> None:
        """The arm and the fingers for the part held at reset: the fingertips at the tip height, joint 7 at Q7_START
        (a part with flats: across the flats at or clockwise of that yaw), the pads on the part."""
        h = self.tip_height() + self.tip_reach
        for k, i in enumerate(idx):
            R, p = pR[k], ppos[k]
            gp = p + R @ (self.start.a + np.array([0.0, 0.0, h]))
            psi = self._start_pose(int(i), gp, Q7_START, SWIVEL,
                                   snap=lambda y, R=R: self._closing_yaw(R, y, below=True))
            closing = np.array([math.cos(psi), math.sin(psi), 0.0])
            self._start_fingers_at(int(i), self.grip_half_width(R.T @ closing) + PAD_CLEAR, SQUEEZE)
        self._start_hook.pending = idx

    # ── episode state ──
    def _reset_tracking(self, idx: np.ndarray) -> None:
        if not hasattr(self, "_t_ep"):
            B = self._B
            z = lambda *s, dtype=float: np.zeros((B, *s), dtype=dtype)  # noqa: E731
            self._t_ep, self._hold_sum, self._hold_n, self._start_lift, self._min_lift = z(), z(2), z(), z(), z()
            self._hold_max = z(2)
            self._grasp_sum, self._grasp_n, self._touch_z, self._touch_lift, self._touch_yaw = z(2), z(), z(), z(), z()
            self._still_t, self._last_gp, self._released = z(), z(3), z(dtype=bool)
            self._probe_ph, self._probe_t, self._probe_lo, self._probe_hi = z(dtype=int), z(), z(), z()
            self._probe_ok = z(dtype=bool)
        for a in (self._t_ep, self._hold_sum, self._hold_n, self._hold_max, self._grasp_sum, self._grasp_n,
                  self._still_t, self._probe_t, self._probe_lo, self._probe_hi, self._touch_lift, self._touch_yaw):
            a[idx] = 0.0
        self._start_lift[idx] = np.nan
        self._min_lift[idx] = np.inf
        self._touch_z[idx] = np.inf
        self._last_gp[idx] = np.nan
        self._released[idx] = False
        self._probe_ph[idx] = 0
        self._probe_ok[idx] = False

    def seated(self) -> np.ndarray:
        return self.start.engaged & (self.start.st["pair_z"] <= self.hook.z_seat)

    def preload(self) -> np.ndarray:
        """(B,) the thread's preload (N): the axial load the seat carries, remembered after tightening."""
        h = self.hook
        return np.maximum(h.F_mem, np.where(h.seated, h.axial_load, 0.0)) * self.start.engaged

    def _track(self) -> None:
        dt, st = self.SIM_DT, self.start.st
        self._t_ep += dt
        pads, most = self.pad_forces()
        touch = most > CONTACT_CLEAR
        gp = self.pad_centres()
        lift = st["lift"]
        early = self._t_ep <= self.HOLD[0]
        self._start_lift = np.where(np.isnan(self._start_lift), lift, self._start_lift)
        self._min_lift = np.where(early, np.minimum(self._min_lift, lift), self._min_lift)
        self._hold_sum += pads * early[:, None]
        self._hold_n += early
        self._hold_max = np.where(early[:, None], np.maximum(self._hold_max, pads), self._hold_max)
        twisting = (np.abs(st["omega"]) >= TURNING) & (pads.min(1) > CONTACT_CLEAR) & ~early
        self._grasp_sum += pads * twisting[:, None]
        self._grasp_n += twisting
        self._touch_z = np.where(touch, gp[:, 2], self._touch_z)
        self._touch_lift = np.where(touch, lift, self._touch_lift)
        self._touch_yaw = np.where(touch, st["yaw"], self._touch_yaw)
        speed = np.where(np.isnan(self._last_gp[:, 0]), 0.0, np.linalg.norm(gp - self._last_gp, axis=-1) / dt)
        self._last_gp = gp
        clear = ~touch & (gp[:, 2] - self._touch_z >= RISE_CLEAR)
        still = clear & (speed < STILL_SPEED)
        self._still_t = np.where(still, self._still_t + dt, 0.0)
        self._released = clear
        if self.PROBE:
            self._probe_step(still, touch)
        self._track_stages()

    def _probe_step(self, still: np.ndarray, touch: np.ndarray) -> None:
        """ContactBench's holding probe (module docstring), run by the task once the robot is clear and still."""
        dt, q = self.SIM_DT, self.start.st["pair_q"]
        ph = self._probe_ph
        ph[touch | (((ph == 1) | (ph == 2)) & ~still)] = 0
        go = (ph == 0) & self.seated() & (self._still_t >= T_STILL)
        ph[go] = 1
        self._probe_t = np.where(go, 0.0, self._probe_t + dt)
        self._probe_ok = np.where(go, True, self._probe_ok)
        lo = np.where(go, q, np.minimum(self._probe_lo, q))
        hi = np.where(go, q, np.maximum(self._probe_hi, q))
        for k in (1, 2):
            end = (ph == k) & (self._probe_t >= k * T_PROBE)
            self._probe_ok &= ~(end & (hi - lo >= STATIONARY))
            ph[end] = k + 1
            lo, hi = np.where(end, q, lo), np.where(end, q, hi)
        self._probe_lo, self._probe_hi = lo, hi
        self.start.probe_tau = np.where(ph == 1, PROBE_TAU, np.where(ph == 2, -PROBE_TAU, 0.0))

    STAGES = ("thread engaged", "seated and tightened", "released and clear", "holds the small torque")

    def _track_stages(self) -> None:
        S = self.start
        tight = self.seated() & (self.preload() >= PRELOAD_MIN)
        for k, m in enumerate((S.engaged, tight, tight & self._released, tight & (self._probe_ph == 3)), 1):
            self.reach_stage(k, torch.as_tensor(m, device=self.device))

    def _criteria(self) -> dict[str, torch.Tensor]:
        S = self.start
        b = lambda m: torch.as_tensor(np.asarray(m, bool), device=self.device)  # noqa: E731
        window, pad_n, peak = self.HOLD
        hold = (self._hold_max if peak else self._hold_sum / np.maximum(self._hold_n, 1)[:, None]).min(1)
        grasp = (self._grasp_sum / np.maximum(self._grasp_n, 1)[:, None]).min(1)
        held = (self._t_ep >= window) & (hold > pad_n) & (self._start_lift - self._min_lift < HOLD_DROP)
        revs = float(self.pair_v.thread.get("label_revs") or 0.0)
        on_thread = (S.q_capture - S.st["pair_q"]) / (2 * math.pi) >= MIN_TURNS_FRAC * revs
        return {
            "held_in_hand_at_start": b(held),
            f"{self.PART}_threaded_{'in' if self.PART == 'bulb' else 'on'}": b(S.engaged & (S.captures >= 1)
                                                                                & on_thread),
            "seated_and_tightened": b(self.seated() & (self.preload() >= PRELOAD_MIN)),
            "stationary_under_small_torque": b((self._probe_ph == 3) & self._probe_ok),
            "real_finger_grasp": b((self._grasp_n > 0) & (grasp > GRASP_PAD_N)),
            "released_and_clear": b(self._released & (self._still_t >= T_STILL)),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        S, st, B = self.start, self.start.st, self._B
        t = lambda x, k: torch.as_tensor(np.asarray(x, float).reshape(B, k), dtype=torch.float32,  # noqa: E731
                                         device=self.device)
        return {
            "fixture_pos": t(S.S_pos, 3), "fixture_quat": t(S.S_quat, 4),
            "thread_axis_point": t(S.axis_p, 3), "thread_axis_dir": t(S.axis_d, 3),
            "part_pos": t(st["part_pos"], 3), "part_quat": t(st["part_quat"], 4),
            "part_lift": t(st["lift"], 1), "part_axis_offset": t(st["offset"], 3),
            "part_tilt": t(st["tilt"], 1), "part_yaw": t(st["yaw"], 1), "part_turn_rate": t(st["omega"], 1),
            "thread_engaged": t(S.engaged, 1), "thread_turns": t(st["turns"], 1),
            "thread_preload": t(self.preload(), 1), "part_seated": t(self.seated(), 1),
            "probe_phase": t(self._probe_ph, 1),
        }


@register_cb_task
class PutBottleCapOntoBottle(ThreadTask):
    """Put bottle cap onto bottle: screw the cap held in the hand onto the bottle and tighten it (module docstring).

    Tokens: ``bottle1`` (default) ``bottle2`` ``bottle3``; ``t2`` (default) ``t2p5`` ``t3`` ``t3p5`` ``t4``.  The pads
    pinch the cap's side, the fingertips 1 mm above the skirt's rim."""

    TASK = "put_bottle_cap_onto_bottle"
    NAME = "Put bottle cap onto bottle"
    WEB_ID, PAPER_ID = "19", "19"
    SUCCESS_CRITERION = ("The bottle cap is tightened and remains stationary when a small force is applied in an "
                         "attempt to rotate the cap. The robot movement stops after terminating the tightening "
                         "motion, moving away from, and breaking contact with the task objects.")
    AXES = (BOTTLES, TURNS)
    PART = "cap"

    def installed_pair(self) -> cb.Installed:
        return cb.installed(self.value("Object geometry"), self.value("Amount of rotation to tighten"))


@register_cb_task
class InstallLightBulb(ThreadTask):
    """Install light bulb: screw the bulb held in the hand into the socket and tighten it (module docstring).

    Tokens: ``bulb1`` (default) ``bulb2`` ``bulb3``; ``d55`` ``d60`` ``d65`` (bulb 1), ``d45`` ``d50`` ``d55``
    (bulb 2), ``d70`` ``d80`` ``d90`` (bulb 3); ``t2`` (default) ``t2p5`` ``t3`` ``t3p5`` ``t4``.  The pads pinch the
    bulb at its widest section (bulbs 1 and 2: the globe's equator; bulb 3: the reflector's rim), the hand pointing
    down, at 80 mm tilted BULB_LEAN.  No pinch fits bulb 3 at 90 mm (BULB_NO_PINCH): it starts on the socket's
    thread, the hand open above it, and is turned by contact.  Its checks have ``turned_by_contact`` in place of
    ``held_in_hand_at_start`` and ``real_finger_grasp``, which need a grasp: the robot's contacts on the bulb sum
    PRESS_N or more on every physics step that turns it the tightening way and counts (at least the turns
    ``bulb_threaded_in`` asks for), and the bulb turns at most STATIONARY in all on the steps where they sum less (the
    holding probe's windows aside).  The other four checks are the other bulbs'."""

    TASK = "install_light_bulb"
    NAME = "Install light bulb"
    WEB_ID, PAPER_ID = "32", "31"
    SUCCESS_CRITERION = ("The light bulb is tightened and remains stationary when a small force is applied in an "
                         "attempt to rotate it. The robot movement stops after terminating the tightening motion, "
                         "moving away from, and breaking contact with the task objects.")
    AXES = (BULBS, BULB_D, TURNS)
    PART = "bulb"

    @classmethod
    def resolve_variant(cls, variant: str = "") -> dict[str, str]:
        given = {t for t in variant.lower().split("-") if t}
        out = parse_variant(cls.AXES, variant, cls.TASK)
        if given & set(BULBS.values) and not given & set(BULB_D.values):
            out["Lightbulb geometry"] = BULB_DEFAULT_D[out["Object geometry"]]
        elif given & set(BULB_D.values) and not given & set(BULBS.values):
            out["Object geometry"] = next(b for b, ds in BULB_DIAMETERS.items() if out["Lightbulb geometry"] in ds)
        return out

    @classmethod
    def valid_combination(cls, chosen: dict[str, str]) -> bool:
        return chosen["Lightbulb geometry"] in BULB_DIAMETERS[chosen["Object geometry"]]

    def installed_pair(self) -> cb.Installed:
        bulb = self.value("Object geometry")
        return cb.installed("lightbulb_slot", self.value("Amount of rotation to tighten"),
                            f"{bulb}-{self.value('Lightbulb geometry')}")

    def tip_height(self) -> float:
        """The pad centres level with the bulb's widest section, or higher if the fingertips would otherwise come
        within 5 mm of the socket's top with the bulb seated."""
        v = self.geo.verts
        z_wide = float(v[np.argmax(np.hypot(v[:, 0], v[:, 1])), 2])
        socket_top = self.geo.static_top - self.geo.seat_pos[2]       # in the bulb's frame, seated
        return max(z_wide - 0.5 * self.PAD_SPAN, socket_top + 0.005)

    @property
    def grip_lean(self) -> float:
        """The start pinch's tilt about the axis across the closing axis (rad, BULB_LEAN); the thread expert keeps
        it."""
        return BULB_LEAN.get(self.value("Lightbulb geometry"), 0.0)

    @property
    def pinch_fits(self) -> bool:
        """Whether a pinch of the UMI fits the bulb (BULB_NO_PINCH)."""
        return self.value("Lightbulb geometry") not in BULB_NO_PINCH

    @property
    def START_TURNS(self) -> float:
        """ThreadTask's start on the thread: a bulb no pinch fits starts NO_PINCH_TURNS onto the socket's thread, the
        others above it."""
        return 0.0 if self.pinch_fits else NO_PINCH_TURNS

    def _place_hand(self, idx: np.ndarray, ppos: np.ndarray, pR: np.ndarray) -> None:
        """ThreadTask's start, the hand tilted ``grip_lean``: the pads on the bulb's extremes along the tilted closing
        axis, the grasp point midway between them.  A bulb no pinch fits starts free on the socket's thread
        (START_TURNS), the open hand pointing down above it, its fingertips NO_PINCH_ABOVE above the bulb's top."""
        lean = self.grip_lean
        if self.pinch_fits and not lean:
            super()._place_hand(idx, ppos, pR)
            return
        v, up = self.geo.verts, np.array([0.0, 0.0, 1.0])
        h = self.tip_height() if self.pinch_fits else float(v[:, 2].max()) + NO_PINCH_ABOVE
        q_open = float(to_np(self.robot.gripper.q_hi).max())
        for k, i in enumerate(idx):
            R, p = pR[k], ppos[k]
            gp = p + R @ (self.start.a + np.array([0.0, 0.0, h + self.tip_reach]))
            psi = self._start_pose(int(i), gp, Q7_START, SWIVEL)
            if not self.pinch_fits:
                self._start_fingers[i] = self._start_targets[i] = (q_open, -q_open)
                continue
            c = np.array([math.cos(psi), math.sin(psi), 0.0])
            s = v @ (R.T @ (c * math.cos(lean) - up * math.sin(lean)))
            gp = p + R @ (0.5 * (v[np.argmin(s)] + v[np.argmax(s)]))
            q = self._start_arm[i]
            for _ in range(3):
                q = self._arm_ik(int(i), gp, psi, q, lean)
            self._start_arm[i] = q
            self._start_fingers_at(int(i), 0.5 * float(np.ptp(s)) + PAD_CLEAR, SQUEEZE)
        self._start_hook.pending = idx

    # ── a bulb no pinch fits: turned by contact ──
    def _reset_tracking(self, idx: np.ndarray) -> None:
        super()._reset_tracking(idx)
        if self.pinch_fits:
            return
        # it starts on the thread: that is its capture (start_on_thread counts none; bulb_threaded_in needs one)
        self.start.captures[idx] = np.maximum(self.start.captures[idx], 1)
        if not hasattr(self, "_push_turn"):
            self._push_turn, self._free_turn = np.zeros(self._B), np.zeros(self._B)
            self._last_q, self._last_eng = np.full(self._B, np.nan), np.zeros(self._B, bool)
        self._push_turn[idx] = 0.0
        self._free_turn[idx] = 0.0
        self._last_q[idx] = np.nan

    def bulb_press(self) -> np.ndarray:
        """(B,) the sum of the robot's (arm and gripper) contact forces on the bulb's body (N), on whichever copy is
        in use (the installed pair's socket body left out)."""
        out = np.zeros(self._B)
        S = self.start
        bulb = {S.link.idx, *(lk.idx for lk in self.free.entity.links)}
        robots = {id(e): e for e in (self.robot.arm_ent, getattr(self.robot, "hand_ent", None)) if e}.values()
        for ent, use in ((self.pair.entity, S.engaged), (self.free.entity, ~S.engaged)):
            if not use.any():
                continue
            for rob in robots:
                c = rob.get_contacts(with_entity=ent)
                if not c or c["force_a"].numel() == 0:
                    continue
                on = np.isin(to_np(c["link_a"]), list(bulb)) | np.isin(to_np(c["link_b"]), list(bulb))
                f = np.linalg.norm(to_np(c["force_a"]), axis=-1) * on
                if "valid_mask" in c:
                    f = f * to_np(c["valid_mask"])
                out += f.reshape(self._B, -1).sum(1) * use
        return out

    def _track(self) -> None:
        super()._track()
        if self.pinch_fits:
            return
        st = self.start.st
        # the bulb's turn in this physics step about its axis (the installed hinge, or the free part's yaw)
        eng = self.start.engaged.copy()
        q = np.where(eng, st["pair_q"], st["yaw"])
        dq = np.where(np.isnan(self._last_q) | (eng != self._last_eng), 0.0, q - self._last_q)
        dq = np.where(np.abs(dq) > math.pi, 0.0, dq)            # the free part's yaw wrapped
        self._last_q, self._last_eng = q, eng
        moving = dq != 0.0                                     # (the contacts are only looked at then)
        pressed = (self.bulb_press() >= PRESS_N) & moving if moving.any() else moving
        probing = (self._probe_ph == 1) | (self._probe_ph == 2)
        tightening = st["omega"] <= -TURNING
        self._push_turn += np.where(pressed & tightening, -dq, 0.0)
        self._free_turn += np.where(~pressed & ~probing, np.abs(dq), 0.0)

    def _criteria(self) -> dict[str, torch.Tensor]:
        c = super()._criteria()
        if self.pinch_fits:
            return c
        revs = float(self.pair_v.thread.get("label_revs") or 0.0)
        ok = (self._push_turn >= MIN_TURNS_FRAC * revs * 2 * math.pi) & (self._free_turn < STATIONARY)
        out = {k: v for k, v in c.items() if k not in ("held_in_hand_at_start", "real_finger_grasp")}
        clear = out.pop("released_and_clear")
        return {**out, "turned_by_contact": torch.as_tensor(ok, device=self.device), "released_and_clear": clear}


@register_cb_task
class ThreadNutOntoScrew(ThreadTask):
    """Thread nut onto screw: turn the nut held in the hand onto the toy block's bolt until the whole nut is on its
    full thread (module docstring).  No name tokens.  The pads pinch two of the nut's flats."""

    TASK = "thread_nut_onto_screw"
    NAME = "Thread nut onto screw"
    WEB_ID, PAPER_ID = "21", "20"
    SUCCESS_CRITERION = ("The nut and screw threads engage. The robot movement stops after terminating the rotation "
                         "motion, moving away from, and breaking contact with the task objects.")
    AXES = ()
    YAW_BAND = 15.0 * DEG        # the block is not round: its yaw on the board
    FLATS = 6
    GRIP_BELOW = 0.5 * MM
    PROBE = False
    PART = "nut"
    START_TURNS = NUT_START_TURNS
    HOLD = (NUT_HOLD_WINDOW, NUT_HOLD_PAD_N, True)
    STAGES = ("thread engaged", "threads fully engaged", "released and clear", "stays put")

    def installed_pair(self) -> cb.Installed:
        return cb.installed("toy_assembly_block", None, "bolt-llong-nut")

    def flat_normal_yaw(self) -> float:
        """The nut's flats: the narrowest direction of its collision vertices (15.5 mm across the flats)."""
        v = self.geo.verts[:, :2]
        angs = np.radians(np.arange(0.0, 60.0, 0.25))
        return float(angs[int(np.argmin([np.abs(v @ np.array([math.cos(a), math.sin(a)])).max() for a in angs]))])

    def fully_engaged(self) -> np.ndarray:
        return self.start.engaged & (self.start.st["pair_z"] <= NUT_FULL_RISE)

    def stays_put(self) -> np.ndarray:
        st = self.start.st
        dyaw = np.remainder(st["yaw"] - self._touch_yaw + math.pi, 2 * math.pi) - math.pi
        return self._released & (np.abs(st["lift"] - self._touch_lift) < NUT_STAYS_Z) & (np.abs(dyaw) < NUT_STAYS_YAW)

    def _track_stages(self) -> None:
        full = self.fully_engaged()
        for k, m in enumerate((self.start.engaged, full, full & self._released,
                               full & self.stays_put() & (self._still_t >= T_NUT_STILL)), 1):
            self.reach_stage(k, torch.as_tensor(m, device=self.device))

    def _criteria(self) -> dict[str, torch.Tensor]:
        c = super()._criteria()
        b = lambda m: torch.as_tensor(np.asarray(m, bool), device=self.device)  # noqa: E731
        still = self._still_t >= T_NUT_STILL
        return {
            "held_in_hand_at_start": c["held_in_hand_at_start"],
            "threads_fully_engaged": b(self.fully_engaged()),
            "nut_stays_put_after_release": b(self.stays_put() & still),
            "real_finger_grasp": c["real_finger_grasp"],
            "released_and_clear": b(self._released & still),
        }


@register_cb_task
class TurnDialToTargetPosition(HandStart):
    """Turn dial to target position: turn the dial from 0 to the target with the knob pinched, let go and move away
    (module docstring).

    Tokens: ``push`` (default) ``standard`` ``snap``; ``flat`` (default) ``round``; ``to45`` ``to90`` ``to135``
    ``to180`` (the continuous dials, default ``to90``), ``to60`` ``to120`` ``to180`` (the snap dial, default
    ``to120``).  The open hand starts around the knob's grip (ContactBench's start): the fingertips 5 mm above the
    grip's base, the pads 6 mm off it on each side (the flat knob: across the bar), joint 7 near its clockwise limit
    for the counter-clockwise turn.  The finger drive is ContactBench's: 20000 N/m capped at 70 N (flat) or 45 N
    (round)."""

    TASK = "turn_dial_to_target_position"
    NAME = "Turn dial to target position"
    WEB_ID, PAPER_ID = "31", "30"
    SKILLS = ("Articulated Object Manipulation",)
    SUCCESS_CRITERION = ("The dial is turned to the target position. For dials that can be turned continuously, the "
                         "final position should be within half a tick interval from the target position. The robot "
                         "movement stops after terminating the rotation motion, moving away from, and breaking "
                         "contact with the task objects.")
    AXES = (DIAL_TYPES, KNOB_GEOMETRY, TARGETS)
    HORIZON = 600                # control steps: 30 s at 20 Hz (ContactBench's budget: 16 s and 1 s per 45 deg)
    GRIP_KP = 20000.0            # N/m (ContactBench FINGER_KE); the cap is DIAL_SQUEEZE's, set with the knob
    STAGES = ("knob pinched", "dial at the target", "released and clear", "stays at the target")

    @classmethod
    def resolve_variant(cls, variant: str = "") -> dict[str, str]:
        given = {t for t in variant.lower().split("-") if t}
        out = parse_variant(cls.AXES, variant, cls.TASK)
        if not given & set(TARGETS.values):
            out["Target position"] = DIAL_DEFAULT_TARGET[out["Object type"]]
        elif not given & set(DIAL_TYPES.values):
            out["Object type"] = next(k for k, ts in DIAL_TARGETS.items() if out["Target position"] in ts)
        return out

    @classmethod
    def valid_combination(cls, chosen: dict[str, str]) -> bool:
        return chosen["Target position"] in DIAL_TARGETS[chosen["Object type"]]

    @property
    def kind(self) -> str:
        return self.chosen["Object type"]

    @property
    def knob(self) -> str:
        return self.chosen["Object geometry"]

    @property
    def target(self) -> float:
        return float(self.value("Target position")) * DEG

    # ── the scene ──
    def _build_scene(self) -> None:
        v = cb.variant(self.value("Object type"), self.knob)
        f = dial_file(flat_knob_file(str(v.file())) if self.knob == "flat" else str(v.file()))
        self.dial_v = v
        self.GRIP_FORCE = DIAL_SQUEEZE[self.knob]
        # not add_part: its rooted_file would put the bodies back under one root (dial_file)
        ent = self.scene.add_entity(gs.morphs.MJCF(file=f, pos=(*DIAL_XY, TABLE_Z), batch_fixed_verts=True))
        self.dial = Part(v=v, entity=ent, fixed=True)
        self.parts.append(self.dial)

    def _after_build(self) -> None:
        super()._after_build()
        self._hand_start_build()
        j, ent = self.dial_v.joints, self.dial.entity

        def dof(key: str) -> int:
            return ent.get_joint(j[key]).dofs_idx_local[0]

        self._jk = dof("knob")
        self._jp = dof("press") if "press" in j else None
        self._jpads = [dof(f"pad_{k}") for k in range(6)] if "pad_0" in j else []
        self._roots = [lk.idx for lk in ent.links if lk.parent_idx == -1]
        self._up = float(self.dial_v.entry["info"].get("up_gap_mm", 0.0)) * MM
        self._half = self._grip_half()
        self._reset_tracking(np.arange(self._B))

    def _grip_half(self) -> float:
        """Half the knob's grip across the closing axis, its widest over the pads' band (ContactBench
        _grip_geometry): the flat knob's bar across its flats (the knob's y axis), the round grip's radius; from
        sections of the knob's collision pieces at the build pose, every 3 mm up the band (a piece's vertices lie at
        its ends: the round grip's hull has none in the band)."""
        import trimesh

        lk = self.dial.entity.get_link(self.dial_v.entry["bodies"]["knob"])
        z0, half = GRIP_BASE + self._up + TIP_ABOVE_GRIP, 0.0
        for g in lk.geoms:
            V = to_np(g.get_verts()).reshape(-1, 3) - np.array([*DIAL_XY, TABLE_Z])
            hull = trimesh.convex.convex_hull(V)
            for z in np.linspace(z0, z0 + GRIP_BAND, 7):
                s = hull.section(plane_origin=(0.0, 0.0, z), plane_normal=(0.0, 0.0, 1.0))
                if s is not None:
                    P = s.vertices
                    half = max(half, float(np.abs(P[:, 1]).max() if self.knob == "flat"
                                           else np.hypot(P[:, 0], P[:, 1]).max()))
        return half

    # ── reset ──
    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        idx = np.arange(self._B) if envs_idx is None else np.asarray(torch.as_tensor(envs_idx).cpu()).reshape(-1)
        n = len(idx)
        x0, y0 = DIAL_XY
        xy = np.stack([x0 + r.uniform(-XY_BAND, XY_BAND, n), y0 + r.uniform(-XY_BAND, XY_BAND, n)], axis=1)
        yaw = r.uniform(-DIAL_YAW_BAND, DIAL_YAW_BAND, n)
        pos = np.c_[xy, np.full(n, TABLE_Z - self.dial.z_lo)]
        quat = np.array([yaw_quat(float(y)) for y in yaw])
        ei, k, ent = self._ei(idx), len(self._roots), self.dial.entity
        # every root in the same place (dial_file), every joint at its rest (the file pose): the knob at 0, pressed
        # 0, the pads' faces on the hub, the plates up
        solver = self.scene.sim.rigid_solver
        solver.set_base_links_pos(self._tensor(np.repeat(pos[:, None], k, 1)), self._roots, envs_idx=ei)
        solver.set_base_links_quat(self._tensor(np.repeat(quat[:, None], k, 1)), self._roots, envs_idx=ei)
        ent.set_dofs_position(self._tensor(np.zeros((n, ent.n_dofs))), envs_idx=ei, zero_velocity=True)
        self._dial_pos[idx], self._dial_yaw[idx] = pos, yaw
        self._place_hand(idx)
        self._reset_tracking(idx)

    def _place_hand(self, idx: np.ndarray) -> None:
        """The open hand around the knob's grip for the envs ``idx`` (class docstring)."""
        z_tip = TABLE_Z - self.dial.z_lo + GRIP_BASE + self._up + TIP_ABOVE_GRIP
        for i in idx:
            gp = np.r_[self._dial_pos[i, :2], z_tip + self.tip_reach]
            snap = (lambda y, d=float(self._dial_yaw[i]): self._bar_yaw(y, d)) if self.knob == "flat" else None
            self._start_pose(int(i), gp, Q7_DIAL, SWIVEL_DIAL, snap=snap)
            self._start_fingers_at(int(i), self._half + OPEN_CLEAR, 0.0)
        self._start_hook.pending = idx

    def _bar_yaw(self, yaw: float, dial_yaw: float) -> float:
        """The closing yaw across the flat knob's bar (one every 180 deg) that leaves joint 7 the most room: it starts
        at most J7_START_MAX and ends, past the target and the trim, above J7_DIAL_LOW (joint 7 falls as the hand
        turns counter-clockwise; at ``yaw`` it is at Q7_DIAL)."""
        lo = J7_DIAL_LOW + self.target + DIAL_TRIM
        best, room = yaw, -math.inf
        for k in range(-3, 4):
            y = dial_yaw + 0.5 * math.pi + k * math.pi
            j7 = Q7_DIAL + (yaw - y)
            if min(j7 - lo, J7_START_MAX - j7) > room:
                best, room = y, min(j7 - lo, J7_START_MAX - j7)
        return best

    # ── episode state ──
    def _reset_tracking(self, idx: np.ndarray) -> None:
        if not hasattr(self, "_t_ep"):
            B = self._B
            z = lambda *s, dtype=float: np.zeros((B, *s), dtype=dtype)  # noqa: E731
            self._dial_pos, self._dial_yaw = z(3), z()
            self._t_ep, self._q, self._press, self._pad_dev, self._pad0_sum, self._pad0_n = z(), z(), z(), z(), z(), z()
            self._pinched_once, self._pressed_once, self._released = z(dtype=bool), z(dtype=bool), z(dtype=bool)
            self._try_yaw0, self._try_twist, self._try_angle, self._grasp_sum, self._grasp_n = z(), z(), z(), z(), z()
            self._touch_gp, self._last_gp, self._still_t, self._still_lo, self._still_hi = z(3), z(3), z(), z(), z()
        for a in (self._t_ep, self._q, self._press, self._pad_dev, self._pad0_sum, self._pad0_n, self._try_yaw0,
                  self._try_twist, self._try_angle, self._grasp_sum, self._grasp_n, self._still_t, self._still_lo,
                  self._still_hi):
            a[idx] = 0.0
        for a in (self._pinched_once, self._pressed_once, self._released):
            a[idx] = False
        self._touch_gp[idx] = np.nan
        self._last_gp[idx] = np.nan

    def knob_angle(self) -> np.ndarray:
        """(B,) the knob's angle from 0 (rad, counter-clockwise seen from above)."""
        return self._q.copy()

    def knob_press(self) -> np.ndarray:
        """(B,) how far the push-down dial's knob is pressed (m; 0 on the other dials)."""
        return self._press.copy()

    def knob_axis(self) -> np.ndarray:
        """(B, 2) the knob's axis on the table (the dial's origin)."""
        return to_np(self.dial.entity.get_pos()).reshape(self._B, 3)[:, :2]

    def hand_yaw(self) -> np.ndarray:
        """(B,) the closing axis's yaw (rad), from the pads' centres."""
        hand = self.robot.hand_ent
        c = [to_np(hand.get_link(n).get_AABB()).reshape(self._B, 2, 3).mean(1)
             for n in self.robot.gripper.tactile_links]
        d = c[1] - c[0]
        return np.arctan2(d[:, 1], d[:, 0])

    def at_target(self) -> np.ndarray:
        """(B,) the knob at the target: the continuous dials within HALF_TICK; the snap dial within SNAP_TOL with its
        pads back on the hub's flats (their mean deflection within SNAP_SEAT of the episode's first PAD_WINDOW)."""
        err = np.abs(self._q - self.target)
        if self.kind == "snap":
            seat = self._pad_dev - self._pad0_sum / np.maximum(self._pad0_n, 1)
            return (err <= SNAP_TOL) & (seat <= SNAP_SEAT)
        return err <= HALF_TICK

    def _track(self) -> None:
        dt, B, ent = self.SIM_DT, self._B, self.dial.entity
        self._t_ep += dt
        q = to_np(ent.get_dofs_position([self._jk])).reshape(B)
        w = to_np(ent.get_dofs_velocity([self._jk])).reshape(B)
        press = -to_np(ent.get_dofs_position([self._jp])).reshape(B) if self._jp is not None else np.zeros(B)
        pads, most = self.pad_forces()
        pinched = pads.min(1) > PINCH_N
        touch = most > CONTACT_CLEAR
        if self._jpads:
            self._pad_dev = to_np(ent.get_dofs_position(self._jpads)).reshape(B, -1).mean(1)
            early = self._t_ep <= PAD_WINDOW
            self._pad0_sum += self._pad_dev * early
            self._pad0_n += early
        if self._jp is not None:
            # the unpressed try: the hand's twist on the pinched knob from where it first pinched it, and the knob's
            # turn, until the knob is first pressed
            self._pressed_once |= press >= PRESSED
            yaw, unpressed = self.hand_yaw(), ~self._pressed_once
            self._try_yaw0 = np.where(pinched & ~self._pinched_once, yaw, self._try_yaw0)
            twist = np.abs(np.remainder(yaw - self._try_yaw0 + math.pi, 2 * math.pi) - math.pi)
            self._try_twist = np.where(pinched & unpressed, np.maximum(self._try_twist, twist), self._try_twist)
            self._try_angle = np.where(unpressed, np.maximum(self._try_angle, np.abs(q)), self._try_angle)
        self._pinched_once |= pinched
        turning = pinched & (np.abs(w) >= KNOB_TURNING)
        self._grasp_sum += pads.sum(1) * turning
        self._grasp_n += turning
        gp = self.pad_centres()
        self._touch_gp = np.where(touch[:, None], gp, self._touch_gp)
        speed = np.where(np.isnan(self._last_gp[:, 0]), 0.0, np.linalg.norm(gp - self._last_gp, axis=-1) / dt)
        self._last_gp = gp
        away = np.linalg.norm(np.nan_to_num(gp - self._touch_gp, nan=0.0), axis=-1) >= MOVE_AWAY
        clear = ~touch & away
        still = clear & (speed < STILL_SPEED)
        first = still & (self._still_t == 0.0)
        self._still_t = np.where(still, self._still_t + dt, 0.0)
        self._still_lo = np.where(first, q, np.minimum(self._still_lo, q))
        self._still_hi = np.where(first, q, np.maximum(self._still_hi, q))
        self._released, self._q, self._press = clear, q, press
        at = self.at_target()
        settled = clear & (self._still_t >= T_DIAL_STILL)
        for k, m in enumerate((pinched, at, at & clear, at & settled), 1):
            self.reach_stage(k, torch.as_tensor(m, device=self.device))

    def _criteria(self) -> dict[str, torch.Tensor]:
        b = lambda m: torch.as_tensor(np.asarray(m, bool), device=self.device)  # noqa: E731
        settled = self._released & (self._still_t >= T_DIAL_STILL)
        c = {"dial_at_target": b(settled & self.at_target()),
             "dial_stays_after_release": b(settled & (self._still_hi - self._still_lo < DRIFT_MAX))}
        if self._jp is not None:
            c["unpressed_try_blocked"] = b((self._try_twist >= TRY_TWIST) & (self._try_angle < TRY_MAX))
            c["held_down_off_zero"] = b(settled & (self._press >= HELD_DOWN) & (np.abs(self._q) > OFF_ZERO))
        grasp = self._grasp_sum / np.maximum(self._grasp_n, 1)
        c["finger_grasp_real"] = b((self._grasp_n > 0) & (grasp > DIAL_GRASP_N))
        c["released_and_clear"] = b(settled)
        return c

    def _task_obs(self) -> dict[str, torch.Tensor]:
        B = self._B
        t = lambda x, k: torch.as_tensor(np.asarray(x, float).reshape(B, k), dtype=torch.float32,  # noqa: E731
                                         device=self.device)
        return {"dial_pos": t(self._dial_pos, 3), "dial_yaw": t(self._dial_yaw, 1), "knob_angle": t(self._q, 1),
                "knob_press": t(self._press, 1), "target_angle": t(np.full(B, self.target), 1),
                "pad_deflection": t(self._pad_dev, 1)}
