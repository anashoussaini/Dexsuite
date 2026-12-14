"""Scripted expert for ``cb_add_keys_to_keyring`` (website C02, paper C2.2; ContactBench does not simulate it).

A person adds keys to a split ring by threading each one round between the coils until it passes the bottom coil's
end and hangs, then the next.  This expert does that with one arm, the ring standing in its holder and the loose
keys lying on the raised platform (``AddKeysToKeyring``), key by key in ORDER (the plate keys first, the 6 mm fob
last):

  1  slide the key over the platform's open edge, blade first, as task 06's expert slides key 1 (``press_slide``:
     the closed fingertips pressed on it with PRESS_N behind its centre and dragged along the edge's normal until
     its MEASURED overhang reaches the one wanted, STROKES at most; the fob with the hand turned a quarter turn about
     the vertical, ``_across``, its drag stopping at SLIDE_GUARD_N); then the hand up HOME_UP and back to where the
     episode started (``go_home``);
  2  plan from the arm's present joints: the side face pinch (the hand level and facing the platform, the closing
     axis vertical, the nearest fingertip corner EDGE_CLEAR before the sheet's edge) with either closing sign, square
     to the edge or turned PINCH_YAW about the vertical, the hand's back away from the ring; the way in to it,
     from beside the overhang (SIDE along the edge, on the side away from the ring) or else along the key (PRE out
     along the edge's normal), a straight line in joint space to the pose before the pinch (``_way_in``); the
     lift, LIFT straight up and on by the first of CLEAR_OUT that is clear (out
     along the edge's normal, out and away from the ring, or up); the carry in front of the mouth, a straight line in
     joint space to the IK there (``joint_path``: the arm's controller, run offline along it, must arrive with every
     joint JOINT_NEAR inside its limits, the hand and the key clear along it and the arm's links 2-6 ARM_CLEAR off
     everything); and the whole way round the ring with the key's face either way out (sigma), by the IK chain from
     where the controller arrives.  The first that gets the whole way round with MARGIN_OK to spare is taken, else
     the one that gets furthest;
  3  pinch the overhang on its faces (``close_on_key`` at TAKE_CLOSE_SPEED, TAKE_SQUEEZE_N from the touch; once the
     weaker finger then reads under TAKE_FLOOR_N the fingers' targets go TAKE_SQUEEZE_N inside their opening at the
     close, once, never under the key's thickness less 2 PAD_SINK: ``_Squeeze.floor``); wait for a steady hold
     (``_steady``: the weaker finger over TAKE_FLOOR_N for TAKE_FLOOR_STEPS control steps in a row, within
     TAKE_HELD_S), lift it LIFT straight up and out as planned (off the sheet, the weaker finger under TAKE_FLOOR_N
     while the key slides in the hand over TAKE_SLIDE, both for TAKE_LOST_S, is a pinch that did not hold: the key is
     flown back onto the sheet, ``_put_back``), and
     carry it (planned again from the arm's joints there) in front of the mouth: its bow's end MOUTH deg before the
     top coil's free end, the key pitched PITCH out of the ring's plane, HOVER out (both fingers must bear on it
     again there, ``_held_over``); then in along the ring's axis to ZFB over the bottom coil (stopping if the key
     turns SLIP_DEG in the hand on the way in, or has moved SLIP_MM in it since the lift);
  4  in the same grip, slide it into the mouth (SLIDE_SPEED) to REL + 10 deg, where the coils hold it, and pinch it
     again deeper (``repinch``: the fingertips DEEP_CLEAR over the top coil at full lift, the pads from just past
     the hole toward the blade); from then on the fingers squeeze SQUEEZE_FIRM_N each (``_Squeeze``: their targets
     past the closed stop, at most Q_PAST, so that GRIP_KP gives that force; at the stop a 2.5 mm plate gets 4.5 N).
     Then push it round the passage (SPEED, STEP deg at a time) to PAST_B past the bottom coil's end, the key
     re-measured in the hand every control step and the hand yielding along the ring's axis and its radius (the
     coils carry the key, the hand only drives its leading face round).  A push stops at IN_PLANE_N in the key's
     plane (on the 10 ms filtered load), NORMAL_N along its normal, or a slip (the key turned SLIP_DEG in the hand,
     or its turn growing SLIP_RATE over SLIP_WINDOW at a steady load of SLIP_LOAD or more: the pads' stick deflects
     with the load); the hand backs off BACK_DEG, re-aligns the key radially on its measured pose and goes on at
     half speed (RETRIES at most at one place).  A slip once the coils hold the key (``_coils_hold``: SLIP_HELD past
     the free end, the top coil lifted HOLD_LIFT; the slide goes on SLIDE_MORE at a time until they do), or a trip
     while backing off there, ends the push: the hand stops
     loading the key, opens and closes on it again where it is, square to its measured pose with the same roll, on
     the take's line along the key and once re-pinched at the re-pinch's station (``regrip``), or if
     that fails pinches it again from TURN_BACK out (``repinch``; settled there and still within the planner's
     clearance of the key, from further out, BACK_MORE).  After either the push goes on from the key's pose as the
     coils left it (``_Key.keep``).  A push's hand targets are set in the ring's frame as MEASURED at the start of the
     episode, not as the ring stands now, and each moves DRIVE_STEP_MM and DRIVE_STEP_DEG a control step at most,
     its yield GIVE_STEP.  In a push, its back-off and a regrip's or a re-pinch's close, over HAND_GUARD_N
     at the hand or FINGER_CAP_N on a finger the hand lets the key go and backs off LET_OFF (``_let_off``), then
     closes on it again where it is if the coils hold it.  Before each station the IK
     chain checks the next two with the present grip; if they are out of reach or joint 7 would pass Q7_MAX, the
     hand pinches again with the roll that gets furthest round the rest of the passage (the jaws are symmetric: a
     re-pinch rolled by 180 deg is the same grasp with joint 7 moved by pi), REPINCH_MAX times at most per key;
  5  let go and back off along the key: it drops past the bottom coil's end and hangs on the ring.

From the second key on, the hand first goes from where the last key was let go back to the pose the episode started
in (``way_home``), so that the slide starts where key 1's did (its first move takes the slide's orientation at once:
from where key 1 was let go, that swung the gripper's body onto the platform and folded the arm onto itself).  The way
is a straight line in joint space to the start's joints (``joint_path``), or else straight up HOME_UP first with the
wrist held, clear at every control step the controller is tracked through (``arm_hit``; any two of the arm's links
three or more apart in its chain SELF_CLEAR apart; the hand ARM_CLEAR off the ring and the keys on it, the holder, the
platform, the riser, the keys on the sheet and the table); with neither clear it stops.  It is driven along the line's
poses with the arm's MEASURED self-clearance guarded; the controller arrives at the start's pose with the elbow turned
as its own redundancy leaves it (seed 0: joint 1 at 1.0 rad, not 0).

A pinch on the sheet that did not hold (step 3) is let go there only with the key's centre of mass on the sheet
(``_com_out``; past the edge the hand stays closed on it and the attempt ends) and taken again, TAKE_RETRIES times at
most, never with the yaw and roll that did not hold (``plan_key``); a regrip or a re-pinch never flies the same plan
twice on the same state (``_flown``).

Then the ring (``ring_off``): pinched across its top through the holder's top gap, the pinch turned about the ring's
tangent there by the first of OFF_TILT that the arm reaches (the way there a straight line in joint space, checked as
the carry), pulled out of the jaws along the ring's axis PULL_OUT at a time until it is off the holder (the pull stops
at PULL_N), lifted and carried over the table, the hand turning on the way about the ring's top tangent until the
ring's axis is SET_LEAN over level (the pads hold the ring as on a hinge about that tangent: nearly plumb, the ring
takes the keys' push from the table through the pinch), lowered until the keys' lowest point is KEY_TOUCH over the
table (slowly over the last KEY_NEAR), then the keys laid down (``_lay``: the hand drawn LAY_V along the ring's axis,
away from the robot, and down as fast as the keys let it, the ring no lower than SET_LOW), let go (each part of the
way down ends when the force at the hand changes by SET_N, the hand's target then back up to where the hand is: held
where it stopped, the arm's lag pressed the chain into the table at 100 N); the hand back out the way it came in,
OFF_FREE, and up, then still END_HOLD.  No part of the way down, planned or moved, takes the hand's lowest point
within HAND_CLEAR of the table.  The ring is not turned flat in the hand: with its axis vertical the
closing axis is too, and the gripper's palm reaches 100 mm under the pinch (the lower finger 40 mm); so turned, the
hand met the table with the ring still 105 mm over it (200-235 N on the first 2 ms step) and the chain fell from there.

Every guarded move also stops when the ring has moved RING_SHIFT_MM or turned RING_TILT_DEG in its holder (MEASURED
against its pose at the start), and the key's threading then ends.  Every move is planned for reach (IK chain) and
checked for clearance (the hand's convex pieces, and the key it holds, against the ring, the holder, the other
keys, the platform, the riser and the table; the arm's links 2-6 against them, 2-4 against the hand) before it
starts, and it is force-guarded.  If a step cannot be done
the expert says which and holds still (the episode then fails its checks).  The arm controller runs with ARM's
posture costs (joint 7 free: the push turns the wrist 290 deg about the key's axis).

The task runs Genesis at float64 (``AddKeysToKeyring.PRECISION``), fixed per process: the command line starts it
so before it makes the task (``start_genesis``).

    python scripts/contactbench/experts/add_keys_to_keyring.py [--seed N] [--episodes N] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexsuite.environments.single.contactbench import pick_place as pp  # noqa: E402
from scripts.contactbench.experts._bins import hull_points  # noqa: E402
from scripts.contactbench.experts._common import (  # noqa: E402
    Episode, Pilot, axis_angle, make_env, mat_to_quat, np1, quat_to_mat, smooth, unit)
from scripts.contactbench.experts._pick_place import lift_off, move_gap, press_slide, slerp, still  # noqa: E402
from scripts.contactbench.experts.grasp_target_key_from_keychain import _finger_forces, close_on_key  # noqa: E402

K = pp.AddKeysToKeyring

ORDER = ("key1", "key2", "key3", "fob")
ARM = {"posture_cost": [0.1] * 6 + [0.0]}
EZ = np.array([0.0, 0.0, 1.0])
# ── 1: the slide (task 06's press and drag) ──
# per key, in its body frame: the half length to the blade's tip (the end that goes over the edge), the press point
# (body x, behind the centre), the overhang wanted (the pinch station near the hole; its centre of mass stays about
# 3 mm on the sheet) and the speed
SLIDE = {
    "key1": dict(half=0.0249, press_x=-0.015, overhang=0.028, speed=0.008),
    "key2": dict(half=0.0251, press_x=-0.015, overhang=0.031, speed=0.008),
    "key3": dict(half=0.0255, press_x=-0.015, overhang=0.029, speed=0.008),
    "fob": dict(half=0.0192, press_x=-0.004, overhang=0.014, speed=0.008),
}
PRESS_N = 6.0                # N (task 06's)
PRESS_APPROACH = 0.004       # m/s
STROKES = 3
ROOM_PAST = 0.003            # m, the pads may pass the sheet's edge by this much
PAD_HALF = 0.013             # m, half the pad's width
TIP_HALF = 0.0018            # m: the closed fingertips' half width along their closing axis (then kept EDGE_CLEAR
                             # behind the sheet's edge)
SLIDE_GUARD_N = 20.0         # N at the hand (10 ms): the fob's drag stops there (the next stroke presses again)
# ── 2-3: the side face pinch, the lift and the carry ──
EDGE_CLEAR = 0.002           # m, the fingertips before the sheet's edge (the nearest corner of them)
PINCH_YAW = (0.0, 20.0, 35.0)    # deg: the side pinch square to the edge, or turned this far about the vertical, the
                                 # hand's back away from the ring (by a key in a lane near it, the arm's links 5-6
                                 # are over the holder otherwise)
FACE_CLEAR = 0.003           # m, each pad off the key's face before it closes
SQUEEZE_N = 9.0              # N per finger commanded (at GRIP_KP 5000 a 2.5 mm plate gets 4-5 N: the gap command
                             # stops at 0.1 mm)
HELD_N = 0.3                 # N on each finger: the key is in the hand
TAKE_CLOSE_SPEED = 0.03      # m/s of gap: the pinch's close on the key until both fingers bear on it
TAKE_SQUEEZE_N = 1.0         # N per finger the take squeezes from the touch (its gap command 2 TAKE_SQUEEZE_N / GRIP_KP
                             # inside the touch's gap; SQUEEZE_N's target, the closed stop, drove the pads through the
                             # 1.4 g key's soft contacts or squeezed it out sideways)
TAKE_HELD_S = 0.7            # s: the take's held tests re-read the fingers over up to this long at the pose (a light
                             # squeeze's contacts drop out for single control steps while they settle; 0: one read);
                             # the lift waits this long at most for a steady hold (``_steady``), 1.5 x the slowest of
                             # five held takes' 0.15-0.45 s from the close
TAKE_FLOOR_N = 0.5           # N: from the take's close on, the weaker finger under this for TAKE_FLOOR_STEPS control
TAKE_FLOOR_STEPS = 4         # steps in a row sets the fingers' targets TAKE_SQUEEZE_N inside their opening at the
                             # take's close, once, never under g_min and never stepped in again, until the passage's
                             # squeeze or an opening (``_Squeeze.floor``; the pads on the blade's ridges and web sink
                             # in and the force falls to 0.2 N within 0.2 s).  Over it for TAKE_FLOOR_STEPS in a row
                             # is a steady hold, under it as long after the floor acts is none (``_steady``).  Five
                             # held takes had theirs 0.15-0.45 s after the close, their
                             # reads in it 0.80 N at the least, none under it 4 steps in a row after a floor.  Key 1 on
                             # a pinch that never held (seed 106) read 0.85/0.14/0.04 ... 2.07/0.08 ... 2.40/0.48 N,
                             # over 0.5 N 2 steps in a row at most, while it slid out at 1-3 mm/s: let go 0.45 s after
                             # the close, its centre of mass 0.58 mm on the sheet (0.31 mm at TAKE_HELD_S, past the
                             # edge after 1.1 s).  It is caught at the sheet's edge, with the let-go's check behind it
                             # (``take``, ``_com_out``)
SQUEEZE_FIRM_N = 12.0        # N per finger from the first re-pinch in the passage on (``_Squeeze``: at the closed
                             # stop a 2.5 mm plate gets 4.5 N; on the sheet, key 3 pinched at 12 N sank 0.9 mm into
                             # each pad, the lower finger pressed it onto the sheet and the pull dragged it at 4.4 N)
SQUEEZE_RAMP_S = 0.5         # s: the squeeze goes up to that from the fingers' force at the pinch over this (switched
                             # up at once after a regrip or a re-pinch in the passage, from 4.5 to 12 N, it threw the
                             # ring out of its holder twice, 16-18 mm in one step)
Q_PAST = 0.004               # m per finger: the finger targets this far past the closed stop at most
PRE = 0.060                  # m out along the edge's normal before the pinch (the way in along the key)
SIDE = 0.034                 # m along the edge: the way in from beside the overhang, from the side away from the ring
                             # (the hand's body stays clear of the holder; tried first)
LIFT = 0.060                 # m: the key lifted straight off the sheet
LIFT_SPEED = 0.020           # m/s
CLEAR_OUT = (("out", 0.080), ("out", 0.050), ("side", 0.060), ("up", 0.080))   # m: then the hand clear of the
                             # platform's side before the carry, the first of these clear of everything: out along
                             # the edge's normal, out and along the edge away from the ring, or straight up
CARRY_S = 6.0                # s
PRE_S = 3.0                  # s: the way in to the pinch, a straight line in joint space (at least)
JSTEP = 4.0                  # deg: a carry's steps, a straight line in joint space (the joint that turns most)
TRACK_EVERY = 4              # control steps: the arm's clearance checked every this many of the controller's steps
ARM_CLEAR = 0.010            # m: the arm's links 2-6 this far off the ring, the holder, the platform, the riser, a key
ARM_SELF = 0.010             # m: and links 2-4 this far off the hand
MARGIN_OK = 0.15             # rad: a plan round the whole passage whose joints stay this far inside their limits is
                             # taken at once
VIA = 0.060                  # m: if the wrist's turn to the pre-pinch pose meets something, it turns this far to one
                             # side of it along the edge (or above it) instead and comes in straight from there
# ── 4: the mouth and the passage ──
PITCH = 88.0                 # deg, the key's x out of the ring's plane in the mouth (90 round the passage)
HOVER = 0.040                # m, the bow's end in front of the bottom coil before it goes in
ZFB = 0.0003                 # m, the bow's end over the bottom coil in the mouth
# FB (the bow's end) deg before the top coil's free end, clear of it, and the depth past it where the bevel first
# lifts the top coil 0.15 mm, per sigma (+1, -1) (the LP study of the coils and the key, the key inflated 0.5 mm)
MOUTH = {"key1": (17, 17), "key2": (17, 17), "key3": (17, 17), "fob": (26, 38)}
REL = {"key1": (20, 16), "key2": (14, 12), "key3": (38, 38), "fob": (18, 6)}
SLIDE_SPEED = 5.0            # deg/s, into the mouth (to REL + 10)
SPEED = 10.0                 # deg/s, round the passage
STEP = 10.0                  # deg per push station
PAST_B = 8.0                 # deg, the bow's end past the bottom coil's end
IN_PLANE_N = 2.0             # N in the key's plane at the hand (its weight taken off): stop, back off, re-align
PAD_SINK = 0.0007            # m per pad: g_min = the key's thickness - 2 PAD_SINK.  Held keys over 25 runs: the gap's
                             # median 1.72 mm under 2 N, 1.42 mm at 10-12 N, 1.34 mm at 14-16 N per finger, its 5th
                             # percentile 1.16 mm at 10-12 N (the 2.5 mm bow: g_min 1.1 mm)
TAKE_LOST_S = 0.2            # s
TAKE_RETRIES = 2             # re-takes after a pinch that did not hold
KEY_OFF = 0.001              # m: the key off the sheet in the lift, its lowest point this far over where it lay (the
                             # loss verdict counts from there, ``_Squeeze._off``)
TAKE_SLIDE = 1.0             # mm/s: the grasp point's move on the key over the last TAKE_LOST_S, at every control step
                             # of TAKE_LOST_S (``_Squeeze._slide``), once the key is off the sheet: the loss verdict's
                             # second condition, the low read its first.  Five held takes slid 1.4-3.1 mm/s on the
                             # sheet, 0.5-2.2 in the lift, under 0.5 on the way out and 0.7-2.5 in the carry, the low
                             # read with it for 2 of the 4 steps at most.  Key 1 lifted on a pinch that did not hold:
                             # 1.5-2.0 mm/s at 0.14 N lifted at once (the held takes' medians 1.4-1.6 N), 9.6 mm/s at
                             # 0.09 N lifted after 1.7 s
SAME_MM = 0.0005             # m and
SAME_DEG = 1.0               # deg: a regrip's or a re-pinch's hand pose, and the key's pose, this close to an earlier
                             # one's: the same plan on the same state (not flown again)
NORMAL_N = 8.0               # N along the key's normal (the push): stop, back off, re-align
SLIP_DEG = 8.0               # deg: the key turned this far in the hand since the last re-pinch or re-align slips
SLIP_MM = 0.010              # m: going in stops if the key has moved this far in the hand since the lift
SLIP_RATE = 2.0              # deg/s: so does a turn growing this fast over SLIP_WINDOW at a steady load (the pads'
SLIP_WINDOW = 0.3            # s       stick deflects with the load, 0-3 deg in the passage, and holds at a steady one)
LOAD_STEADY = 0.3            # N: the load at the hand (10 ms filtered) within this over SLIP_WINDOW
SLIP_LOAD = 0.5              # N: and at least this all the while (unloaded, in the mouth, the key's measured turn in
                             # the hand wavers by up to 0.8 deg in 0.3 s: a rate stop there was no slip)
BACK_DEG = 3.0               # deg back the way it came after a stop
BACKING_N = 4.0              # N in the key's plane or along its normal while it backs off or re-aligns: it stops there
RETRIES = 6                  # stops at most within STEP deg of each other
JOINT_NEAR = 0.10            # rad: the passage's IK chains keep every joint this far inside its limits, and a push
                             # stops when one comes closer
TRACK_MM, TRACK_DEG = 4.0, 4.0     # a push stops when the grasp point is this far off its target (the arm not
                                   # following it)
Q7_MAX = 2.55                # rad: joint 7 past this at the next station (limit 2.90), the hand turns over
TURN_BACK = 0.050            # m along the key's axis: the hand off the blade before it pinches it again
BACK_MORE = 2                # settled there and still within the planner's clearance of the key (the key slid back
                             # out of the coils with the open hand, 35 to -3 deg), the hand goes TURN_BACK further
                             # along it, this often at most
REPINCH_MAX = 8              # re-pinches at most per key
REGRIP_MAX = 40              # closings on the key again where it is, at most per key
SLIP_HELD = 10.0             # deg: a slip stop past this depth, the coils holding the key (``_coils_hold``), ends
HOLD_LIFT = 0.0002           # m    the push in a re-pinch; they hold it once it has lifted the top coil this far
SLIDE_MORE, SLIDE_MAX = 5.0, 70.0    # deg: the slide goes on this far at a time until the coils hold the key, to
                                     # this depth at most
GIVE_GAIN = 2e-5             # m/N per control step, the hand yielding along the ring's axis and its radius
GIVE_LIMIT = 0.004           # m
GIVE_GAIN_AX = 1e-4          # m/N per control step along the ring's axis: the hand floats there (the coils centre it)
DRIVE_STEP_MM, DRIVE_STEP_DEG = 0.5, 1.5     # a push's hand target moves this far per control step at most
GIVE_STEP = 0.0002           # m: and its yield changes by this much per control step at most
HAND_GUARD_N = 15.0          # N at the hand (the step's reading) in a push, its back-off, or a regrip's or a
FINGER_CAP_N = 25.0          # N on either finger              re-pinch's close: the hand lets the key go (``_let_off``)
LET_OFF = 0.005              # m: then backs off this far along its approach
DEEP_CLEAR = 0.0025          # m: a re-pinch's fingertips this far over the top coil's free end, the coil lifted by the
                             # bridge (its hulls bear on the coil up to 1.1 mm past KEY_BRIDGE)
PARTS_N = 0.5                # N of the robot on the ring or the holder (but through the key it holds)
KEYS_N = 2.0                 # N of the robot on a key it does not hold
APPROACH_N = 1.5             # N at the hand on an approach in free space
RING_SHIFT_MM, RING_TILT_DEG = 2.0, 3.0    # the ring MEASURED this far off its pose in the holder at the start (or its
                                           # axis turned this far): every guarded move stops, and the key's thread ends
HOME_UP = 0.050              # m: after the slide, the hand up this far, then back to where the episode started
HOME_SPEED = 0.15            # m/s on the way back
# ── 5: after a let_go, the way home (``way_home``) ──
HOME_S = 4.0                 # s: a straight line in joint space to the joints the episode started at
UP_S = 0.8                   # s: or first straight up HOME_UP, the wrist held
SELF_CLEAR = 0.040           # m: two of the arm's links three or more apart in its chain this far apart at least, at
                             # every control step the controller is tracked through, and measured on the way (task
                             # 02's value).  From where key 1 was let go (seed 0) the slide's first move, which takes
                             # the slide's orientation at once, swung the gripper's body onto the platform at 3991 N
                             # (1.2 m/s, the first 2 ms step) and folded the elbow (joint 4 0.13 rad off its limit)
                             # until link 5 was 32 and 33 mm off links 1 and 2, closing 4-5 mm every 10 ms, in 0.6 s
SELF_SPACING = 0.004         # m: the points on the arm links' surfaces that measure it (``hull_points``, as task 02's)
# ── the ring off ──
PAD_LOW = 0.010              # m above the ring's centre: the pads' lower end, on the ring's top (the holder's top gap)
RING_CLEAR = 0.004           # m, each pad off the ring's faces before it closes
PAD_SHORT = 0.0017           # m: the pads end this far short of the fingertips
RING_SQUEEZE_N = 12.0        # N per finger
PULL_OUT = 0.006             # m along the ring's axis, toward the robot, at a time: out of the jaws (they hold 0.5 mm
PULL_MAX = 0.018             # m   of coil); on until the ring is off the holder, this far at most (pulled at its top
                             #     the ring may first turn about the jaws' line, the band rolling in the pads)
PULL_N = 20.0                # N at the hand: the pull stops
BACK = 0.050                 # m, then on toward the robot along the ring's axis, clear of the holder
OUT_MARGIN = 0.001           # m, the held parts grown this much (not 2) on that way: off the jaws, the keys hang
                             # against the holder's base (at -35 deg key 2 met it at 0 mm; 10 mm out, key 1 passed
                             # jaw 3's end 1-2 mm off)
LIFT_UP = (0.025, 0.050, 0.080, 0.110)   # m, then up: the first whose way over the table is clear and in reach (at
                             # -35 deg the way back passes over the holder, and at 25 mm the held parts met it)
PLACE_X = 0.45               # m, then over the table here (the robot's base frame), and down
SET_N = 2.0                  # N: the change at the hand that ends the way down
SET_LOW = 0.010              # m: the ring's lowest point over the table at least, all the way down (lower, the ring
                             # pushed the laid keys' holes along the wire and stood them up again: from 12 to 7 mm,
                             # leans of 76-85 deg from the vertical went back to 43-72 deg)
SET_SPEED = 0.030            # m/s on the way down, until the keys are KEY_NEAR over the table
SET_SLOW = 0.004             # m/s from there
KEY_NEAR = 0.015             # m
SET_BACK = 0.002             # m: on a touch the hand's target back up to where the hand is and this far over it
SET_LEAN = 10.0              # deg: the ring's axis this far over level when it is set down (HOLD_TILT in the
                             # holder): the hand turns about the ring's top on the way over the table (the pads hold
                             # the ring as on a hinge about its top's tangent: at HOLD_TILT keys landing under it,
                             # pushing up 0.2-0.4 N, turned it 40 deg in the pads and out of them; hung nearly plumb,
                             # it takes their push through the pinch)
LAY_V = 0.005                # m/s along -n_h while the keys are laid down (``_lay``), and down at SET_SLOW at most:
LAY_F = 0.35                 # N: the slower the more the hand is pushed up since the keys were over the table, not at
                             # all from LAY_F (the keys' weight on the table is 0.3 N of it; upright on it, they are
                             # pushed along their length; drawn along on their tips, they lie down)
LAY_X = 0.090                # m along -n_h at most
LAY_TURN_DEG = 20.0          # deg: the ring turned this far in the pads: it is let go where it is
LAY_HOLD_STEPS = 4           # control steps: the lay ends on a change of SET_N at the hand only when it lasts this long
                             # (a key standing on its tip caught on the table and spiked the force for a step: the
                             # ring was let go 47 mm over the table)
HAND_CLEAR = 0.003           # m: the hand's lowest point over the table at least, all the way down (planned and moved)
OFF_FREE = 0.015             # m: let go, the hand back out this far the way it came in, the pads off the ring
END_HOLD = 8.0               # s: then held still (the episode ends once the chain rests: let go nearly plumb, the ring
                             # lands on the keys' bows and may settle for 5 s, propped on them)
KEY_TOUCH = 0.003            # m: straight down until the keys' lowest point is this far over the table
OFF_TILT = (0.0, 15.0, 30.0)   # deg: the pinch on the ring's top turned this far about the ring's tangent there
                               # (the wrist up, toward the robot's side), the first in reach
OFF_ABOVE = 0.060            # m: the hand this far out from the ring's top before it goes down onto it
OFF_S = 5.0                  # s, the way there

STATS: dict = {}             # per episode: what the threading met (the command line prints it with the verdict)


def _say(msg: str) -> None:
    print(f"add_keys_to_keyring: {msg}", flush=True)


def _pose(part) -> tuple[np.ndarray, np.ndarray]:
    return np1(part.entity.get_pos()).reshape(3), quat_to_mat(np1(part.entity.get_quat()).reshape(4))


def _f(t) -> float:
    return float(np1(t).reshape(-1)[0])


def _frame(phi: float, a: float, sigma: float) -> np.ndarray:
    """The threading frame's key rotation (ring frame) at ring angle phi and pitch a: the key's x up the passage's
    counter-clockwise tangent pitched a out of the ring's plane, its y -sigma radial."""
    t = np.array([-math.sin(phi), math.cos(phi), 0.0])
    x = math.cos(a) * t + math.sin(a) * EZ
    y = -sigma * np.array([math.cos(phi), math.sin(phi), 0.0])
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _rot_deg(q0, q1) -> float:
    R = quat_to_mat(q0).T @ quat_to_mat(q1)
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


def _hull(V, grow: float = 0.0):
    h = ConvexHull(V)
    return h.equations[:, :3], h.equations[:, 3] - grow, V.min(0) - grow, V.max(0) + grow


def _meet(e1, e2) -> bool:
    """Two convex pieces (``_hull``) overlap: their AABBs, then an LP for a common point."""
    A1, b1, lo1, hi1 = e1
    A2, b2, lo2, hi2 = e2
    if np.any(lo1 > hi2) or np.any(lo2 > hi1):
        return False
    r = linprog(np.zeros(3), A_ub=np.vstack([A1, A2]), b_ub=-np.concatenate([b1, b2]), bounds=[(None, None)] * 3,
                method="highs")
    return r.status == 0


class _Squeeze:
    """The finger targets of the expert's actions, rewritten while the key is in the hand.  ``Pilot.action`` stops
    each finger's target at the closed stop and the drive is a spring to its target (GRIP_KP): on a 2.5 mm plate the
    soft pads close to a 1.85-2.0 mm gap, each finger 0.9 mm from the stop, so 4.5 N.  While on, both targets are set
    ``newtons`` / GRIP_KP inside the fingers' measured mean opening (at most Q_PAST past the stop): each finger
    presses with ``newtons`` however far the pads sink, and the key stays sprung along the closing axis as before
    (the finger controller does not clip its targets; the task caps the drive at GRIP_FORCE).  With a floor instead
    (``floor``) the expert's own targets stand until the fingers' force falls under it."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot
        self.kp = float(getattr(env, "GRIP_KP", None) or 4000.0)
        self.dof = int(env.robot.gripper.dof)
        self.sign = torch.tensor([1.0 if float(h) > 0 else -1.0 for h in np1(env.robot.gripper.q_hi)])
        self.newtons, self.low, self.lost = None, None, False
        self.h_lay, self.is_off = None, False

    def on(self, newtons: float | None = None, start: float | None = None) -> None:
        """Squeeze with ``newtons`` per finger (SQUEEZE_FIRM_N), from ``start`` (N, the fingers' force now) up over
        SQUEEZE_RAMP_S."""
        self.newtons, self.k, self.low = float(SQUEEZE_FIRM_N if newtons is None else newtons), 0, None
        self.start = self.newtons if start is None else min(float(start), self.newtons)

    def floor(self, newtons: float, low: float, steps: int, thick: float = 0.0, part=None) -> None:
        """While no squeeze is on: once the weaker finger has read under ``low`` N for ``steps`` control steps in a
        row, both targets go ``newtons`` / GRIP_KP inside the fingers' mean opening at this call (if tighter than
        the expert's) and stay there, once, never under g_min (the key's thickness ``thick`` less 2 PAD_SINK);
        ``lost`` once, for TAKE_LOST_S after that, the weaker finger has read under ``low`` and the key ``part`` has
        slid in the hand over TAKE_SLIDE (``_slide``) at every control step."""
        self.low, self.q_low, self.n_low = ((float(newtons), float(low), int(steps)) if low > 0 else None), None, 0
        self.q_close = self._q()
        self.q_min = max(0.0, (thick - 2.0 * PAD_SINK + self.pilot.pad_t - self.pilot.q_c) / 2.0) if thick else 0.0
        self.n_after, self.lost = 0, False
        self.part, self.n_slide = part, 0
        self.at = deque(maxlen=int(round(TAKE_LOST_S / self.env.control_dt)) + 1)
        self.h_lay, self.is_off = None, False

    def lift(self, h_lay: float) -> None:
        """The lift begins, the key's lowest point ``h_lay`` (m, ``_over_sheet``) over the sheet."""
        self.h_lay, self.is_off = float(h_lay), False

    def _off(self) -> bool:
        """The key off the sheet in the lift (its lowest point KEY_OFF over where it lay); the slide's window starts
        again there, so ``_slide`` is the lift's alone."""
        if self.h_lay is None or self.part is None:
            return False
        if not self.is_off and _over_sheet(self.env, self.part) - self.h_lay > KEY_OFF:
            self.is_off = True
            self.at.clear()
        return self.is_off

    def _slide(self) -> float:
        """mm/s: the grasp point's move on the key (in the key's frame) over the last TAKE_LOST_S (0 until then)."""
        if self.part is None:
            return 0.0
        p_k, R_k = _pose(self.part)
        self.at.append(R_k.T @ (self.pilot.grasp_now() - p_k))
        if len(self.at) < self.at.maxlen:
            return 0.0
        return float(np.linalg.norm(self.at[-1] - self.at[0])) * 1e3 / ((len(self.at) - 1) * self.env.control_dt)

    def _q(self) -> float:
        return float(np.abs(np1(self.env.robot.hand_ent.get_dofs_position()).reshape(-1)[-self.dof:]).mean())

    def off(self) -> None:
        self.newtons, self.low, self.lost = None, None, False

    def __call__(self, a: torch.Tensor) -> torch.Tensor:
        if self.newtons is None and self.low is None:
            return a
        if self.newtons is None:
            n, low, steps = self.low
            weak = min(_finger_forces(self.pilot))
            off = self._off()
            slide = self._slide()
            self.n_low = self.n_low + 1 if weak < low else 0
            if self.q_low is not None:
                self.n_after = self.n_after + 1 if weak < low and off else 0
                self.n_slide = self.n_slide + 1 if slide > TAKE_SLIDE and off else 0
                if not self.lost and min(self.n_after, self.n_slide) * self.env.control_dt >= TAKE_LOST_S - 1e-9:
                    self.lost = True
            elif self.n_low >= steps:
                self.q_low = max(self.q_min, self.q_close - n / self.kp)
            a = a.clone()
            own = float(torch.abs(a[-self.dof:]).min())
            q = max(self.q_min, own if self.q_low is None else min(own, self.q_low))
            a[-self.dof:] = (self.sign * q).to(a.dtype)
            return a
        self.k += 1
        n = self.start + (self.newtons - self.start) * min(1.0, self.k * self.env.control_dt / SQUEEZE_RAMP_S)
        q = float(np.abs(np1(self.env.robot.hand_ent.get_dofs_position()).reshape(-1)[-self.dof:]).mean())
        a = a.clone()
        a[-self.dof:] = (self.sign * max(-Q_PAST, q - n / self.kp)).to(a.dtype)
        return a


class _Arm:
    """The planning (no stepping) and the guarded moves of one episode."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot
        self.sq = _Squeeze(env, pilot)
        self.ent, self.link = env.robot.arm_ent, env.robot.arm_ctrl._link
        # the arm's last link, rigid with the wrist (the flange is on it): its collision geometry moves with the hand
        self.wrist_geoms = [g for lk in self.ent.links if lk.name == "link7" for g in lk.geoms]
        self.lo, self.hi = [np1(v).reshape(-1)[:7] for v in self.ent.get_dofs_limit()]
        self.held: list = []           # parts the hand carries (left out of the guards' 'other parts')
        self.watch_hold = False        # in a take, the guards stop on a pinch that did not hold (``_Squeeze.lost``)
        self.legs: list = []           # the take's way from its pinch (``pinch``), leg by leg (``_put_back``)
        self.pinch = None
        self.on_sheet = False          # the take's key on the sheet in the hand after a pinch that did not hold
        self.no_take: dict = {}        # per key, the (yaw, roll) of its pinches that did not hold (``plan_key``)
        self.flown: list = []          # the regrips and re-pinches flown, the key's pose then (``_flown``)
        self.steady = None             # the take's time from its close to a steady hold (``_steady``), s
        self.unsteady = None           # or why it had none
        self.keep = False              # the next push step keeps the key's pose as it is (``_Key.keep``)
        self.home = (pilot.grasp_now().copy(), np.asarray(pilot.origin_q, float).copy())
        self.q_home = self.joints()
        # the arm's links 2-6: their convex pieces in their link frames (the carry's clearance, by forward kinematics)
        self.arm_pieces, self.self_pieces = [], []
        for lk in self.ent.links:
            if lk.name in ("link2", "link3", "link4", "link5", "link6"):
                lp, lR = np1(lk.get_pos()).reshape(3), quat_to_mat(np1(lk.get_quat()).reshape(4))
                pcs = [(lk.idx_local, (np1(g.get_verts()).reshape(-1, 3) - lp) @ lR) for g in lk.geoms]
                self.arm_pieces += pcs
                if lk.name in ("link2", "link3", "link4"):        # the hand kept ARM_SELF off these
                    self.self_pieces += pcs
        self.ring0 = _pose(env.ring)   # the ring as the holder has it at the start

    # ── reach ──
    def joints(self) -> np.ndarray:
        return np1(self.ent.get_dofs_position()).reshape(-1)[:7]

    def ik(self, gp, q, seed):
        wp = self.pilot.wrist_for(gp, q)
        qs, err = self.ent.inverse_kinematics(link=self.link, pos=torch.tensor(wp, dtype=torch.float32),
                                              quat=torch.tensor(np.asarray(q), dtype=torch.float32),
                                              init_qpos=torch.tensor(np.asarray(seed, dtype=np.float32)),
                                              max_samples=1, max_solver_iters=60, return_error=True)
        e = np1(err).reshape(-1)
        return np1(qs).reshape(-1)[:7], float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def chain(self, poses, q0=None, near: float = 0.03) -> dict:
        """IK along poses [(grasp point, quat)] from joints q0 (default the present ones), each from the last:
        every pose within 2 mm and 1.5 deg, every joint ``near`` rad inside its limits (a joint that starts closer
        may not come closer)."""
        qc = self.joints() if q0 is None else np.array(q0, float)
        need = np.minimum(near, np.minimum(qc - self.lo, self.hi - qc) - 1e-3)
        marg = 9.0
        for i, (gp, q) in enumerate(poses):
            qn, e_p, e_r = self.ik(gp, q, qc)
            m = np.minimum(qn - self.lo, self.hi - qn)
            if e_p > 0.002 or e_r > math.radians(1.5) or (m < need).any():
                return dict(ok=False, at=i, q=qc, margin=marg, joint=int(np.argmin(m - need)))
            need = np.maximum(need, np.minimum(near, m - 1e-3))
            qc, marg = qn, min(marg, float(m.min()))
        return dict(ok=True, at=len(poses), q=qc, margin=marg)

    def fk(self, qj):
        """The grasp point and the wrist's quat at arm joints qj (forward kinematics; the scene is left as it is)."""
        lp, lq = self.ent.forward_kinematics(torch.tensor(np.asarray(qj, dtype=np.float32)),
                                             links_idx_local=[self.link.idx_local])
        lp, lq = np1(lp).reshape(3), np1(lq).reshape(4)
        return lp + quat_to_mat(lq) @ self.pilot.grasp_w, lq

    def track(self, poses, seconds: float, q0, settle: int = 40) -> list:
        """The arm's joints, one set per control step, as ``path`` drives it along ``poses`` [(grasp point, quat)]
        over ``seconds`` from joints q0, then as ``settle`` holds the last pose (its trim integrating the error left,
        up to ``settle`` steps): the arm controller's own IK (its posture, limits and step size) run offline, each
        step from the joints the last one commanded."""
        ctrl, pilot = self.env.robot.arm_ctrl, self.pilot
        full = np1(self.ent.get_dofs_position()).reshape(-1).astype(np.float64)
        qc, trim = np.asarray(q0, float), pilot.trim.copy()
        pts = [self.fk(qc)] + list(poses)
        n, m = max(1, int(seconds / self.env.control_dt)), len(pts) - 1
        out = []
        for k in range(n + settle):
            f = smooth(min(1.0, (k + 1) / n)) * m
            j = min(int(f), m - 1)
            u = f - j
            gp, q = pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u, slerp(pts[j][1], pts[j + 1][1], u)
            full[:7] = qc
            qn = ctrl._backend.solve_targets(
                q_init=torch.tensor(full[None], dtype=torch.float32),
                pos_tgt=torch.tensor(pilot.wrist_for(gp + pilot.bias + trim, q)[None], dtype=torch.float32),
                quat_tgt=torch.tensor(np.asarray(q, float)[None], dtype=torch.float32),
                iterations=ctrl.mink_substeps, integration_dt=ctrl._integration_dt)
            qc = np1(qn).reshape(-1)[:7].astype(float)
            out.append(qc)
            if k >= n - 1:
                e = self.fk(qc)[0] - gp
                if float(np.linalg.norm(e)) < 0.0007:
                    break
                if float(np.linalg.norm(e)) < 0.004:
                    trim = trim - 0.15 * e
        return out

    def joint_path(self, q0, q1, seconds: float) -> dict:
        """The straight line in joint space from q0 to q1, at most JSTEP of any joint apart, as poses (forward
        kinematics), and the arm's joints as the controller takes it along them over ``seconds`` (``track``): ok if
        they end on q1's pose (2 mm, 1.5 deg) and every joint stays JOINT_NEAR inside its limits (one that starts
        closer may not come closer)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, math.ceil(math.degrees(float(np.abs(q1 - q0).max())) / JSTEP))
        poses = [self.fk(q0 + (q1 - q0) * s) for s in np.linspace(1.0 / n, 1.0, n)]
        qs = self.track(poses, seconds, q0)
        need = np.minimum(JOINT_NEAR, np.minimum(q0 - self.lo, self.hi - q0) - 1e-3)
        out = next(((k, int(np.argmin(np.minimum(qj - self.lo, self.hi - qj) - need))) for k, qj in enumerate(qs)
                    if (np.minimum(qj - self.lo, self.hi - qj) < need).any()), None)
        gp, q = self.fk(qs[-1])
        e_p, e_r = float(np.linalg.norm(gp - poses[-1][0])), _rot_deg(q, poses[-1][1])
        why = None
        if out is not None:
            why = f"the arm would leave joint {out[1] + 1}'s range (step {out[0]} of {len(qs)})"
        elif e_p > 0.002 or e_r > 1.5:
            why = f"the arm would not arrive ({e_p * 1e3:.1f} mm, {e_r:.1f} deg off)"
        return dict(poses=poses, qs=qs, q_end=qs[-1], ok=why is None, why=why)

    def arm_hit(self, qs, skip=()):
        """The first of the joint sets qs where a convex piece of the arm's links 2-6 (forward kinematics) comes within
        ARM_CLEAR of the ring, the holder, the platform, the riser or a key (but those in ``skip``), or of the table,
        or one of links 2-4 within ARM_SELF of the hand (its pieces and those it holds; the arm folded back on
        itself: link 2 met a finger at 512 N on a way to the pinch): (index, what) or None."""
        env = self.env
        obs = []
        for name, part in [("the ring", env.ring), ("the holder", env.holder), ("the platform", env.platform),
                           ("the riser", env.riser), *env.keys.items()]:
            if part not in skip:
                obs += [(name if part is not env.holder else f"the holder ({g.link.name}, piece {i})",
                         _hull(np1(g.get_verts()).reshape(-1, 3))) for i, g in enumerate(part.entity.geoms)]
        hand = [V for _, V in self.shape(self.held)]
        Vh = np.concatenate(hand)
        ch = 0.5 * (Vh.min(0) + Vh.max(0))
        rh = float(np.linalg.norm(Vh - ch, axis=1).max())
        iw = self.link.idx_local
        for k, qj in enumerate(qs):
            lp, lq = self.ent.forward_kinematics(torch.tensor(np.asarray(qj, dtype=np.float32)))
            lp, lq = np1(lp).reshape(-1, 3), np1(lq).reshape(-1, 4)
            Rw = quat_to_mat(lq[iw])
            cw = lp[iw] + Rw @ ch
            for i, V in self.self_pieces:
                W = lp[i] + V @ quat_to_mat(lq[i]).T
                cv = 0.5 * (W.min(0) + W.max(0))
                if float(np.linalg.norm(cv - cw)) < rh + float(np.linalg.norm(W - cv, axis=1).max()) + ARM_SELF:
                    e = _hull(W, ARM_SELF)
                    if any(_meet(e, _hull(lp[iw] + H @ Rw.T)) for H in hand):
                        return k, "the hand"
            for i, V in self.arm_pieces:
                W = lp[i] + V @ quat_to_mat(lq[i]).T
                if W[:, 2].min() < pp.TABLE_Z + ARM_CLEAR:
                    return k, "the table"
                e = _hull(W, ARM_CLEAR)
                for name, o in obs:
                    if _meet(e, o):
                        return k, name
        return None

    @staticmethod
    def dens(poses, deg: float = 8.0, mm: float = 25.0) -> list:
        """The poses with poses slerped in between, at most deg and mm apart (the first pose left out)."""
        out = []
        for (p0, q0), (p1, q1) in zip(poses[:-1], poses[1:], strict=True):
            p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
            n = max(1, math.ceil(_rot_deg(q0, q1) / deg), math.ceil(np.linalg.norm(p1 - p0) * 1e3 / mm))
            out += [(p0 + (p1 - p0) * s, slerp(q0, q1, s)) for s in np.linspace(1.0 / n, 1.0, n)]
        return out

    def twist(self, a, b, w, k: int, deg: float = 8.0, mm: float = 25.0) -> list:
        """Poses from a = (grasp point, quat) to b (a left out): the turn from a to b split into a twist about the
        world axis w and a swing about an axis square to it; the wrist turned the twist plus k full turns about w, the
        swing slerped (well defined with the closing axis along w, as in the side pinch)."""
        (p0, q0), (p1, q1) = a, b
        p0, p1, w = np.asarray(p0, float), np.asarray(p1, float), unit(w)
        R1 = quat_to_mat(q1)
        r = mat_to_quat(R1 @ quat_to_mat(q0).T)
        th0 = 2.0 * math.atan2(float(np.asarray(r[1:], float) @ w), float(r[0]))
        th0 = (th0 + math.pi) % (2.0 * math.pi) - math.pi
        th = th0 + 2.0 * math.pi * k
        q_res = mat_to_quat(axis_angle(w, -th0) @ R1)
        n = max(1, math.ceil(abs(math.degrees(th)) / deg), math.ceil(_rot_deg(q0, q_res) / deg),
                math.ceil(np.linalg.norm(p1 - p0) * 1e3 / mm))
        return [(p0 + (p1 - p0) * s, mat_to_quat(axis_angle(w, th * s) @ quat_to_mat(slerp(q0, q_res, s))))
                for s in np.linspace(1.0 / n, 1.0, n)]

    # ── clearance ──
    def shape(self, held=()) -> list:
        """The hand's convex pieces (the fingers as they are now), the wrist link's and those of parts it holds,
        each as vertices in the wrist frame."""
        pw, qw = self.pilot._wrist()
        Rw = quat_to_mat(qw)
        geoms = list(self.env.robot.hand_ent.geoms) + list(getattr(self.link, "geoms", [])) + self.wrist_geoms
        out = [("hand", (np1(g.get_verts()).reshape(-1, 3) - pw) @ Rw) for g in geoms]
        names = {id(self.env.ring): "ring", **{id(k): t for t, k in self.env.keys.items()}}
        for part in held:
            out += [(f"held {names.get(id(part), 'part')}", (np1(g.get_verts()).reshape(-1, 3) - pw) @ Rw)
                    for g in part.entity.geoms]
        return out

    def shape_at(self, part, gp, q) -> list:
        """The hand's convex pieces (the fingers as they are now) and those of ``part`` as it will sit in the hand
        once it is pinched at (gp, q) where it lies, each as vertices in the wrist frame."""
        pw = self.pilot.wrist_for(np.asarray(gp) + self.pilot.bias + self.pilot.trim, q)
        Rw = quat_to_mat(q)
        return self.shape() + [("held", (np1(g.get_verts()).reshape(-1, 3) - pw) @ Rw) for g in part.entity.geoms]

    def place(self, shape, gp, q) -> list:
        pw = self.pilot.wrist_for(np.asarray(gp) + self.pilot.bias + self.pilot.trim, q)
        Rw = quat_to_mat(q)
        return [(lab, pw + V @ Rw.T) for lab, V in shape]

    def collide(self, shape, poses, margin: float = 0.003, held_margin: float = 0.002, skip=(), table: float = 0.002):
        """The first pose of ``poses`` where a piece of ``shape`` (grown by margin, held parts' by held_margin)
        meets the ring, the holder, a key, the platform or the riser (but those in ``skip``), or comes within
        ``table`` of the table: (pose index, piece, what) or None."""
        env = self.env
        obs = []
        for name, part in [("the ring", env.ring), ("the holder", env.holder), ("the platform", env.platform),
                           ("the riser", env.riser), *env.keys.items()]:
            if part not in skip:
                obs += [(name if part is not env.holder else f"the holder ({g.link.name}, piece {i})",
                         _hull(np1(g.get_verts()).reshape(-1, 3))) for i, g in enumerate(part.entity.geoms)]
        for k, (gp, q) in enumerate(poses):
            for lab, V in self.place(shape, gp, q):
                if V[:, 2].min() < pp.TABLE_Z + table:
                    return k, lab, "the table"
                e = _hull(V, margin if lab == "hand" else held_margin)
                for name, o in obs:
                    if _meet(e, o):
                        return k, lab, name
        return None

    # ── guarded moves ──
    def ring_moved(self) -> str | None:
        """The ring MEASURED RING_SHIFT_MM off its pose at the start, or its axis turned RING_TILT_DEG (not while the
        hand holds it)."""
        if self.env.ring in self.held:
            return None
        (p, R), (p0, R0) = _pose(self.env.ring), self.ring0
        dp = float(np.linalg.norm(p - p0)) * 1e3
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 2] @ R0[:, 2])))))
        if dp > RING_SHIFT_MM or tilt > RING_TILT_DEG:
            return f"the ring moved {dp:.1f} mm and {tilt:.1f} deg in its holder"
        return None

    def tripped(self, f_hand: float | None) -> str | None:
        env = self.env
        if self.watch_hold and self.sq.lost:
            return HOLD_LOST
        why = self.ring_moved()
        if why:
            return why
        if f_hand is not None:
            fh = float(np.linalg.norm(self.pilot.hand_force()))
            if fh > f_hand:
                return f"{fh:.1f} N at the hand"
        for what, parts, lim in (("the ring", [env.ring], PARTS_N), ("the holder", [env.holder], PARTS_N),
                                 ("a key", [k for k in env.keys.values() if k not in self.held], KEYS_N)):
            if what == "the ring" and env.ring in self.held:
                continue
            v = _f(env.robot_on(parts)) if parts else 0.0
            if v > lim:
                return f"{v:.2f} N on {what}"
        return None

    def back_off(self, at, s0: float, s1: float, g, seconds: float = 0.5):
        """A trip's way back: the target from at(s0) to at(s1) (smoothstep) over ``seconds``, then held as long, in
        plain steps (settled on, as ``Pilot.move`` does, the trim winds up against whatever holds the arm: a link
        on a key went on at 50 N for 4 s)."""
        n = max(1, int(seconds / self.env.control_dt))
        for k in range(2 * n):
            yield self.pilot.action(*at(s0 + (s1 - s0) * smooth(min(1.0, (k + 1) / n))), g)

    def move(self, p0, p1, q0, q1, g, seconds: float, f_hand: float | None = APPROACH_N, back: float = 0.005):
        """Smoothstep from (p0, q0) to (p1, q1); on a trip, back ``back`` the way it came, the wrist turned back in
        step (all the way to (p0, q0) if it came less far, or only turned; ``back_off``): returns the trip or None."""
        pilot, n = self.pilot, max(1, int(seconds / self.env.control_dt))
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        for k in range(n):
            s = smooth((k + 1) / n)
            yield pilot.action(p0 + (p1 - p0) * s, slerp(q0, q1, s), g)
            why = self.tripped(f_hand)
            if why:
                yield from self.back_off(lambda u: (p0 + (p1 - p0) * u, slerp(q0, q1, u)), s,
                                         max(0.0, s - back / L) if L > 1e-6 else 0.0, g)
                return why
        return None

    def path(self, poses, seconds: float, g, f_hand: float | None = APPROACH_N, back: float = 0.005):
        """Along dense poses from the last target (smoothstep along them); on a trip, back ``back`` the way it came
        (``back_off``)."""
        pilot = self.pilot
        pts = [(pilot.last_p.copy(), pilot.last_q.copy())] + list(poses)
        n, m = max(1, int(seconds / self.env.control_dt)), len(pts) - 1
        for k in range(n):
            x = smooth((k + 1) / n) * m
            j = min(int(x), m - 1)
            u = x - j
            p, q = pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u, slerp(pts[j][1], pts[j + 1][1], u)
            yield pilot.action(p, q, g)
            why = self.tripped(f_hand)
            if why:
                d = p - pts[max(0, j - 1)][0]
                L = float(np.linalg.norm(d))
                p1 = p - d / L * min(back, L) if L > 1e-6 else p
                yield from self.back_off(lambda u, p=p, p1=p1, q=q: (p + (p1 - p) * u, q), 0.0, 1.0, g)
                return why
        return None

    def settle(self, p, q, g, f_hand: float | None = APPROACH_N, timeout: float = 2.0, ki: float = 0.15):
        """Hold (p, q) until the grasp point is within 0.7 mm and the wrist 0.5 deg of it for 4 steps (or timeout);
        in free space the remaining error is integrated into the pilot's trim, as ``Pilot.reach``."""
        pilot, ok = self.pilot, 0
        for _ in range(max(1, int(timeout / self.env.control_dt))):
            yield pilot.action(p, q, g)
            why = self.tripped(f_hand)
            if why:
                return why
            e = pilot.grasp_now() - p - pilot.bias
            if np.linalg.norm(e) < 0.004 and np.linalg.norm(pilot.hand_force()) < 0.5:
                pilot.trim = pilot.trim - ki * e
            ok = ok + 1 if (np.linalg.norm(e) < 0.0007 and pilot.rot_err(q) < math.radians(0.5)) else 0
            if ok >= 4:
                return None
        return None


class _Key:
    """Key ``tok`` in the hand: its pose relative to the wrist (re-measured each step) and the hand pose that puts
    it in the threading frame with its bow's end (FB: the bow's end on the face -sigma z) at ring angle phi, z off
    the coils' meeting plane (the ring's frame), ``radial`` m outward of the coils' centre-line."""

    def __init__(self, env, pilot: Pilot, tok: str, sigma: float, in_hand: bool = True):
        self.env, self.pilot, self.tok, self.part, self.sigma = env, pilot, tok, env.keys[tok], sigma
        a = pp.KEY_ASSETS[tok]
        self.xf = pp.KEY_HOLE[a][0] - K.KEY_BRIDGE[a]
        self.t = 2.0 * pp.KEY_HALF_T[a]
        self.zf = sigma * self.t / 2          # FB on the leading face (the coils first bear there)
        self.lead = math.degrees(self.t / pp.RING_R)     # deg round the passage from the trailing face to it
        self.weight = float(np1(self.part.entity.get_mass()).reshape(-1)[0]) * 9.81
        self.radial, self.dz, self.D = 0.0, 0.0, np.eye(3)
        self.hist: deque = deque(maxlen=max(2, int(round(SLIP_WINDOW / env.control_dt)) + 1))
        p_k, R_k = _pose(self.part)
        self.y0 = float((R_k.T @ (pilot.grasp_now() - p_k))[1])      # the grasp's line along the key (key frame)
        if in_hand:
            self.measure()
            self.rebase()

    def line(self) -> float:
        """The re-pinch's grasp point across the key (its y): the take's line."""
        return self.y0

    def station(self) -> float:
        """The re-pinch's grasp point along the key (its x): the fingertips DEEP_CLEAR over the top coil's free
        end at full lift, the pads from just past the hole to the blade's end."""
        a = pp.KEY_ASSETS[self.tok]
        return pp.KEY_HOLE[a][0] + K.OPEN_GAP + K.COIL_T + DEEP_CLEAR + self.pilot.tip_reach

    def measure(self) -> None:
        p_k, R_k = _pose(self.part)
        R_w = quat_to_mat(self.pilot._wrist()[1])
        self.R_wk, self.p_wk = R_w.T @ R_k, R_w.T @ (p_k - self.pilot.grasp_now())

    def hand_at(self, phi: float, a: float, z: float, R_wk=None, p_wk=None, ring=None):
        R_wk = self.R_wk if R_wk is None else R_wk
        p_wk = self.p_wk if p_wk is None else p_wk
        rp, rR = _pose(self.env.ring) if ring is None else ring
        Rk = _frame(phi, a, self.sigma) @ self.D
        r = pp.RING_R + self.radial
        fb = np.array([r * math.cos(phi), r * math.sin(phi), z + self.dz])
        p_k = rp + rR @ (fb - Rk @ np.array([self.xf, 0.0, self.zf]))
        R_w = rR @ Rk @ R_wk.T
        return p_k - R_w @ p_wk, mat_to_quat(R_w)

    def keep(self, phi: float, a: float, z: float, ring=None) -> None:
        """After a regrip or a re-pinch: the key's MEASURED turn off the threading frame at (phi, a) and its FB's
        radial and axial offsets (off z) kept in ``hand_at`` from here on, its pose there as the coils hold it, not
        put back onto the frame in one step."""
        rR = (_pose(self.env.ring) if ring is None else ring)[1]
        self.D = _frame(phi, a, self.sigma).T @ rR.T @ _pose(self.part)[1]
        fb = self.fb(ring)
        self.radial, self.dz = math.hypot(fb[0], fb[1]) - pp.RING_R, float(fb[2]) - z

    def fb(self, ring=None) -> np.ndarray:
        """FB in the ring's frame (measured)."""
        rp, rR = _pose(self.env.ring) if ring is None else ring
        kp, kR = _pose(self.part)
        return rR.T @ (kp + kR @ np.array([self.xf, 0.0, self.zf]) - rp)

    def depth(self) -> float:
        """FB's depth past the top coil's free end round the passage (deg, negative before it)."""
        fb = self.fb()
        d = (K.END_A_DEG - math.degrees(math.atan2(fb[1], fb[0]))) % 360.0
        return d - 360.0 if d > 300.0 else d

    def pitch(self) -> float:
        return math.asin(max(-1.0, min(1.0, float((_pose(self.env.ring)[1].T @ _pose(self.part)[1][:, 0])[2]))))

    def load(self, filtered: bool = False, drawn=None) -> tuple[float, float]:
        """The force of the key on the hand less its weight (what the ring puts on it) and less ``drawn``, the force
        the hand draws it with on purpose: its magnitude in the key's plane and along its normal (N); ``filtered``:
        the wrist force averaged over the last 10 ms."""
        f = (np1(self.env._wrist_buf.mean(dim=1)).reshape(-1)[:3] if filtered else self.pilot.hand_force()) + \
            EZ * self.weight
        if drawn is not None:
            f = f + drawn
        R_k = _pose(self.part)[1]
        return float(np.linalg.norm(R_k[:, :2].T @ f)), abs(float(R_k[:, 2] @ f))

    def slip(self, ref: np.ndarray | None = None) -> float:
        """How far the key has turned in the hand since ``ref`` (by default the one ``rebase`` set) (deg)."""
        c = (np.trace((self.ref if ref is None else ref).T @ self.R_wk) - 1.0) / 2.0
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    def rebase(self) -> None:
        """The key's present turn and place in the hand as the slip guards' reference."""
        self.ref, self.p_ref = self.R_wk.copy(), self.p_wk.copy()
        self.hist.clear()

    def slipping(self, t: float, load: float, rate: bool = True) -> str | None:
        """The push's slip guard: the turn in the hand past SLIP_DEG, or growing faster than SLIP_RATE over the
        last SLIP_WINDOW while the load stayed within LOAD_STEADY and at SLIP_LOAD or more."""
        s = self.slip()
        self.hist.append((t, s, load))
        if s > SLIP_DEG:
            return f"the key turned {s:.1f} deg in the hand"
        if not rate:
            return None
        t0, s0, _ = self.hist[0]
        loads = [h[2] for h in self.hist]
        if t - t0 >= SLIP_WINDOW - 1e-6 and s - s0 > SLIP_RATE * (t - t0) and max(loads) - min(loads) < LOAD_STEADY \
                and min(loads) >= SLIP_LOAD:
            return f"the key turned {s - s0:.1f} deg in {t - t0:.2f} s at a steady {load:.1f} N"
        return None


def _held(pilot: Pilot) -> bool:
    return min(_finger_forces(pilot)) > HELD_N


def _steady(x: _Arm, g: float, s: float):
    """The take's test before the lift, at the pinch on the sheet: held until the weaker finger has read
    over TAKE_FLOOR_N for TAKE_FLOOR_STEPS control steps in a row, for up to ``s`` s (TAKE_HELD_S); once the floor
    has acted (``_Squeeze.floor``), TAKE_FLOOR_STEPS in a row under it end the wait as not held.  Returns whether it
    held (``_Arm.steady``: the time it took, s, or None; ``_Arm.unsteady``: why not)."""
    pilot, n, low, k = x.pilot, 0, 0, 0
    steps = int(round(s / x.env.control_dt))
    while True:
        weak = min(_finger_forces(pilot))
        n = n + 1 if weak > TAKE_FLOOR_N else 0
        low = low + 1 if x.sq.q_low is not None and weak < TAKE_FLOOR_N else 0
        if n >= TAKE_FLOOR_STEPS:
            x.steady, x.unsteady = round(k * x.env.control_dt, 3), None
            return True
        if low >= TAKE_FLOOR_STEPS or k >= steps:
            x.steady = None
            x.unsteady = (f"the weaker finger under {TAKE_FLOOR_N:g} N for {TAKE_FLOOR_STEPS} steps after the floor"
                          if low >= TAKE_FLOOR_STEPS else f"no steady hold in {s:g} s")
            return False
        yield pilot.action(pilot.last_p.copy(), pilot.last_q.copy(), g)
        k += 1


def _held_over(pilot: Pilot, g: float, s: float):
    """``_held`` re-read for up to ``s`` s at the last pose (TAKE_HELD_S): the key is in the hand once the weaker
    finger reads over HELD_N at a control step."""
    best = min(_finger_forces(pilot))
    for _ in range(int(round(s / pilot.env.control_dt))):
        if best > HELD_N:
            break
        yield pilot.action(pilot.last_p.copy(), pilot.last_q.copy(), g)
        best = max(best, min(_finger_forces(pilot)))
    return best > HELD_N


def _overload(pilot: Pilot) -> str | None:
    """The passage's guard on the hand: over HAND_GUARD_N at the hand or FINGER_CAP_N on a finger."""
    fh, ff = float(np.linalg.norm(pilot.hand_force())), max(_finger_forces(pilot))
    if fh > HAND_GUARD_N or ff > FINGER_CAP_N:
        return f"{fh:.1f} N at the hand and {ff:.1f} N on a finger"
    return None


def _let_off(x: _Arm, g_open: float):
    """After an overload: the hand's target to where it is (its yield dropped), the fingers open to ``g_open`` and
    the hand LET_OFF back along its approach, unguarded."""
    pilot = x.pilot
    x.sq.off()
    pilot.bias = np.zeros(3)
    p, q = pilot.grasp_now(), np.asarray(pilot._wrist()[1], float)
    yield from move_gap(pilot, p, q, pilot.gap_now(), g_open, 0.3)
    x.held = []
    back = p - quat_to_mat(q) @ pilot.approach_w * LET_OFF
    n = max(1, int(0.3 / pilot.env.control_dt))
    for k in range(n):
        yield pilot.action(p + (back - p) * smooth((k + 1) / n), q, g_open)
    pilot.grip_gap = g_open


def _guarded(x: _Arm, steps, g_open: float):
    """``steps`` (a generator of actions) with the passage's guard (``_overload``) after each: on it the hand lets
    the key go (``_let_off``).  Returns (the generator's value, None) or (None, why)."""
    while True:
        try:
            a = next(steps)
        except StopIteration as e:
            return e.value, None
        yield a
        why = _overload(x.pilot)
        if why:
            steps.close()
            yield from _let_off(x, g_open)
            return None, why


def _stat(tok: str) -> dict:
    return STATS.setdefault(tok, dict(stops=[], in_plane_peak_N=0.0, normal_peak_N=0.0, in_plane_sum_N=0.0,
                                      n=0))


# ── 1: the slide ─────────────────────────────────────────────────────────────────────────────────────────────────
def _sheet(env):
    """The sheet's top centre, the edge's outward normal (level) and a point on the edge."""
    c, R = env.sheet_frame()
    c, R = np1(c).reshape(3), np1(R).reshape(3, 3)
    n_e = unit(R[:, 1] * np.array([1.0, 1.0, 0.0]))
    return c, n_e, c + pp.PLATFORM_HALF * n_e


def _body(part, x: float, y: float = 0.0) -> np.ndarray:
    p, R = _pose(part)
    return p + R @ np.array([x, y, 0.0])


def _overhang(env, tok: str) -> float:
    _, n_e, edge = _sheet(env)
    return float((_body(env.keys[tok], SLIDE[tok]["half"]) - edge) @ n_e)


def _across(x: _Arm, tok: str, n_e):
    """The fob's slide: the wrist with its closing axis along the drag, of the two senses the one whose IK chain (over
    the press point, on it, at the drag's end) gets furthest, then keeps the joints furthest inside their limits.  The
    closed fingertips' line (3.6 x 26 mm) is then across the fob at its press point, not along the drag: lying on its
    cap the fob rocked about the cap's end under a line along it, 0-12 N on the sheet, and slipped 5-7 mm back in a
    stroke."""
    env, pilot = x.env, x.pilot
    k, part = SLIDE[tok], env.keys[tok]
    tip = _body(part, k["press_x"])
    tip[2] = float(np1(part.entity.get_AABB()).reshape(2, 3)[1, 2])
    p = tip + EZ * pilot.tip_reach
    run = max(0.0, k["overhang"] - _overhang(env, tok))
    best = None
    for c in (1.0, -1.0):
        q = pilot.quat_for(-EZ, c * n_e)
        r = x.chain([(p + EZ * 0.03, q), (p, q), (p + n_e * run, q)])
        if best is None or (r["at"], r["margin"]) > best[0]:
            best = ((r["at"], r["margin"]), q)
    return best[1]


def slide_out(x: _Arm, tok: str):
    """Step 1 for key ``tok``: returns None, or why it stopped."""
    env, pilot = x.env, x.pilot
    k, part = SLIDE[tok], env.keys[tok]
    c, n_e, edge = _sheet(env)
    lat = np.cross(EZ, n_e)
    lat = lat if lat[0] >= 0 else -lat                 # the closing axis along the edge, toward +x (joint 7's room)
    q = pilot.quat_for(-EZ, lat)
    across = tok == "fob"
    if across:                                         # turned where the hand is first, guarded
        q = _across(x, tok, n_e)
        p0, q0 = pilot.last_p.copy(), pilot.last_q.copy()
        why = yield from x.move(p0, p0, q0, q, pilot.gap_now(), max(1.0, _rot_deg(q0, q) / 45.0))
        if why:
            return f"turning the hand for the slide: {why}"

    def done():
        return _overhang(env, tok) >= k["overhang"] - k["speed"] * 0.1

    def room():
        if not across:
            return float((edge - pilot.grasp_now()) @ n_e) - PAD_HALF + ROOM_PAST
        if float(np.linalg.norm(np1(env._wrist_buf.mean(dim=1)).reshape(-1)[:3])) > SLIDE_GUARD_N:
            return 0.0
        return float((edge - pilot.grasp_now()) @ n_e) - TIP_HALF - EDGE_CLEAR

    p = None
    for _ in range(STROKES):
        press = _body(part, k["press_x"])
        press[2] = float(np1(part.entity.get_AABB()).reshape(2, 3)[1, 2])
        p = yield from press_slide(pilot, press, q, n_e, k["speed"], PRESS_N, done, 14.0, room=room,
                                   approach=PRESS_APPROACH)
        p = yield from lift_off(pilot, p, q, 0.0, 0.020, 0.6)
        if done():
            break
    R = _pose(part)[1]
    if not done():
        return f"the slide left it {_overhang(env, tok) * 1e3:.1f} mm over the edge"
    if abs(R[2, 2]) < math.cos(math.radians(5.0)):
        return "the slide tipped it"
    return None


def go_home(x: _Arm):
    """After the slide: the hand up HOME_UP off the sheet and back to where the episode started, the way the slide's
    approach came, so that the take plans from there (from the slide's pose the way to the pinch can swing the arm
    through the holder, and that way's checks cover the hand only).  Returns None, or why it stopped."""
    pilot = x.pilot
    p, q = pilot.last_p.copy(), pilot.last_q.copy()
    hp, hq = x.home
    if float(np.linalg.norm(p - hp)) < 0.02 and _rot_deg(q, hq) < 3.0:
        return None
    g = pilot.gap_now()
    up = p + EZ * HOME_UP
    why = yield from x.move(p, up, q, q, g, 0.8)
    why = why or (yield from x.move(up, hp, q, hq, g, max(2.0, float(np.linalg.norm(hp - up)) / HOME_SPEED)))
    why = why or (yield from x.settle(hp, hq, g))
    return why


# ── 2: the plan ──────────────────────────────────────────────────────────────────────────────────────────────────
def _g_open(tok: str) -> float:
    """The fingers' gap before they close on key ``tok`` (FACE_CLEAR off each face)."""
    return 2.0 * pp.KEY_HALF_T[pp.KEY_ASSETS[tok]] + 2.0 * FACE_CLEAR


def _pinch_pose(x: _Arm, tok: str, sc: float, yaw: float = 0.0, lean=None):
    """The side face pinch of key ``tok``'s overhang, the closing axis sc * up, the approach turned ``yaw`` deg about
    the vertical from the edge's inward normal, the hand's back toward ``lean`` (along the edge): the grasp point on
    the key's centre line, at its mid-plane, the nearest fingertip corner EDGE_CLEAR before the edge.  Returns (grasp
    point, quat, open gap, the key's rotation and position in the wrist frame)."""
    env, pilot = x.env, x.pilot
    part = env.keys[tok]
    c, n_e, edge = _sheet(env)
    p_k, R_k = _pose(part)
    xk = unit(R_k[:, 0] * np.array([1.0, 1.0, 0.0]))
    y = math.radians(yaw)
    a = -n_e if not yaw else -(n_e * math.cos(y) + lean * math.sin(y))
    d = EDGE_CLEAR + pilot.tip_reach * math.cos(y) + PAD_HALF * abs(math.sin(y))     # gp's way out from the edge
    s = (float((edge - p_k) @ n_e) + d) / max(1e-6, float(xk @ n_e))
    gp = p_k + xk * s
    gp[2] = p_k[2]
    q = pilot.quat_for(a, sc * EZ)
    g_open = _g_open(tok)
    R_w = quat_to_mat(q)
    return gp, q, g_open, R_w.T @ R_k, R_w.T @ (p_k - gp)


def _round_poses(key: _Key, mouth: float, rel: float, R_wk, p_wk) -> list:
    """The hand in front of the mouth, in at ZFB, every 5 deg of the slide to REL + 10, then every STEP deg of the
    push to PAST_B past the bottom coil's end."""
    e_a, a0 = math.radians(K.END_A_DEG), math.radians(PITCH)
    out = [key.hand_at(e_a + math.radians(mouth), a0, HOVER, R_wk, p_wk),
           key.hand_at(e_a + math.radians(mouth), a0, ZFB, R_wk, p_wk)]
    out += [key.hand_at(e_a - math.radians(d), a0, ZFB, R_wk, p_wk) for d in np.arange(-mouth + 5.0, rel + 10.01, 5.0)]
    d_end = (K.END_A_DEG - K.END_B_DEG) % 360.0 + PAST_B
    out += [key.hand_at(e_a - math.radians(d), math.pi / 2, 0.0, R_wk, p_wk)
            for d in list(np.arange(rel + 10.0 + STEP, d_end, STEP)) + [d_end]]
    return out


def _carry(x: _Arm, q0, ent: list, shape, part, seeds):
    """The carry in front of the mouth: a straight line in joint space from q0 to the IK at the hover pose ent[0] from
    each of ``seeds`` (every joint JOINT_NEAR inside its limits) that the arm's controller follows to its end
    (``joint_path``) and that is clear (the hand and the key it holds along its poses; the arm's links 2-6 at the
    controller's joints, ``arm_hit``); then the IK chain from the controller's last joints in and round (ent[1:]).
    Returns ((the carry's poses, the round's chain result, the controller's joints at ent[0]) for the one that gets
    furthest round, None) or (None, why the last one failed)."""
    best, whys = None, []
    for i, s0 in enumerate(seeds):
        qm, e_p, e_r = x.ik(*ent[0], s0)
        m = np.minimum(qm - x.lo, x.hi - qm)
        if e_p > 0.002 or e_r > math.radians(1.5) or float(m.min()) < JOINT_NEAR:
            whys.append(f"{i}: no IK at the mouth")
            continue
        jp = x.joint_path(q0, qm, CARRY_S)
        if not jp["ok"]:
            whys.append(f"{i}: {jp['why']}")
            continue
        hit = x.collide(shape, jp["poses"], skip=(part,))
        if hit:
            whys.append(f"{i}: the {hit[1]} meets {hit[2]} ({hit[0]} of {len(jp['poses'])})")
            continue
        qs = jp["qs"][::TRACK_EVERY] + [jp["q_end"]]
        hit = x.arm_hit(qs, skip=(part,))
        if hit:
            whys.append(f"{i}: the arm meets {hit[1]} ({hit[0]} of {len(qs)})")
            continue
        r = x.chain(x.dens(ent[:2]) + ent[2:], jp["q_end"])
        if best is None or (r["at"], r["margin"]) > (best[1]["at"], best[1]["margin"]):
            best = (jp["poses"], r, jp["q_end"])
    return (best, None) if best is not None else (None, "; ".join(whys))


def _way_in(x: _Arm, q0, b, then: list):
    """The way from the arm's joints q0 to the pose b = (grasp point, quat) and on along ``then``: a straight line in
    joint space to the IK at b from q0 (``joint_path``), then the IK chain along ``then`` from where the controller
    arrives: (the line's poses, the chain's result), or (None, why).  Driven along a line in Cartesian space through
    the large turn from the start pose to the side pinch, the controller's own IK, run each step from the arm's
    lagging joints, folded the arm back (joint 1 to -2 rad) and link 2 met a finger at 500 N, in four runs of four;
    the controller's model (``track``), run from the joints it commands, did not fold.  Along a line in joint space
    every pose's IK lies by the joints the arm has, and the arm keeps to its branch."""
    qb, e_p, e_r = x.ik(*b, q0)
    m = np.minimum(qb - x.lo, x.hi - qb)
    if e_p > 0.002 or e_r > math.radians(1.5) or float(m.min()) < JOINT_NEAR:
        return None, dict(at=0, why="no IK at the way in")
    jp = x.joint_path(q0, qb, PRE_S)
    if not jp["ok"]:
        return None, dict(at=0, why=jp["why"])
    r = x.chain(list(then), jp["q_end"])
    return (jp["poses"], r) if r["ok"] else (None, r)


def _to_pre_s(to_pre: list) -> float:
    """The take's way to the pinch: its duration (s)."""
    return PRE_S + 0.04 * max(0, len(to_pre) - 30)


def _seeds(x: _Arm, q) -> list:
    """IK seeds for a pose in front of the mouth: joints q, the start's, the middle of the range, and q with joint 7
    near either end of its range, two ways (a passage turns joint 7 most: from near one end it has the most room)."""
    q = np.asarray(q, float)
    ends = [np.concatenate([q[:6], [v]]) for v in (x.lo[6] + 2 * JOINT_NEAR, x.hi[6] - 2 * JOINT_NEAR,
                                                    x.lo[6] + 5 * JOINT_NEAR, x.hi[6] - 5 * JOINT_NEAR)]
    return [q, x.q_home, 0.5 * (x.lo + x.hi), *ends]


def plan_key(x: _Arm, tok: str):
    """Step 2: (the plan, a log of the candidates)."""
    env, pilot = x.env, x.pilot
    _, n_e, _ = _sheet(env)
    q_now = x.joints()
    shape, part = x.shape(), env.keys[tok]
    lat = np.cross(EZ, n_e)
    lat = lat if float(lat @ (_pose(env.ring)[0] - _pose(part)[0])) < 0 else -lat     # along the edge, off the ring
    best, log = None, []
    for yaw, sc in [(yw, sc) for yw in PINCH_YAW for sc in (1.0, -1.0)]:
        if (yaw, sc) in x.no_take.get(tok, ()):        # a pinch that did not hold is not flown again
            log.append(dict(sc=sc, yaw=yaw, skipped=HOLD_LOST))
            continue
        gp, q, g_open, R_wk, p_wk = _pinch_pose(x, tok, sc, yaw, lat)
        a = quat_to_mat(q) @ pilot.approach_w
        lift = gp + EZ * LIFT
        shape_k = x.shape_at(part, gp, q)
        ways_out = dict(out=n_e, side=unit(n_e + lat), up=EZ)
        for wo, d_out in CLEAR_OUT:
            v_out = ways_out[wo] * d_out
            out = lift + v_out
            up_out = x.dens([(gp + EZ * 0.004, q), (lift, q), (out, q)], mm=10.0)    # the key off the sheet: the
            hit = x.collide(shape_k, up_out, margin=0.001, skip=(part,))            # fingertips 2 mm off its edge
            if hit is None:
                break
        if hit:
            log.append(dict(sc=sc, yaw=yaw, lift=f"the {hit[1]} meets {hit[2]}", at=f"{hit[0]}/{len(up_out)}"))
            continue
        to_pre, q_lift = None, None
        for way, pre in (("side", gp + lat * SIDE), ("out", gp - a * PRE)):
            way_in = [(pre + (gp - pre) * s, q) for s in np.linspace(0.25, 1.0, 4)]
            if x.collide(shape, way_in, margin=0.001, skip=(part,)):
                log.append(dict(sc=sc, yaw=yaw, way=way, pinch=False, blocked=True))
                continue
            rest = x.dens([(pre, q), (gp, q), (lift, q), (out, q)])
            for via in (pre, pre + EZ * VIA, pre + EZ * 2 * VIA, pre + lat * VIA):
                down = x.dens([(via, q), (pre, q)]) if via is not pre else []
                to_pre, r1 = _way_in(x, q_now, (via, q), down + rest)
                if to_pre is not None and x.collide(shape, to_pre + down + [(pre, q)], skip=(part,)):
                    to_pre, r1 = None, dict(r1, blocked=True)
                if to_pre is None:
                    log.append(dict(sc=sc, yaw=yaw, way=way, pinch=False, at=r1.get("at"), joint=r1.get("joint"),
                                    blocked=r1.get("blocked", False), why=r1.get("why")))
                    continue
                to_pre = to_pre + down
                qs = x.track(to_pre, _to_pre_s(to_pre), q_now)          # the arm as the controller takes it to the
                qs += x.track([(gp, q)], 2.0, qs[-1])                    # pinch, up and out
                qs += x.track([(lift, q)], LIFT / LIFT_SPEED, qs[-1])
                qs += x.track([(out, q)], d_out / LIFT_SPEED, qs[-1])          # (v_out: d_out long)
                hit = x.arm_hit(qs[::TRACK_EVERY] + [qs[-1]], skip=(part,))
                if hit is None:
                    q_lift = qs[-1]
                    break
                log.append(dict(sc=sc, yaw=yaw, way=way, take=f"the arm meets {hit[1]}"))
                to_pre = None
            if to_pre is not None:
                break
        if to_pre is None:
            continue
        face = 1.0 if float(_pose(env.keys[tok])[1][2, 2]) > 0 else -1.0
        for sigma in (face, -face):
            key = _Key(env, pilot, tok, sigma, in_hand=False)
            si = 0 if sigma > 0 else 1
            mouth, rel = MOUTH[tok][si] + 1.0 - key.lead, REL[tok][si] + key.lead     # on the leading face
            ent = _round_poses(key, mouth, rel, R_wk, p_wk)
            n_round = len(ent) - 2
            n_in = 2 + len(np.arange(-mouth + 5.0, rel + 10.01, 5.0))
            c, why = _carry(x, q_lift, ent, shape_k, part, _seeds(x, q_lift))
            if c is None:
                log.append(dict(sc=sc, yaw=yaw, way=way, sigma=sigma, carry=why))
                continue
            poses, r2, qm = c
            got = n_round if r2["ok"] else r2["at"] - len(x.dens(ent[:2]))
            margin = min(r1["margin"], r2["margin"])
            log.append(dict(sc=sc, yaw=yaw, way=way, sigma=sigma, round=f"{max(0, got)}/{n_round}",
                            margin=round(margin, 3), joint=r2.get("joint"), q7=round(float(qm[6]), 2)))
            plan = dict(sc=sc, yaw=yaw, sigma=sigma, gp=gp, q=q, g_open=g_open, pre=pre, lift=lift, v_out=v_out,
                        to_pre=to_pre, carry=poses, q_mouth=qm, mouth=mouth, rel=rel, got=got, of=n_round, n_in=n_in,
                        margin=margin)
            if got == n_round and margin >= MARGIN_OK:
                return plan, log
            if best is None or (got, margin) > (best["got"], best["margin"]):
                best = plan
    return best, log


# ── 3: the pinch, the lift and the carry ─────────────────────────────────────────────────────────────────────────
def _close_again(x: _Arm, p, q, g_open: float):
    """A regrip's or a re-pinch's close on the key between the coils (SQUEEZE_N to the closed stop), guarded
    (``_guarded``): returns None (held) or why not."""
    pilot = x.pilot
    _, why = yield from _guarded(x, close_on_key(pilot, p, q, g_open, SQUEEZE_N), g_open)
    if why:
        return f"let it go: {why}"
    return None if _held(pilot) else "did not take the key"


HOLD_LOST = "the pinch did not hold"


def take(x: _Arm, tok: str, plan: dict):
    """``_take`` with a watch on the pinch (``_Arm.tripped``).  A pinch that did not hold leaves the key on the sheet
    with the hand still closed on it (``_Arm.on_sheet``): put back there first if it was lifted (``_put_back``)."""
    x.watch_hold, x.legs, x.pinch, x.on_sheet = True, [], None, False
    x.steady, x.unsteady = None, None
    try:
        key, why = yield from _take(x, tok, plan)
    finally:
        x.watch_hold = False
    if why and HOLD_LOST in why and x.pinch is not None:
        why_b = None
        if x.legs:
            _, why_b = yield from _put_back(x, x.env.keys[tok])
        if why_b:
            why = f"{why}; putting it back on the sheet stopped: {why_b}"
        com = _com_out(x.env, x.env.keys[tok])
        if why_b is None and com > 0.0:            # let go, it would tip off the sheet: the hand stays closed on it
            why_b = f"its centre of mass {com * 1e3:.1f} mm past the sheet's edge, the hand stays closed on it"
            why = f"{why}; {why_b}"
        x.on_sheet = why_b is None
    return key, why


def _com_out(env, part) -> float:
    """m: key ``part``'s centre of mass past the sheet's edge (+: off the sheet)."""
    _, n_e, edge = _sheet(env)
    p_k, R_k = _pose(part)
    com = p_k + R_k @ np.asarray(part.entity.links[0].inertial_pos, float).reshape(3)
    return float((com - edge) @ n_e)


def _over_sheet(env, part) -> float:
    """m: the lowest point of key ``part`` inside the sheet's edge, over the sheet's top."""
    c, n_e, _ = _sheet(env)
    V = np.vstack([np1(g.get_verts()).reshape(-1, 3) for g in part.entity.geoms])
    inside = V[(V - c) @ n_e < pp.PLATFORM_HALF]
    return float((inside if len(inside) else V)[:, 2].min() - c[2])


def _put_back(x: _Arm, part):
    """A lifted key whose pinch did not hold goes back on the sheet before the hand opens: the take's legs
    flown back (``_Arm.legs``) to over the pinch, then down with ``_lower``'s force guard (SET_N), at SET_SPEED until
    the key's lowest point over the sheet is KEY_NEAR over where it lay, then at SET_SLOW until it is back there, the
    hand no lower than its pinch pose.  Returns (the way down: its peak change at the hand, N, whether it touched,
    the key's height over where it lay at the end, mm; None or why it stopped)."""
    pilot, (p, q) = x.pilot, x.pinch
    g = pilot.grip_gap
    for start, poses, secs in reversed(x.legs[1:]):     # each leg after the lift, back to where it began
        j = int(np.argmin([float(np.linalg.norm(np.asarray(pt) - pilot.last_p)) for pt, _ in poses]))
        why = yield from x.path(poses[:j][::-1] + [start], max(1.0, secs * (j + 1) / len(poses)), g, 3.0)
        why = why or (yield from x.settle(*start, g, 3.0))
        if why:
            return None, why
    t0, f0, peak, touched = _f(x.env.episode_time()), pilot.hand_force().copy(), 0.0, False
    for near, speed in ((KEY_NEAR, SET_SPEED), (0.0, SET_SLOW)):
        here = pilot.last_p.copy()
        to = here.copy()
        to[2] = max(float(p[2]), float(pilot.grasp_now()[2]) - (_over_sheet(x.env, part) - x.h_sheet - near))
        if to[2] >= here[2]:
            continue
        down = _lower(x, here, to, q, g, speed)
        while True:
            try:
                a = next(down)
            except StopIteration as e:
                touched = touched or bool(e.value[1])
                break
            yield a
            peak = max(peak, float(np.linalg.norm(pilot.hand_force() - f0)))
    return dict(peak_N=round(peak, 2), touched=touched, s=round(_f(x.env.episode_time()) - t0, 2),
                key_over_mm=round((_over_sheet(x.env, part) - x.h_sheet) * 1e3, 2), legs=len(x.legs)), None


def _take(x: _Arm, tok: str, plan: dict):
    """Step 3 for key ``tok``: pinch its overhang, lift it off the sheet, out clear of it and carry it in front of
    the mouth.
    Returns (the key in the hand, None) or (None, why it stopped)."""
    env, pilot = x.env, x.pilot
    part = env.keys[tok]
    gp, q, g_open = plan["gp"], plan["q"], plan["g_open"]
    yield from move_gap(pilot, pilot.last_p.copy(), pilot.last_q.copy(), pilot.gap_now(), g_open, 0.5)
    shape = x.shape()
    way_in = [(plan["pre"] + (gp - plan["pre"]) * s, q) for s in np.linspace(0.25, 1.0, 4)]
    hit = x.collide(shape, plan["to_pre"] + [(plan["pre"], q)], skip=(part,)) or \
        x.collide(shape, way_in, margin=0.001, skip=(part,))
    if hit:
        return None, f"the way to the pinch would meet {hit[2]}"
    why = yield from x.path(plan["to_pre"], _to_pre_s(plan["to_pre"]), g_open)
    why = why or (yield from x.settle(plan["pre"], q, g_open))
    why = why or (yield from x.move(plan["pre"], gp, q, q, g_open, 2.0))
    why = why or (yield from x.settle(gp, q, g_open))
    if why:
        return None, f"the way to the pinch stopped: {why}"
    yield from close_on_key(pilot, gp, q, g_open, TAKE_SQUEEZE_N, speed=TAKE_CLOSE_SPEED)
    g = pilot.grip_gap
    x.sq.floor(TAKE_SQUEEZE_N, TAKE_FLOOR_N, TAKE_FLOOR_STEPS, thick=2.0 * pp.KEY_HALF_T[pp.KEY_ASSETS[tok]],
               part=part)
    held = yield from _steady(x, g, TAKE_HELD_S)
    p = pilot.last_p + pilot.bias
    pilot.bias = np.zeros(3)
    x.pinch, x.h_sheet = (p.copy(), q), _over_sheet(env, part)
    if x.watch_hold and x.sq.lost:
        return None, HOLD_LOST
    if not held:
        return None, f"{HOLD_LOST} on the sheet: {x.unsteady}"
    x.held = [part]
    lift = p + EZ * LIFT
    clear = lift + plan["v_out"]
    x.sq.lift(x.h_sheet)
    x.legs.append(((p, q), [(lift, q)], LIFT / LIFT_SPEED))
    why = yield from x.move(p, lift, q, q, g, LIFT / LIFT_SPEED, 3.0)
    if not why:
        x.legs.append(((lift, q), [(clear, q)], float(np.linalg.norm(plan["v_out"])) / LIFT_SPEED))
        why = yield from x.move(lift, clear, q, q, g, float(np.linalg.norm(plan["v_out"])) / LIFT_SPEED, 3.0)
    if why or not (yield from _held_over(pilot, g, TAKE_HELD_S)):
        return None, f"the lift: {why or 'the key left the hand'}"
    if x.watch_hold and x.sq.lost:
        return None, f"the lift: {HOLD_LOST}"
    key = _Key(env, pilot, tok, plan["sigma"])
    ent = _round_poses(key, plan["mouth"], plan["rel"], key.R_wk, key.p_wk)
    c, why = _carry(x, x.joints(), ent, x.shape([part]), part, (plan["q_mouth"], *_seeds(x, x.joints())))
    if c is None:
        return None, f"the carry is out of reach ({why})"
    x.legs.append(((clear, q), list(c[0]), CARRY_S))
    why = yield from x.path(c[0], CARRY_S, g, 3.0)
    why = why or (yield from x.settle(*ent[0], g, 3.0))
    if why:
        return None, f"the carry stopped: {why}"
    if not (yield from _held_over(pilot, g, TAKE_HELD_S)):
        return None, "the carry: the key left the hand"
    if x.watch_hold and x.sq.lost:
        return None, f"the carry: {HOLD_LOST}"
    if x.collide(x.shape(), [ent[1]], margin=0.002, skip=(part,)):
        return None, "the hand would meet the ring going in"
    return key, None


# ── 4: the mouth and the passage ─────────────────────────────────────────────────────────────────────────────────
def _drive(x: _Arm, key: _Key, g: float, d0: float, d1: float, a0: float, a1: float, z: float, speed: float,
           guard: bool = True):
    """FB driven from depth d0 to d1 (deg past the top coil's free end) at ``speed`` deg/s, the pitch from a0 to
    a1, z off the coils' meeting plane, the key re-measured in the hand every step and the hand yielding along the
    ring's axis and its radius.  With ``guard``, first the arm's way along it with the present grip
    (``_arm_way``), then it stops at IN_PLANE_N in the key's plane, NORMAL_N along its normal, the key turned
    SLIP_DEG in the hand, or the robot on the ring, the holder or another key: returns (the depth reached, None or
    why).  Without (backing off), the key is taken as it sat in the hand at the start (following its slip, the hand
    turned on with it: 8 deg became 25 deg) and it stops at BACKING_N or the robot on those.  Each step its target
    moves DRIVE_STEP_MM and DRIVE_STEP_DEG and its yield GIVE_STEP at most, and over HAND_GUARD_N at the hand or
    FINGER_CAP_N on a finger the hand lets the key go (``_let_off``): "overload"."""
    env, pilot = x.env, x.pilot
    st = _stat(key.tok)
    e_a = math.radians(K.END_A_DEG)
    n = max(1, int(abs(d1 - d0) / speed / env.control_dt))
    d = d0
    if guard:
        key.measure()
        frame = x.ring0
        kept = bool(x.keep)
        if kept:                                       # just taken again: from the key's pose as the coils hold it
            key.keep(e_a - math.radians(d0), a0, z, frame)
            x.keep = False
        m = max(1, math.ceil(abs(d1 - d0) / 2.5))
        why = _arm_way(x, key, [key.hand_at(e_a - math.radians(d0 + (d1 - d0) * s), a0 + (a1 - a0) * s, z,
                                            ring=frame) for s in np.linspace(1.0 / m, 1.0, m)], n * env.control_dt)
        if why:
            return d0, f"{why} on the push"
    for k in range(n):
        s = (k + 1) / n
        d = d0 + (d1 - d0) * s
        if guard:
            key.measure()
        phi = e_a - math.radians(d)
        rR = _pose(env.ring)[1]
        frame = x.ring0
        if not guard:
            kept = bool(x.keep and k == 0)
            if kept:
                key.keep(e_a - math.radians(d0), a0, z, frame)
                x.keep = False
        gp, q = key.hand_at(phi, a0 + (a1 - a0) * s, z, ring=frame)
        dp, dq = gp - pilot.last_p, _rot_deg(pilot.last_q, q)
        if np.linalg.norm(dp) > DRIVE_STEP_MM * 1e-3:  # at most DRIVE_STEP_MM and DRIVE_STEP_DEG a step
            gp = pilot.last_p + dp * (DRIVE_STEP_MM * 1e-3 / float(np.linalg.norm(dp)))
        if dq > DRIVE_STEP_DEG:
            q = slerp(pilot.last_q, q, DRIVE_STEP_DEG / dq)
        dirs = [rR[:, 2], rR @ np.array([math.cos(phi), math.sin(phi), 0.0])]
        ref = [float(-EZ @ v) * key.weight for v in dirs]
        b0 = pilot.bias.copy()
        pilot.give(dirs, ref=ref, gain=[GIVE_GAIN_AX, GIVE_GAIN], limit=GIVE_LIMIT)
        db = pilot.bias - b0
        if np.linalg.norm(db) > GIVE_STEP:
            pilot.bias = b0 + db * (GIVE_STEP / float(np.linalg.norm(db)))
        yield pilot.action(gp, q, g)
        why = _overload(pilot)
        if why:
            yield from _let_off(x, _g_open(key.tok))
            return d, f"overload: {why}"
        f_in, f_n = key.load(filtered=True)
        if not guard:
            why = x.tripped(None)
            if why or max(f_in, f_n) > BACKING_N:
                return d, why or f"{max(f_in, f_n):.1f} N backing off"
        else:
            st["in_plane_peak_N"] = max(st["in_plane_peak_N"], f_in)
            st["normal_peak_N"] = max(st["normal_peak_N"], f_n)
            st["in_plane_sum_N"] += f_in
            st["n"] += 1
            if f_in > IN_PLANE_N:
                return d, f"{f_in:.1f} N in the key's plane"
            if f_n > NORMAL_N:
                return d, f"{f_n:.1f} N along the key's normal"
            why = key.slipping(_f(env.episode_time()), math.hypot(f_in, f_n))
            if why:
                return d, why
            why = x.tripped(None) or _off_track(x, gp, q)
            if why:
                return d, why
    return d, None


def _off_track(x: _Arm, gp, q) -> str | None:
    """A push's guard on the arm: a joint within JOINT_NEAR of its limit, or the grasp point TRACK_MM / the wrist
    TRACK_DEG off the target."""
    qj = x.joints()
    m = np.minimum(qj - x.lo, x.hi - qj)
    if float(m.min()) < JOINT_NEAR:
        return f"joint {int(np.argmin(m)) + 1} at {float(qj[int(np.argmin(m))]):.2f} rad, near its limit"
    pilot = x.pilot
    e = float(np.linalg.norm(pilot.grasp_now() - gp - pilot.bias - pilot.trim)) * 1e3
    if e > TRACK_MM or math.degrees(pilot.rot_err(q)) > TRACK_DEG:
        return f"the arm {e:.1f} mm and {math.degrees(pilot.rot_err(q)):.1f} deg off the push"
    return None


def _arm_way(x: _Arm, key: _Key, poses, seconds: float, settle: int = 0) -> str | None:
    """The arm as its controller takes the hand along ``poses`` over ``seconds`` from where it is, then holds the
    last (``track``): why not (a link within ARM_CLEAR of something but the key in hand, ``arm_hit``) or None."""
    qs = x.track(poses, seconds, x.joints(), settle=settle)
    hit = x.arm_hit(qs[::TRACK_EVERY] + [qs[-1]], skip=(key.part,))
    return None if hit is None else f"the arm would meet {hit[1]}"


def _realign(x: _Arm, key: _Key, g: float, a: float, z: float):
    """After a stop, backed off: the key's FB put back on the coils' centre-line (its MEASURED radial offset taken
    out of the target) and its turn in the hand taken as the new reference; not if the arm would meet something on
    the way (``_arm_way``: a key slipped in the hand turns the wrist, and the arm with it)."""
    pilot = x.pilot
    yield from pilot.hold(pilot.last_p, pilot.last_q, g, 0.3)
    fb = key.fb()
    phi = math.atan2(fb[1], fb[0])
    dr = math.hypot(fb[0], fb[1]) - (pp.RING_R + key.radial)
    trim = pilot.trim.copy()
    pilot.trim = trim - _pose(x.env.ring)[1] @ np.array([math.cos(phi), math.sin(phi), 0.0]) * dr
    key.measure()
    key.rebase()
    gp, q = key.hand_at(math.radians(K.END_A_DEG - key.depth()), a, z)
    why = _arm_way(x, key, [(gp, q)], 0.5, settle=10)
    if why:
        pilot.trim = trim
        return f"re-aligning: {why}"
    return (yield from x.move(pilot.last_p, gp, pilot.last_q, q, g, 0.5, BACKING_N))


def _next_out_of_reach(x: _Arm, key: _Key, d1: float, d_end: float) -> bool:
    """With the present grip: does the IK chain from the arm's joints miss the next two push stations, or put
    joint 7 past Q7_MAX?"""
    e_a = math.radians(K.END_A_DEG)
    key.measure()
    r = x.chain([key.hand_at(e_a - math.radians(d), math.pi / 2, 0.0) for d in (d1, min(d_end, d1 + STEP))],
                near=JOINT_NEAR)
    return not r["ok"] or abs(float(r["q"][6])) > Q7_MAX


def _flown(x: _Arm, kind, part, gp, q) -> bool:
    """A re-pick ``kind`` to the hand pose (gp, q) was flown before on the same state: that one's hand
    pose and the key's (``part``) pose then within SAME_MM and SAME_DEG of these."""
    p_k, R_k = _pose(part)
    return any(k == kind and float(np.linalg.norm(p_k - p0)) < SAME_MM and _turn_deg(R0, R_k) < SAME_DEG
               and float(np.linalg.norm(np.asarray(gp) - g0)) < SAME_MM and _rot_deg(q, q0) < SAME_DEG
               for k, p0, R0, g0, q0 in x.flown)


def regrip(x: _Arm, key: _Key, g_open: float, what: str):
    """The coils hold the key: the hand stops loading it, opens to ``g_open`` where it is (the key settles between
    the coils, the pads' wind-up let go) and closes on it again square to its MEASURED pose with the same roll (joint
    7 stays where it is), on the take's line along the key, at the same station or, once re-pinched, at the
    re-pinch's station: not where the hand has drifted to (after five regrips it was 54 mm along the key and 12-15 mm
    off that line).  Returns None, or why it did not take the key."""
    pilot = x.pilot
    st = _stat(key.tok)
    if st.get("regrip", 0) >= REGRIP_MAX:
        return f"{what}: closed on it again {REGRIP_MAX} times already"
    gp0, q0 = pilot.last_p.copy(), pilot.last_q.copy()
    p_k, R_k = _pose(key.part)
    at = R_k.T @ (pilot.grasp_now() - p_k)
    at = np.array([key.station(), key.line(), 0.0]) if st.get("repinch", 0) else np.array([at[0], key.y0, 0.0])
    c = 1.0 if float((quat_to_mat(q0) @ pilot.closing_w) @ R_k[:, 2]) >= 0.0 else -1.0
    x.sq.off()
    yield from move_gap(pilot, gp0, q0, pilot.grip_gap, g_open, 0.4)
    x.held = []
    pilot.bias = np.zeros(3)
    yield from pilot.hold(gp0, q0, g_open, 0.3)
    p_k, R_k = _pose(key.part)
    q1 = pilot.quat_for(-R_k[:, 0], c * R_k[:, 2])
    gp1 = p_k + R_k @ np.array([at[0], at[1], 0.0])
    if _flown(x, ("regrip", key.tok), key.part, gp1, q1):
        st.setdefault("same_plan", []).append([round(_f(x.env.episode_time()), 2), "regrip", round(key.depth(), 1)])
        return f"{what}: closing on it again: flown on this state before"
    why = _arm_way(x, key, [(gp1, q1)], 0.5, settle=10)
    if not why:
        x.flown.append((("regrip", key.tok), p_k, R_k, gp1, q1))
    why = why or (yield from x.move(gp0, gp1, q0, q1, g_open, 0.5))
    if why:
        return f"{what}: closing on it again: {why}"
    why = yield from _close_again(x, gp1, q1, g_open)
    pilot.bias = np.zeros(3)
    if why:
        return f"{what}: closing on it again {why}"
    x.sq.on(start=float(np.mean(_finger_forces(pilot))))
    x.held = [key.part]
    x.keep = True
    key.measure()
    key.rebase()
    st["regrip"] = st.get("regrip", 0) + 1
    return None


def repinch(x: _Arm, key: _Key, g_open: float, d_end: float, what: str, need: int = 0):
    """The coils hold the key: the hand opens, backs off TURN_BACK along the key and pinches it again on its measured
    pose, the fingertips DEEP_CLEAR over the top coil's free end at full lift (the pads from just past the hole to the
    blade's end).  Of the two rolls (the closing axis either way along the key's normal: the same grasp with joint 7
    apart by pi) and the wrist's turns to them, it takes the one whose IK chain gets furthest along the rest of the
    passage (the push stations to ``d_end``), then the one with the most joint margin; ``need``: the stations it must
    reach.  Returns None, or why it stopped."""
    pilot = x.pilot
    st = _stat(key.tok)
    if st.get("repinch", 0) >= REPINCH_MAX:
        return f"{what}: re-pinched {REPINCH_MAX} times already"
    gp0, q0 = pilot.last_p.copy(), pilot.last_q.copy()
    p_k, R_k = _pose(key.part)
    x.sq.off()
    yield from move_gap(pilot, gp0, q0, pilot.grip_gap, g_open, 0.6)
    yield from pilot.hold(gp0, q0, g_open, 0.3)
    x.held = []
    pilot.bias = np.zeros(3)
    out = gp0 + R_k[:, 0] * TURN_BACK
    why = yield from x.move(gp0, out, q0, q0, g_open, 1.5)
    for k in range(BACK_MORE + 1):                     # settled there, the hand clear of the key, or on along it
        why = why or (yield from x.settle(out, q0, g_open))
        if why:
            return f"{what}: backing off to pinch again: {why}"
        here = (pilot.grasp_now(), np.asarray(pilot._wrist()[1], float))
        if x.collide(x.shape(), [here]) is None:
            break
        if k == BACK_MORE:
            return f"{what}: backing off to pinch again: the hand is still on {key.tok}"
        nxt = out + _pose(key.part)[1][:, 0] * TURN_BACK
        why = yield from x.move(out, nxt, q0, q0, g_open, 1.5)
        out = nxt
    p_k, R_k = _pose(key.part)
    e_a = math.radians(K.END_A_DEG)
    gp1 = p_k + R_k @ np.array([key.station(), key.line(), 0.0])
    above = gp1 + R_k[:, 0] * TURN_BACK
    d_now = key.depth()
    ds = list(np.arange(max(d_now, 0.0) + STEP, d_end, STEP)) + [d_end]
    shape = x.shape()
    best, notes = None, []
    for c in (1.0, -1.0):
        q1 = pilot.quat_for(-R_k[:, 0], c * R_k[:, 2])
        R_w1 = quat_to_mat(q1)
        way_in = [(above + (gp1 - above) * s, q1) for s in np.linspace(0.25, 1.0, 4)]
        stations = [key.hand_at(e_a - math.radians(d), math.pi / 2, 0.0, R_w1.T @ R_k, R_w1.T @ (p_k - gp1))
                    for d in ds]
        for k in (0, 1, -1):
            tw = x.twist((out, q0), (above, q1), -R_k[:, 0], k)
            tag = f"roll {c:+.0f} turn {k:+d}"
            if len(tw) > 30:                               # more than about a half turn
                notes.append(f"{tag}: {len(tw)} poses")
                continue
            if _flown(x, ("repinch", key.tok, c, k), key.part, gp1, q1):
                notes.append(f"{tag}: flown on this state before")
                st.setdefault("same_plan", []).append([round(_f(x.env.episode_time()), 2), tag, round(d_now, 1)])
                continue
            r = x.chain(tw + way_in + stations, near=JOINT_NEAR)
            got = r["at"] - len(tw) - len(way_in)
            if got < max(0, need):
                notes.append(f"{tag}: reached {r['at']} of {len(tw)} + {len(way_in)} + {len(stations)} (joint "
                             f"{r.get('joint', -1) + 1})")
                continue
            if best is not None and (got, r["margin"]) <= best[0]:
                continue
            hit = x.collide(shape, tw) or x.collide(shape, way_in, margin=0.001, skip=(key.part,))
            if hit:
                notes.append(f"{tag}: the {hit[1]} meets {hit[2]}")
                continue
            why = _arm_way(x, key, tw + [(above, q1), (gp1, q1)], 2.5 + 0.1 * len(tw), settle=10)
            if why:
                notes.append(f"{tag}: {why}")
                continue
            best = ((got, r["margin"]), c, k, tw, way_in, q1)
    if best is None:
        return f"{what}: the pinch again is out of reach at {d_now:.0f} deg round the passage ({'; '.join(notes)})"
    (got, marg), c, k, tw, way_in, q1 = best
    x.flown.append((("repinch", key.tok, c, k), p_k, R_k, gp1, q1))
    why = yield from x.path(tw, 1.0 + 0.1 * len(tw), g_open)
    why = why or (yield from x.settle(above, q1, g_open))
    why = why or (yield from x.move(above, gp1, q1, q1, g_open, 1.5))
    why = why or (yield from x.settle(gp1, q1, g_open))
    if why:
        return f"{what}: the pinch again stopped: {why}"
    why = yield from _close_again(x, gp1, q1, g_open)
    pilot.bias = np.zeros(3)
    if why:
        return f"{what}: the pinch again {why}"
    x.sq.on(start=float(np.mean(_finger_forces(pilot))))
    x.held = [key.part]
    x.keep = True
    key.measure()
    key.rebase()
    st["repinch"] = st.get("repinch", 0) + 1
    st.setdefault("repinches", []).append([round(d_now, 1), what, int(c * float(np.sign((quat_to_mat(q0) @
                                           pilot.closing_w) @ R_k[:, 2]))), k, int(got), len(ds), round(marg, 2)])
    return None


def _ring_out(why: str | None) -> bool:
    """A stop because the ring moved in its holder: the thread ends there (no re-pinch, no regrip)."""
    return bool(why) and "the ring moved" in why


def _coils_hold(x: _Arm, key: _Key) -> bool:
    """The coils hold the key: it is SLIP_HELD past the top coil's free end and has lifted the top coil HOLD_LIFT."""
    return key.depth() > SLIP_HELD and _f(x.env.lift()) > HOLD_LIFT


def thread(x: _Arm, key: _Key, plan: dict):
    """Step 4: in at the mouth, then round the passage to PAST_B past the bottom coil's end in the same grip.
    Returns None, or why it stopped."""
    env, pilot = x.env, x.pilot
    st = _stat(key.tok)
    g = pilot.grip_gap
    e_a, a0, a2 = math.radians(K.END_A_DEG), math.radians(PITCH), math.pi / 2
    mouth, rel = plan["mouth"], plan["rel"]
    phi_m = e_a + math.radians(mouth)
    n = max(1, int(2.5 / env.control_dt))
    key.measure()
    r_in = key.R_wk.copy()                               # the key's turn in the hand as it starts in
    for k in range(n):                                   # in along the ring's axis, the key re-measured
        key.measure()
        turned, moved = key.slip(r_in), float(np.linalg.norm(key.p_wk - key.p_ref))
        if turned > SLIP_DEG or moved > SLIP_MM:
            return f"going in: the key turned {turned:.0f} deg and moved {moved * 1e3:.0f} mm in the hand"
        gp, q = key.hand_at(phi_m, a0, HOVER + (ZFB - HOVER) * smooth((k + 1) / n))
        yield pilot.action(gp, q, g)
        why = x.tripped(1.0)
        if why:
            return f"going in: {why}"
    yield from x.settle(gp, q, g, 1.0, 1.0)
    key.measure()
    key.rebase()
    d_end = (K.END_A_DEG - K.END_B_DEG) % 360.0 + PAST_B + key.lead     # the trailing face PAST_B past it
    d_slide = rel + 10.0
    d, tries, last_stop, deep = -mouth, 0, None, False
    while d < d_end - 1e-6:
        if d < d_slide:
            d1, a_from, a_to, z, speed = min(d_slide, d + 1.0), a0, a0, ZFB, SLIDE_SPEED
        elif not deep:
            if not _coils_hold(x, key):                  # not yet held: slide on
                if d_slide + SLIDE_MORE > SLIDE_MAX + 1e-6:
                    return f"the coils do not hold the key at {key.depth():.0f} deg round the passage"
                d_slide += SLIDE_MORE
                continue
            why = yield from repinch(x, key, plan["g_open"], d_end, "after the slide")
            if why:
                return why
            g, deep = pilot.grip_gap, True
            d = key.depth()
            continue
        else:
            d1, z, speed = min(d_end, d + STEP), 0.0, SPEED
            a_from, a_to = key.pitch(), a2
            if _next_out_of_reach(x, key, d1, d_end):
                why = yield from repinch(x, key, plan["g_open"], d_end, "the push out of reach", need=2)
                if why:
                    return why
                g = pilot.grip_gap
                d = key.depth()
                continue
        if tries:
            speed *= 0.5
        d_got, why = yield from _drive(x, key, g, d, d1, a_from, a_to, z, speed)
        if why is None:
            d = d1
            if last_stop is not None and d - last_stop > STEP:
                tries = 0
            continue
        st["stops"].append([round(d_got, 1), why])
        if _ring_out(why):
            return why
        if why.startswith("overload"):
            # the hand has let the key go: if the coils hold it, the hand closes on it again where it is
            if not _coils_hold(x, key):
                return f"{why} at {d_got:.0f} deg round the passage"
            why = yield from regrip(x, key, plan["g_open"], why)
            if why and not _ring_out(why):
                why = yield from repinch(x, key, plan["g_open"], d_end, why)
            if why:
                return why
            g, deep, tries, last_stop = pilot.grip_gap, True, 0, None
            d = key.depth()
            continue
        if (why.startswith("joint") or why.startswith("the arm")) and _coils_hold(x, key):
            # the arm cannot go on with this grip: the coils hold the key, and the hand pinches it again
            why = yield from repinch(x, key, plan["g_open"], d_end, why, need=2)
            if why:
                return why
            g, deep = pilot.grip_gap, True
            d = key.depth()
            continue
        if why.startswith("the arm would"):            # and the coils do not hold the key: it cannot go on
            return f"{why} at {d_got:.0f} deg round the passage"
        if why.startswith("the key turned") and _coils_hold(x, key):
            # the slip ends the push: the coils hold the key, and the hand closes on it again on its measured pose
            why = yield from regrip(x, key, plan["g_open"], "slipped")
            if why and not _ring_out(why):
                why = yield from repinch(x, key, plan["g_open"], d_end, why)
            if why:
                return why
            g, deep = pilot.grip_gap, True
            d = key.depth()
            continue
        if last_stop is not None and d_got - last_stop <= STEP:
            tries += 1
        else:
            tries = 1
        last_stop = d_got
        if tries > RETRIES:
            if not _coils_hold(x, key):
                return f"stopped {tries} times at {d_got:.0f} deg round the passage ({why})"
            # stuck in one place: the coils hold the key, and the hand takes it again before it goes on
            what = f"stopped {tries} times at {d_got:.0f} deg ({why})"
            why = yield from regrip(x, key, plan["g_open"], what)
            if why and not _ring_out(why):
                why = yield from repinch(x, key, plan["g_open"], d_end, why)
            if why:
                return why
            g, deep, tries, last_stop = pilot.grip_gap, True, 0, None
            d = key.depth()
            continue
        a_now = key.pitch()
        d_back, why_b = yield from _drive(x, key, g, d_got, d_got - BACK_DEG, a_now, a_now, z, speed * 0.5,
                                          guard=False)
        why_r = why_b or (yield from _realign(x, key, g, a_now, z))
        if _ring_out(why_r):
            return why_r
        if why_r and why_r.startswith(("overload", "re-aligning")) and not _coils_hold(x, key):
            return f"backing off: {why_r}"
        if why_r and _coils_hold(x, key):
            why = yield from regrip(x, key, plan["g_open"], f"backing off: {why_r}")
            if why and not _ring_out(why):
                why = yield from repinch(x, key, plan["g_open"], d_end, why)
            if why:
                return why
            g, deep = pilot.grip_gap, True
            d = key.depth()
            continue
        d = d_back
        if not _held(pilot):
            return f"the key left the hand at {d:.0f} deg"
    yield from pilot.hold(pilot.last_p, pilot.last_q, g, 0.3)
    return None


def let_go(x: _Arm, key: _Key, g_open: float):
    """Step 5: open, back off along the key and hold: returns None, or why it stopped."""
    env, pilot = x.env, x.pilot
    gp, q = pilot.last_p.copy(), pilot.last_q.copy()
    xk = _pose(key.part)[1][:, 0]
    x.sq.off()
    yield from move_gap(pilot, gp, q, pilot.grip_gap, g_open + 0.004, 0.6)
    x.held = []
    pilot.bias = np.zeros(3)
    why = yield from x.move(gp, gp + 0.06 * xk, q, q, g_open + 0.004, 1.5)
    yield from pilot.hold(gp + 0.06 * xk, q, g_open + 0.004, 1.0)
    if why:
        return f"backing off the hung key: {why}"
    if not bool(np1(env.on_ring(key.tok)).reshape(-1)[0]):
        return "the key is not on the ring"
    return None


def _arm_points(x: _Arm) -> dict:
    """{arm link index: points on its collision surface, SELF_SPACING apart (``hull_points``), in the link's frame}
    (task 02's ``arm_link_points``)."""
    ent = x.ent
    verts = np1(ent.get_verts()).reshape(-1, 3)
    pos, quat = np1(ent.get_links_pos()).reshape(-1, 3), np1(ent.get_links_quat()).reshape(-1, 4)
    names = [lk.name for lk in ent.links]
    rng = np.random.default_rng(0)
    out: dict = {}
    for g in ent.geoms:
        k = names.index(g.link.name)
        P = hull_points(verts[g.vert_start - ent.vert_start:g.vert_start - ent.vert_start + g.n_verts],
                        np.asarray(g.init_faces), SELF_SPACING, rng)
        out.setdefault(k, []).append((P - pos[k]) @ quat_to_mat(quat[k]))
    return {k: np.vstack(v) for k, v in out.items()}


def _self_gap(pts: dict, pos, quat) -> float:
    """The least distance (m) between the surfaces (``_arm_points``) of two arm links three or more apart in its
    chain, the links at (pos, quat) (task 02's ``arm_self_gap``)."""
    W = {k: P @ quat_to_mat(quat[k]).T + pos[k] for k, P in pts.items()}
    best = np.inf
    for a in sorted(W):
        far = [b for b in W if b >= a + 3]
        if not far:
            continue
        tree = cKDTree(W[a])
        for b in far:
            best = min(best, float(tree.query(W[b], distance_upper_bound=best)[0].min()))
    return best


def _home_clear(x: _Arm, pts: dict, shape, qs) -> str | None:
    """Why the arm's joints qs (the controller tracked along a way home, one set per control step) are not clear, or
    None: the arm's links (``arm_hit``), two of them three or more apart in its chain within SELF_CLEAR of each other
    (forward kinematics), or the hand (``shape``) within ARM_CLEAR of the ring and the keys on it, the holder, the
    platform, the riser, the keys on the sheet or the table."""
    hit = x.arm_hit(qs)
    if hit:
        return f"the arm would meet {hit[1]} (step {hit[0] + 1} of {len(qs)})"
    for k, qj in enumerate(qs):
        lp, lq = x.ent.forward_kinematics(torch.tensor(np.asarray(qj, dtype=np.float32)))
        d = _self_gap(pts, np1(lp).reshape(-1, 3), np1(lq).reshape(-1, 4))
        if d < SELF_CLEAR:
            return f"two of the arm's links would come {d * 1e3:.0f} mm apart (step {k + 1} of {len(qs)})"
    hit = x.collide(shape, [x.fk(qj) for qj in qs], margin=ARM_CLEAR, table=ARM_CLEAR)
    if hit:
        return f"the {hit[1]} would meet {hit[2]} (step {hit[0] + 1} of {len(qs)})"
    return None


def _home_way(x: _Arm, pts: dict):
    """The way home after a let_go, as legs [(poses, seconds)]: the straight line in joint space from the arm's
    joints to the joints the episode started at (``joint_path``), or else straight up HOME_UP with the wrist held and
    that line from where the controller arrives; each clear at every control step (``_home_clear``).  Returns (the
    legs, which way) or (None, why neither)."""
    pilot = x.pilot
    shape, q0 = x.shape(), x.joints()
    jp = x.joint_path(q0, x.q_home, HOME_S)
    why = jp["why"] or _home_clear(x, pts, shape, jp["qs"])
    if why is None:
        return [(jp["poses"], HOME_S)], "straight"
    up = [(pilot.last_p + EZ * HOME_UP, pilot.last_q.copy())]
    qs = x.track(up, UP_S, q0, settle=0)
    why_up = _home_clear(x, pts, shape, qs)
    if why_up is None:
        jp = x.joint_path(qs[-1], x.q_home, HOME_S)
        why_up = jp["why"] or _home_clear(x, pts, shape, jp["qs"])
        if why_up is None:
            return [(up, UP_S), (jp["poses"], HOME_S)], "up first"
    return None, f"straight: {why}; up first: {why_up}"


def _self_guard(x: _Arm, pts: dict, steps):
    """The moves of ``steps`` (a guarded move), stopped once the arm's MEASURED self-clearance (``_self_gap``) is
    under SELF_CLEAR and smaller than at the control step before (task 02's ``ArmPicker``), the hand then held where
    it is: returns that stop, the move's trip or None."""
    pilot = x.pilot

    def gap() -> float:
        return _self_gap(pts, np1(x.ent.get_links_pos()).reshape(-1, 3), np1(x.ent.get_links_quat()).reshape(-1, 4))

    last = gap()
    while True:
        try:
            a = next(steps)
        except StopIteration as e:
            return e.value
        yield a
        d = gap()
        if d < SELF_CLEAR and d < last:
            steps.close()
            yield pilot.action(pilot.grasp_now() - pilot.bias - pilot.trim, pilot._wrist()[1], pilot.gap_now())
            return f"two of the arm's links came {d * 1e3:.0f} mm apart"
        last = d


def way_home(x: _Arm):
    """After a key's let_go, before the next key's slide: back to the pose the episode started in (``_home_way``), so
    that the slide's first move, which takes the slide's orientation at once (``press_slide``), starts where key 1's
    did; driven along the way's poses (``_Arm.path``, its trips) with the arm's measured self-clearance guarded
    (``_self_guard``), then settled there.  Returns None, or why it stopped."""
    pilot = x.pilot
    pts = _arm_points(x)
    legs, how = _home_way(x, pts)
    if legs is None:
        return f"no clear way: {how}"
    g = pilot.gap_now()
    for poses, seconds in legs:
        why = yield from _self_guard(x, pts, x.path(poses, seconds, g))
        if why:
            return why
    hp, hq = x.home
    return (yield from x.settle(hp, hq, g))


# ── the ring off ─────────────────────────────────────────────────────────────────────────────────────────────────
def _lower(x: _Arm, p0, p1, q, g, speed: float = SET_SPEED):
    """From p0 to p1 at ``speed`` (smoothstep) until the hand's force changes by SET_N; then the target back up to
    where the hand is, SET_BACK over it (the arm lags its target: held there, the target pressed the chain into the
    table at 100 N): (where it stopped, whether it touched)."""
    pilot, p = x.pilot, np.asarray(p0, float)
    f0 = pilot.hand_force().copy()
    n = max(1, int(max(1.0, float(np.linalg.norm(np.asarray(p1) - p)) / speed) / x.env.control_dt))
    for k in range(n):
        p = p0 + (np.asarray(p1) - p0) * smooth((k + 1) / n)
        yield pilot.action(p, q, g)
        if float(np.linalg.norm(pilot.hand_force() - f0)) > SET_N:
            up = pilot.grasp_now() - pilot.bias + EZ * SET_BACK
            yield from x.move(p, up, q, q, g, 0.3, None)
            yield from pilot.hold(up, q, g, 0.3)
            return up, True
    return p, False


def _lowest(part) -> float:
    return min(float(np1(g.get_verts()).reshape(-1, 3)[:, 2].min()) for g in part.entity.geoms)


def _off_poses(x: _Arm, tilt: float) -> dict:
    """ring_off's poses for a pinch on the ring's top turned ``tilt`` deg about the ring's tangent there: the grasp
    point (untilted, the fingertips PAD_SHORT under the pads' lower end, PAD_LOW over the ring's centre; tilted, the
    wire's top where it is then in the hand), the wrist's side of it (w, the approach is -w), the closing axis (c),
    the pose OFF_ABOVE out along w, the pull out along the ring's axis, on along it, up, over the table at
    PLACE_X and down to the keys (``_set_down``, by the parts' present heights), and how much further down the ring
    then goes (d2; the last pose is ``_down_pose``'s).  On the way over the table the hand turns (T) about the
    ring's top tangent, through the grasp point, until the ring's axis is SET_LEAN over level (w2, c2: w and c
    turned); the heights there are the ring's turned with it, the keys as far under it as they hang now."""
    env, pilot = x.env, x.pilot
    rp, rR = _pose(env.ring)
    n = rR[:, 2]
    a, t = math.radians(K.HOLD_LOW), math.radians(tilt)
    up = rR @ np.array([-math.cos(a), -math.sin(a), 0.0])
    w, c = up * math.cos(t) + n * math.sin(t), n * math.cos(t) - up * math.sin(t)
    gp = rp + up * pp.RING_R + w * (PAD_LOW - PAD_SHORT + pilot.tip_reach - pp.RING_R)   # the wire where it is
    T = axis_angle(unit(np.cross(up, n)), math.asin(max(-1.0, min(1.0, float(n @ EZ)))) - math.radians(SET_LEAN))
    out = gp + n * PULL_OUT                                                                 # untilted, in the hand
    back = out + n * BACK
    top = back + EZ * LIFT_UP[0]
    over = np.array([PLACE_X, top[1], top[2]])
    n_h = unit(n - EZ * float(n @ EZ))
    V = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in env.ring.entity.geoms])
    r_low = over[2] + float(((V - gp) @ T.T)[:, 2].min()) - pp.TABLE_Z
    k_low = r_low - (_lowest(env.ring) - min(_lowest(k) for k in env.keys.values()))
    d1 = max(0.0, k_low - KEY_TOUCH)
    d2 = max(0.0, r_low - d1 - SET_LOW)
    return dict(gp=gp, w=w, c=c, w2=T @ w, c2=T @ c, n=n, n_h=n_h, above=gp + w * OFF_ABOVE, out=out, top=top,
                back=back, over=over, keys=over - EZ * d1, d2=d2)


def _down_pose(x: _Arm, P: dict, q) -> np.ndarray:
    """ring_off's last pose, the way ``_set_down`` goes there: from the keys' pose down until the ring is SET_LOW
    over the table and LAY_X along -n_h (away from the robot), but no further down than the hand's room
    (``_hand_room``)."""
    d2 = max(0.0, min(P["d2"], _hand_room(x, P["keys"], q)))
    return P["keys"] - EZ * d2 - P["n_h"] * LAY_X


def _off_plan(x: _Arm):
    """ring_off's pinch on the ring's top: the first of OFF_TILT and the two closing senses whose way down onto the
    top is clear, with a straight line in joint space from the present joints to the IK at the pose above the top
    (from the present joints, the start's or the middle of the range) that the controller follows (``joint_path``)
    clear of everything (the hand along its poses; the arm's links 2-6, ``arm_hit``), the way down over the table
    (``_down_pose``) clear of it for the hand by HAND_CLEAR, and the IK chain from there on through the pinch, the
    pull, the way back, over the table and down.  Returns (the poses, the pinch's quat, the way there, None) or
    (None, None, None, why the last one failed)."""
    pilot = x.pilot
    q_now, shape = x.joints(), x.shape()
    why = "no IK over the ring's top"
    for tilt in OFF_TILT:
        P = _off_poses(x, tilt)
        for sense in (-1.0, 1.0):
            q, P["q2"] = pilot.quat_for(-P["w"], sense * P["c"]), pilot.quat_for(-P["w2"], sense * P["c2"])
            if x.collide(shape, [(P["above"] + (P["gp"] - P["above"]) * s, q) for s in np.linspace(0.2, 1.0, 9)],
                         margin=0.001):
                why = "the way down onto the ring's top is blocked"
                continue
            P["down"] = _down_pose(x, P, P["q2"])
            hit = x.collide(shape, x.dens([(P[k], P["q2"]) for k in ("over", "keys", "down")]),
                            skip=(x.env.ring, *x.env.keys.values()), table=HAND_CLEAR)
            if hit:
                why = f"the way down onto the table: the {hit[1]} would meet {hit[2]}"
                continue
            for s0 in (q_now, x.q_home, 0.5 * (x.lo + x.hi)):
                qa, e_p, e_r = x.ik(P["above"], q, s0)
                if e_p > 0.002 or e_r > math.radians(1.5) or float(np.minimum(qa - x.lo, x.hi - qa).min()) < JOINT_NEAR:
                    continue
                jp = x.joint_path(q_now, qa, OFF_S)
                if not jp["ok"]:
                    why = jp["why"]
                    continue
                hit = x.collide(shape, jp["poses"])
                if hit:
                    why = f"the {hit[1]} would meet {hit[2]} on the way to the ring's top"
                    continue
                hit = x.arm_hit(jp["qs"][::TRACK_EVERY] + [jp["q_end"]])
                if hit:
                    why = f"the arm would meet {hit[1]} on the way to the ring's top"
                    continue
                r = x.chain(x.dens([(P[k], q) for k in ("above", "gp", "out", "back", "top")]
                                   + [(P[k], P["q2"]) for k in ("over", "keys", "down")]), jp["q_end"])
                if not r["ok"]:
                    why = f"the way off with the ring leaves the arm's reach (joint {r['joint'] + 1})"
                    continue
                return P, q, jp["poses"], None
    return None, None, None, why


def ring_off(x: _Arm):
    """The ring with its keys: pinched across its top (the holder's top gap; ``_off_plan``), pulled out of the jaws
    along its axis until it is off the holder, lifted, carried back and over the table (turned to SET_LEAN on the
    way), lowered until the keys are about to land and the keys laid down (``_set_down``), let go; the hand back out
    the way it came in, and up.  Returns None, or why it stopped."""
    env, pilot = x.env, x.pilot
    g_open = 2.0 * K.COIL_T + 2.0 * RING_CLEAR
    here = (pilot.last_p.copy(), pilot.last_q.copy())
    yield from move_gap(pilot, here[0], here[1], pilot.gap_now(), g_open, 0.6)
    P, q, way, why = _off_plan(x)
    if P is None:
        return f"the ring's top is out of reach: {why}"
    gp, above, n, q2 = P["gp"], P["above"], P["n"], P["q2"]
    why = yield from x.path(way, OFF_S, g_open)
    why = why or (yield from x.settle(above, q, g_open))
    why = why or (yield from x.move(above, gp, q, q, g_open, 2.0))
    why = why or (yield from x.settle(gp, q, g_open))
    if why:
        return f"the way to the ring's top stopped: {why}"
    yield from pilot.close(gp, q, g_open, speed=0.02, squeeze=RING_SQUEEZE_N, hold=0.5)
    x.sq.on(RING_SQUEEZE_N, start=float(np.mean(_finger_forces(pilot))))
    yield from pilot.hold(gp, q, pilot.grip_gap, 0.3)
    g = pilot.grip_gap
    pilot.bias = np.zeros(3)
    x.held = [env.ring, *env.keys.values()]
    p = gp
    for _ in range(int(round(PULL_MAX / PULL_OUT))):
        why = yield from x.move(p, p + n * PULL_OUT, q, q, g, 1.5, PULL_N)
        if why:
            return f"the pull stopped: {why}"
        p = p + n * PULL_OUT
        yield from pilot.hold(p, q, g, 0.5)
        if bool(np1(env.off_holder()).reshape(-1)[0]):
            break
    else:
        return "the ring is still in the holder"
    back = p + n * BACK                               # straight out of the holder first, then up and over
    out_way = x.dens([(p, q), (back, q)], mm=10.0)
    hit = x.collide(x.shape(x.held), out_way, held_margin=OUT_MARGIN, skip=x.held)
    if hit:                                           # no lift helps here
        return (f"the way straight out of the holder is blocked: the {hit[1]} would meet {hit[2]} "
                f"{(hit[0] + 1) * BACK / len(out_way) * 1e3:.0f} mm out")
    for lift in LIFT_UP:
        top = back + EZ * lift
        over = np.array([PLACE_X, top[1], top[2]])
        way = x.dens([(back, q), (top, q), (over, q2)], mm=10.0)
        hit = x.collide(x.shape(x.held), way, skip=x.held)
        if not hit:
            r = x.chain(out_way + way, x.joints())
            if r["ok"]:
                break
            hit = (None, "arm", f"the end of its reach (joint {r['joint'] + 1})")
    else:
        return f"the way up and over the table is blocked at every lift (the last: the {hit[1]} would meet {hit[2]})"
    why = yield from x.move(p, back, q, q, g, 2.0, 3.0)
    why = why or (yield from x.move(back, top, q, q, g, 1.5, 3.0))
    why = why or (yield from x.move(top, over, q, q2, g, 2.0, 3.0))
    if why:
        return f"the carry stopped: {why}"
    yield from pilot.hold(over, q2, g, 1.0)
    p = yield from _set_down(x, over, q2, g, P["n_h"])
    x.sq.off()
    yield from move_gap(pilot, p, q2, g, g_open + 0.01, 0.6)
    x.held = []
    free = p + P["w2"] * OFF_FREE                     # the pads off the ring's edge, the way the hand came in
    away = free + EZ * 0.06
    yield from pilot.move(p, free, q2, g_open + 0.01, 1.0)
    yield from pilot.move(free, away, q2, g_open + 0.01, 1.5)
    return None


def _hand_room(x: _Arm, p, q) -> float:
    """How far the hand may go down from p (its grasp point there, at q; the fingers as they are now) before its
    lowest point is HAND_CLEAR over the table."""
    return min(float(V[:, 2].min()) for _, V in x.place(x.shape(), p, q)) - pp.TABLE_Z - HAND_CLEAR


def _set_down(x: _Arm, p0, q, g, n_h):
    """The chain set down from p0, over the table: straight down until the keys' lowest point is KEY_TOUCH over the
    table (at SET_SPEED to KEY_NEAR, then at SET_SLOW; each part stops if the hand's force changes by SET_N, and a
    touch ends the way down: ``_lower``), then the keys laid down, the ring no lower than SET_LOW (``_lay``).
    No part goes further than the hand's room over the table (``_hand_room``).  Returns where the hand stopped."""
    env = x.env
    p = np.asarray(p0, float)
    for clear in (KEY_NEAR, KEY_TOUCH):              # fast to KEY_NEAR over the table, then slow to KEY_TOUCH
        d1 = max(0.0, min(min(_lowest(k) for k in env.keys.values()) - pp.TABLE_Z - clear, _hand_room(x, p, q)))
        p, touched = yield from _lower(x, p, p - EZ * d1, q, g, SET_SPEED if clear == KEY_NEAR else SET_SLOW)
        if touched:
            return p
    return (yield from _lay(x, p, q, g, n_h))


def _lay(x: _Arm, p0, q, g, n_h):
    """The keys laid down on the table and the ring brought down after them: each step the hand is drawn LAY_V along
    -n_h (away from the robot, the way the ring leans) and goes down at SET_SLOW less in the ratio the hand is
    pushed up (since the start) to LAY_F, not at all from there: the keys standing on the table are drawn on along
    their tips and lie down toward the robot, not pushed along their length (pushed so, a key turns the ring in the
    pads).  The ring goes no lower than SET_LOW over the table, nor the hand into its room; the draw goes on to LAY_X
    along, or ends on a change of SET_N at the hand lasting LAY_HOLD_STEPS or the ring turned LAY_TURN_DEG in the
    pads, the target then back up to where the hand is (as ``_lower``).  Returns where the hand stopped."""
    env, pilot = x.env, x.pilot
    dt = env.control_dt
    p = np.asarray(p0, float)
    f0, R0 = pilot.hand_force().copy(), _in_hand(x)
    along, over = 0.0, 0
    while along < LAY_X:
        room = min(_lowest(env.ring) - pp.TABLE_Z - SET_LOW, _hand_room(x, p, q))
        f = pilot.hand_force()
        up = float((f - f0) @ EZ)
        dz = max(0.0, min(room, SET_SLOW * dt * max(0.0, min(1.0, 1.0 - up / LAY_F))))
        p = p - n_h * (LAY_V * dt) - EZ * dz
        along += LAY_V * dt
        yield pilot.action(p, q, g)
        over = over + 1 if float(np.linalg.norm(pilot.hand_force() - f0)) > SET_N else 0
        if over >= LAY_HOLD_STEPS or _turn_deg(R0, _in_hand(x)) > LAY_TURN_DEG:
            top = pilot.grasp_now() - pilot.bias + EZ * SET_BACK
            yield from x.move(p, top, q, q, g, 0.3, None)
            yield from pilot.hold(top, q, g, 0.3)
            return top
    return p


def _lean(part) -> float:
    """rad: a key's length (its x axis) off the vertical."""
    return math.acos(min(1.0, abs(float(_pose(part)[1][:, 0] @ EZ))))


def _in_hand(x: _Arm) -> np.ndarray:
    """The ring's frame in the wrist's."""
    return quat_to_mat(x.pilot._wrist()[1]).T @ _pose(x.env.ring)[1]


def _turn_deg(R0, R1) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R0.T @ R1)) - 1.0) / 2.0))))


# ── the episode ──────────────────────────────────────────────────────────────────────────────────────────────────
def one_key(x: _Arm, tok: str):
    """Steps 1-5 for key ``tok`` (after the first key, the way home first: ``way_home``): returns None, or why it
    stopped."""
    if tok != ORDER[0]:
        why = yield from way_home(x)
        if why:
            return f"the way home: {why}"
    why = yield from slide_out(x, tok)
    if why:
        return why
    why = yield from go_home(x)
    if why:
        return f"the way back from the slide stopped: {why}"
    pilot = x.pilot                                  # open as for the pinch: the plan's clearance with these fingers
    why0 = None
    plan = None
    for attempt in range(1 + TAKE_RETRIES):
        if attempt:                                  # a re-take: the key on the sheet, let go there, back out the way
            _stat(tok)["retakes"] = attempt          # the pinch came in and home, plan again
            x.sq.off()
            x.held = []
            pilot.bias = np.zeros(3)
            p0, q0 = pilot.last_p.copy(), pilot.last_q.copy()
            yield from move_gap(pilot, p0, q0, pilot.gap_now(), _g_open(tok), 0.5)
            why = yield from x.move(p0, p0 + (plan["pre"] - plan["gp"]), q0, q0, _g_open(tok), 2.0)
            why = why or (yield from go_home(x))
            if why:
                return f"{why0}; the re-take: the way back stopped: {why}"
        yield from move_gap(pilot, pilot.last_p.copy(), pilot.last_q.copy(), pilot.gap_now(), _g_open(tok), 0.5)
        plan, log = plan_key(x, tok)
        _stat(tok)["plan"] = log
        again = f"{why0}; the re-take: " if attempt else ""
        if plan is None:
            return f"{again}no side pinch in reach"
        if plan["got"] < plan["n_in"] + 2:
            return f"{again}the way into the passage is out of reach past station {plan['got']} of {plan['of']}"
        key, why = yield from take(x, tok, plan)
        why0 = why
        if not (why and HOLD_LOST in why and x.on_sheet):
            break
        x.no_take.setdefault(tok, set()).add((plan["yaw"], plan["sc"]))
    if why:
        return why
    why = yield from thread(x, key, plan)
    if why:
        return why
    return (yield from let_go(x, key, plan["g_open"]))


def policy(env, pilot: Pilot):
    """The episode's actions, their finger targets set by the squeeze while a key is in the hand."""
    STATS.clear()
    x = _Arm(env, pilot)
    for a in _episode(x):
        yield x.sq(a)


def _episode(x: _Arm):
    env, pilot = x.env, x.pilot
    yield pilot.action(pilot.grasp_now(), pilot.origin_q, pilot.gap_now())
    for tok in ORDER:
        why = yield from one_key(x, tok)
        if why:
            _say(f"{tok}: {why}; stopping")
            yield from still(pilot, pilot.last_p.copy(), pilot.last_q.copy(), pilot.gap_now(), 3.0)
            return
        _say(f"{tok} on the ring at {_f(env.episode_time()):.1f} s")
    why = yield from ring_off(x)
    if why:
        _say(f"the ring: {why}; stopping")
    else:
        _say(f"the chain on the table at {_f(env.episode_time()):.1f} s")
    yield from still(pilot, pilot.last_p.copy(), pilot.last_q.copy(), pilot.gap_now(), END_HOLD)


def start_genesis() -> None:
    """Start Genesis at the task's precision (``AddKeysToKeyring.PRECISION``, float64), with what ``dexsuite.make``
    starts it with otherwise: the precision is fixed per process, and ``dexsuite.make`` takes a Genesis already
    started as it is.  A Genesis started before this is left as it is (the task refuses one at float32)."""
    import genesis as gs

    from dexsuite.utils import get_device
    from dexsuite.utils.egl_teardown import patch_genesis_egl_teardown

    if gs._initialized:
        return
    patch_genesis_egl_teardown()
    gs.init(backend=gs.gpu if get_device().type == "cuda" else gs.cpu, logging_level="error", performance_mode=False,
            theme="dark", precision=K.PRECISION)


def main(argv=None) -> int:
    """The command line: --seed, --episodes, --out (one verdict per episode), Genesis at the task's precision
    (``start_genesis``), the arm controller with ARM's posture costs; each episode's printed verdict carries what the
    threading met per key (``threading``: the in-plane stops and the peak and mean force in the key's plane at the
    hand)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    start_genesis()
    name = "cb_add_keys_to_keyring"
    env = make_env(name, arm=ARM)
    results = []
    for e in range(a.episodes):
        r = Episode(name, seed=a.seed + e, out=a.out).run(policy, env=env)
        r["threading"] = {t: dict(stops=v["stops"], in_plane_peak_N=round(v["in_plane_peak_N"], 2),
                                  in_plane_mean_N=round(v["in_plane_sum_N"] / max(1, v["n"]), 2),
                                  normal_peak_N=round(v["normal_peak_N"], 2), regrips=v.get("regrip", 0),
                                  repinches=v.get("repinches", [])) for t, v in STATS.items()}
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
