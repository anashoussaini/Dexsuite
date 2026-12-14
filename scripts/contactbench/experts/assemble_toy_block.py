"""Scripted expert for ``cb_assemble_toy_block`` (website task C01) on DexSuite's Franka + UMI: one arm, the
tools taken from the table as they are needed.

The block is put together at SITE, its x axis along SITE_YAW (the world's y axis: both holes at the same distance
from the robot).  Every move is planned on the measured state and checked on the measured result:

  0  the bins: the UMI's fingers do not reach a part on a fastener bin's floor, so each bin is emptied onto the
     table: pinched from above across its x walls (its opening faces the palm), lifted, carried over its patch
     (turned about the vertical on the way to the closing axis the plan picks) and turned POUR_ANGLE about the
     closing axis in settled steps: the opening faces down, the parts slide out over the lower long wall and fall
     clear of the hand, which hangs on the other side of the grasp point with the arm under it (the turn is planned
     on the Franka's kinematics: the joints inside their limits and the arm over the table, as low as that allows);
     turned back, put back BIN_BACK farther from the robot than it stood (where it is free and the arm reaches it;
     ``bin_back``: the hand's housing over a hole at a screw's insertion reaches where the bins stand) and let go;
     shaken while a part stays in, then poured again;
  1  the nuts: each taken from the table with the bins family's pinch planner (``_bins``) and set down flat near
     its pocket's place, then pinched again from above across its flats and set down at the place, its corners on
     the block's x axis (mod 60 deg) as the pocket's; the second nut at 50 mm from the first, measured.  A nut
     standing on a side is tipped over first (the push as much higher as it stands on something; not flown where the
     push would run into a bin, ``topple_nut``).  A nut lying on something (``off_table``) is never carried to its
     place, nor counted as set down there; it may be re-laid on the free table (``relay_nut``: pinched as it lies,
     lifted, its axis turned up, and let go just over a free patch of table, so that it falls flat; the nuts by it
     measured after the lift's first RELAY_CHECK_LIFT, and a pinch that took one along set back down and refused),
     RELAY_TRIES times over the phase for each way it lies on something, flat on it or tilted on it (``relay_lie``),
     outside the pocket's NUT_TRIES.  Where it has no pinch as it lies, its pinches were refused or its re-lays are
     spent, or it was tipped past TOPPLE_TILT by another nut's push after the topple loop (dev seed 110), it is
     pushed off as before: lying flat, SPREAD_PUSH across the table at its own level
     (``spread_nut``); lying more than FLAT_TILT off flat, over (``topple_nut``, the push as much higher as it lies:
     away from the nearest other nut), and one that push lays flat on something is re-laid in the same try (it may
     be the pocket's last).  A nut lying flat is pushed so too where it has no pinch or where it lies on
     the place of the nut to be taken there; a move that failed and left a nut as it lay is not flown on it again
     (``left_as_is``), and one the arm reaches neither way is not flown;
  2  the bottom half: pinched across its width over its middle, carried over the two nuts as they lie (the pose
     that puts each pocket over its nut), lowered onto them (a jam lifts it and tries again), pressed on the table
     until its Velcro switch fires, let go;
  3  the top half: pinched across its width over its tabs, carried over the fixed bottom half (the assembled pose),
     lowered with its tabs into the notches, let go;
  4  the screws, one hole at a time: a screw lying on the table pinched from above across its head (the closing
     axis square to it, or else turned 8 deg; the pads over the head alone, the squeeze light), lifted, carried to
     STAND_Z over its hole turned about the vertical so that its tip points back along the approach-to-be (along the
     holes' line: the arm's joints 0.7-1.1 rad inside their limits there, at them pointing away from the robot), and
     turned there with the hand about the closing axis until the approach is that: it hangs tip down from the pads
     (the pinch's sense the one that keeps the joints furthest inside their limits through the turns, planned on the
     Franka's kinematics).  One with another part by its head (the fingers' way down not clear of it), or whose turns
     would take the joints within SENSE_MIN of their limits, is first laid down by itself where that pinch, planned
     on it lying there, can turn it (``lay_choice``: of the free places nearest LAY_SPOT and its tip's directions
     round, the one that keeps the joints furthest inside their limits); one standing on its tip is pinched across
     its head from above; any other way it is laid on its side first (taken by its upper end, it is turned to lie
     in the hand, lowered and let fall, and the hand turns back to pointing down the way it came, ``fall_plan``; the
     screws tried least go first).  Turned
     about the hole's axis into phase with the hole's thread start (its pinch's sense chosen for that too,
     ``land_phase``; the hand's links clear of the bins with the screw lowered, ``hand_over_bins``; the arm's links
     5-7 LINK_CLEAR from the other parts, the bins and the table all the way in, foreseen from the hold as
     measured, or else turned the nearest of LINK_TURNS that keeps them so, and with none the screw let go over the
     hole for the next try, ``insert_clear``), its axis servoed onto the hole's, lowered in until its tip bears on
     the nut's mouth or the
     finger frames are just over the top face; bearing on the nut it is turned clockwise there, held upright in
     the pads, until the thread start takes it (``take_thread``: TAKE_TURN at most, and no further once the wrist
     bears TAKE_N), and let go; pinched on its head from above (the
     frames' ends TIPS_OVER_UNDER over its underside) and screwed down to its seat in wrist strokes
     (``HandScrewing``: the threads family's ``Screwing``, the hole's thread start its ``start``, with a watchdog:
     the hand opens and rises, and the screw is tried again from where it is; it also takes a screw the held turn
     left off its thread, from where it stands, and grips a free screw again before a stroke where the pads have
     slid up its head, ``HandScrewing.regrip``);
  5  the screwdriver: pinched on its handle from above (it lies with its tip toward the robot; the pads at
     DRIVER_STATION, or where a loose part leaves no pinch there or the pinch misses, at the next of DRIVER_STATIONS
     along the handle), lifted, turned about the vertical until its tip points back along DRIVER_APPROACH and about
     the closing axis until the approach is that: it hangs tip down (the sense planned as the screws', through both
     sockets too); over each screw its tip's
     flats turned onto the socket's (mod 90 deg, the turn that puts the approach's yaw in DRIVER_YAW, or a quarter
     turn from there where the arm controller's own IK foresees the hand settling nearer its target, ``drive_turn``),
     its tip centred on the screw's axis and lowered into the socket (the tool's measured offset integrated into
     the hand's target) and turned clockwise about the screw's axis (the hand orbits it) until the tool's torque on
     the screw has held SNUG; then lifted out, and the hand moves away and keeps still with the screwdriver in it.

    python scripts/contactbench/experts/assemble_toy_block.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts import _threads as TH  # noqa: E402
from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, CLEAR_PART, CLEAR_WALL, DESCEND_SPEED, DOWN, FASTENER_MARGIN, HELD_N, OTHER_N, STEEP, TIP_ABOVE_TABLE,
    TRAVEL_SPEED, TURN_SPEED, UP,
    VIA_HOME, Picker, Pinch, best_pinch, candidates, check, clutter_for, com_world, depths_bottom, depths_top,
    first_over, frames_axial, frames_free, free_candidates, free_preference, highest_first, quat_angle, slerp)
from scripts.contactbench.experts._common import (  # noqa: E402
    Episode, Pilot, axis_angle, mat_to_quat, np1, quat_to_mat, smooth, unit)

TASK = "cb_assemble_toy_block"
TOOL_NAMES = ("allen_key", "screwdriver", "wrench")      # the task's tools, in its order
DEG = math.pi / 180.0
MM = 1e-3
LOG = bool(os.environ.get("CB_C01_LOG"))
UPTO = os.environ.get("CB_C01_UPTO", "")       # debugging: stop after this phase ("nuts", "bottom", "top", ...)
FORCE_LOG = 30.0                  # N: the raw wrist peak logged past this (``phase_guard``, CB_C01_LOG only)
GUARD_N = 30.0                    # N, the wrist's 10 ms force (the bar's, 40 N) in any phase: the phase stops,
                                  # the hand rises 30 mm (``phase_guard``; the expert's moves stay under 12 N)
TRAVEL_Z = 0.10                   # m, the grasp point over the table on every travel across, at least
                                  # (``C01Picker``: the fingertips about 65 mm up, over the bins' 46 mm rims)
JOINT_GUARD = 3.0 * DEG           # one of the arm's joints this near its limit with the grasp point LOST_M off its
LOST_M = 0.025                    # target, in any phase: the arm cannot follow; the phase stops (``phase_guard``)
UPRIGHT_FIRST = 45.0 * DEG        # a travel from an approach this far off pointing down to one within it turns the
                                  # hand back to pointing down first (``C01Picker.travel``)
TURN_BACK_Z = 0.16                # m, the grasp point over the table at least where the hand turns from a horizontal
                                  # approach back to pointing down (``pitch_back``'s callers)
PITCH_BACK_RATE = 15.0 * DEG      # rad/s: that turn's rate (and its turn about the approach first), and a let-fall's
                                  # turns about the vertical and to its approach (``pitch``)

# the site: the block's frame on the table (the kit block's frame, CAD (0, 0, 10.25 mm))
SITE = (0.50, 0.0)
SITE_YAW = 0.5 * math.pi
HOLE_X = (0.025, -0.025)          # m, the pockets' and holes' axes on the block's x axis
FRAME_Z = 0.00975                 # m, the frame above the bottom half's lower face
NUT_H = 0.00701                   # m, the nut's height
NUT_FLATS = 0.0155                # m, across the flats
NUT_C_Z = 0.5 * NUT_H - FRAME_Z   # the nut's centre in the half's frame, the nut on the table
SIXTH = math.pi / 3

# the nuts
NUT_SPACING = 0.050               # m, between the pockets' axes
NUT_POS_TOL = 0.00025             # m: a nut set down this close to its place (the pocket's chamfer takes 1.25 mm)
NUT_YAW_TOL = 2.0 * DEG           # and its corners this close to the pocket's (the hexagons allow 5.5 deg)
NUT_DROP = 0.0003                 # m, the nut's lower face above the table when it is let go
NUT_SQUEEZE = 1.5                 # N per finger
NUT_TRIES = 4
TOPPLE_TILT = 30.0 * DEG          # a nut's axis this far off the vertical: on a side, it is tipped over first
TOPPLE_LOW = 0.011                # m, the closed fingers' lowest point over the table on the push (a standing nut's
                                  # top is 15.5 mm up, its centre 7.75)
FINGER_FACE = 0.020               # m, the closed fingers' face along the hand's third axis from the grasp point
TOPPLE_BACK = 0.008               # m, that face off the nut's near face before the push
TOPPLE_PUSH = 0.016               # m, the push past the near face
TOPPLE_SPEED = 0.02               # m/s
TOPPLE_WIDTH = 0.045              # m, the closed fingers' half width across the push, and a margin (less room is
                                  # logged; a push with room under 0 runs into a bin: not flown, ``topple_nut``)
TOPPLE_TRIES = 2
FLAT_TILT = 10.0 * DEG            # a nut's axis this far off the vertical lies on something (another nut): when no
                                  # pinch is found (and it is not re-laid, ``relay_nut``) it is pushed off (seed 0: a
                                  # nut tipped over onto another lay at 28 deg, and neither had a pinch)
LEFT_MOVE = 0.001                 # m: a nut whose centre is within this of where it lay after a push or a pinch on it
LEFT_TURN = 2.0 * DEG             # that failed, and its axis within this, lies as that move left it: the move is not
                                  # flown on it again (``left_as_is``)
RAISE = 0.0015                    # m: a nut whose lowest point is more than this over the table lies on something
                                  # (``off_table``): it is not carried to its place, nor counted as set down, until
                                  # re-laid (``relay_nut``) or pushed off
SPREAD_LOW = 0.003                # m, the closed fingers' lowest point over the nut's own lowest point (or the table,
                                  # whichever is higher) on the push of a nut lying flat (``spread_nut``): its top is
                                  # NUT_H up; over a nut it lies on, the fingers clear that one's top by CLEAR_PART and
                                  # 1 mm
SPREAD_PUSH = 0.030               # m, how far that push moves it
SPREAD_DIRS = 12                  # its directions tried, evenly round
SPREAD_STEP = 0.003               # m: its path (down to the start, then along) sampled this often for the hand's
                                  # clearance
SPREAD_NEARER = 0.0005            # m: a push that brings the nut's outline within CLEAR_PART of another part's point
                                  # it starts farther from, or more than this nearer one it starts nearer to, would
                                  # drive it into that part (not made; a push of two nuts touching along their common
                                  # flat, or away, is kept: the outline's distance from the other stays as it was)
SPREAD_MAX = 2                    # pushes on a nut while it lies where the last one left it, at most
NUT_R = NUT_FLATS / math.sqrt(3)  # m, a nut's corners off its axis
PLACE_CLEAR = 0.030               # m: another nut whose centre is within this of a nut's place is pushed clear of it
                                  # before a nut is taken there and before the pinch from above at the place
                                  # (``nut_take``, ``nut_to_place``: that pinch across the flats needs 22-26 mm round
                                  # the nut's centre).  Nut 1's place is NUT_SPACING (50 mm) from nut 0 as it lies:
                                  # nut 0's corners (NUT_R) stay 41 mm from it
RELAY_TRIES = 2                   # re-lays of a nut lying on something over the phase for each way it lies on
                                  # it, flat or tilted (``relay_lie``), a refused one counted in the way it lay
                                  # when flown (``relay_nut``; not counted in NUT_TRIES)
RELAY_FREE = 0.035                # m: it is let go over a patch of table this clear of every other part and bin
                                  # (``free_spots``' r) and at least
RELAY_PLACES = 0.045              # m this far from both pockets' places,
RELAY_DROP = 0.004                # m its lowest point this far over the table
RELAY_CHECK_LIFT = 0.004          # m: lifted this far, it is held still and the loose nuts by it (their centres
                                  # within 2 NUT_R of its own, across) are measured: one risen more than
RELAY_MOVED_UP = 0.001            # m this, or moved more than
RELAY_MOVED_ACROSS = 0.002        # m this across, came along: the pinch is set back down and refused for the try
RELAY_SAME = 0.003                # m: a pinch whose grasp point is within this of a refused one's, its closing axis
RELAY_SAME_TURN = 15.0 * DEG      # within this of that one's either way, is that pinch

# the halves
HALF_W = 0.030                    # m, across
HALF_MARGIN = 0.003               # m, the pads' clearance each side on the way down
HALF_SQUEEZE = 7.0                # N per finger (the pinch carries the press: about 0.6 mu N a side)
HALF_LIFT = 0.025                 # m
TOP_TIP_OVER = 0.0008             # m, the fingertips over the top half's mating face in its pinch
ABOVE_NUTS = 0.002                # m, the bottom half's lower face over the nuts' tops before it is lowered
ABOVE_TOP = 0.003                 # m, the top half's tabs over the bottom half's face before it is lowered
FIT_TOL, FIT_ROT = 0.00008, 0.15 * DEG       # the held half's pose to its target before it is lowered
SENSE_MARGIN = 20.0 * DEG          # joint 7 at least this inside its limits at a half's pinch (half_sense)
LOWER_TOL, LOWER_ROT = 0.0005, 1.0 * DEG     # not within this of it after the servo: the half is not lowered (the
                                  # lowering goes on correcting it; the pockets' chamfers take 1.25 mm)
LOWER_SPEED = 0.002               # m/s, onto the nuts / the bottom half
JAM_N = 2.5                       # N up on the hand before the half is down: it has landed on something
PRESS_N = (6.0, 10.0)             # N, the press on the bottom half, in turn (the nuts take some of it)
PRESS_T = 0.6                     # s at each
HALF_TRIES = 3

# the bins
POUR_GRASP_H = 0.040              # m, the grasp point above a bin's base: the pads on its x walls' upper 37 mm, the
                                  # fingertips 5 mm over the table
BIN_SQUEEZE = 4.0                 # N per finger
BIN_OPEN = 0.006                  # m a side, the open pads off the x walls
CARRY_Z = 0.22                    # m, the grasp point over the table on the carry
POUR_Z = (0.31, 0.33)             # m, the grasp point over the table while the bin turns: the first the plan allows
POUR_ANGLE = 130.0 * DEG          # the turn about the closing axis: the opening 130 deg from up, the lower long wall
                                  # 40 deg steep (the parts slide on it past 27 deg: mu 0.5)
POUR_SHAKE = 10.0 * DEG           # each way about POUR_ANGLE, while a part stays in
POUR_STEP = 10.0 * DEG            # the turn in steps, each settled
POUR_RATE = 50.0 * DEG            # rad/s within a step
POUR_LOST = 0.020                 # m, the grasp point this far off target: the arm cannot follow, the turn undone
POUR_HOLD = 1.5                   # s turned
POUR_MARGIN = 7.0 * DEG           # the plan: joints 1-6 this far inside their limits at every step,
POUR_CLEAR = 0.030                # m, and the arm, the hand and the bin this far over the table
LINK_R = 0.070                    # m, the Franka's links' reach round their joints' axes
PATCH = ((0.63, -0.225), (0.63, 0.225))   # the screws' and the nuts' spills: the task's SPILL_KEEPOUT, clear
POUR_TRIES = 2
BIN_BACK = (0.08, 0.06, 0.04)     # m: a poured bin is put back this much farther from the robot (+x) than it stood,
                                  # the first of these whose footprint holds no loose part and over which the arm
                                  # keeps its joints SENSE_MIN inside their limits (else where it stood): at a
                                  # screw's insertion the hand's housing is 9-18 cm behind the grasp point and 20 cm
                                  # wide across the closing axis, so over a hole with the approach along the holes'
                                  # line it reaches x 0.60 m, where a bin stands (x 0.58-0.66 m); it met the screws'
                                  # bin (a debug start, hole 0: the lowering stopped 8.5 mm in, three times)

# the screws (the C01 screw's frame: its axis body z, the head at +z)
SCREW_UNDER = 0.00473             # m, the head's underside (body z: its collision pieces' split)
SCREW_HEAD_TOP = 0.01175          # the head's top
SCREW_TIP = -0.01175              # the tip
HEAD_D = 0.015                    # m, across the head
PAD_EDGE = 0.0005                 # m, the pads' edge over the head's underside
TIPS_OVER_UNDER = 0.0010          # m, the fingertips over the head's underside in the pinch from above (the tips are
                                  # the finger frames' ends, 1.67 mm past the pads' edge, umi.xml): over the top face
                                  # by as much once the head is seated, the hand level (at 0.5 mm the frames met the
                                  # top half there, 8 N; at 2 mm the pads held 3.4 mm of the head and the screw never
                                  # went on its thread in 60 s)
SCREW_SQUEEZE = 2.5               # N per finger on the head
STAND_Z = 0.10                    # m over the table, above its hole: where a lying screw is turned to hang tip down
STAND_TILT = 15.0 * DEG           # it hangs at most this off the vertical
LAY_SPOT = (0.58, 0.0)            # where a screw is laid tip toward the robot (beyond the block)
LAY_SPOTS = 6                     # the free places nearest LAY_SPOT a screw may be laid at (``lay_choice``)
LAY_YAWS = 8                      # and its tip's directions tried, evenly round from -x
SENSE_MIN = 0.10                  # rad: the arm's joints at least this inside their limits on a screw's lay and on
                                  # its turn to hang tip down (planned), or the pinch is not tried
TIP_ABOVE_FACE = 0.003            # m, the tip over the top face before it goes in
SCREW_R = 0.00495                 # m, the thread's crests
NUT_BELOW_FACE = 0.0125           # m, the captured nut's top under the top face (CAD z 20 and 7.5 mm)
FINGER_OVER_FACE = 0.0015         # m, the finger frames over the top face where the screw is let go
NUT_ENTRY = 0.0025                # m, the tip's target past the nut's top: lowered into the nut's mouth until it
                                  # bears on the nut (INSERT_JAM_N; let go 1 mm over the nut, a screw fell 2.7 mm
                                  # into the mouth and stood 2.1 deg off the axis)
INSERT_SPEED = 0.003              # m/s
INSERT_JAM_N = 1.0                # N up on the hand: the tip has landed on the face (or on its nut)
SCREW_TRIES = 3
Z_LAND = 0.00224                  # m, a screw's rise over its seated pose with its tip on the nut's mouth (measured)
LAND_BAND = (-0.00040, 0.00020)   # m, the landing phase aimed for (``land_phase``), inside the thread start's
                                  # capture window (-0.45..+0.30 mm): turned the engaging way there, held, the screw
                                  # is taken
YAW_TRIM_MAX = 45.0 * DEG         # the hand's turn about the hole's axis over the hole for that, at most
TAKE_TURN = 5.0 * DEG             # the held screw's clockwise turn on the nut's mouth, at most (``take_thread``;
                                  # every take seen came within 1.5 deg of it, 32 of them)
TAKE_RATE = 10.0 * DEG            # rad/s (the capture needs 0.05 rad/s the engaging way)
TAKE_BAND = (-0.00060, 0.00045)   # m: the held turn is made only with the landing phase on the nut's mouth inside
                                  # this (the capture's -0.45..+0.30 mm and 0.15 mm more either way: every take
                                  # seen came at -0.48..+0.20 mm, every screw not taken at -1.04..-0.74 or
                                  # +0.67..+0.90 mm, 26 held turns on val1, md5 e5a3230e)
TAKE_N = 8.0                      # N on the wrist in that turn: the screw does not turn with the hand; it stops
FALL_DIP = 20.0 * DEG             # a let-fall's approach this far under the horizontal (``fall_plan``)
FALL_DIP_STEEP = 40.0 * DEG       # and in the last fallback: the wrist and the hand's body higher still
FALL_NEAR = (0.42, 0.0)           # the open table between the robot and the block (the first fallback's places)
FALL_CLEAR = 0.005                # m: at a let-fall's let-go the hand's links and the arm's links 4-7 (their boxes)
                                  # this high over the table and over the parts and the bins under them, at least
FALL_XY = 0.010                   # m: the parts' and the bins' points this far round a box's footprint count
FALL_SCREW = 0.003                # m: the held screw's lowest point over the table at the let-go, at least
FALL_DIRS = 8                     # the directions about the vertical tried for it, evenly round from the preferred
FALL_SPOTS = 6                    # and the free places (``free_spots``, nothing within 60 mm)
PITCH_ROLLS = (30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0)   # deg: the turns about the approach
                                  # tried before a turn back to pointing down (``pitch_back``)
J7_TURN_ROOM = 25.0 * DEG         # joint 7 kept this far inside its limits all along that turn (``pitch_back``)
CTRL_LAG = 0.005                  # m: the grasp point predicted this far off its target at most along a path
                                  # (``CtrlIK``: a turn back, a let-fall's travel, turns and descent)
CTRL_SETTLE = 20                  # control steps held at such a path's end in the prediction
STAND_ROOM = 15.0 * DEG           # joint 7 kept this far inside its limits on the arm controller's own IK all along
                                  # a lying screw's take, from the travel to its pinch to its tip on the nut
                                  # (``stand_check``)
# the Franka's links 4-7: their collision meshes' bounds (m) in their joints' frames (``Franka.frames``; the arm's
# panda_nohand.xml: link4.stl, link5_collision_0-2.obj, link6.stl, link7.stl)
LINK_BOUNDS = ((3, (-0.1376, -0.0551, -0.0552), (0.0551, 0.1240, 0.1111)),
               (4, (-0.0525, -0.0521, -0.2590), (0.0510, 0.1258, 0.0495)),
               (5, (-0.0480, -0.0514, -0.0440), (0.1322, 0.0817, 0.0563)),
               (6, (-0.0440, -0.0440, 0.0520), (0.0813, 0.0812, 0.1068)))
LINK_CLEAR = 0.010                # m: the arm's links 5-7 (their collision pieces' hulls, ``link_hulls``) this clear
                                  # of every part but the held screw, of each bin and of the table all along a
                                  # screw's way into its hole, foreseen from the hold as measured
                                  # (``insert_clear``; on a debug start link 7's box above reached 19 mm under the
                                  # table where its hull stayed 27 mm over it)
LINK_TURNS = tuple(t * DEG for t in range(-45, 46, 15))   # the turns about the hole's axis tried, the nearest to
                                  # the in-phase one first, where that one leaves the links nearer than LINK_CLEAR
BIN_CLEAR = 0.008                 # m: the hand's link boxes this clear of a bin (its footprint, up to its rim) with
                                  # a screw lowered onto its nut (``hand_over_bins``): the phase turn and the held
                                  # turn are cut back until they are
IN_HOLE_OFF = 0.001               # m, a free screw standing in a hole: its axis this near the hole's, and leaning
IN_HOLE_TILT = 6.0 * DEG          # this little at most (in the clearance, its tip on the nut's mouth: 3.1 deg seen)
WATCH_N = 20.0                    # N on the wrist, WATCH_STEPS control steps running: the hand screw-down is stopped
WATCH_STEPS = 3
WATCH_OFF = 0.004                 # m, the grasp point this far off the hole's axis sideways: stopped (12 mm before
                                  # seed 0's 218 N, below; the pinch is centred on the head, the head on the axis)
WATCH_J7 = 163.0 * DEG            # joint 7 this close to its limit (166 deg): stopped
WATCH_CMD_OFF = 0.004             # m, the hand's target (with the admittance's offset, not the IK trim) this far off
                                  # the hole's axis sideways: stopped (seed 0, md5 8818bbeb: it ran 7.5 mm off at 21
                                  # mm/s while the screw was off its thread, a finger frame met the top half, 218 N)
WATCH_CATCH_N = 15.0              # N on the wrist in one control step while the screw is off its thread: stopped
WATCH_RIGID_N = 10.0              # N on any one of the hand's links but the pads (a finger frame, a finger, the body:
                                  # its net contact force), or WATCH_RIGID_SUM on them together: stopped.  Pressing a
                                  # screw from either side, the frames cancel in the wrist's net force.  These limits,
                                  # read at the control steps, do not catch seed 109's failure (md5 208d5dac, hole 1:
                                  # both frames on the free screw from 258 to 292 s, 3.4-8.0 N each in the 3 s before
                                  # the thread start's capture and 13.3 N together at the most; the capture then moved
                                  # the screw onto its thread and the frames clamped it, 614 N in one sub-step inside a
                                  # control step, which they do not see; PADS_ON_HEAD's regrip keeps the pads on the
                                  # head there); on that run's other seeds the frames together pressed a screw 10.6 N at
                                  # the most, the halves never
WATCH_RIGID_SUM = 15.0            # N
J7_TURN_LOW = 135.0 * DEG         # the hand turned back on a free screw with joint 7 kept above -this (the threads
                                  # family's 161 deg: with the hand tilted 3 deg the arm then reached the limit, the
                                  # hand fell 25 mm and its finger frames met the table; at 150 deg it ran on to 165)
EASE = 0.001                      # m per side the pads open first in the hand screw-down's release: off the head
T_EASE = 0.15                     # s, that opening
PADS_OFF_N = 0.5                  # N on each pad at most before the hand rises off the head (waited for T_EASE_WAIT
T_EASE_WAIT = 0.3                 # at most)
RISE_CLEAR = 0.005                # m the hand rises then, the pads by the head, before they open fully: the finger
T_CLEAR = 0.5                     # frames' ends 6 mm over the top face, from TIPS_OVER_UNDER's 1 (in T_CLEAR s)
RELEASE_LIFT_MAX = 0.003          # m: the release's hold moves the target along the axis this far at most, both ways
FZ_HOLD = 1.0                     # N: that hold servos the target until the wrist's vertical force is this near 0
GIVE_HOLD = 3e-5                  # m/N per control step, its gain (the arm about 9 N/mm on a seated screw's pinch)
T_HOLD_MAX = 1.0                  # s: the hold at most (TH.T_HOLD at least, then FZ_HOLD 3 steps running)
REGRASP_LAG = 0.0005              # m: a regrasp begun with the hand this far or more over its target along the
                                  # axis holds the trim's height to its end (``HandScrewing.regrasp``)
TURN_ON_UNDER = 0.00040           # m: a free screw whose stroke stalls up to this far under the thread start's
                                  # capture window (-0.45..+0.30 mm) is lifted and turned on into it (``HandScrewing.
                                  # rewind_goal``; the threads family's band, NEAR of a lead, is 0.24 mm on this
                                  # kit's 2.4 mm lead)
PULL_BACK_MAX = 30.0 * DEG        # a stroke's yaw command goes back (the unscrewing way) on a free screw at most
                                  # this far from the furthest it turned on in the stroke (``HandScrewing.psi``): the
                                  # family's hold sets it back onto the measured screw at once, and its lead bound
                                  # then follows a screw the hand drags back (seed 100, md5 e5a3230e, hole 0: 66 deg
                                  # back in 2.2 s, the screw free and not coaxial; a bulb start flung so: 197 N); the
                                  # other strokes of seeds 100 and 105 came back 10-29 deg (sampled every 0.1 s), the
                                  # threads family's bulbs 27 at most in 224 runs (a rate bound changed 72 of them)
PADS_ON_HEAD = 0.0034             # m: a free screw whose head the pads overlap less than this along its axis is gripped
                                  # again before a stroke, the finger frames' ends TIPS_OVER_UNDER over its underside as
                                  # the pinch from above puts them (``HandScrewing.regrip``): with the pads over the
                                  # head's top edge alone the frames carry the pinch (seed 109, md5 af9b73da, hole 1:
                                  # the pads over 4.29, 4.17 and 0.74 mm of the 7.02 mm head at its three strokes'
                                  # starts; in the third the frames clamped the screw at the thread start's capture,
                                  # 614 N in a sub-step, the wrist's 10 ms force 59.4 N).  At 3.4 mm, the frames' ends
                                  # 2 mm over the underside, a pinch never took the thread in 60 s; the 8 free strokes
                                  # of that validation's 6 other seeds with a free screw began with the pads over
                                  # 3.82-4.43 mm, so it fires on none of them.  With it (md5 1540da28) seed 109 was
                                  # gripped again at 0.74, 1.77 and 2.09 mm (the pads then over 4.4-4.8 mm; a stroke
                                  # begun over 3.67 mm slid them to 1.6 mm and WATCH_RIGID_N stopped it) and passed, the
                                  # wrist's 10 ms force 14.9 N at the most; at 1.0 mm (md5 60fc9d5e) the 1.77 mm stroke
                                  # went on and WATCH_RIGID_SUM stopped it
LEAN_PINCH = 0.3 * DEG            # a screw leaning more than this is pinched from above across its lean
J7_PINCH = (-160.0 * DEG, 20.0 * DEG)   # joint 7 at the pinch from above (the strokes turn it up to J7_SAFE)
PINCH_TURN_MAX = 165.0 * DEG      # the turn about the vertical onto that pinch at most: it turns the shorter way
PINCH_TURN_LONG = 270.0 * DEG     # ... or this, made in place first (``screw_down``): the shorter way round, or the
                                  # longer where only that leaves joint 7 inside J7_PINCH (``pinch_turn``; the
                                  # shorter way alone left a screw leaning in hole 1 one pinch, joint 7 at 125-129
                                  # deg: free strokes of 20-30 deg, debug starts g68 and g68b)
PINCH_TURN_STEP = 30.0 * DEG      # that turn made in place first, in steps of this at most (``turn_level``)
LEVEL_TOL = 10.0 * DEG            # a wrist orientation this near pointing down is level (``home_turn``)

# the screwdriver (its frame: the axis body x, the tip at +x)
DRIVER_TIP = 0.0625               # m, the tip (body x)
DRIVER_STATION = -0.030           # m, the pads' centre on the handle (body x)
DRIVER_STATIONS = (DRIVER_STATION, -0.022, -0.038, -0.014, -0.046)   # m: the pads' centres tried in turn where a
                                  # loose part leaves no pinch, or the pinch misses (a finger came down on it); the
                                  # pads (13 mm each way) stay on the handle (body x -62.5 mm to about 0)
DRIVER_MISSES = 2                 # missed pinches on the screwdriver, at most, before the take stops
DRIVER_SQUEEZE = 12.0             # N per finger (the screwdriver tasks' grip)
DRIVER_APPROACH = (0.0, 1.0, 0.0)  # the hand's approach with the screwdriver hanging tip down from it (+y).  Planned
DRIVER_YAW = (45.0 * DEG, 135.0 * DEG)  # on the arm's kinematics from seed 0's start, the tip in either socket: the
                                  # approach's yaw from -135 to 135 deg is reached, 0.8-1.0 rad inside the joints'
                                  # limits at +-75..105 deg, 0.2-0.3 near +x (0-15 deg), none past 150 deg; the tip's
                                  # flats are turned onto the socket's with the yaw in DRIVER_YAW, and the clockwise
                                  # turn takes it down from there
DRIVE_LAG = 0.002                 # m: that turn is kept unless the arm controller's own IK foresees the grasp point
                                  # this far or more off its target with the tip over the head (DRIVE_SETTLE steps
                                  # held there); then of the quarter turns about the tool's axis from it, the one
                                  # foreseen nearest with the joints SENSE_MIN inside their limits and joint 7
                                  # STAND_ROOM inside its own all along, where that is DRIVE_GAIN nearer at least
                                  # (``drive_turn``; seed 1, md5 06953077, screw 1: the hand settled 6.8 mm off its
                                  # command, foreseen 6.6 mm, the centring's 4 mm offset left the tip 2.6 mm off the
                                  # axis, and the tip met the head off the socket three times; turned -90 deg, foreseen
                                  # 0.9 mm, joint 7 -130 deg)
DRIVE_GAIN = 0.001                # m
DRIVE_SETTLE = 40                 # control steps
SOCKET_IN = 0.0030                # m, the tip this far into the socket (3.8 mm deep)
SOCKET_SQUARE = 0.5 * math.pi     # the socket's and the tip's square
ALIGN_TOL = 1.5 * DEG             # the tip's flats on the socket's
DRIVER_HOVER = 0.002              # m, the tip over the head's top, centred on the axis, before it goes in
DRIVER_IN_SPEED = 0.002           # m/s, the tip's target on the way in
DRIVER_JAM_N = 2.0                # N up on the hand on the way in: the tip bears on the head off the socket
SNUG = 0.030                      # N m, the seating torque held (the task's test: 24 mN m)
SNUG_HOLD = 0.5                   # s
SNUG_RATE = 10.0 * DEG            # rad/s, the orbit's rate at most
SNUG_GAIN = 0.4                   # rad per N m of torque error per control step
SNUG_STEP = 0.3 * DEG             # rad per control step at most
SNUG_TURN_MAX = 60.0 * DEG        # the orbit at most
DRIVE_TRIES = 3


def _log(env, *msg) -> None:
    if LOG:
        print(f"[{float(getattr(env, '_t_ep', 0.0)):7.2f}]", *msg, flush=True)


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a: float, period: float = 2 * math.pi) -> float:
    return (a + 0.5 * period) % period - 0.5 * period


def yaw_of(v) -> float:
    return math.atan2(float(v[1]), float(v[0]))


def rot_between(u, v) -> np.ndarray:
    """The smallest rotation taking unit vector ``u`` to ``v``."""
    u, v = unit(u), unit(v)
    w = np.cross(u, v)
    s, c = float(np.linalg.norm(w)), float(u @ v)
    if s < 1e-9:
        return np.eye(3) if c > 0 else axis_angle(unit(np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9
                                                       else np.cross(u, [0, 1.0, 0])), math.pi)
    return axis_angle(w / s, math.atan2(s, c))


def rot_angle(R) -> float:
    return math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0))))


def rot_vec(R) -> np.ndarray:
    """The rotation vector (axis times angle) of R."""
    a = rot_angle(R)
    if a < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(a))
    return w * a


class C01Picker(Picker):
    """The bins family's ``Picker`` with four changes.  Every travel across goes at least TRAVEL_Z over the table
    (the grasp point): ``Picker.travel`` crosses at the higher of its start, its goal and ``z_clear``, and
    ``Picker.pinch`` gives it no ``z_clear``.  A travel from a horizontal approach (a screw or the screwdriver hung
    from the pads, ``pitch``) to one pointing down first rises there (TURN_BACK_Z over the table at least) and turns
    the hand back to pointing down about the horizontal (``pitch_back``), the way it turned from it: turned from
    there through the home orientation in place
    (``Picker.travel``'s VIA_HOME), the arm ran joint 7 to 165 deg with the grasp point 27 mm off its target after a
    screw's let-go in hole 1 (seed 3), and swung the hand 97-135 mm off onto the table or a bin after a let-fall
    (seeds 1 and 4).  Any other travel from a level hand to a level goal through the home orientation that would
    bring joint 7 within STAND_ROOM of its limit turns the hand in place onto the goal's closing axis first, the way
    round that keeps it inside (``home_turn``, ``turn_first``).  And a pinch's wrist orientation (``Picker.quat``:
    the closing axis either way, the smaller turn from home) is checked on the arm's joints at the pinch
    (``sense_quat``)."""

    _q = None                                  # the wrist orientation of the pinch under way (``pinch``)
    peaks = (0.0, 0.0, 0.0, 0.0)               # the wrist's 10 ms and raw peaks so far and when (``phase_guard``)
    boxes = None                               # the hand's link boxes (``hand_boxes``), read at rest by ``pour``

    def travel(self, p1, q1, gap: float, z_clear: float = 0.0, **kw):
        zc = max(z_clear, table_z(self.env) + TRAVEL_Z)
        a_now = quat_to_mat(self.q) @ self.pilot.approach_w
        a_goal = quat_to_mat(np.asarray(q1, float)) @ self.pilot.approach_w
        if float(a_now @ DOWN) < math.cos(UPRIGHT_FIRST) and float(a_goal @ DOWN) >= math.cos(UPRIGHT_FIRST):
            top = max(float(self.p[2]), float(np.asarray(p1, float)[2]), zc, table_z(self.env) + TURN_BACK_Z)
            if top > float(self.p[2]) + 0.002:
                yield from self.glide(np.array([self.p[0], self.p[1], top]), self.q, gap)
            yield from pitch_back(self)
        elif quat_angle(self.q, q1) > VIA_HOME:
            ht = home_turn(self.env, self, self.p, self.q, p1, q1, j7(self.env))
            if ht is not None:
                yield from self.turn_first(p1, gap, zc, kw.get("speed", TRAVEL_SPEED), *ht)
        return (yield from super().travel(p1, q1, gap, z_clear=zc, **kw))

    def turn_first(self, p1, gap: float, zc: float, speed: float, t: float, jh: float, je: float, jt: float):
        """``home_turn``'s turn ``t``: up as ``Picker.travel`` goes up (to the highest of here, p1 and zc), then
        about the vertical in place, in PINCH_TURN_STEP glides at most (``turn_level``'s).  (Seed 4, md5 06953077:
        from the release of a screw screwed down from above, the travel to the screwdriver's pinch turned the hand
        toward home the shorter way, joint 7 ran into its limit, 165 deg, the grasp point 26 mm off, and the phase
        stopped.)"""
        top = max(float(self.p[2]), float(np.asarray(p1, float)[2]), zc)
        if top > float(self.p[2]) + 0.002:
            yield from self.glide(np.array([self.p[0], self.p[1], top]), self.q, gap, speed)
        R0, j_0 = quat_to_mat(self.q), j7(self.env)
        n = int(math.ceil(abs(t) / PINCH_TURN_STEP - 1e-9))
        for i in range(1, n + 1):
            yield from self.glide(self.p.copy(), mat_to_quat(rz(t * i / n) @ R0), gap, speed)
        _log(self.env, f"travel: the hand turned {math.degrees(t):+.0f} deg about the vertical in place first, onto "
                       f"its goal's closing axis (through the home orientation joint 7 would come to "
                       f"{math.degrees(jh):.0f} deg there and {math.degrees(je):.0f} at the goal; so "
                       f"{math.degrees(jt):.0f}), joint 7 {math.degrees(j_0):.0f} -> "
                       f"{math.degrees(j7(self.env)):.0f} deg")

    def pinch(self, it, pin, *args, q=None, **kw):
        """``Picker.pinch`` with the wrist's orientation ``q`` (``sense_quat`` on the grasp point if not given)."""
        self._q = sense_quat(self.env, self, pin.a, pin.c, [pin.p]) if q is None else q
        try:
            return (yield from super().pinch(it, pin, *args, **kw))
        finally:
            self._q = None

    def quat(self, a, c) -> np.ndarray:
        return super().quat(a, c) if self._q is None else self._q


@dataclass
class Plan:
    """The block's place and what has been done."""

    p: np.ndarray                    # the block's frame at the site (world)
    R: np.ndarray
    nuts: list = field(default_factory=list)     # the nuts set down, pocket 0 first
    failed: list = field(default_factory=list)   # grasp points of failed pinches
    left: list = field(default_factory=list)     # (nut, move, centre, axis): moves that failed on it (``leave``)
    pushed: list = field(default_factory=list)   # (nut, pushes in a row, centre, axis, the stopped pushes'
                                                 # directions) after ``spread_nut``'s last
    relaid: dict = field(default_factory=dict)   # (nut label, lie): the re-lays flown on it so (``relay_lie``)

    def pocket(self, k: int) -> np.ndarray:
        return self.p + self.R @ np.array([HOLE_X[k], 0.0, NUT_C_Z])


# ── measuring ─────────────────────────────────────────────────────────────────────────────────────────────────────
def table_z(env) -> float:
    from dexsuite.environments.single.contactbench._base import TABLE_Z

    return TABLE_Z


def nut_state(env, it):
    """(centre, axis up, corner yaw (rad, mod 60 deg)) of a nut."""
    p, R = env.item_pose(it)
    n = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    x = R[:, 0] - n * float(R[:, 0] @ n)
    return p, n, wrap(yaw_of(x), SIXTH)


def hand_frame(pk: Picker):
    """(grasp point, wrist rotation) measured."""
    p, q = pk.pilot._wrist()
    R = quat_to_mat(q)
    return p + R @ pk.pilot.grasp_w, R


def hand_target_for(pk: Picker, it, p_t, R_t):
    """The grasp point and wrist quaternion that put the held part's frame at (p_t, R_t), from the part's pose in
    the hand as measured now."""
    g, Rw = hand_frame(pk)
    p, R = pk.env.item_pose(it)
    rel_p, rel_R = Rw.T @ (p - g), Rw.T @ R
    Rw_t = R_t @ rel_R.T
    return p_t - Rw_t @ rel_p, mat_to_quat(Rw_t)


# ── moves ────────────────────────────────────────────────────────────────────────────────────────────────────────
def servo_part(pk: Picker, it, p_t, R_t, tol: float, rot_tol: float, timeout: float = 3.0, ki: float = 0.3,
               settle: int = 4, acc=None):
    """Hold the held part's frame on (p_t, R_t): each step the hand target from the part's measured pose in the
    hand, plus the integral of the part's remaining position error (the arm settles off its command; ``acc``, if
    given, the integral's start, updated in place).  Returns whether the part came within ``tol`` and ``rot_tol``
    for ``settle`` steps; False at once if the part is no longer in the hand (a parked part's pose is 3 m out:
    servoed on it, the arm flew off)."""
    env = pk.env
    acc = np.zeros(3) if acc is None else acc
    ok = 0
    for _ in range(int(timeout / pk.dt)):
        if env.parked(it) or not pk.holds(it):
            return False
        g_t, q_t = hand_target_for(pk, it, p_t, R_t)
        pk.p, pk.q = g_t + acc, q_t
        yield pk.pilot.action(pk.p, pk.q, pk.gap)
        p, R = env.item_pose(it)
        e = p_t - p
        acc += ki * e
        n = float(np.linalg.norm(acc))
        if n > 0.004:
            acc *= 0.004 / n
        ok = ok + 1 if (float(np.linalg.norm(e)) < tol and rot_angle(R_t @ R.T) < rot_tol) else 0
        if ok >= settle:
            return True
    return False


def lower_part(pk: Picker, it, p_t, R_t, dz: float, speed: float, jam_n: float, done):
    """Lower the held part's frame target from ``dz`` above (p_t, R_t) to it at ``speed``, the part's horizontal
    position and orientation held on target; stops when ``done()`` or when the hand is pushed up by more than
    ``jam_n`` before, or the part is no longer in the hand.  Returns "done", "jam", "lost" or "end" (the target
    reached)."""
    env = pk.env
    n = max(2, int(dz / speed / pk.dt))
    acc = np.zeros(3)
    for k in range(n + int(1.0 / pk.dt)):
        s = min(1.0, (k + 1) / n)
        pt = p_t + UP * dz * (1.0 - s)
        g_t, q_t = hand_target_for(pk, it, pt, R_t)
        pk.p, pk.q = g_t + acc, q_t
        yield pk.pilot.action(pk.p, pk.q, pk.gap)
        p, _ = env.item_pose(it)
        f = float(pk.pilot.hand_force()[2])
        if f < 0.5:                      # the part bears on nothing yet: the arm's offset is integrated out
            acc[:2] = np.clip(acc[:2] + 0.3 * (pt - p)[:2], -0.003, 0.003)
        if done():
            return "done"
        if env.parked(it) or not pk.holds(it):
            return "lost"
        if f > jam_n:
            return "jam"
    return "end"


# ── the arm's kinematics (for planning; it never touches the simulation) ───────────────────────────────────────────
def _homog(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _rot_vec_pi(R) -> np.ndarray:
    """``rot_vec``, also at 180 deg."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    if math.pi - a < 1e-6:
        w, V = np.linalg.eigh(R + np.eye(3))
        return V[:, int(np.argmax(w))] * a
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(a)) * a


class Franka:
    """The Franka arm's kinematics (Craig's DH parameters; they match the simulated arm's to float precision), placed
    in the world by the arm's base link and the wrist link's offset from the flange, both read once from the measured
    state: the frames of all joints and a damped least-squares IK for the wrist link inside the joint limits."""

    A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
    D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
    AL = (0.0, -0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi, -0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi)
    FLANGE = 0.107

    def __init__(self, base_p, base_R, lo, hi, q, wrist_p, wrist_R):
        self.T_base = _homog(np.asarray(base_R, float), np.asarray(base_p, float))
        self.lo, self.hi = np.asarray(lo, float)[:7], np.asarray(hi, float)[:7]
        self.T_off = np.eye(4)
        self.T_off = np.linalg.inv(self.frames(q)[-1]) @ _homog(np.asarray(wrist_R, float),
                                                                np.asarray(wrist_p, float))

    def frames(self, q) -> list:
        """The frames of joints 1-7 (each its joint's axis along z) and, last, the wrist link's."""
        T, out = self.T_base.copy(), []
        for i in range(7):
            ca, sa, ct, st = math.cos(self.AL[i]), math.sin(self.AL[i]), math.cos(q[i]), math.sin(q[i])
            T = T @ np.array([[ct, -st, 0.0, self.A[i]], [st * ca, ct * ca, -sa, -sa * self.D[i]],
                              [st * sa, ct * sa, ca, ca * self.D[i]], [0.0, 0.0, 0.0, 1.0]])
            out.append(T)
        Tf = T.copy()
        Tf[:3, 3] = Tf[:3, 3] + Tf[:3, 2] * self.FLANGE
        out.append(Tf @ self.T_off)
        return out

    def margin(self, q, joints: int = 6) -> float:
        """How far joints 1..``joints`` are inside their limits at the closest (rad)."""
        q = np.asarray(q, float)
        return float(np.min(np.minimum(q[:joints] - self.lo[:joints], self.hi[:joints] - q[:joints])))

    def ik(self, p, R, seed, iters: int = 80, damping: float = 0.03, pos_tol: float = 2e-4, rot_tol: float = 2e-3):
        """Joints putting the wrist link at (p, R), from ``seed``: (q, converged)."""
        p, R = np.asarray(p, float), np.asarray(R, float)
        q = np.clip(np.asarray(seed, float)[:7].copy(), self.lo, self.hi)
        for _ in range(iters + 1):
            F = self.frames(q)
            T = F[-1]
            ep, er = p - T[:3, 3], _rot_vec_pi(R @ T[:3, :3].T)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                return q, True
            J = np.zeros((6, 7))
            for i in range(7):
                z, o = F[i][:3, 2], F[i][:3, 3]
                J[:3, i], J[3:, i] = np.cross(z, T[:3, 3] - o), z
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), np.concatenate([ep, er]))
            s = float(np.abs(dq).max())
            q = np.clip(q + (dq * (0.3 / s) if s > 0.3 else dq), self.lo, self.hi)
        return q, False


def arm_q(env) -> np.ndarray:
    return np1(env.robot.arm_ent.get_dofs_position())[:7]


def home_joints(env) -> np.ndarray:
    """The arm controller's home joints, its IK's posture target (joints 1-6 drawn to it, ``ARM``; joint 7 free);
    the measured joints if it has none."""
    hq = getattr(env.robot.arm_ctrl, "home_q", None)
    return np1(hq)[:7].astype(float) if hq is not None and np1(hq).size >= 7 else arm_q(env)


def franka(env) -> Franka:
    """The arm's kinematics placed by its measured base and wrist link."""
    arm, link = env.robot.arm_ent, env.robot.arm_ctrl._link
    lo, hi = arm.get_dofs_limit()
    base = arm.base_link
    return Franka(np1(base.get_pos()), quat_to_mat(np1(base.get_quat())), np1(lo), np1(hi), arm_q(env),
                  np1(link.get_pos()), quat_to_mat(np1(link.get_quat())))


def path_margin(env, pk: Picker, poses) -> float:
    """The seven joints' least margin to their limits (rad) along the hand poses ``poses`` ((grasp point, wrist R)
    each), each solved from the one before, the first from the arm's measured joints; -inf where one has none."""
    kin = franka(env)
    q, worst = arm_q(env), math.inf
    for g, R in poses:
        q, ok = kin.ik(np.asarray(g, float) - R @ pk.pilot.grasp_w, R, q)
        if not ok:
            return -math.inf
        worst = min(worst, kin.margin(q, joints=7))
    return worst


class CtrlIK:
    """The arm controller's own IK as a path predictor: its Mink backend's solve (the same model, tasks and costs,
    joint and step limits, iterations and step size) on a private solver state given the live one's posture target
    (``ARM``: joints 1-6 drawn to the home joints, joint 7 free), each control step's target solved from the joints
    the step before left, the first from the measured joints (the arm follows its commands closely).  The plain
    least-squares IK (``Franka.ik``) knows no draw to home: its joints at a turn back's end were 13-86 deg off the
    measured, these within 0.2 deg (debug start g57), at 3-4 ms a step."""

    def __init__(self, env):
        c = env.robot.arm_ctrl
        self.c, self.be = c, c._backend
        self.st = self.be._make_state(self.be._mujoco_model, self.be._end_link_name)
        self.idx = list(self.be.dofs_idx)

    def start(self) -> np.ndarray:
        """The measured joints (the arm entity's, as the controller reads them), the live posture target taken."""
        live = self.be._states[0].posture_target_q if self.be._states else None
        self.st.posture_target_q = None if live is None else np.array(live, float).copy()
        return np1(self.c._full_qpos_template(1)).astype(float)

    def run(self, pk: Picker, qf, poses):
        """Step the solve along ``poses`` ((grasp point target, wrist R), one per control step) from the joints
        ``qf`` (``start``'s): (the joints after, and after each step the arm's seven joints and how far the grasp
        point is predicted off its target, m)."""
        gw, off = pk.pilot.grasp_w, pk.pilot.bias + pk.pilot.trim
        lever = float(np.linalg.norm(gw))
        qf, qs, lags = np.array(qf, float), [], []
        for g, R in poses:
            R = np.asarray(R, float)
            q = self.be._solve_single_target(
                state=self.st, q_init_row=torch.as_tensor(qf.copy()),
                pos_tgt_row=torch.as_tensor(np.asarray(g, float) + off - R @ gw), rot_tgt_row=torch.as_tensor(R),
                iterations=self.c.mink_substeps, integration_dt=self.c._integration_dt, posture_target_row=None,
                hold=False)
            qf[self.idx] = np.asarray(q, float).reshape(-1)[:len(self.idx)]
            cf = self.st.configuration
            lags.append(float(np.linalg.norm(self.st.position_task.compute_error(cf)[:3]))
                        + lever * float(np.linalg.norm(self.st.orientation_task.compute_error(cf)[3:])))
            qs.append(qf[self.idx[:7]].copy())
        return qf, qs, lags


def ctrl_ik(env) -> CtrlIK:
    """The episode's ``CtrlIK`` (made once per controller backend)."""
    ik = getattr(env, "_c01_ctrl_ik", None)
    if ik is None or ik.be is not env.robot.arm_ctrl._backend:
        ik = env._c01_ctrl_ik = CtrlIK(env)
    return ik


def stand_ik(env) -> CtrlIK:
    """The episode's ``CtrlIK`` for ``stand_check``, apart from ``ctrl_ik``'s (made once per controller backend)."""
    ik = getattr(env, "_c01_stand_ik", None)
    if ik is None or ik.be is not env.robot.arm_ctrl._backend:
        ik = env._c01_stand_ik = CtrlIK(env)
    return ik


def insert_ik(env) -> CtrlIK:
    """The episode's ``CtrlIK`` for ``insert_clear``, apart from the others (made once per controller backend)."""
    ik = getattr(env, "_c01_insert_ik", None)
    if ik is None or ik.be is not env.robot.arm_ctrl._backend:
        ik = env._c01_insert_ik = CtrlIK(env)
    return ik


def glide_poses(p0, R0, p1, R1, dt: float, speed: float = 0.05, t_min: float = 0.3) -> list:
    """The targets ``Picker.glide`` gives from (p0, R0) to (p1, R1), one per control step ((grasp point, wrist R);
    its holds for a lagging arm left out)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    q0, q1 = mat_to_quat(np.asarray(R0, float)), mat_to_quat(np.asarray(R1, float))
    n = max(1, int(max(t_min, float(np.linalg.norm(p1 - p0)) / speed, quat_angle(q0, q1) / TURN_SPEED) / dt))
    return [(p0 + (p1 - p0) * smooth(k / n), quat_to_mat(slerp(q0, q1, smooth(k / n)))) for k in range(1, n + 1)]


def turn_poses(g, R, u, ang: float, dt: float, rate: float = PITCH_BACK_RATE) -> list:
    """The targets of ``pitch_back``'s turns (``slow_turn``, 30 deg at most each) by ``ang`` about the axis ``u``
    from the wrist rotation R, the grasp point at g."""
    out, done = [], 0.0
    while ang - done >= 0.5 * DEG:
        th = min(ang - done, 30.0 * DEG)
        Rs = axis_angle(u, done) @ np.asarray(R, float)
        out += glide_poses(g, Rs, g, axis_angle(u, th) @ Rs, dt, t_min=max(0.3, th / rate))
        done += th
    return out


def sense_quat(env, pk: Picker, a, c, path, refuse: bool = False) -> np.ndarray | None:
    """The wrist quaternion for approach ``a`` and closing axis ``c`` or ``-c`` (the same pinch; with the fingers
    closed, the same push): the smaller turn from the wrist's home orientation (``Picker.quat``), unless along the
    grasp points ``path`` the arm's joints keep less than SENSE_MIN inside their limits that way (``path_margin``)
    and more (and some) the other.  (Kept within a quarter turn of home, the travel's turn through home, VIA_HOME,
    stays inside joint 7's range.)  ``refuse`` (the nuts' moves): the other way too if this way has no IK and that
    has, and None if neither has IK all along ``path``: the move is not flown."""
    q1, q2 = pk.pilot.quat_for(a, c), pk.pilot.quat_for(a, -c)
    near, far = (q1, q2) if quat_angle(pk.home[1], q1) <= quat_angle(pk.home[1], q2) else (q2, q1)
    m = path_margin(env, pk, [(g, quat_to_mat(near)) for g in path])
    if m >= SENSE_MIN:
        return near
    m2 = path_margin(env, pk, [(g, quat_to_mat(far)) for g in path])
    none = refuse and m == m2 == -math.inf
    other = m2 > max(m, 0.0) or (refuse and m == -math.inf < m2)
    _log(env, f"wrist: the joints {m:.2f} rad inside their limits with the closing axis's sense nearer home, "
              f"{m2:.2f} the other way: {'no IK either way' if none else 'the other' if other else 'nearer home'}")
    return None if none else far if other else near


def turn_sense(env, pk: Picker, pin: Pinch, turn: float, a, p_lift, p_turn, after=()) -> tuple[float, float]:
    """For a part pinched from above by ``pin`` and turned to hang from the pads (``stand_screw``,
    ``take_driver``): lifted to ``p_lift``, turned ``turn`` about the vertical on the way to ``p_turn``, turned there
    about the closing axis until the approach is ``a``, then carried to the grasp points ``after``.  The pinch's
    sense (1 or -1 on ``pin.c``) whose path keeps the arm's joints furthest inside their limits (``path_margin``,
    through the second turn's middle), and that margin."""
    best = None
    for sg in (1.0, -1.0):
        m, _, _ = turn_path(env, pk, pin, sg, turn, a, p_lift, p_turn, after)
        if best is None or m > best[1]:
            best = (sg, m)
    return best


def turn_path(env, pk: Picker, pin: Pinch, sg: float, turn: float, a, p_lift, p_turn, after=()):
    """``turn_sense``'s path for the sense ``sg``: (the joints' least margin along it, the wrist's rotation at the
    pinch, the wrist's rotation at the end)."""
    R0 = quat_to_mat(pk.pilot.quat_for(pin.a, sg * pin.c))
    R1 = rz(turn) @ R0
    v = rot_vec(rot_between(R1 @ pk.pilot.approach_w, a))
    R2h = axis_angle(unit(v), 0.5 * float(np.linalg.norm(v))) @ R1 if np.linalg.norm(v) > 1e-9 else R1
    R2 = rot_between(R1 @ pk.pilot.approach_w, a) @ R1
    m = path_margin(env, pk, [(pin.p, R0), (p_lift, R0), (p_turn, R1), (p_turn, R2h), (p_turn, R2)]
                    + [(g, R2) for g in after])
    return m, R0, R2


def hand_boxes(pk: Picker) -> list:
    """The hand's links' boxes, as corners in the hand's (approach, closing, third axis) frame about the grasp point;
    read with the hand at rest (pointing down along the world's axes, its links' world boxes are its own)."""
    g, R = hand_frame(pk)
    M = np.stack([R @ pk.pilot.approach_w, R @ pk.pilot.closing_w,
                  R @ np.cross(pk.pilot.approach_w, pk.pilot.closing_w)], 1)
    out = []
    for link in pk.env.robot.hand_ent.links:
        try:
            box = np1(link.get_AABB()).reshape(2, 3)
        except Exception:               # a link without collision geometry
            continue
        corners = np.array([[box[i, 0], box[j, 1], box[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        out.append((corners - g) @ M)
    return out


def lowest_point(kin: Franka, pk: Picker, boxes, q) -> float:
    """The lowest point of the arm (its joints' axes from joint 3 on, less LINK_R) and of ``boxes`` (corners in the
    hand frame, ``hand_boxes``) at joints ``q``."""
    F = kin.frames(q)
    low = min(float(T[2, 3]) for T in F[2:]) - LINK_R
    Tw = F[-1]
    R = Tw[:3, :3]
    a, c = R @ pk.pilot.approach_w, R @ pk.pilot.closing_w
    M = np.stack([a, c, np.cross(a, c)], 1)
    g = Tw[:3, 3] + R @ pk.pilot.grasp_w
    return min([low] + [float((g + b @ M.T)[:, 2].min()) for b in boxes])


# ── 0: the bins ──────────────────────────────────────────────────────────────────────────────────────────────────
class BinRef:
    """A bin as ``env.pad_force`` reads a part: its link."""

    def __init__(self, b):
        self.link = b.entity.base_link.idx


def j7(env) -> float:
    return float(np1(env.robot.arm_ent.get_dofs_position())[6])


def joint_margins(env) -> np.ndarray:
    """The arm's seven joints' margins to their limits now (rad), from the measured joints."""
    if not hasattr(env, "_c01_limits"):
        lo, hi = env.robot.arm_ent.get_dofs_limit()
        env._c01_limits = (np1(lo)[:7], np1(hi)[:7])
    lo, hi = env._c01_limits
    q = arm_q(env)
    return np.minimum(q - lo, hi - q)


def bin_frame(env, b):
    """(base centre, rotation, its long axis (horizontal), the approach: horizontal, across it, away from the
    robot)."""
    o, R = env.bin_pose(b)
    L = unit(R[:, 0] - UP * float(R[:, 0] @ UP))
    a = unit(np.cross(UP, L))
    return o, R, L, (a if a[0] >= 0 else -a)


def rolled(q, a, phi: float) -> np.ndarray:
    """Wrist orientation ``q`` turned by ``phi`` about the world axis ``a``."""
    return mat_to_quat(axis_angle(a, phi) @ quat_to_mat(q))


def loose(env):
    """The fasteners out of the bins and not parked: on the table (or anywhere else)."""
    return [it for it in (*env.screws, *env.nuts) if not env.parked(it) and env.where(it) < 0]


def plan_turn(env, pk: Picker, kin: Franka, boxes, P):
    """The turn over P: for the hand pointing down with closing axis c (16 yaws) and the turn about c either way, the
    arm's IK chain from its measured configuration in 15-degree steps to POUR_ANGLE + POUR_SHAKE.  Of the chains that
    keep joints 1-6 POUR_MARGIN inside their limits and the arm, the hand and the bin POUR_CLEAR over the table, the
    one with the most margin (a long carry costs).  Returns (c, the turn's sign, the hand's quaternion pointing down)
    or None.  The plan picks the yaw and the way; the arm's own IK then follows the turn (its configuration ends up
    to 15 deg off the chain's in joints 1 and 3: its posture cost pulls toward its first solve's)."""
    q_now = arm_q(env)
    floor = table_z(env) + POUR_CLEAR
    top = POUR_ANGLE + POUR_SHAKE
    angles = [min(top, j * 15.0 * DEG) for j in range(1, int(math.ceil(top / (15.0 * DEG))) + 1)]
    best = None
    for k in range(16):
        c = np.array([math.cos(k * math.pi / 8), math.sin(k * math.pi / 8), 0.0])
        q0 = pk.pilot.quat_for(DOWN, c)
        qa, ok = kin.ik(pk.pilot.wrist_for(P, q0), quat_to_mat(q0), q_now)
        if not ok or kin.margin(qa) < POUR_MARGIN or lowest_point(kin, pk, boxes, qa) < floor:
            continue
        for sgn in (1.0, -1.0):
            qk, m = qa, kin.margin(qa)
            for ang in angles:
                qt = rolled(q0, c, sgn * ang)
                qn, ok = kin.ik(pk.pilot.wrist_for(P, qt), quat_to_mat(qt), qk)
                if (not ok or kin.margin(qn) < POUR_MARGIN or float(np.abs(qn - qk).max()) > 0.8
                        or lowest_point(kin, pk, boxes, qn) < floor):
                    break
                qk, m = qn, min(m, kin.margin(qn))
            else:
                score = min(m, 0.6) - 0.15 * float(np.abs(qa - q_now).max())
                if best is None or score > best[0]:
                    best = (score, c, sgn, q0)
    return None if best is None else best[1:]


def turn_about(pk: Picker, P, c, q0, a0: float, a1: float):
    """Turn the hand at P about the world axis c from a0 to a1 (rad, from q0) in POUR_STEP steps, each settled.
    Returns (whether the arm followed, the angle reached)."""
    n = max(1, int(math.ceil(abs(a1 - a0) / POUR_STEP - 1e-9)))
    for j in range(1, n + 1):
        ang = a0 + (a1 - a0) * j / n
        yield from pk.glide(P, rolled(q0, c, ang), pk.gap, t_min=abs(a1 - a0) / n / POUR_RATE)
        yield from pk.settle(tol=0.003, timeout=1.0)
        if float(np.linalg.norm(pk.pilot.grasp_now() - P)) > POUR_LOST:
            return False, ang
    return True, a1


def pour_bin(env, pk: Picker, b, patch, kin: Franka, boxes):
    """Empty bin ``b`` onto the table at ``patch``: pinched from above across its x walls (its opening faces the
    palm), lifted, carried over the patch, the hand turned about the vertical to the closing axis the plan picks
    (``plan_turn``), and turned POUR_ANGLE about that axis: the opening faces down, the parts slide out over the
    lower long wall and fall clear of the hand, which hangs on the other side.  Held, shaken while a part stays in,
    turned back, carried back, put down BIN_BACK farther from the robot than it stood (``bin_back``) and let go.
    Returns whether it was turned."""
    o, _, L, _ = bin_frame(env, b)
    tz = table_z(env)
    g = o + UP * POUR_GRASP_H
    gap = 2 * float(b.geom.outer[0]) + 2 * BIN_OPEN
    cg = L if float(L @ pk.closing()) >= 0 else -L
    qg = pk.pilot.quat_for(DOWN, cg)
    yield from pk.travel(g + UP * 0.06, qg, gap, z_clear=tz + CARRY_Z)
    yield from pk.glide(g + UP * 0.01, qg, gap, speed=0.05)
    hit = yield from pk.guarded(g, gap, speed=0.03, guard=3.0)
    yield from pk.pilot.close(g, qg, gap, squeeze=BIN_SQUEEZE)
    pk.p, pk.q, pk.gap = g.copy(), qg, pk.pilot.grip_gap
    f = env.pad_force(BinRef(b))
    _log(env, f"bin {b.label}: pinched (hit {hit}), pads {np.round(f, 2).tolist()} N")
    if min(f) < 0.3:
        yield from pk.open_to(gap)
        yield from pk.glide(pk.p + UP * 0.08, qg, gap, speed=0.10)
        return False
    up = np.array([g[0], g[1], tz + CARRY_Z])
    yield from pk.glide(up, qg, pk.gap, speed=0.08)
    yield from pk.settle(tol=0.002, timeout=1.0)
    rim, ox, oy = float(b.geom.rim), float(b.geom.outer[0]), float(b.geom.outer[1])
    held = [*boxes, np.array([[h, cs * ox, ls * oy] for h in (POUR_GRASP_H - rim, POUR_GRASP_H)
                               for cs in (-1, 1) for ls in (-1, 1)])]
    plan, P = None, None
    for z in POUR_Z:
        P = np.array([patch[0], patch[1], tz + z])
        plan = plan_turn(env, pk, kin, held, P)
        if plan is not None:
            break
    turned = plan is not None
    if turned:
        c, sgn, q0 = plan
        yield from pk.glide(P, q0, pk.gap, speed=0.08)
        yield from pk.settle(tol=0.002, timeout=1.5)
        turned, ang = yield from turn_about(pk, P, c, q0, 0.0, sgn * POUR_ANGLE)
        if turned:
            yield from pk.hold(POUR_HOLD)
            for _ in range(2):
                if not any(env.in_bin(it, b) for it in (*env.screws, *env.nuts)):
                    break
                for d in (POUR_SHAKE, -POUR_SHAKE, 0.0):
                    yield from pk.glide(P, rolled(q0, c, sgn * (POUR_ANGLE + d)), pk.gap, t_min=0.4)
                yield from pk.hold(0.5)
        _log(env, f"bin {b.label}: turned {math.degrees(ang):+.0f} deg about {np.round(c[:2], 2).tolist()} over "
                  f"{np.round(P, 3).tolist()} (followed: {turned}), pads "
                  f"{np.round(env.pad_force(BinRef(b)), 2).tolist()} N, left in it "
                  f"{[it.label for it in (*env.screws, *env.nuts) if env.in_bin(it, b)]}")
        yield from turn_about(pk, P, c, q0, ang, 0.0)
    else:
        _log(env, f"bin {b.label}: no turn over the patch keeps the arm inside its limits and over the table")
    g2 = bin_back(env, pk, b, g, quat_to_mat(qg))
    _log(env, f"bin {b.label}: put back {(float(g2[0]) - float(g[0])) * 1e3:+.0f} mm in x from where it stood")
    yield from pk.glide(np.array([g2[0], g2[1], up[2]]), qg, pk.gap, speed=0.08)
    yield from pk.settle(tol=0.002, timeout=1.0)
    yield from pk.guarded(g2 + UP * 0.002, pk.gap, speed=0.03, guard=2.0)
    yield from pk.open_to(gap, seconds=0.5)
    yield from pk.glide(pk.p + UP * 0.10, qg, gap, speed=0.10)
    return turned


def pour(env, pk: Picker, plan: Plan):
    """Empty both bins, each onto its patch; a bin with parts still in it is poured again."""
    kin, boxes = franka(env), hand_boxes(pk)
    pk.boxes = boxes
    for b, patch in zip(env.bins, PATCH):
        for _ in range(POUR_TRIES):
            if not any(env.in_bin(it, b) for it in (*env.screws, *env.nuts)):
                break
            yield from pour_bin(env, pk, b, patch, kin, boxes)
            yield from pk.wait_still(loose(env), timeout=2.0)
        left = [it.label for it in (*env.screws, *env.nuts) if env.in_bin(it, b)]
        _log(env, f"bin {b.label}: emptied, left in it {left}; out "
                  f"{[(it.label, np.round(env.item_pose(it)[0][:2], 3).tolist()) for it in loose(env)]}")
    need_s = sum(1 for it in env.screws if env.where(it) < 0 and not env.parked(it))
    need_n = sum(1 for it in env.nuts if env.where(it) < 0 and not env.parked(it))
    return need_s >= 2 and need_n >= 2


def bin_back(env, pk: Picker, b, g, R) -> np.ndarray:
    """The grasp point at which poured bin ``b`` (pinched at ``g`` as it stood, the wrist rotation ``R``) is put
    back: BIN_BACK farther from the robot (+x), the first shift whose footprint (``bin_keepout``, 15 mm) holds no
    point of a loose part and over which the arm keeps its joints SENSE_MIN inside their limits; or else ``g``."""
    x0, x1, y0, y1 = env.bin_keepout(b, 0.015)
    pts = [env.item_surface(it)[:, :2] for it in loose(env)]
    g = np.asarray(g, float)
    for dx in BIN_BACK:
        if any(bool(np.any((P[:, 0] > x0 + dx) & (P[:, 0] < x1 + dx) & (P[:, 1] > y0) & (P[:, 1] < y1)))
               for P in pts):
            continue
        g2 = g + np.array([dx, 0.0, 0.0])
        if path_margin(env, pk, [(g2 + UP * 0.06, R), (g2, R)]) >= SENSE_MIN:
            return g2
    return g


def hand_over_bins(env, pk: Picker, g, R) -> list:
    """The bins the hand would be over with its grasp point at ``g`` and the wrist rotation ``R``: one of its link
    boxes (``hand_boxes``, read at rest) within BIN_CLEAR of the bin's footprint and lower than its rim plus
    BIN_CLEAR (the boxes' world bounds).  Empty before the boxes are read."""
    if pk.boxes is None:
        return []
    R = np.asarray(R, float)
    a, c = R @ pk.pilot.approach_w, R @ pk.pilot.closing_w
    M = np.stack([a, c, np.cross(a, c)], 1)
    W = [np.asarray(g, float) + bx @ M.T for bx in pk.boxes]
    out = []
    for b in env.bins:
        x0, x1, y0, y1 = env.bin_keepout(b, BIN_CLEAR)
        rim = float(env.from_bin(b, np.array([[0.0, 0.0, float(b.geom.rim)]]))[0, 2]) + BIN_CLEAR
        if any(float(w[:, 0].min()) < x1 and float(w[:, 0].max()) > x0 and float(w[:, 1].min()) < y1
               and float(w[:, 1].max()) > y0 and float(w[:, 2].min()) < rim for w in W):
            out.append(b.label)
    return out


# ── 1: the nuts ──────────────────────────────────────────────────────────────────────────────────────────────────
def nut_target(plan: Plan, k: int, env) -> tuple[np.ndarray, float]:
    """The place of nut k (its centre, the nut on the table) and its corner yaw: pocket 0 at the site; pocket 1 at
    NUT_SPACING from nut 0 as it lies, along the block's x axis."""
    yaw_x = yaw_of(plan.R[:, 0])
    c = plan.pocket(k)
    if k == 1 and plan.nuts:
        p0, _, _ = nut_state(env, plan.nuts[0])
        c = p0 + plan.R[:, 0] * (HOLE_X[1] - HOLE_X[0])
    c = np.array([c[0], c[1], table_z(env) + 0.5 * NUT_H])
    return c, wrap(yaw_x, SIXTH)


def nut_error(env, it, c, yaw_t) -> tuple[float, float, float]:
    """(horizontal distance from its place, corner yaw error, tilt) of a nut."""
    p, n, yaw = nut_state(env, it)
    return float(np.linalg.norm((p - c)[:2])), abs(wrap(yaw - yaw_t, SIXTH)), math.acos(min(1.0, float(n[2])))


def flat_nut_pinch(env, pk: Picker, it, near_yaw: float) -> Pinch:
    """A pinch on a nut lying flat: from above, across the pair of flats whose normal is nearest ``near_yaw``
    (mod 180 deg), the fingertips TIP_ABOVE_TABLE over the table."""
    p, _, yaw_c = nut_state(env, it)
    normals = [yaw_c + SIXTH / 2 + SIXTH * j for j in range(3)]
    psi = min(normals, key=lambda a: abs(wrap(a - near_yaw, math.pi)))
    c = np.array([math.cos(psi), math.sin(psi), 0.0])
    tip = table_z(env) + TIP_ABOVE_TABLE + 0.0002
    g = np.array([p[0], p[1], tip + pk.grip.tip])
    return Pinch(p=g, a=DOWN.copy(), c=c, gap=NUT_FLATS + 2 * 0.003, width=NUT_FLATS, cover=0.8,
                 station=p.copy(), depth=float(p[2] + 0.5 * NUT_H - tip))


def set_down(pk: Picker, it, drop: float, speed: float = 0.01):
    """Lower the held part straight down until its lowest point is ``drop`` over the table (guarded), let go and
    leave upwards."""
    env = pk.env
    low = float(env.lowest(it)[2]) - table_z(env)
    target = pk.p + DOWN * max(0.0, low - drop)
    yield from pk.guarded(target, pk.gap, speed=speed, guard=3.0)
    yield from pk.open_to(pk.gap + 0.006, seconds=0.5)
    yield from pk.hold(0.2)
    yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.05)
    yield from pk.wait_still([it], timeout=2.0)


def nut_tilt(env, it) -> float:
    """The angle of a nut's axis off the vertical (rad)."""
    return math.acos(min(1.0, float(nut_state(env, it)[1][2])))


def left_as_is(env, plan: Plan, it, move: str) -> bool:
    """Whether ``move`` ("push", "pinch") failed on nut ``it`` and left it lying as it lies now: its centre
    within LEFT_MOVE, its axis within LEFT_TURN of where that move left it (``leave``)."""
    p, n, _ = nut_state(env, it)
    return any(o is it and m == move and float(np.linalg.norm(p - p0)) < LEFT_MOVE
               and float(n @ n0) > math.cos(LEFT_TURN) for o, m, p0, n0 in plan.left)


def leave(env, plan: Plan, it, move: str, before) -> None:
    """Note that ``move`` failed on nut ``it`` if it lies as it lay before (``before``: its ``nut_state`` then)."""
    p, n, _ = nut_state(env, it)
    if float(np.linalg.norm(p - before[0])) < LEFT_MOVE and float(n @ before[1]) > math.cos(LEFT_TURN):
        plan.left.append((it, move, p, n))


def lift_of(env, it) -> float:
    """How far nut ``it``'s lowest point lies over the table where that is more than RAISE (it lies on something:
    another nut, in its bore); 0 else."""
    lift = float(env.lowest(it)[2]) - table_z(env)
    return lift if lift > RAISE else 0.0


def off_table(env, it) -> str:
    """Why nut ``it`` does not lie on the table ('' if it does): its lowest point more than RAISE over the table, or
    another loose nut's centre within NUT_FLATS of its own across and lower (by RAISE at least): two nuts that close
    do not both lie on the table (a debug start from dev seed 110's pour: a nut tipped off another's bore left that
    one standing with its corner in the first's bore, at the table, the centres 7.6 mm apart)."""
    lift = lift_of(env, it)
    if lift:
        return f"its lowest point {lift * 1e3:.1f} mm over the table"
    p = env.item_pose(it)[0]
    for o in loose(env):
        if o is it or o not in env.nuts:
            continue
        q = env.item_pose(o)[0]
        d = float(np.linalg.norm((q - p)[:2]))
        if d < NUT_FLATS and float(q[2]) < float(p[2]) - RAISE:
            return f"nut {o.label}'s centre {d * 1e3:.1f} mm from its own and lower"
    return ""


def in_pocket(env, it) -> bool:
    """Whether nut ``it`` is in a pocket of the bottom half: captured (parked, the fixed copy in its place) or inside
    one of the free half's pockets wherever the half lies (its centre within NUT_FLATS / 2 of the pocket's axis and
    its top over the half's lower face)."""
    if env.parked(it):
        return True
    p, R = env.free_half_pose()
    for k in range(2):
        _, m = env.nut_in_pocket(it, p, R, k)
        if m["radial_mm"] * MM < 0.5 * NUT_FLATS and -NUT_H < m["top_mm"] * MM < 0.001:
            return True
    return False


def push_clear(env, it, start, s, length: float) -> list:
    """(room, label) of each other part and bin in the closed fingers' sweep from ``start`` along ``s`` for
    ``length`` (its ends 20 mm longer): its distance across the push line, less 35 mm for a bin (its disc round its
    centre), so that only a bin's room can be under 0: the push line runs inside its disc.  A nut lying flat does not
    count: its top (NUT_H) is under the fingers' lowest point (TOPPLE_LOW)."""
    things = [(env.item_pose(o)[0], 0.0, o.label) for o in env.active()
              if o is not it and not (o in env.nuts and nut_tilt(env, o) < FLAT_TILT)]
    things += [(env.bin_pose(b)[0], 0.035, b.label) for b in env.bins]
    out = []
    for c, r, label in things:
        q = (c - start)[:2]
        along = float(q @ s[:2])
        if -0.02 - r < along < length + 0.02 + r:
            out.append((abs(float(q[0] * s[1] - q[1] * s[0])) - r, label))
    return out


def push_blocked(env, it, start, s, length: float) -> float:
    """How close (m, across the push) the nearest other part or bin comes to the closed fingers' sweep from
    ``start`` along ``s`` for ``length`` (``push_clear``); 1.0 if none is in its length."""
    return min([1.0] + [room for room, _ in push_clear(env, it, start, s, length)])


def topple_nut(env, pk: Picker, it, flat: float = TOPPLE_TILT):
    """Tip a nut standing on a side (or lying on another nut) over onto a face: the closed fingers, pointing down,
    their lowest point TOPPLE_LOW over the table (or that over its own lowest point, where that lies more than RAISE
    up: ``lift_of``; dev seed 110, a nut standing with a corner in another's bore, its centre 12.2 mm up, still stood
    at 73 deg after both pushes at 11 mm), pushed along its axis against its upper half (the way with room,
    of those the one away from the nearest other nut; of the two, the ones the arm reaches, ``sense_quat``).  A push
    whose room is under 0 (``push_blocked``: the push line runs inside a bin's disc) would run into the bin and is
    not flown: on dev seed 162 a nut stood on a side against the nut bin's wall, its pushes' room -29 to -14 mm, and
    on the fourth the hand came down at 78 mm/s onto the bin's rim, the wrist's 10 ms force 48.1 N.  The cut is 0,
    not TOPPLE_WIDTH (under which the room is logged, and the push flown): at 45 mm it would have dropped pushes that
    tipped their nuts over on val seeds 0 and 2 and on dev seeds 126, 135, 143, 149, 158, 166 and 168.  Returns
    whether it lies within ``flat`` of flat; None, with nothing flown, if the arm reaches neither way or the first
    push would run into a bin (the take goes on with the other nuts), False if a later one would."""
    tz = table_z(env)
    length = TOPPLE_BACK + TOPPLE_PUSH
    for k in range(TOPPLE_TRIES):
        p, R = env.item_pose(it)
        nh = unit(R[:, 2] - UP * float(R[:, 2] @ UP))
        others = [env.item_pose(o)[0] for o in env.nuts if o is not it and not env.parked(o)]
        near = min(others, key=lambda c: float(np.linalg.norm((c - p)[:2])), default=None)
        ways = []
        for s in (nh, -nh):
            start = p - s * (0.5 * NUT_H + FINGER_FACE + TOPPLE_BACK)
            away = 0.0 if near is None else float(s[:2] @ (p - near)[:2])
            ways.append((push_blocked(env, it, start, s, length), s, start, away))
        ways.sort(key=lambda w: (w[0] >= TOPPLE_WIDTH, w[3] if w[0] >= TOPPLE_WIDTH else w[0]), reverse=True)
        # the closing axis across the push either way (the fingers closed), chosen as a pinch's (``sense_quat``).
        # Seed 2, with ``quat_for`` alone: from the push on nut_1 (0.69 m out) the next pinch's travel turned the
        # wrist back through its home orientation in place (VIA_HOME), joint 7 ran into its limit (166 deg), and the
        # arm's other joints swung the hand 330-393 mm off its target, down onto the table: a finger frame on it at
        # 165 N, then the hand at 712 N (the wrist 1126 N over 10 ms, 1666 N raw)
        lift = lift_of(env, it)                  # a nut on another (its corner in that one's bore): its own level
        if lift:
            _log(env, f"nut {it.label}: its lowest point {lift * 1e3:.1f} mm over the table; the push that much "
                      f"higher")
        for room, s, start, _ in ways:
            g0 = np.array([start[0], start[1], tz + lift + TOPPLE_LOW + pk.grip.tip])
            q = sense_quat(env, pk, DOWN, np.cross(s, DOWN), [g0 + UP * 0.03, g0, g0 + s * length], refuse=True)
            if q is not None:
                break
        else:
            _log(env, f"nut {it.label}: the arm reaches neither push to tip it over; not flown")
            return None if k == 0 else False
        if room < TOPPLE_WIDTH:
            _log(env, f"nut {it.label}: no room to tip it over ({room * 1e3:.0f} mm)")
        if room < 0.0:                           # the push line inside a bin's disc: the push would run into it
            inside = ", ".join(label for r, label in push_clear(env, it, start, s, length) if r < 0.0)
            _log(env, f"nut {it.label}: not flown (the push line runs inside {inside}'s disc, room "
                      f"{room * 1e3:.0f} mm)")
            return None if k == 0 else False
        yield from pk.travel(g0 + UP * 0.03, q, 0.0, z_clear=tz + 0.08)
        yield from pk.guarded(g0, 0.0, speed=0.02, guard=2.0)
        yield from pk.guarded(g0 + s * length, 0.0, speed=TOPPLE_SPEED, guard=3.0)
        yield from pk.glide(pk.p + UP * 0.04, q, 0.0, speed=0.05)
        yield from pk.wait_still([it], timeout=1.5)
        if nut_tilt(env, it) < flat:
            return True
    return False


def spread_ways(env, pk: Picker, it, stopped=(), clear_of=None) -> list:
    """``spread_nut``'s pushes on nut ``it``, the most room first: (the room round it at the push's end, the push's
    direction, the closing axis, the grasp points: over the start, the start, the end).  The closed fingers point
    down, their width along the push (the closing axis across it, as ``topple_nut``'s), their face TOPPLE_BACK off
    its corners at the start and their lowest point SPREAD_LOW over its own lowest point or the table, whichever is
    higher.  Of SPREAD_DIRS directions evenly round, those along which (the path sampled every SPREAD_STEP down from
    30 mm over the start and along the push, the closing axis either way) the hand keeps CLEAR_WALL from the bins and
    CLEAR_PART from every other part (the screws, the halves, the tools, the other nuts), the nut's sweep keeps
    NUT_R + CLEAR_WALL across from the bins' walls ahead and drives it into no other part (SPREAD_NEARER: its
    outline, the hull of its points across, moved along the push in SPREAD_STEP; of the parts' points, those between
    RAISE over its own lowest point and CLEAR_PART over its top: one it lies on passes under it), and not along a
    push of ``stopped`` (within half a direction's step); given a place ``clear_of``, one that leaves the nut's centre
    PLACE_CLEAR from it at least.  The room: from its centre at the end to the nearest point of a wall or another
    part, capped at the hand's reach round it."""
    tz = table_z(env)
    p, _ = env.item_pose(it)
    low = max(tz, float(env.lowest(it)[2]))
    cl = clutter_for(env, it)
    length = TOPPLE_BACK + SPREAD_PUSH
    back = NUT_R + FINGER_FACE + TOPPLE_BACK
    V = pk.grip.vertices(np.zeros(3), DOWN, np.array([1.0, 0.0, 0.0]), 0.0)
    reach = back + float(np.linalg.norm(V[:, :2], axis=1).max()) + 0.01   # the hand's footprint along a push

    def near(X):
        return X[np.linalg.norm(X[:, :2] - p[:2], axis=1) < reach] if len(X) else X
    walls, parts = near(cl.walls), near(cl.parts)
    W2 = walls[:, :2]
    meet = (parts[:, 2] > low + RAISE) & (parts[:, 2] < low + NUT_H + CLEAR_PART) if len(parts) else []
    P2 = parts[meet][:, :2] if len(parts) else parts[:, :2]
    hull = ConvexHull(env.item_surface(it)[:, :2]).equations          # inside where N x + off <= 0
    N, off = hull[:, :2], hull[:, 2]
    d0 = (P2 @ N.T + off).max(1) if len(P2) else np.zeros(0)          # each point's distance out of the outline
    ts = np.linspace(0.0, SPREAD_PUSH, max(2, int(math.ceil(SPREAD_PUSH / SPREAD_STEP))) + 1)
    obst = np.vstack([W2, parts[:, :2]]) if len(parts) else W2
    k_down, k_along = int(round(0.03 / SPREAD_STEP)), max(2, int(math.ceil(length / SPREAD_STEP)))
    out = []
    for j in range(SPREAD_DIRS):
        th = 2.0 * math.pi * j / SPREAD_DIRS
        s = np.array([math.cos(th), math.sin(th), 0.0])
        if any(float(s @ u) > math.cos(math.pi / SPREAD_DIRS) for u in stopped):
            continue
        if clear_of is not None and float(np.linalg.norm(p[:2] + s[:2] * SPREAD_PUSH - clear_of[:2])) < PLACE_CLEAR:
            continue
        c = np.cross(s, DOWN)
        start = p - s * back
        g0 = np.array([start[0], start[1], low + SPREAD_LOW + pk.grip.tip])
        path = [g0 + UP * (0.03 * i / k_down) for i in range(k_down, 0, -1)] \
            + [g0 + s * (length * i / k_along) for i in range(k_along + 1)]
        if pk.grip.lowest(g0, DOWN, c, 0.0) < tz:
            continue
        # the hand clear of the bins' walls and of the other parts all along, the closing axis either way
        if min(pk.grip.clearance(walls, g, DOWN, sg * c, 0.0, fingers=False) for g in path for sg in (1, -1)) \
                < CLEAR_WALL:
            continue
        if min(pk.grip.clearance(parts, g, DOWN, sg * c, 0.0, fingers=False) for g in path for sg in (1, -1)) \
                < CLEAR_PART:
            continue
        d = W2 - p[:2]                         # the nut's sweep clear of the walls
        along, across = d @ s[:2], np.abs(d[:, 0] * s[1] - d[:, 1] * s[0])
        if np.any((along > 0.0) & (along < SPREAD_PUSH + NUT_R + CLEAR_WALL) & (across < NUT_R + CLEAR_WALL)):
            continue
        if len(P2):                            # and driven into no other part: its outline moved along the push
            dmin = ((P2 @ N.T + off)[:, None, :] - ts[None, :, None] * (N @ s[:2])[None, None, :]).max(2).min(1)
            if np.any(dmin < np.minimum(d0 - SPREAD_NEARER, CLEAR_PART)):
                continue
        end = p[:2] + s[:2] * SPREAD_PUSH
        room = min(reach, float(np.linalg.norm(obst - end, axis=1).min())) if len(obst) else reach
        out.append((room, s, c, [path[0], g0, path[-1]]))
    out.sort(key=lambda w: -w[0])
    return out


def last_push(env, plan: Plan, it) -> tuple[int, list]:
    """How many pushes in a row (``spread_nut``) left nut ``it`` where it lies now, and the directions of those of
    them a guard stopped: (0, []) if none, or if it has moved since the last (LEFT_MOVE, LEFT_TURN)."""
    p, n, _ = nut_state(env, it)
    for o, k, p0, n0, stopped in plan.pushed:
        if o is it and float(np.linalg.norm(p - p0)) < LEFT_MOVE and float(n @ n0) > math.cos(LEFT_TURN):
            return k, stopped
    return 0, []


def spread_nut(env, pk: Picker, plan: Plan, it, trigger: int, why: str, clear_of=None):
    """Push a nut lying flat SPREAD_PUSH across the table (``spread_ways``), for one of three triggers: 1, it has no
    pinch (a bin's wall within the fingers' reach of it, another nut against it); 2, it lies on the place of the nut
    to be taken (``on_place``; pushed clear of it, ``clear_of``); 3, it lies on another nut (``off_table``) and was
    not re-laid (``relay_nut``: no pinch as it lies, its pinches refused, or its re-lays spent), pushed off at its
    own level.  Guarded as ``topple_nut``'s push: 2 N on the way down (stopped: no push), 3 N along the
    push (stopped: the push ends there); a stopped push is not made again along its line while the nut lies where it
    left it.  SPREAD_MAX pushes at most while the nut lies where the last left it, none on a nut set down
    (``plan.nuts``) or in a pocket (``in_pocket``), and every push logged with its trigger.  Returns whether it was
    pushed; None, with nothing flown, if no push fits or it may not be pushed."""
    tz = table_z(env)
    if it in plan.nuts or in_pocket(env, it):
        _log(env, f"nut {it.label}: {why} (trigger {trigger}); set down or in a pocket, not pushed")
        return None
    k, stopped = last_push(env, plan, it)
    if k >= SPREAD_MAX:
        _log(env, f"nut {it.label}: {why} (trigger {trigger}); pushed {k} times already where it lies, not again")
        return None
    for room, s, c, path in spread_ways(env, pk, it, stopped, clear_of):
        q = sense_quat(env, pk, DOWN, c, path, refuse=True)
        if q is not None:
            break
    else:
        _log(env, f"nut {it.label}: {why} (trigger {trigger}); no push clears it, not flown")
        return None
    p0 = env.item_pose(it)[0]
    yield from pk.travel(path[0], q, 0.0, z_clear=tz + 0.08)
    down = yield from pk.guarded(path[1], 0.0, speed=0.02, guard=2.0)
    stop = False if down else (yield from pk.guarded(path[2], 0.0, speed=TOPPLE_SPEED, guard=3.0))
    yield from pk.glide(pk.p + UP * 0.04, q, 0.0, speed=0.05)
    yield from pk.wait_still([it], timeout=1.5)
    p, n, _ = nut_state(env, it)
    stopped = list(stopped) + ([s] if down or stop else [])
    plan.pushed = [e for e in plan.pushed if e[0] is not it] + [(it, k + 1, p, n, stopped)]
    _log(env, f"nut {it.label}: {why}; push {k + 1} (trigger {trigger}) along {np.round(s[:2], 2).tolist()} (planned "
              f"{SPREAD_PUSH * 1e3:.0f} mm, to {room * 1e3:.0f} mm from the bins and the other parts), moved "
              f"{np.linalg.norm((p - p0)[:2]) * 1e3:.1f} mm"
              + (", the way down stopped (2 N): not pushed" if down else "")
              + (", the push stopped (3 N): not made again along that line" if stop else ""))
    return True


def on_place(env, plan: Plan, c) -> list:
    """The loose nuts whose centres are within PLACE_CLEAR of the place ``c``, the nearest first: never one set
    down (``plan.nuts``) or one in a pocket (``in_pocket``)."""
    d = [(float(np.linalg.norm((env.item_pose(o)[0] - c)[:2])), k, o) for k, o in enumerate(env.nuts)
         if o in loose(env) and o not in plan.nuts and not in_pocket(env, o)]
    return [o for dist, _, o in sorted(d, key=lambda e: e[:2]) if dist < PLACE_CLEAR]


def take_plan(env, pk: Picker, plan: Plan, todo: list):
    """``nut_take``'s pinch: on the highest nut of ``todo`` that has one (``first_over``; not one a pinch failed on
    and left as it lay, ``left_as_is``, nor one lying on something, ``off_table``: such a nut is never carried to
    its place; it may be re-laid on the free table, ``relay_nut``.  On dev seed 110 such a pinch lifted the nut
    whose bore its corner lay in, and set both down at the place), and its wrist orientation (``sense_quat``).  A
    nut whose pinch has no IK either way is taken out of ``todo`` and the rest planned.  ((nut, pinch),
    orientation) or (None, None)."""
    for o in todo:
        why = off_table(env, o)
        if why:
            _log(env, f"nut {o.label}: not on the table ({why}); not pinched")
    while True:
        cands = [o for o in todo if not left_as_is(env, plan, o, "pinch") and not off_table(env, o)]
        missed = [o for o in todo if left_as_is(env, plan, o, "pinch")]
        if missed:
            _log(env, "nuts " + ", ".join(o.label for o in missed) + ": a pinch missed and left it as it lies; not "
                      "tried again")
        choice = first_over(pk, highest_first(env, cands), free_candidates, free_preference, failed=plan.failed)
        if choice is None:
            return None, None
        q = sense_quat(env, pk, choice[1].a, choice[1].c, [choice[1].p], refuse=True)
        if q is not None:
            return choice, q
        _log(env, f"nut {choice[0].label}: no IK at its pinch either way; left")
        todo.remove(choice[0])


def relay_spot(env, plan: Plan, it):
    """The patch of table nut ``it`` is re-laid on (``relay_nut``): of ``free_spots`` near it (no other part and no
    bin within RELAY_FREE), the nearest at least RELAY_PLACES from both pockets' places; None if there is none."""
    places = [np.asarray(plan.pocket(k), float)[:2] for k in range(2)]
    for xy in free_spots(env, env.item_pose(it)[0][:2], skip=it, r=RELAY_FREE):
        if min(float(np.linalg.norm(xy - c)) for c in places) >= RELAY_PLACES:
            return np.asarray(xy, float)
    return None


def refused_pinch(pin: Pinch, refused) -> bool:
    """Whether ``pin`` is one of the ``refused`` (grasp point, closing axis) pinches: its grasp point within
    RELAY_SAME of that one's and its closing axis within RELAY_SAME_TURN of that one's, either way."""
    return any(float(np.linalg.norm(pin.p - p0)) < RELAY_SAME and abs(float(pin.c @ c0)) > math.cos(RELAY_SAME_TURN)
               for p0, c0 in refused)


def relay_lie(env, it) -> str:
    """How nut ``it`` lies on something, for the re-lay's budget (``relay_lying``: RELAY_TRIES re-lays for each):
    "flat" within FLAT_TILT of flat, "tilted" past it (``to_relay`` takes none past TOPPLE_TILT).  The two behave
    apart under the re-lay's check: lying flat on a nut, the nut under it stayed as it was lifted (dev seed 143,
    0.01 mm; a debug start from dev seed 110's pour, nut_0 lying flat on two nuts, 0.00 mm); lying 16-17 deg off
    flat on a nearly coaxial nut, that nut came along with both its pinches (dev seed 147, 3.84 and 3.82 mm).  A
    nut whose re-lays were spent lying tilted is re-laid again once it lies flat on something."""
    return "flat" if nut_tilt(env, it) <= FLAT_TILT else "tilted"


def to_relay(env, todo: list) -> list:
    """The nuts of ``todo`` to be re-laid on the free table (``relay_nut``), the highest first: lying on something
    (``off_table``), within TOPPLE_TILT of flat (one standing on a side is tipped over first; one tipped past
    TOPPLE_TILT by another nut's push after the topple loop is pushed over, ``nut_take``) and in no pocket."""
    return [o for o in highest_first(env, todo)
            if off_table(env, o) and nut_tilt(env, o) <= TOPPLE_TILT and not in_pocket(env, o)]


def relay_plan(env, pk: Picker, plan: Plan, it, refused: list):
    """``relay_nut``'s plan for nut ``it``: (pinch, wrist orientation, patch), or None (logged) where it has none: a
    pinch missed and left it as it lies (``left_as_is``), no pinch as it lies but the try's ``refused`` ones
    (``first_over``, ``refused_pinch``), no IK at that pinch either way (``sense_quat``), or no free patch
    (``relay_spot``)."""
    why, tilt = off_table(env, it), math.degrees(nut_tilt(env, it))
    if left_as_is(env, plan, it, "pinch"):
        _log(env, f"nut {it.label}: a pinch missed and left it as it lies; not re-laid")
        return None

    def pinches(pk_, o):
        return [c for c in free_candidates(pk_, o) if not refused_pinch(c, refused)]

    choice = first_over(pk, [it], pinches, free_preference, failed=plan.failed)
    q = None if choice is None else sense_quat(env, pk, choice[1].a, choice[1].c, [choice[1].p], refuse=True)
    spot = None if q is None else relay_spot(env, plan, it)
    if spot is None:
        said = ("no free patch of table for it" if q is not None else "no IK at its pinch as it lies either way"
                if choice is not None else "no pinch as it lies" + (f" but the {len(refused)} refused" if refused
                                                                     else ""))
        _log(env, f"nut {it.label} ({why}, {tilt:.1f} deg off flat): {said}; not re-laid")
        return None
    return choice[1], q, spot


def relay_nut(env, pk: Picker, plan: Plan, it, refused: list):
    """Re-lay nut ``it``, lying on something (``off_table``: such a nut is never carried to its place), on the free
    table: pinched as it lies (``first_over``, none of the try's ``refused`` pinches, ``refused_pinch``), lifted
    RELAY_CHECK_LIFT and held still, and the loose nuts by it (their centres within 2 NUT_R of its own, across)
    measured.  One risen more than RELAY_MOVED_UP or moved more than RELAY_MOVED_ACROSS across came along: the hand
    goes back down to where it pinched (guarded, 3 N), lets go, rises 30 mm and waits for the nuts to keep still, and
    that pinch is refused for the rest of the try (added to ``refused``).  On dev seed 147, nut_1 lying 16-17 deg off
    flat on nut_2 (their centres 3 mm apart), pinched as it lay and carried off, took nut_2 along (the finger frames
    on both), and the pair landed stacked again; with the check, nut_2 rose 3.8 mm with each of nut_1's two
    pinches, both were set back down and refused, and the fallbacks ran as before.  Else it is lifted to 40 mm, its
    axis turned up (its corners' turn, mod 60 deg, the one the arm keeps its joints in, as ``nut_take``'s carry),
    carried over the patch (``relay_spot``) and let go there with its lowest point RELAY_DROP over the table, so
    that it falls flat (a debug start from dev seed 110's pour, nut_0 lying flat on two nuts touching across pocket
    0's place: re-laid in 14.75 s, it lay flat on the table 0.2 mm from the patch, and the other two were set at
    their places).  Returns "re-laid", "refused", "missed" (the pinch missed, or the nut was not held after the
    lift), or None with nothing flown (no plan, ``relay_plan``)."""
    t0 = float(getattr(env, "_t_ep", 0.0))
    planned = relay_plan(env, pk, plan, it, refused)
    if planned is None:
        return None
    pin, q, spot = planned
    why, tilt = off_table(env, it), math.degrees(nut_tilt(env, it))
    before = nut_state(env, it)
    by = [o for o in loose(env) if o in env.nuts and o is not it
          and float(np.linalg.norm((env.item_pose(o)[0] - before[0])[:2])) < 2.0 * NUT_R]
    was = [env.item_pose(o)[0].copy() for o in by]
    near = ", ".join(f"{o.label} {np.linalg.norm((w - before[0])[:2]) * 1e3:.1f} mm off"
                     for o, w in zip(by, was, strict=True))
    k_re = plan.relaid.get((it.label, relay_lie(env, it)), 0) + 1
    _log(env, f"nut {it.label}: re-lay {k_re} ({why}, {tilt:.1f} deg off flat; the nuts "
              f"by it: {near or 'none'}): pinch at {np.round(pin.p, 3).tolist()}, approach "
              f"{np.round(pin.a, 2).tolist()}, closing {np.round(pin.c, 2).tolist()}; the patch at "
              f"{np.round(spot, 3).tolist()}")
    held = yield from pk.pinch(it, pin, slow_push=True, squeeze=NUT_SQUEEZE, q=q)
    if not held:
        plan.failed.append(pin.p.copy())
        leave(env, plan, it, "pinch", before)
        _log(env, f"nut {it.label}: the re-lay's pinch missed ({float(env._t_ep) - t0:.2f} s)")
        return "missed"
    p_pin = pk.p.copy()
    yield from pk.glide(pk.p + UP * RELAY_CHECK_LIFT, pk.q, pk.gap, speed=0.01)
    yield from pk.hold(0.2)
    moved = []
    for o, w in zip(by, was, strict=True):
        d = env.item_pose(o)[0] - w
        moved.append((o, float(d[2]), float(np.linalg.norm(d[:2]))))
    came = [o for o, up, across in moved if up > RELAY_MOVED_UP or across > RELAY_MOVED_ACROSS]
    said = "; ".join(f"{o.label} risen {up * 1e3:.2f} mm, moved {across * 1e3:.2f} mm across"
                     for o, up, across in moved)
    _log(env, f"nut {it.label}: lifted {RELAY_CHECK_LIFT * 1e3:.0f} mm, the nuts by it: {said or 'none'}"
              + (f"; {', '.join(o.label for o in came)} came along" if came else "; they stayed"))
    if came:
        yield from pk.guarded(p_pin, pk.gap, speed=0.01, guard=3.0)
        yield from pk.open_to(pk.gap + 0.006, seconds=0.5)
        yield from pk.hold(0.2)
        yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.05)
        yield from pk.wait_still([it, *by], timeout=2.0)
        refused.append((pin.p.copy(), pin.c.copy()))
        _log(env, f"nut {it.label}: set back down where it was pinched and let go, that pinch refused for the try; "
                  f"{off_table(env, it) or 'on the table'}, {math.degrees(nut_tilt(env, it)):.1f} deg off flat "
                  f"({float(env._t_ep) - t0:.2f} s)")
        return "refused"
    if not pk.holds(it):
        yield from pk.open_to(pin.gap)
        _log(env, f"nut {it.label}: not held after the check's lift ({float(env._t_ep) - t0:.2f} s)")
        return "missed"
    rim = table_z(env) + 0.05
    yield from pk.lift(UP, 0.04 - RELAY_CHECK_LIFT)
    if not pk.holds(it):
        yield from pk.open_to(pin.gap)
        _log(env, f"nut {it.label}: not held after the lift ({float(env._t_ep) - t0:.2f} s)")
        return "missed"
    _, R = env.item_pose(it)
    n = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    R_up = rot_between(n, UP)
    zc = max(float(pk.p[2]), rim + 0.06, table_z(env) + TRAVEL_Z)
    best = None
    for kk in (0, 1, -1):                    # the corners' turn mod 60 deg: the one the arm keeps its joints in
        R_turn = rz(kk * SIXTH) @ R_up
        g, q = pk.carry_pose(it, R_turn, table_z(env) + 0.002, place_xy=spot)
        Rq = quat_to_mat(q)
        a, cl = Rq @ pk.pilot.approach_w, Rq @ pk.pilot.closing_w
        short = max(0.0, table_z(env) + TIP_ABOVE_TABLE + 0.001 - pk.grip.lowest(g, a, cl, pk.gap))
        m = path_margin(env, pk, [(np.array([pk.p[0], pk.p[1], zc]), quat_to_mat(pk.q)),
                                  (np.array([g[0], g[1], zc]), Rq), (g + UP * (0.02 + short), Rq)])
        if best is None or (m >= SENSE_MIN and best[0] < SENSE_MIN) or (best[0] < SENSE_MIN and m > best[0]):
            best = (m, g, q, short)
        if best[0] >= SENSE_MIN:
            break
    m, g, q, short = best
    _log(env, f"nut {it.label}: held, its axis {math.degrees(math.acos(min(1.0, float(n[2])))):.1f} deg off the "
              f"vertical; carried to {np.round(g, 3).tolist()} (the joints {m:.2f} rad inside their limits), let go "
              f"{(RELAY_DROP + short) * 1e3:.1f} mm up")
    yield from pk.travel(g + UP * (0.02 + short), q, pk.gap, z_clear=rim + 0.06)
    yield from set_down(pk, it, RELAY_DROP + short)
    p, n, _ = nut_state(env, it)
    low = float(env.lowest(it)[2]) - table_z(env)
    _log(env, f"nut {it.label}: re-laid at {np.round(p, 4).tolist()}, {np.linalg.norm(p[:2] - spot) * 1e3:.1f} mm "
              f"from the patch, {math.degrees(math.acos(min(1.0, float(n[2])))):.2f} deg off flat, its lowest point "
              f"{low * 1e3:.2f} mm over the table: {off_table(env, it) or 'on the table'} "
              f"({float(env._t_ep) - t0:.2f} s)")
    return "re-laid"


def relay_lying(env, pk: Picker, plan: Plan, todo: list):
    """A try's re-lays (``nut_take``, once the nuts standing on a side are tipped over): each nut of ``todo``
    lying on something (``to_relay``) re-laid on the free table (``relay_nut``) while it lies so and fewer than
    RELAY_TRIES re-lays were flown on it over the phase in the way it lies now (``relay_lie``: flat on something or
    tilted on it; a refused one counted in the way it lay when flown, none with nothing flown); a pinch refused is
    refused for the rest of the try.  The try then goes on as before: a nut still lying on something (no pinch as it
    lies, its pinches refused, its re-lays spent, or tipped past TOPPLE_TILT by another nut's push after the topple
    loop) is pushed off it."""
    refused = []
    for o in to_relay(env, todo):
        while o in to_relay(env, [o]):
            key = (o.label, relay_lie(env, o))   # the way it lies as the re-lay is flown: counted there
            if plan.relaid.get(key, 0) >= RELAY_TRIES:
                _log(env, f"nut {o.label}: its {RELAY_TRIES} re-lays spent (lying {key[1]} on something); not "
                          f"re-laid")
                break
            r = yield from relay_nut(env, pk, plan, o, refused)
            if r is None:
                break
            plan.relaid[key] = plan.relaid.get(key, 0) + 1
            if r == "re-laid":
                break


def nut_take(env, pk: Picker, plan: Plan, c, yaw_t, it=None):
    """Take a nut (from the table, or ``it`` wherever it lies) with the bins family's pinch planner and set it
    down flat about its place: the hand turned so that the nut's axis stands up and its corners point along the
    pocket's, mod 60 deg the turn over which the arm keeps its joints SENSE_MIN inside their limits (``path_margin``
    at the travel's top before and after the turn and over the place; seed 100, md5 e7de6002: a nut lying 40 deg
    off flat, turned 39 deg on the carry, ran joint 7 to 164 deg with the grasp point 33 mm off its target), lifted
    as far as the fingers need to keep clear of the table.  Every move on a nut is one that can change it: a nut the
    arm cannot reach (no IK either way for its push or its pinch, ``sense_quat``) is left and the others planned,
    a push or a pinch that failed and left a nut as it lay is not flown on it again while it lies so
    (``left_as_is``; ``plan.failed`` only lowers the score of pinches near a failed one, and every pinch on a nut is
    centred near its centre, so the same pinch came back), and one lying flat with no pinch is pushed clear
    (``spread_nut``) and planned again.  A nut lying on something (``off_table``) is never carried to its place:
    once the nuts standing on a side are tipped over, it is re-laid on the free table (``relay_lying``,
    ``relay_nut``: RELAY_TRIES times over the phase for each way it lies, flat or tilted, ``relay_lie``; not
    counted in NUT_TRIES).  The trigger-3 push and the raised
    push-over are now its fallbacks, where it has no pinch as it lies, its pinches were refused or its re-lays are
    spent, or where it was tipped past TOPPLE_TILT by another nut's push after the topple loop (dev seed 110): lying
    flat, it is pushed off at its own level (``spread_nut``'s trigger 3); lying more than FLAT_TILT off flat with no
    pinch found, it is pushed over, the push as much higher as it lies (``topple_nut``), and one that push lays flat
    on something is re-laid in the same try before the take is planned again (``relay_lying`` on it alone, then the
    trigger-3 push): the try may be the pocket's last, with no next try to re-lay it in.  A nut on the place (within
    PLACE_CLEAR) is the one taken there, and any other there (never one set down or in a pocket) is pushed clear of
    it first: one carried there would be set down on it; while another lies within 2 NUT_R of the place, none is
    carried there."""
    on = on_place(env, plan, c)
    if it is None and on:                      # the nut on the place is the one taken there
        it = on[0]
    todo = [it] if it is not None else [o for o in env.nuts if o in loose(env) and o not in plan.nuts]
    for o in list(todo):
        if nut_tilt(env, o) > TOPPLE_TILT and left_as_is(env, plan, o, "push"):
            _log(env, f"nut {o.label}: the push to tip it over failed and left it as it lies; not flown again")
        elif nut_tilt(env, o) > TOPPLE_TILT:
            before = nut_state(env, o)
            ok = yield from topple_nut(env, pk, o)
            _log(env, f"nut {o.label}: stood on a side; tipped over: {ok}, tilt now "
                      f"{math.degrees(nut_tilt(env, o)):.0f} deg")
            if ok is None:
                todo.remove(o)
            elif not ok:
                leave(env, plan, o, "push", before)
    yield from relay_lying(env, pk, plan, todo)   # one lying on something re-laid on the free table
    for o in list(todo):                       # one still lying flat on another nut pushed off it (the fallback)
        why = off_table(env, o)
        if why and nut_tilt(env, o) <= FLAT_TILT:
            yield from spread_nut(env, pk, plan, o, 3, f"not on the table ({why})")
    for o in on_place(env, plan, c):           # and any other nut on the place pushed clear of it first
        if o is not it and nut_tilt(env, o) <= FLAT_TILT:
            yield from spread_nut(env, pk, plan, o, 2, "on the place" + (f" of nut {it.label}" if it is not None
                                                                         else ""), clear_of=c)
    choice, q = take_plan(env, pk, plan, todo)
    if choice is None:                         # one still lying on another: pushed off it (the fallback), replanned
        tilted = [o for o in todo if nut_tilt(env, o) > FLAT_TILT and not left_as_is(env, plan, o, "push")]
        for o in todo:
            if nut_tilt(env, o) > FLAT_TILT and o not in tilted:
                _log(env, f"nut {o.label}: the push off what it lies on failed and left it as it lies; not flown "
                          f"again")
        for o in tilted:
            before = nut_state(env, o)
            ok = yield from topple_nut(env, pk, o, flat=FLAT_TILT)
            _log(env, f"nut {o.label}: no pinch, lying {math.degrees(nut_tilt(env, o)):.0f} deg off flat; pushed "
                      f"over: {ok}")
            if ok is None:
                todo.remove(o)
            elif not ok:
                leave(env, plan, o, "push", before)
        laid = [o for o in tilted if o in todo and nut_tilt(env, o) <= FLAT_TILT and off_table(env, o)]
        if laid:                               # one that push laid flat on something: re-laid in this try
            yield from relay_lying(env, pk, plan, laid)
            for o in laid:                     # still lying flat on it: pushed off it (trigger 3)
                why = off_table(env, o)
                if why and nut_tilt(env, o) <= FLAT_TILT:
                    yield from spread_nut(env, pk, plan, o, 3, f"not on the table ({why})")
        if tilted:
            choice, q = take_plan(env, pk, plan, todo)
    if choice is None:                         # one lying flat where the fingers do not fit: pushed clear, replanned
        for o in highest_first(env, [o for o in todo if nut_tilt(env, o) <= FLAT_TILT and not off_table(env, o)]):
            ok = yield from spread_nut(env, pk, plan, o, 1, "no pinch")
            if ok:
                choice, q = take_plan(env, pk, plan, todo)
                break
    if choice is None:
        _log(env, "nuts: no pinch")
        return None
    it, pin = choice
    for o in on_place(env, plan, c):           # one still on the place after its push: nothing is carried onto it
        d = float(np.linalg.norm((env.item_pose(o)[0] - c)[:2]))
        if o is not it and d < 2.0 * NUT_R:
            _log(env, f"nut {o.label}: still on the place ({d * 1e3:.1f} mm from it); nut {it.label} not carried there")
            return None
    _log(env, f"nut {it.label}: pinch at {np.round(pin.p, 3).tolist()}, approach {np.round(pin.a, 2).tolist()}, "
              f"closing {np.round(pin.c, 2).tolist()}")
    before = nut_state(env, it)
    held = yield from pk.pinch(it, pin, slow_push=True, squeeze=NUT_SQUEEZE, q=q)
    if not held:
        plan.failed.append(pin.p.copy())
        leave(env, plan, it, "pinch", before)
        _log(env, f"nut {it.label}: that pinch missed")
        return None
    rim = table_z(env) + 0.05
    yield from pk.lift(UP, 0.04)
    if not pk.holds(it):
        yield from pk.open_to(pin.gap)
        return None
    _, R = env.item_pose(it)
    n = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    R_up = rot_between(n, UP)
    base = wrap(yaw_t - yaw_of(R_up @ R[:, 0]), SIXTH)
    zc = max(float(pk.p[2]), rim + 0.06, table_z(env) + TRAVEL_Z)
    best = None
    for kk in (0, 1, -1):                    # the corners' turn mod 60 deg: the one the arm keeps its joints in
        R_turn = rz(base + kk * SIXTH) @ R_up
        g, q = pk.carry_pose(it, R_turn, table_z(env) + 0.002, place_xy=c[:2])
        a, cl = quat_to_mat(q) @ pk.pilot.approach_w, quat_to_mat(q) @ pk.pilot.closing_w
        short = max(0.0, table_z(env) + TIP_ABOVE_TABLE + 0.001 - pk.grip.lowest(g, a, cl, pk.gap))
        Rq = quat_to_mat(q)
        m = path_margin(env, pk, [(np.array([pk.p[0], pk.p[1], zc]), quat_to_mat(pk.q)),
                                  (np.array([g[0], g[1], zc]), Rq), (g + UP * (0.02 + short), Rq)])
        if best is None or (m >= SENSE_MIN and best[0] < SENSE_MIN) or (best[0] < SENSE_MIN and m > best[0]):
            best = (m, kk, R_turn, g, q, short)
        if best[0] >= SENSE_MIN:
            break
    m, kk, R_turn, g, q, short = best
    _log(env, f"nut {it.label}: held, carried to {np.round(g, 3).tolist()} (turned "
              f"{math.degrees(rot_angle(R_turn)):.0f} deg" + (f", the corners {60 * kk:+d} deg" if kk else "")
              + f"; the joints {m:.2f} rad inside their limits)")
    yield from pk.travel(g + UP * (0.02 + short), q, pk.gap, z_clear=rim + 0.06)
    yield from set_down(pk, it, 0.002 + short)
    return it


def nut_to_place(env, pk: Picker, plan: Plan, it, c, yaw_t):
    """Pinch a nut lying flat from above across its flats, lift it 3 mm, turn and move it onto its place (its pose
    servoed there), set it down and let go; any other nut on the place (``on_place``) pushed clear of it first.
    None, with nothing flown since, if the pinch has no IK either way."""
    for o in on_place(env, plan, c):
        if o is not it and nut_tilt(env, o) <= FLAT_TILT:
            yield from spread_nut(env, pk, plan, o, 2, f"on the place of nut {it.label}", clear_of=c)
    pin = flat_nut_pinch(env, pk, it, yaw_of(pk.closing()))
    fit = check(pk.grip, clutter_for(env, it), pin, table_z(env))
    if not fit.ok():
        _log(env, f"nut {it.label}: the pinch from above is not clear ({fit})")
    q = sense_quat(env, pk, pin.a, pin.c, [pin.p], refuse=True)
    if q is None:
        _log(env, f"nut {it.label}: no IK at the pinch from above either way; not flown")
        return None
    held = yield from pk.pinch(it, pin, squeeze=NUT_SQUEEZE, q=q)
    if not held:
        return False
    yield from pk.glide(pk.p + UP * 0.003, pk.q, pk.gap, speed=0.01)
    p_t, R_t = flat_target(env, it, yaw_t, c, 0.003)
    g, q = hand_target_for(pk, it, p_t, R_t)
    yield from pk.glide(g, q, pk.gap, speed=0.02)
    ok = yield from servo_part(pk, it, p_t, R_t, 0.0001, 0.5 * DEG, timeout=2.0)
    _log(env, f"nut {it.label}: on its place {ok}")
    yield from set_down(pk, it, NUT_DROP, speed=0.005)
    return True


def flat_target(env, it, yaw_t, c, lift: float):
    """The frame of a nut lying flat on its place, ``lift`` over the table, its corners at ``yaw_t`` (the nearest
    sixth of a turn to its yaw now, either face up)."""
    _, R = env.item_pose(it)
    up = R[2, 2] >= 0
    n = R[:, 2] if up else -R[:, 2]
    yaw = yaw_of(R[:, 0] - n * float(R[:, 0] @ n))
    Rt = rz(yaw + wrap(yaw_t - yaw, SIXTH))
    if not up:
        Rt = Rt @ np.diag([1.0, -1.0, -1.0])
    return np.array([c[0], c[1], table_z(env) + 0.5 * NUT_H + lift]), Rt


def place_nuts(env, pk: Picker, plan: Plan):
    """Nut 0 at pocket 0's place, then nut 1 at NUT_SPACING from nut 0 as it lies.  A nut is set down when it lies
    within NUT_POS_TOL and NUT_YAW_TOL of its place, flat, and on the table (``off_table``: those three read where it
    lies across and how it is turned, not its height, and a nut lying on others at its place passes them); else it
    is taken again."""
    for k in range(2):
        it = None
        for _ in range(NUT_TRIES):
            c, yaw_t = nut_target(plan, k, env)
            if it is None or nut_error(env, it, c, yaw_t)[2] > 5 * DEG or off_table(env, it):
                t0 = getattr(env, "_t_ep", 0.0)
                it = yield from nut_take(env, pk, plan, c, yaw_t, it)
                if it is None:
                    if getattr(env, "_t_ep", 0.0) == t0:     # nothing flown: the next try would find the same
                        _log(env, "nuts: nothing left to try")
                        return False
                    continue
            e, ey, tilt = nut_error(env, it, c, yaw_t)
            why = off_table(env, it)
            _log(env, f"nut {k} ({it.label}): off {e * 1e3:.3f} mm, corners {math.degrees(ey):.2f} deg, tilt "
                      f"{math.degrees(tilt):.2f} deg" + (f"; not on the table ({why}): not set down" if why else ""))
            if why:
                continue
            if e > NUT_POS_TOL or ey > NUT_YAW_TOL:
                if tilt > 5 * DEG:
                    continue
                if (yield from nut_to_place(env, pk, plan, it, c, yaw_t)) is None:
                    _log(env, "nuts: nothing left to try")
                    return False
                e, ey, tilt = nut_error(env, it, c, yaw_t)
                why = off_table(env, it)
                _log(env, f"nut {k}: set down off {e * 1e3:.3f} mm, corners {math.degrees(ey):.2f} deg, tilt "
                          f"{math.degrees(tilt):.2f} deg" + (f"; not on the table ({why}): not set down" if why
                                                             else ""))
            if e <= NUT_POS_TOL and ey <= NUT_YAW_TOL and tilt < 1 * DEG and not why:
                plan.nuts.append(it)
                break
        else:
            return False
    return True


# ── 2: the bottom half ───────────────────────────────────────────────────────────────────────────────────────────
def half_pinch(env, pk: Picker, it, x_station: float = 0.0) -> Pinch:
    """From above across a half's width, centred at ``x_station`` along its x axis, the fingertips TIP_ABOVE_TABLE
    over the table (a half lying on the table) or over the half's lowest point; the top half's TOP_TIP_OVER over its
    mating face (its frame), so that the pads, which end 1.7 mm short of the fingertips, stay clear of the bottom
    half's sides when it is lowered onto it (taken by its tabs' level, the pads met the bottom half's upper edges and
    the top half jammed 1.5-2.0 mm short of its seat)."""
    p, R = env.item_pose(it)
    c = unit(R[:, 1] - UP * float(R[:, 1] @ UP))
    s = p + R @ np.array([x_station, 0.0, 0.0])
    tip = max(table_z(env), float(env.lowest(it)[2])) + TIP_ABOVE_TABLE + 0.0003
    if it is env.top:
        tip = max(tip, float(p[2]) + TOP_TIP_OVER)
    g = np.array([s[0], s[1], tip + pk.grip.tip])
    top = float(env.item_verts(it)[:, 2].max())
    return Pinch(p=g, a=DOWN.copy(), c=c, gap=HALF_W + 2 * HALF_MARGIN, width=HALF_W, cover=1.0, station=s,
                 depth=top - tip)


def half_sense(env, pk: Picker, pin: Pinch) -> Pinch:
    """``pin`` with its closing axis or the reverse (the same pinch): the one with the smaller turn from the wrist's
    present orientation, unless the planning IK (from the measured joints) leaves joint 7 within SENSE_MARGIN of a
    limit there and the other farther in.  The halves lie with their width across the home orientation's closing
    axis, so ``Picker.pinch``'s choice (the smaller turn from home) is a toss-up between joint 7 near -160 deg and
    near +15 deg: seed 0 took the first, -164.6 deg, 1.4 deg from its limit.  (Chosen by the margin alone, a half
    taken again where it was put down had the wrist turned half a turn, past the end of joint 7's range on the way:
    the arm, its other joints swinging, came down 50 mm off on the bottom half at 105 N.)"""
    kin, q0 = franka(env), arm_q(env)
    opts = []
    for s in (1.0, -1.0):
        qw = pk.pilot.quat_for(pin.a, s * pin.c)
        Rw = quat_to_mat(qw)
        q, ok = kin.ik(pin.p - Rw @ pk.pilot.grasp_w, Rw, q0)
        opts.append((quat_angle(pk.q, qw), kin.margin(q, 7) if ok else -math.inf, s))
    opts.sort()
    near, far = opts
    pick = far if near[1] < SENSE_MARGIN and far[1] > near[1] else near
    _log(env, f"pinch: turn {math.degrees(pick[0]):.0f} deg, joint 7 margin {math.degrees(pick[1]):.0f} deg "
              f"(the other way {math.degrees((far if pick is near else near)[1]):.0f})")
    return replace(pin, c=pick[2] * pin.c)


def nearer_home(pk: Picker, it, R_t) -> np.ndarray:
    """The held half's target rotation ``R_t`` or ``R_t`` turned half a turn about its z axis (the halves, their
    pockets, holes, tabs and notches, are the same that way round), whichever leaves the wrist nearer its home
    orientation with the half as it is held.  Seed 0's bottom half, taken 87 deg from home, had the wrist 180 deg
    from home over the nuts: the carry ran joint 7 into its limit and the arm, its other joints swinging, stopped
    55 mm off."""
    best = None
    for Rc in (R_t, R_t @ rz(math.pi)):
        _, q = hand_target_for(pk, it, np.zeros(3), Rc)
        off = pk.wrist_off(q)
        if best is None or off < best[0]:
            best = (off, Rc)
    return best[1]


def part_error(env, it, p_t, R_t) -> tuple[float, float]:
    """(m, rad) of a part's frame from (p_t, R_t)."""
    p, R = env.item_pose(it)
    return float(np.linalg.norm(p_t - p)), rot_angle(R_t @ R.T)


def servo_gate(env, pk: Picker, it, p_t, R_t):
    """``servo_part`` onto (p_t, R_t), a second time if the first did not settle; returns whether the half is held
    within LOWER_TOL and LOWER_ROT of it, so that it may be lowered."""
    ok = yield from servo_part(pk, it, p_t, R_t, FIT_TOL, FIT_ROT, timeout=3.0)
    if not ok and pk.holds(it):
        ok = yield from servo_part(pk, it, p_t, R_t, FIT_TOL, FIT_ROT, timeout=3.0)
    e, r = part_error(env, it, p_t, R_t)
    good = pk.holds(it) and not env.parked(it) and e <= LOWER_TOL and r <= LOWER_ROT
    _log(env, f"{it.label} over its place: settled {ok}, {e * 1e3:.3f} mm and {math.degrees(r):.2f} deg off, "
              f"lowered {good}")
    return good


def pick_half(env, pk: Picker, it):
    for xs in (0.0, 0.006, -0.006, 0.012, -0.012):
        pin = half_pinch(env, pk, it, xs)
        fit = check(pk.grip, clutter_for(env, it), pin, table_z(env))
        if not fit.ok():
            continue
        pin = half_sense(env, pk, pin)
        held = yield from pinch_exact(pk, it, pin, HALF_SQUEEZE)
        if held:
            yield from pk.lift(UP, HALF_LIFT)
            if pk.holds(it):
                return True
            yield from pk.open_to(pin.gap)
    return False


def nuts_fit(env, plan: Plan):
    """The bottom half's frame that puts each pocket over its nut as they lie: the midpoint, the x axis from nut 1
    to nut 0; and the nuts' corner yaws' mismatch with it (rad)."""
    p0, _, y0 = nut_state(env, plan.nuts[0])
    p1, _, y1 = nut_state(env, plan.nuts[1])
    x = unit(np.array([p0[0] - p1[0], p0[1] - p1[1], 0.0]))
    yaw = yaw_of(x)
    R = rz(yaw)
    mid = 0.5 * (p0 + p1)
    pf = np.array([mid[0], mid[1], table_z(env) + FRAME_Z])
    return pf, R, (abs(wrap(y0 - yaw, SIXTH)), abs(wrap(y1 - yaw, SIXTH))), float(np.linalg.norm((p0 - p1)[:2]))


def place_bottom(env, pk: Picker, plan: Plan):
    it = env.bottom
    for attempt in range(HALF_TRIES):
        if not (yield from pick_half(env, pk, it)):
            _log(env, "bottom half: no hold")
            continue
        pf, Rf, yaw_err, span = nuts_fit(env, plan)
        Rf = nearer_home(pk, it, Rf)
        _log(env, f"bottom half: nuts {span * 1e3:.3f} mm apart, corners off {np.degrees(yaw_err).round(2)} deg, "
                  f"joint 7 {math.degrees(j7(env)):.1f} deg")
        above = pf + UP * (NUT_H + ABOVE_NUTS)
        g, q = hand_target_for(pk, it, above + UP * 0.02, Rf)
        yield from pk.travel(g, q, pk.gap, z_clear=float(pk.p[2]))
        if not (yield from servo_gate(env, pk, it, above, Rf)):
            return False
        r = yield from lower_part(pk, it, pf, Rf, NUT_H + ABOVE_NUTS, LOWER_SPEED, JAM_N,
                                  lambda: env.lie_of(*env.free_half_pose())[0] < 0.0003)
        lift, tilt = env.lie_of(*env.free_half_pose())
        _log(env, f"bottom half lowered: {r}, lower face {lift * 1e3:.3f} mm over the table, tilt "
                  f"{math.degrees(tilt):.2f} deg")
        if r == "jam":
            yield from pk.glide(pk.p + UP * 0.012, pk.q, pk.gap, speed=0.02)
            yield from pk.open_to(pk.gap + 0.006)
            yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap, speed=0.05)
            continue
        # press: the hand target down until the hand is pushed up with PRESS_N, held PRESS_T (then harder)
        for press in PRESS_N:
            t_on = 0.0
            for _ in range(int(3.0 / pk.dt)):
                f = float(pk.pilot.hand_force()[2])
                pk.p = pk.p + DOWN * 2e-5 * (press - f)
                yield pk.pilot.action(pk.p, pk.q, pk.gap)
                t_on = t_on + pk.dt if f > 0.8 * press else 0.0
                if env.velcro.fired and t_on >= 0.2:
                    break
                if t_on >= PRESS_T:
                    break
            _log(env, f"bottom half pressed {press} N: fired {env.velcro.fired} (table "
                      f"{env.half_table_force():.2f} N)")
            if env.velcro.fired:
                break
        _log(env, f"bottom half: Velcro {env.velcro.fired} {env.velcro.report}")
        pk.p = pk.p + UP * 0.0005
        yield from pk.open_to(pk.gap + 0.008, seconds=0.5)
        yield from pk.hold(0.2)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
        return bool(env.velcro.fired)
    return False


# ── 3: the top half ──────────────────────────────────────────────────────────────────────────────────────────────
def place_top(env, pk: Picker, plan: Plan):
    it = env.top
    pb, Rb = env.fixed_half_pose()
    for attempt in range(HALF_TRIES):
        if not (yield from pick_half(env, pk, it)):
            _log(env, "top half: no hold")
            continue
        Rt = nearer_home(pk, it, Rb)
        above = pb + UP * (0.005 + ABOVE_TOP)
        g, q = hand_target_for(pk, it, above + UP * 0.02, Rt)
        yield from pk.travel(g, q, pk.gap, z_clear=float(pk.p[2]))
        if not (yield from servo_gate(env, pk, it, above, Rt)):
            return False
        r = yield from lower_part(pk, it, pb, Rt, 0.005 + ABOVE_TOP, LOWER_SPEED, JAM_N, lambda: False)
        p, R = env.item_pose(it)
        _log(env, f"top half lowered: {r}, off {np.round((Rt.T @ (p - pb)) * 1e3, 3).tolist()} mm, "
                  f"{math.degrees(rot_angle(Rt.T @ R)):.2f} deg (turned half a turn: "
                  f"{rot_angle(Rb.T @ Rt) > 0.5 * math.pi})")
        if r == "jam" and not env.top_on_bottom():
            yield from pk.glide(pk.p + UP * 0.006, pk.q, pk.gap, speed=0.02)
            continue
        yield from pk.hold(0.3)
        yield from pk.open_to(pk.gap + 0.008, seconds=0.5)
        yield from pk.hold(0.2)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
        yield from pk.wait_still([it], timeout=1.0)
        return env.top_on_bottom()
    return False


# ── 4: the screws ────────────────────────────────────────────────────────────────────────────────────────────────
def tip_dir(env, it) -> np.ndarray:
    """A screw's tip direction (world): its body -z."""
    return -env.item_pose(it)[1][:, 2]


def screw_cands(pk: Picker, it, tilts=(0.0, 12.0, 24.0), n_az: int = 6, n_turns: int = 12) -> list:
    """The bins family's free candidates on the C01 screw, whose axis is its body z (the kit's screws' is body x):
    the pads centred on its centre of mass, its head or the middle of its shank; standing or leaning steeply, also
    on its upper end, down its axis."""
    env = pk.env
    p, R = env.item_pose(it)
    S = env.item_surface(it)
    st = [com_world(env, it), p + R @ np.array([0.0, 0.0, 0.008]), p + R @ np.array([0.0, 0.0, -0.004])]
    out = candidates(pk.grip, S, frames_free(tilts, n_az, n_turns), st, depths_bottom, margin=FASTENER_MARGIN)
    up = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    if float(up[2]) > math.sin(STEEP):
        top = p + R @ np.array([0.0, 0.0, SCREW_HEAD_TOP if R[2, 2] >= 0 else SCREW_TIP])
        out += candidates(pk.grip, S, frames_axial(up, (0.0, 0.5, 1.0), n_turns), [top],
                          depths_top(0.008, 0.012, 0.016), margin=FASTENER_MARGIN)
    return out


def head_cands(pk: Picker, it, turns=(0.0, 8.0, -8.0)) -> list:
    """Pinches from above across the head of a screw lying on its side, the pads' edge PAD_EDGE over the head's
    underside (their centre past the head's top, so they cover the head alone), the closing axis square to the screw
    (turned by ``turns``, deg, about the vertical)."""
    env = pk.env
    p, R = env.item_pose(it)
    hh = unit(R[:, 2] - UP * float(R[:, 2] @ UP))
    c0 = unit(np.cross(UP, hh))
    S = env.item_surface(it)
    out = []
    for dw in (0.0, 0.001):
        st = p + R @ np.array([0.0, 0.0, SCREW_UNDER + PAD_EDGE + pk.grip.pad_w + dw])
        for turn in turns:
            out += candidates(pk.grip, S, [(DOWN.copy(), axis_angle(UP, turn * DEG) @ c0)], [st], depths_bottom,
                              margin=FASTENER_MARGIN)
    return out


def free_spots(env, near, skip=None, r: float = 0.035, step: float = 0.02) -> list:
    """The places on the table within 60 mm (x) and 100 mm (y) of ``near`` with no part (but ``skip``) and no bin
    within ``r``, nearest first."""
    pts = [env.item_verts(o)[:, :2] for o in env.active() if o is not skip and not env.parked(o)]
    pts += [env.bin_surface(b)[:, :2] for b in env.bins]
    P = np.vstack(pts)
    out = []
    for dx in np.arange(-0.06, 0.0601, step):
        for dy in np.arange(-0.10, 0.1001, step):
            xy = np.asarray(near, float) + np.array([dx, dy])
            if np.min(np.linalg.norm(P - xy, axis=1)) >= r:
                out.append((math.hypot(dx, dy), xy))
    return [xy for _, xy in sorted(out, key=lambda t: t[0])]


class VirtualPose:
    """Inside the block, ``env.item_pose`` reports ``pose`` for part ``it`` and the others' as measured: the pinch
    planners (``head_cands``, ``clutter_for``, ``best_pinch``; ``env.item_surface`` reads the pose through it) plan
    on the part where it would lie."""

    def __init__(self, env, it, pose):
        self.env, self.it, self.pose = env, it, pose

    def __enter__(self):
        env, it, pose, real = self.env, self.it, self.pose, type(self.env).item_pose
        env.item_pose = lambda o: pose if o is it else real(env, o)
        return self

    def __exit__(self, *exc) -> bool:
        del self.env.item_pose
        return False


def lie_pose(env, it, xy, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Where screw ``it`` comes to rest laid on its side, its tip along ``yaw`` (about the vertical) and its middle
    over ``xy``: its axis tilted up toward the head until the head's rim and the thread's end both bear on the table
    (9 deg on the C01 screw; the head and the thread are round, so its turn about its axis does not matter)."""
    V = np.asarray(it.local, float)
    head, tail = V[:, 2] > 0.0, V[:, 2] < 0.0
    h = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])         # the head's way
    x = np.cross(UP, h)

    def frame(b: float) -> np.ndarray:
        z = math.cos(b) * h + math.sin(b) * UP
        return np.stack([x, np.cross(z, x), z], 1)

    lo, hi = 0.0, 0.5
    for _ in range(40):
        b = 0.5 * (lo + hi)
        W = V @ frame(b).T
        lo, hi = (b, hi) if W[head, 2].min() < W[tail, 2].min() else (lo, b)
    R = frame(0.5 * (lo + hi))
    return np.array([xy[0], xy[1], table_z(env) - float((V @ R.T)[:, 2].min())]), R


def pitch(pk: Picker, a_new, speed: float = 0.05, rate: float | None = None):
    """Turn the hand about its closing axis until its approach is ``a_new`` (perpendicular to the closing axis),
    the grasp point where it is; with ``rate`` (rad/s), at that rate at most."""
    R0 = quat_to_mat(pk.q)
    Rp = rot_between(R0 @ pk.pilot.approach_w, a_new)
    yield from slow_turn(pk, Rp @ R0, speed, rate)


def slow_turn(pk: Picker, R1, speed: float = 0.05, rate: float | None = None):
    """Glide the wrist to the rotation ``R1``, the grasp point where it is; with ``rate`` (rad/s), at that rate at
    most, the glide holding for the arm up to 3 s in all (``Picker.glide``: 1 s)."""
    if rate is None:
        yield from pk.glide(pk.p, mat_to_quat(R1), pk.gap, speed=speed)
        return
    ang = rot_angle(np.asarray(R1, float) @ quat_to_mat(pk.q).T)
    yield from pk.glide(pk.p, mat_to_quat(R1), pk.gap, speed=speed, t_min=max(0.3, ang / rate), wait=3.0)


def pitch_back(pk: Picker, speed: float = 0.05):
    """Turn the hand from an approach off pointing down back to pointing down, the grasp point where it is (as
    ``pitch``: about the horizontal square to the approach), in turns of 30 deg at most at PITCH_BACK_RATE.  Before
    each, the rest of the turn is predicted on the arm controller's own IK from the measured joints, step by control
    step (``CtrlIK``, ``turn_poses``) and held CTRL_SETTLE steps at its end.  If on that path a joint would come
    within SENSE_MIN of its limit, joint 7 within J7_TURN_ROOM of its own, or the grasp point more than CTRL_LAG off
    its target, the hand first turns about its approach (joint 7 alone: the grasp point is on its axis), at
    PITCH_BACK_RATE too, by the least of PITCH_ROLLS that keeps all three (the turn predicted with it), or else by
    the one that comes nearest, when that is better.  (Seeds 3 and 4, md5 cfc62c5e: the turn back after a screw's
    let-go in hole 1, pinched in the sense +1, ran joint 7 into its limit at 165-166 deg, the grasp point 27 mm off
    its target, and the phase stopped; the joints' margin on the plain least-squares IK's path, which knows nothing
    of the controller's draw of joints 1-6 to home, had passed.  Seed 3, md5 8818bbeb and e7de6002: the same.  On
    debug start g58, that layout's, the controller's IK foresaw joint 7 at its limit and turned -60 deg first; that
    turn at the glide's 60 deg/s swung joints 1 and 3 by 35 deg and the grasp point 14 mm off.)  The turn goes at
    PITCH_BACK_RATE: at the glide's 60 deg/s, after a let-go in hole 1 with the approach 25 deg off pointing away
    from the robot (the trim's -45 deg and the held turn's -20), the arm swung joints 1 and 3 some 70 deg against
    each other (the Jacobian's least singular value 0.20 down to 0.08), fell up to 30 mm behind the grasp point,
    and in one glide, as on md5 e7de6002, 65 mm under it onto the table (seed 0: 630 N; debug start g52: 630 N, the
    same turn as this one 30 mm, the fingertips about 2 mm over the screw's head)."""
    env = pk.env
    for piece in range(8):
        R0 = quat_to_mat(pk.q)
        a0 = R0 @ pk.pilot.approach_w
        v = rot_vec(rot_between(a0, DOWN))
        ang = float(np.linalg.norm(v))
        if ang < 0.5 * DEG:
            return
        g, u = np.asarray(pk.p, float).copy(), v / ang
        kin, ik = franka(env), ctrl_ik(env)
        lo7, hi7 = float(kin.lo[6]), float(kin.hi[6])

        def check(r: float) -> tuple:
            # (the joints' least margin, joint 7's least room, the farthest lag; the turn about the approach)
            Rr = axis_angle(a0, r) @ R0
            poses = ((glide_poses(g, R0, g, Rr, pk.dt, speed, t_min=max(0.3, abs(r) / PITCH_BACK_RATE)) if r else [])
                     + turn_poses(g, Rr, u, ang, pk.dt))
            _, qs, lags = ik.run(pk, ik.start(), poses + poses[-1:] * CTRL_SETTLE)
            return (min(kin.margin(q, joints=7) for q in qs), min(min(q[6] - lo7, hi7 - q[6]) for q in qs),
                    max(lags), r)

        def slack(t) -> float:                  # the lag as a turn at the hand's 0.1 m
            return min(t[0] - SENSE_MIN, t[1] - J7_TURN_ROOM, (CTRL_LAG - t[2]) / 0.1)

        t0 = best = check(0.0)
        if slack(t0) < 0.0:
            scored = [check(rl * DEG) for rl in PITCH_ROLLS]
            passing = [t for t in scored if slack(t) >= 0.0]
            best = min(passing, key=lambda t: abs(t[3])) if passing else max([t0] + scored, key=slack)
        if piece == 0 or slack(t0) < 0.0:
            how = ("" if slack(t0) >= 0.0 else "; no turn about the approach first comes nearer" if best is t0 else
                   f"; turned {math.degrees(best[3]):+.0f} deg about the approach first ({best[0]:.2f} rad, "
                   f"{math.degrees(best[1]):.0f} deg, {best[2] * 1e3:.1f} mm"
                   f"{'' if slack(best) >= 0.0 else ', the nearest'})")
            _log(env, f"turn back to pointing down ({math.degrees(ang):.0f} deg to go, joint 7 now "
                      f"{math.degrees(j7(env)):.0f} deg), on the controller's IK: the joints {t0[0]:.2f} rad inside "
                      f"their limits, joint 7 {math.degrees(t0[1]):.0f} deg from its own, the grasp point "
                      f"{t0[2] * 1e3:.1f} mm off its target at the most{how}")
        if best[3]:
            yield from slow_turn(pk, axis_angle(a0, best[3]) @ R0, speed, PITCH_BACK_RATE)
        Rr = axis_angle(a0, best[3]) @ R0
        yield from slow_turn(pk, axis_angle(u, min(ang, 30.0 * DEG)) @ Rr, speed, PITCH_BACK_RATE)


def fall_points(env, it) -> np.ndarray:
    """Points on what a let-fall's hand and arm could meet, but the table and the held screw ``it``: the parts'
    collision vertices (the fixed bottom half's once it is fixed), the bins' surfaces, and over each hole a ring a
    screw's head across, 12 mm proud of the top face (a screw standing in it or taken by its thread)."""
    pts = [env.item_verts(o, full=True) for o in env.active() if o is not it and not env.parked(o)]
    pb, Rb = env.fixed_half_pose()
    if float(pb[2]) > table_z(env) - 0.05:
        pts.append(np.asarray(env.bottom.full, float) @ np.asarray(Rb, float).T + np.asarray(pb, float))
    pts += [env.bin_surface(b) for b in env.bins]
    ring = np.array([[math.cos(t), math.sin(t), 0.0] for t in np.arange(8) * (0.25 * math.pi)]) * (0.5 * HEAD_D)
    pts += [face_point(env, k) + UP * 0.012 + ring for k in range(2)]
    return np.vstack(pts)


def rise_needed(boxes, P, tz: float) -> float:
    """How far ``boxes`` (each its world corners, or its world bounds) would have to rise to be FALL_CLEAR over the
    table (``tz``) and over the points P within FALL_XY of each one's footprint (m; 0 or less: they are)."""
    need = -math.inf
    for W in boxes:
        lo, hi = W.min(0), W.max(0)
        m = ((P[:, 0] > lo[0] - FALL_XY) & (P[:, 0] < hi[0] + FALL_XY) & (P[:, 1] > lo[1] - FALL_XY)
             & (P[:, 1] < hi[1] + FALL_XY))
        top = max(tz, float(P[m, 2].max())) if bool(m.any()) else tz
        need = max(need, top + FALL_CLEAR - float(lo[2]))
    return need


def fall_need(env, pk: Picker, kin: Franka, q, g, R, P, S) -> float:
    """``rise_needed`` for the hand's links (``hand_boxes``) with the grasp point at g and the wrist rotation R and
    the arm's links 4-7 (LINK_BOUNDS) at joints q, and for the held screw (its vertices S in the hand's frame about
    the grasp point) FALL_SCREW over the table."""
    tz = table_z(env)
    a, c = R @ pk.pilot.approach_w, R @ pk.pilot.closing_w
    M = np.stack([a, c, np.cross(a, c)], 1)
    g = np.asarray(g, float)
    boxes = [g + bx @ M.T for bx in pk.boxes]
    F = kin.frames(q)
    for i, lo, hi in LINK_BOUNDS:
        C = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        boxes.append((C @ F[i].T)[:, :3])
    return max(rise_needed(boxes, P, tz), tz + FALL_SCREW - float((g + S @ R.T)[:, 2].min()))


def fall_plan(env, pk: Picker, it, a_pref, spots, dip: float = FALL_DIP):
    """Where and how to let screw ``it`` fall, held by its upper end with the hand pointing down: of the places
    ``spots`` (the grasp point TRAVEL_Z over the table there) and FALL_DIRS directions about the vertical from
    ``a_pref``, the approach ``dip`` under that direction that the hand turns to, first about the vertical until
    its closing axis is square to it (the nearer way), then about the closing axis (``pitch``), both at
    PITCH_BACK_RATE: the hand's body
    (the Franka hand's, 204 mm across along the closing axis) lies nearly flat, its closing axis horizontal, and the
    wrist stands 60-90 mm higher than the grasp point.  The hand is then lowered there before it lets go, and rises
    back before it turns back (``pitch_back``).  Each candidate is predicted on the arm controller's own IK from the
    measured joints, step by control step (``CtrlIK``): the travel there (as ``lay_screw``'s, the hand as it is;
    once for each place), the turns and the way down.  The joints stay SENSE_MIN inside their limits and the grasp
    point CTRL_LAG on its target all along, and the hand's links where the predicted joints put them
    (``hand_boxes``), the arm's links 4-7 (LINK_BOUNDS) and the screw are clear (``fall_need``) of the table, the
    parts and the bins (``fall_points``) at the turns' start, every fifth step and end, and on the way down to the
    let-go: the lowest height they stay clear down to, from the screw's lowest point FALL_SCREW over the table up.
    Of the candidates, the lowest let-go (to 5 mm; then the first place, then the first direction); none: logged,
    with what ruled each out.  (Seeds 1 and 4, md5 8818bbeb: turned to +x, away from the robot, and then from there
    through the home orientation in the next travel, the arm swung the hand 97-135 mm off its target, onto the
    table and a bin, its joints at their limits.  Seeds 1 and 4, md5 e7de6002: turned straight to +y with the
    closing axis along y, the hand stood on its 204 mm side and its body met the table at 82-118 N on the way down,
    and link 7 a lying screw at 16 N.  Held level, as md5 ac26f345 had it, the hand's lowest point 5 mm over the
    table puts link 7, 44 mm round the approach's line, 7 mm into it; and turned away from the robot, the wrist
    hangs 88 mm under that line.)
    {"spot", "a", "R_yaw", "z", "margin", "lag" (the predicted), "turn", "dip"} or None."""
    if pk.boxes is None:
        return None
    kin, tz, ik, dt = franka(env), table_z(env), ctrl_ik(env), pk.dt
    g0, R0 = hand_frame(pk)
    S = (env.item_verts(it, full=True) - g0) @ R0
    P = fall_points(env, it)
    c0 = R0 @ pk.pilot.closing_w
    c0 = unit(c0 - UP * float(c0 @ UP))
    order = [0] + [s * j for j in range(1, FALL_DIRS // 2 + 1) for s in (1, -1)][:FALL_DIRS - 1]
    p_now, Rq, gw = np.asarray(pk.p, float).copy(), quat_to_mat(pk.q), pk.pilot.grasp_w

    def need(q) -> float:                       # ``fall_need`` with the hand where the joints q put it
        W = kin.frames(q)[-1]
        return fall_need(env, pk, kin, q, W[:3, 3] + W[:3, :3] @ gw, W[:3, :3], P, S)

    def fit(qs, lags) -> float:                 # the joints' least margin, -inf where the grasp point lags
        return min(kin.margin(q, joints=7) for q in qs) if max(lags) <= CTRL_LAG else -math.inf

    q_start, best, why = ik.start(), None, {}
    for si, sp in enumerate(spots):
        g = np.array([float(sp[0]), float(sp[1]), tz + TRAVEL_Z])
        zc = max(float(p_now[2]), float(g[2]), TRAVEL_Z, tz + TRAVEL_Z)       # ``lay_screw``'s travel there
        legs, at = [], p_now
        for nxt in (np.array([p_now[0], p_now[1], zc]), np.array([g[0], g[1], zc]), g):
            if float(np.linalg.norm(nxt - at)) > 0.002:
                legs += glide_poses(at, Rq, nxt, Rq, dt, TRAVEL_SPEED)
                at = nxt
        qf_t, qs, lags = ik.run(pk, q_start, legs + [(g, Rq)] * 5)
        m_t, lag_t = fit(qs, lags), max(lags)
        if m_t < SENSE_MIN or need(qs[-1]) > 0.0:
            why["the travel"] = why.get("the travel", 0) + FALL_DIRS
            continue
        for rank, j in enumerate(order):
            h = rz(2.0 * math.pi * j / FALL_DIRS) @ np.asarray(a_pref, float)
            a = math.cos(dip) * h + math.sin(dip) * DOWN
            ct = unit(np.cross(UP, h))
            ct = ct if float(ct @ c0) >= 0 else -ct
            th = math.atan2(float(np.cross(c0, ct) @ UP), float(c0 @ ct))
            Ry = axis_angle(UP, th) @ R0
            yawed = rot_angle(Ry @ Rq.T) > 1.0 * DEG
            Rs = Ry if yawed else Rq
            Rp = rot_between(Rs @ pk.pilot.approach_w, a)
            R1 = Rp @ Rs
            turns = ((glide_poses(g, Rq, g, Ry, dt, t_min=max(0.3, rot_angle(Ry @ Rq.T) / PITCH_BACK_RATE)) if yawed
                      else [])
                     + glide_poses(g, Rs, g, R1, dt, t_min=max(0.3, rot_angle(Rp) / PITCH_BACK_RATE)))
            qf, qs, lags = ik.run(pk, qf_t, turns)
            worst, lag = min(m_t, fit(qs, lags)), max(lag_t, max(lags))
            if worst < SENSE_MIN:
                why["the turns' joints"] = why.get("the turns' joints", 0) + 1
                continue
            if any(need(q) > 0.0 for q in qs[::5] + qs[-1:]):
                why["the turns' clearance"] = why.get("the turns' clearance", 0) + 1
                continue
            z_lo = tz + FALL_SCREW - float((S @ R1.T)[:, 2].min())
            z, down = float(g[2]), []
            if z_lo < g[2] - 0.001:
                down = glide_poses(g, R1, np.array([g[0], g[1], z_lo]), R1, dt, speed=0.03)
                _, qd, ld = ik.run(pk, qf, down)
                for (gk, _), qk, lk in zip(down, qd, ld):
                    if lk > CTRL_LAG or kin.margin(qk, joints=7) < SENSE_MIN or need(qk) > 0.0:
                        break
                    z, worst, lag = float(gk[2]), min(worst, kin.margin(qk, joints=7)), max(lag, lk)
            key = (round((z - tz) / 0.005), si, rank)
            if best is None or key < best[0]:
                best = (key, {"spot": g[:2].copy(), "a": a, "R_yaw": Ry, "z": z, "margin": worst, "lag": lag,
                              "turn": th, "dip": dip})
    if best is None:
        _log(env, f"screw {it.label}: no let-fall at {len(spots)} places with the approach {math.degrees(dip):.0f} "
                  f"deg under the horizontal (of {len(spots) * FALL_DIRS} candidates, ruled out by "
                  f"{', '.join(f'{k} {n}' for k, n in why.items()) or 'nothing'})")
    return None if best is None else best[1]


def fall_cap(env, pk: Picker, it, P) -> float:
    """How far the hand may go down from where it is (m): its links and the arm's links 4-7, their bounds as
    measured, FALL_CLEAR over the table and over the points P within FALL_XY of their footprints, and the held
    screw's lowest point FALL_SCREW over the table."""
    tz = table_z(env)
    links = [*env.robot.hand_ent.links, *[ln for ln in env.robot.arm_ent.links
                                         if ln.name in ("link4", "link5", "link6", "link7")]]
    boxes = []
    for link in links:
        try:
            boxes.append(np1(link.get_AABB()).reshape(2, 3))
        except Exception:               # a link without collision geometry
            continue
    return min(-rise_needed(boxes, P, tz), float(env.lowest(it)[2]) - tz - FALL_SCREW)


def lay_choice(env, pk: Picker, it, k: int):
    """Where to lay the held screw ``it`` for hole k: of the LAY_SPOTS free places nearest LAY_SPOT
    (``free_spots``), the first where one of LAY_YAWS tip directions lets the hand set it down there and the pinch
    across its head, planned on it lying there (``lie_pose``, ``VirtualPose``, ``head_plan``), turn it to hang over
    hole k, the arm's joints at least SENSE_MIN inside their limits on both; there the direction that keeps them
    furthest inside.  (spot, the tip's yaw, that margin), or None."""
    u = tip_dir(env, it)
    yaw_now = yaw_of(unit(u - UP * float(u @ UP)))
    for spot in free_spots(env, LAY_SPOT, skip=it)[:LAY_SPOTS]:
        best = None
        for n in range(LAY_YAWS):
            yaw = math.pi + 2.0 * math.pi * n / LAY_YAWS
            g, q = pk.carry_pose(it, rz(wrap(yaw - yaw_now)), table_z(env) + 0.002, place_xy=spot)
            Rq = quat_to_mat(q)
            m = path_margin(env, pk, [(g + UP * 0.02, Rq), (g, Rq)])
            if m < SENSE_MIN or (best is not None and m <= best[2]):
                continue
            with VirtualPose(env, it, lie_pose(env, it, spot, yaw)):
                hp = head_plan(env, pk, it, k, phase=False)
            if hp is not None and hp[2] >= SENSE_MIN:
                m = min(m, hp[2])
                if best is None or m > best[2]:
                    best = (spot, yaw, m)
        if best is not None:
            return best
    return None


def lay_screw(env, pk: Picker, plan: Plan, it, k: int) -> bool:
    """Take ``it`` with the bins planner and lay it on its side for hole k where its head can be pinched to stand it
    (``lay_choice``; or else at the free place nearest LAY_SPOT, its tip toward the robot, -x).  A screw taken
    standing (by its upper end) is turned to lie in the hand, lowered and let fall onto the table (``fall_plan``)."""
    choice = first_over(pk, [it], screw_cands, free_preference, failed=plan.failed)
    if choice is None:
        _log(env, f"screw {it.label}: no pinch")
        return False
    it, pin = choice
    held = yield from pk.pinch(it, pin, slow_push=True)
    if not held:
        plan.failed.append(pin.p.copy())
        return False
    yield from pk.lift(UP, 0.05)
    if not pk.holds(it):
        yield from pk.open_to(pin.gap)
        return False
    spots = free_spots(env, LAY_SPOT, skip=it)
    spot = spots[0] if spots else np.asarray(LAY_SPOT, float)
    u = tip_dir(env, it)
    if abs(float(u[2])) > math.sin(45.0 * DEG):
        # taken by its upper end: turn the hand so the screw lies tip toward the robot, then let it fall (where
        # nothing is within 60 mm, if there is such a place: it rolls)
        if float(u[2]) < 0:
            _log(env, f"screw {it.label}: held tip down by its head")
        wide = free_spots(env, LAY_SPOT, skip=it, r=0.06)[:FALL_SPOTS]
        more = (free_spots(env, FALL_NEAR, skip=it, r=0.06)[:FALL_SPOTS]
                + free_spots(env, LAY_SPOT, skip=it)[:FALL_SPOTS])
        a_pref = np.array([1.0 if u[2] > 0 else -1.0, 0.0, 0.0])
        # the fallbacks, in turn: the places nearest FALL_NEAR (60 mm free) and those nearest LAY_SPOT 35 mm free;
        # then all of them with the approach FALL_DIP_STEEP under the horizontal; then a let-go pointing down
        fp, level = None, 0
        for level, (dip, sp) in enumerate(((FALL_DIP, wide), (FALL_DIP, more), (FALL_DIP_STEEP, wide + more))):
            fp = fall_plan(env, pk, it, a_pref, sp, dip=dip) if sp else None
            if fp is not None:
                break
        level = level if fp is not None else 3
        if level:
            why = ("the free places nearest LAY_SPOT have none clear", "nor the other places at FALL_DIP",
                   "nor any at FALL_DIP_STEEP")[:level]
            how = ("" if fp is None else f"; at {np.round(fp['spot'], 3).tolist()} with the approach "
                   f"{math.degrees(fp['dip']):.0f} deg under the horizontal")
            _log(env, f"screw {it.label}: let-fall fallback {level} ({', '.join(why)}{how}"
                      f"{'; let go from TRAVEL_Z pointing down' if fp is None else ''})")
        spot = fp["spot"] if fp is not None else (wide[0] if wide else (more[0] if more else spot))
        yield from pk.travel(np.array([spot[0], spot[1], table_z(env) + TRAVEL_Z]), pk.q, pk.gap, z_clear=TRAVEL_Z)
        if fp is not None:
            again = fall_plan(env, pk, it, a_pref, [spot], dip=fp["dip"])           # again, from where the arm is
            if again is None:
                _log(env, f"screw {it.label}: let-fall re-plan fallback (planned again from the place, no candidate "
                          f"passed: the first plan kept)")
            fp = again or fp
        if fp is None:
            yield from pk.open_to(pk.gap + 0.010, seconds=0.3)
            yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.05)
            yield from pk.wait_still([it], timeout=2.0)
            p, _ = env.item_pose(it)
            _log(env, f"screw {it.label}: let go from {TRAVEL_Z * 1e3:.0f} mm at {np.round(spot, 3).tolist()} "
                      f"pointing down; came to rest at {np.round(p[:2], 3).tolist()}, its tip along "
                      f"{np.round(tip_dir(env, it), 2).tolist()}")
            return True
        seen = []
        if rot_angle(fp["R_yaw"] @ quat_to_mat(pk.q).T) > 1.0 * DEG:
            yield from slow_turn(pk, fp["R_yaw"], 0.05, PITCH_BACK_RATE)
        seen.append(robot_contacts(env, top=3))
        yield from pitch(pk, fp["a"], rate=PITCH_BACK_RATE)
        seen.append(robot_contacts(env, top=3))
        P = fall_points(env, it)
        drop = max(0.0, min(float(pk.p[2]) - fp["z"], fall_cap(env, pk, it, P)))
        yield from pk.glide(pk.p + DOWN * drop, pk.q, pk.gap, speed=0.03)
        yield from pk.settle(tol=0.002, timeout=0.5)
        low, short = float(env.lowest(it)[2]) - table_z(env), float(pk.p[2]) - fp["z"]
        seen.append(robot_contacts(env, top=3))
        yield from pk.open_to(pk.gap + 0.010, seconds=0.3)
        top = max(float(pk.p[2]) + 0.02, table_z(env) + TURN_BACK_Z)
        yield from pk.glide(np.array([pk.p[0], pk.p[1], top]), pk.q, pk.gap, speed=0.05)
        yield from pitch_back(pk)              # back the way it turned (``fall_plan``)
        yield from pk.wait_still([it], timeout=2.0)
        p, _ = env.item_pose(it)
        _log(env, f"screw {it.label}: let fall at {np.round(spot, 3).tolist()}, turned "
                  f"{math.degrees(fp['turn']):.0f} deg about the vertical, then to the approach "
                  f"{np.round(fp['a'], 2).tolist()} (predicted: the "
                  f"joints {fp['margin']:.2f} rad inside their limits, the grasp point {fp['lag'] * 1e3:.1f} mm "
                  f"off its target at the most), let go with its lowest point {low * 1e3:.1f} mm over the table "
                  f"({short * 1e3:.1f} mm over the planned let-go); "
                  f"the robot's contacts after the turn {seen[0]}, the pitch {seen[1]}, at the let-go {seen[2]}; "
                  f"came to rest at {np.round(p[:2], 3).tolist()}, its tip along "
                  f"{np.round(tip_dir(env, it), 2).tolist()}")
        return True
    lc = lay_choice(env, pk, it, k)
    spot, yaw = (lc[0], lc[1]) if lc is not None else (spot, math.pi)
    th = wrap(yaw - yaw_of(unit(u - UP * float(u @ UP))))
    g, q = pk.carry_pose(it, rz(th), table_z(env) + 0.002, place_xy=spot)
    yield from pk.travel(g + UP * 0.02, q, pk.gap, z_clear=table_z(env) + 0.08)
    yield from set_down(pk, it, 0.002)
    p, _ = env.item_pose(it)
    margin = "-" if lc is None else f"{lc[2]:.2f} rad"
    _log(env, f"screw {it.label}: laid at {np.round(p[:2], 3).tolist()} (spot {np.round(spot, 3).tolist()}, tip yaw "
              f"{math.degrees(yaw):.0f} deg, planned margin {margin}), its tip along "
              f"{np.round(tip_dir(env, it), 2).tolist()}")
    return True


def finger_low(env) -> float:
    """The finger frames' lowest point (world z), from their collision vertices."""
    hand = env.robot.hand_ent
    if not hasattr(env, "_c01_finger_v"):
        env._c01_finger_v = np.concatenate([np.arange(g.vert_start, g.vert_start + g.n_verts) - hand.vert_start
                                            for g in hand.geoms if "left" in g.link.name or "right" in g.link.name])
    return float(np1(hand.get_verts()).reshape(-1, 3)[env._c01_finger_v][:, 2].min())


def face_point(env, k: int) -> np.ndarray:
    """The top half's face on hole k's axis (world)."""
    from dexsuite.environments.single.contactbench.assembly import TOP_FACE

    pt, Rt = env.part_pose(env.top.part)
    return pt + Rt @ np.array([HOLE_X[k], 0.0, TOP_FACE])


def on_thread(env, it) -> int | None:
    """The hole whose thread has taken screw ``it`` (the free screw parked, the hole's installed pair in its place),
    or None."""
    for k, h in enumerate(env.holes):
        if h.screw is it and bool(h.engaged[0]):
            return k
    return None


class LinkRef:
    """A part as ``env.pad_force`` reads it, by its link (``BinRef`` for a link)."""

    def __init__(self, link: int):
        self.link = int(link)


def holds_screw(env, pk: Picker, it) -> bool:
    """``Picker.holds`` for a screw, free or on a hole's thread: there the pads are on the installed pair's screw."""
    k = on_thread(env, it)
    if k is None:
        return pk.holds(it)
    ref = LinkRef(env.pairs[k].entity.get_link(env.geo.role).idx)
    return env.held(ref, HELD_N) and not any(max(env.pad_force(o)) > OTHER_N for o in env.active() if o is not it)


def screw_pose(env, it) -> tuple[np.ndarray, np.ndarray]:
    """A screw's body frame (world): the free screw's, or on a hole's thread the installed pair's screw (the same
    body)."""
    k = on_thread(env, it)
    return env.item_pose(it) if k is None else screw_link(env, k)


def screw_in_hole(env, it, k: int) -> tuple[float, float]:
    """(axis offset from hole k's (m), tilt (rad)) of a screw, free or on a thread."""
    p, R = screw_pose(env, it)
    h = env.holes[k]
    ap, ad = h.axis_p[0], h.axis_d[0]
    d = p - ap
    return float(np.linalg.norm(d - ad * float(d @ ad))), math.acos(min(1.0, abs(float(R[:, 2] @ ad))))


def stand_approach(env, k: int) -> np.ndarray:
    """The hand's horizontal approach while screw k hangs tip down from it: along the holes' line toward the other
    hole, so the fingers lie on the far side of hole k from the other hole's screw.  (Planned on the arm's kinematics
    from seed 0's start, with the hand over the holes or 10-20 cm over the table near the block: along the holes'
    line (world y) the joints stay 0.7-1.1 rad inside their limits; pointing away from the robot (+x) they are at
    their limits, and turned that way 10 cm over the table the hand rose 33 cm.)"""
    d = np.asarray(env.holes[1 - k].axis_p[0], float) - np.asarray(env.holes[k].axis_p[0], float)
    return unit(d - UP * float(d @ UP))


def land_phase(env, k: int, R) -> float:
    """The landing phase of a screw turned R (world) on hole k: its height over the hole's thread-start helix at its
    twist about the axis, on the nearest turn (m), with its tip on the nut's mouth (rise Z_LAND), as the hole's
    thread start reads it (it takes a screw turned the engaging way within -0.45..+0.30 mm)."""
    h = env.holes[k]
    Rr = np.asarray(h.RW[0], float).T @ np.asarray(R, float)
    yaw = math.atan2(Rr[1, 0] - Rr[0, 1], Rr[0, 0] + Rr[1, 1])
    L = float(np.asarray(h.L).reshape(-1)[0])
    return Z_LAND - L * (yaw + 2.0 * math.pi * round((Z_LAND / L - yaw) / (2.0 * math.pi)))


def phase_turn(env, k: int, e: float) -> float:
    """The turn about hole k's axis (rad, the screw's twist) that brings the landing phase ``e`` into LAND_BAND, the
    shorter way round; 0 inside it."""
    lo, hi = LAND_BAND
    if lo <= e <= hi:
        return 0.0
    L = float(np.asarray(env.holes[k].L).reshape(-1)[0])
    return min((wrap((e - lo) / L), wrap((e - hi) / L)), key=abs)


def reachable(env, pk: Picker, it, p_t, R_t) -> bool:
    """The hand pose that puts the held part at (p_t, R_t) keeps the arm's joints SENSE_MIN inside their limits."""
    g, q = hand_target_for(pk, it, p_t, R_t)
    return path_margin(env, pk, [(g, quat_to_mat(q))]) >= SENSE_MIN


def head_plan(env, pk: Picker, it, k: int, phase: bool = True, skip=()):
    """The pinch across the head of screw ``it`` lying on its side (``head_cands``: the closing axis square to it,
    or else turned 8 deg; the fingers' sweep clear of every other part, as they come down beside the head) and how it
    hangs over hole k: (pinch, sense, the joints' margin, the approach, the landing phase), or None.  The sense keeps
    the arm's joints furthest inside their limits through the turns (``turn_path``) with the hole's approach
    (``stand_approach``).  With ``phase``: of the senses that keep the joints SENSE_MIN inside, one whose screw lands
    in phase with the hole's thread start (``land_phase``, from its twist in the pads as it lies now) or that a turn
    over the hole the arm can make (``phase_turn``: YAW_TRIM_MAX at most, the joints SENSE_MIN inside their limits
    there, ``trim_reach``) brings into phase, then the larger margin; with neither, the same over the hole's approach
    reversed if the other hole has no screw in it yet (the fingers then on its side); with neither again, of the
    hole's own approach's senses the one the least turn brings into phase.  (On hole 1 the two senses land the screw
    in the same phase, as it turns with the hand alike either side up: 792 of 792 layouts in the kinematics scan
    g67; the reversed approach lands it half a lead away.  On a debug start, hole 0, the one in phase kept the joints
    under SENSE_MIN inside, and the other needed a 99 deg turn the arm could not make: it reached 22 deg.)  ``skip``:
    (sense, approach) pairs left out (``stand_choice``); None if that leaves none."""
    pin = None
    for turns in ((0.0,), (8.0, -8.0)):
        pin = best_pinch(pk.grip, clutter_for(env, it), head_cands(pk, it, turns=turns), pk.table_z,
                         prefer=free_preference(env, it), max_push=0.0)
        if pin is not None:
            break
    if pin is None:
        return None
    u = tip_dir(env, it)
    uh = unit(u - UP * float(u @ UP))
    ap, ad = env.holes[k].axis_p[0], env.holes[k].axis_d[0]
    spot = np.array([ap[0], ap[1], table_z(env) + STAND_Z])
    ps, Rs = env.item_pose(it)
    rel = Rs.T @ (np.asarray(pin.p, float) - ps)          # the grasp point in the screw's frame
    best = None
    own = stand_approach(env, k)
    free = not any(on_thread(env, o) == 1 - k or screw_in_hole(env, o, 1 - k)[0] < 0.003 for o in env.screws)
    for a in ([own, -own] if phase and free else [own]):
        turn = wrap(yaw_of(-a) - yaw_of(uh))
        for sg in (1.0, -1.0):
            if any(sg == s and float(np.dot(a, aa)) > 0.99 for s, aa in skip):
                continue
            m, R0, R2 = turn_path(env, pk, pin, sg, turn, a, pin.p + UP * 0.03, spot)
            Rf = R2 @ R0.T @ Rs
            Rr = rot_between(Rf[:, 2], ad)
            e = land_phase(env, k, Rr @ Rf)
            d = phase_turn(env, k, e)
            if not phase:
                key = (m,)
            else:
                clear0 = not lowered_over_bins(env, pk, k, rel, Rr @ Rf, Rr @ R2)
                Rd = axis_angle(ad, d) @ Rr
                ok = (m >= SENSE_MIN and abs(d) <= YAW_TRIM_MAX and trim_reach(env, pk, k, Rr @ R2, d)
                      and not lowered_over_bins(env, pk, k, rel, Rd @ Rf, Rd @ R2))
                key = (m >= SENSE_MIN, ok, clear0, a is own, 0.0 if ok else -abs(d), m)
            if best is None or key > best[0]:
                best = (key, sg, m, a, e)
        if phase and best is not None and best[0][1]:   # in phase over the hole's own approach: the reversed one
            break                                           # is not needed
    if best is None:
        return None
    _, sg, m, a, e = best
    return pin, sg, m, a, e


def lowered_over_bins(env, pk: Picker, k: int, rel, R_screw, R_hand) -> list:
    """The bins the hand would be over (``hand_over_bins``) holding a screw lowered onto hole k's nut (the tip
    NUT_ENTRY past the nut's top, on the hole's axis) turned ``R_screw``, the wrist turned ``R_hand``, the grasp
    point at ``rel`` in the screw's frame."""
    ap, ad = np.asarray(env.holes[k].axis_p[0], float), np.asarray(env.holes[k].axis_d[0], float)
    low = face_point(env, k) - ad * (SCREW_TIP + NUT_BELOW_FACE + NUT_ENTRY)
    low = low + (ap - low) - ad * float((ap - low) @ ad)
    return hand_over_bins(env, pk, low + np.asarray(R_screw, float) @ rel, R_hand)


def trim_reach(env, pk: Picker, k: int, R_hand, d: float) -> bool:
    """Whether the hand, holding a screw tip down over hole k in the wrist rotation ``R_hand`` (its axis on the
    hole's), turned ``d`` about the hole's axis there, keeps the arm's joints SENSE_MIN inside their limits
    (``path_margin``; the grasp point about where it is with the tip TIP_ABOVE_FACE over the face)."""
    if abs(d) < 2.0 * DEG:
        return True
    ad = np.asarray(env.holes[k].axis_d[0], float)
    g = face_point(env, k) + ad * (TIP_ABOVE_FACE - SCREW_TIP)
    return path_margin(env, pk, [(g, axis_angle(ad, d) @ np.asarray(R_hand, float))]) >= SENSE_MIN


def level(pk: Picker, q) -> bool:
    """The wrist orientation q points the hand down, within LEVEL_TOL."""
    return float((quat_to_mat(np.asarray(q, float)) @ pk.pilot.approach_w) @ DOWN) >= math.cos(LEVEL_TOL)


def closing_yaw(pk: Picker, q) -> float:
    """The closing axis' yaw (rad) at the wrist orientation q."""
    c = quat_to_mat(np.asarray(q, float)) @ pk.pilot.closing_w
    return math.atan2(float(c[1]), float(c[0]))


def base_azimuth(env, p) -> float:
    """The point p's azimuth (rad) about the arm's base."""
    b = franka(env).T_base[:3, 3]
    return math.atan2(float(p[1]) - float(b[1]), float(p[0]) - float(b[0]))


def home_turn(env, pk: Picker, p, q, p1, q1, j: float):
    """For a travel from the level wrist orientation q at p, joint 7 at j, to the level q1 at p1 that turns through
    the home orientation (``Picker.travel``'s VIA_HOME): None where that way (the shorter way round to home, there,
    and the shorter way on from it with the move across) keeps joint 7 STAND_ROOM inside its limits; else the turn
    about the vertical (rad, anticlockwise seen from above) onto q1's closing axis to make in place first, the
    shorter way round or else the longer, that keeps it so at the turn's end and at p1, or of the three the one
    that comes nearest where none does (None if that is the way through home); with joint 7 through the home
    orientation (there, at p1) and that way at p1: (t, jh, je, jt).  Joint 7 falls by the hand's turn about the
    vertical and rises with the grasp point's azimuth about the arm's base (seed 104's first travel, md5 e5a3230e:
    -137.6 deg so after its turn of 84 deg, -137.2 measured)."""
    if not (level(pk, q) and level(pk, q1) and level(pk, pk.home[1])):
        return None
    kin = franka(env)
    lo7, hi7 = float(kin.lo[6]), float(kin.hi[6])

    def room(x: float) -> float:
        return min(x - lo7, hi7 - x)

    daz = wrap(base_azimuth(env, p1) - base_azimuth(env, p))
    y0, yh, y1 = closing_yaw(pk, q), closing_yaw(pk, pk.home[1]), closing_yaw(pk, q1)
    jh = j - wrap(yh - y0)
    je = jh - wrap(y1 - yh) + daz
    via = min(room(jh), room(je))
    if via >= STAND_ROOM:
        return None
    d = wrap(y1 - y0)
    ways = [(min(room(j - t), room(j - t + daz)), t) for t in (d, d - math.copysign(2.0 * math.pi, d))]
    ok = [t for r, t in ways if r >= STAND_ROOM]
    r, t = (STAND_ROOM, ok[0]) if ok else max(ways)
    if r <= via:
        return None
    return t, jh, je, j - t + daz


def travel_j7(env, pk: Picker, p, q, p1, q1, j):
    """Joint 7 at the end of ``C01Picker.travel``'s travel from (p, q), joint 7 at j, to (p1, q1), a level hand to
    a level goal, as ``home_turn`` models it (None for any other, or with j None)."""
    if j is None or not (level(pk, q) and level(pk, q1)):
        return None
    daz = wrap(base_azimuth(env, p1) - base_azimuth(env, p))
    y0, y1 = closing_yaw(pk, q), closing_yaw(pk, q1)
    if quat_angle(q, q1) <= VIA_HOME:
        return j - wrap(y1 - y0) + daz
    ht = home_turn(env, pk, p, q, p1, q1, j)
    if ht is not None:
        return ht[3]
    if not level(pk, pk.home[1]):
        return None
    yh = closing_yaw(pk, pk.home[1])
    return j - wrap(yh - y0) - wrap(y1 - yh) + daz


def travel_poses(pk: Picker, p, q, p1, q1, z_clear: float = 0.0, j=None) -> tuple:
    """The targets ``C01Picker.travel`` gives from (p, q) to (p1, q1), one per control step ((grasp point, wrist R);
    the glides' holds for a lagging arm left out), and where its moves end ([(index, name)]): from an approach off
    pointing down to one within UPRIGHT_FIRST of it, up and the turn back first (``pitch_back``'s turns, without its
    turn about the approach); else with joint 7 at the start ``j`` given, a level hand's turn in place first
    (``home_turn``: up, then the turn in PINCH_TURN_STEP glides); then ``Picker.travel``'s moves: up, a turn over
    VIA_HOME to the home orientation (and from there the shorter way round), across and down."""
    env, dt = pk.env, pk.dt
    p, q, p1, q1 = (np.asarray(v, float).copy() for v in (p, q, p1, q1))
    out, ends = [], []

    def glide(pn, qn, name: str):
        nonlocal p, q
        out.extend(glide_poses(p, quat_to_mat(q), pn, quat_to_mat(qn), dt, TRAVEL_SPEED))
        p, q = np.asarray(pn, float).copy(), np.asarray(qn, float).copy()
        ends.append((len(out), name))

    zc = max(z_clear, table_z(env) + TRAVEL_Z)
    a_now, a_goal = quat_to_mat(q) @ pk.pilot.approach_w, quat_to_mat(q1) @ pk.pilot.approach_w
    if float(a_now @ DOWN) < math.cos(UPRIGHT_FIRST) and float(a_goal @ DOWN) >= math.cos(UPRIGHT_FIRST):
        top = max(float(p[2]), float(p1[2]), zc, table_z(env) + TURN_BACK_Z)
        if top > float(p[2]) + 0.002:
            glide(np.array([p[0], p[1], top]), q, "up to the turn back")
        v = rot_vec(rot_between(a_now, DOWN))
        ang = float(np.linalg.norm(v))
        if ang >= 0.5 * DEG:
            out.extend(turn_poses(p, quat_to_mat(q), v / ang, ang, pk.dt))
            q = mat_to_quat(axis_angle(v / ang, ang) @ quat_to_mat(q))
            ends.append((len(out), "the turn back"))
    elif j is not None and quat_angle(q, q1) > VIA_HOME:
        ht = home_turn(env, pk, p, q, p1, q1, j)
        if ht is not None:
            top = max(float(p[2]), float(p1[2]), zc)
            if top > float(p[2]) + 0.002:
                glide(np.array([p[0], p[1], top]), q, "up")
            R0, n = quat_to_mat(q), int(math.ceil(abs(ht[0]) / PINCH_TURN_STEP - 1e-9))
            for i in range(1, n + 1):
                glide(p.copy(), mat_to_quat(rz(ht[0] * i / n) @ R0), "the turn in place first")
    zc = max(float(p[2]), float(p1[2]), zc)
    if zc > float(p[2]) + 0.002:
        glide(np.array([p[0], p[1], zc]), q, "up")
    if quat_angle(q, q1) > VIA_HOME:
        glide(np.array([p[0], p[1], zc]), pk.home[1], "to the home orientation")
    if float(np.linalg.norm(p[:2] - p1[:2])) > 0.002 or quat_angle(q, q1) > 0.5 * DEG:
        glide(np.array([p1[0], p1[1], zc]), q1, "across")
    if zc > float(p1[2]) + 0.002:
        glide(p1, q1, "down")
    return out, ends


def stand_poses(env, pk: Picker, it, k: int, pin: Pinch, sg: float, a, e: float) -> tuple:
    """The targets ``stand_screw`` and then ``insert_screw`` give for ``head_plan``'s pinch ``pin`` in the sense
    ``sg``, the approach ``a`` and the landing phase ``e``, one per control step (as ``travel_poses``), and where the
    moves end: ``pinch_exact``'s travel and way down, the lift, the travel to STAND_Z over hole k turned about the
    vertical, the turn about the closing axis (``pitch``); the travel over the hole with the screw turned about the
    hole's axis into phase (``phase_turn``, YAW_TRIM_MAX at most), the way down onto the nut and the held turn.  The
    screw turns with the hand from the pinch on, as ``head_plan`` plans it."""
    dt = pk.dt
    q_p = pk.pilot.quat_for(pin.a, sg * pin.c)
    R_p = quat_to_mat(q_p)
    pre = pin.p - pin.pre * pin.a
    out, ends = [], []

    def add(poses, named):
        base = len(out)
        out.extend(poses)
        ends.extend((base + i, n) for i, n in named)

    j0 = j7(env)
    tp, te = travel_poses(pk, pk.p, pk.q, pre, q_p, j=j0)
    add(tp, [(i, "the pinch's travel " + n) for i, n in te])
    n = max(1, int(float(np.linalg.norm(pin.p - pre)) / DESCEND_SPEED / dt))
    add([(pre + (pin.p - pre) * smooth((i + 1) / n), R_p) for i in range(n)], [(n, "the way down to the pinch")])
    add([(np.asarray(pin.p, float), R_p)] * 10, [(10, "the pinch")])
    lift = np.asarray(pin.p, float) + UP * 0.03
    lp = glide_poses(pin.p, R_p, lift, R_p, dt, speed=0.03)
    add(lp, [(len(lp), "the lift")])
    u = tip_dir(env, it)
    turn = wrap(yaw_of(-a) - yaw_of(unit(u - UP * float(u @ UP))))
    ap, ad = np.asarray(env.holes[k].axis_p[0], float), np.asarray(env.holes[k].axis_d[0], float)
    spot = np.array([ap[0], ap[1], table_z(env) + STAND_Z])
    R1 = rz(turn) @ R_p
    tp, te = travel_poses(pk, lift, q_p, spot, mat_to_quat(R1), z_clear=float(spot[2]),
                          j=travel_j7(env, pk, pk.p, pk.q, pre, q_p, j0))     # (down, the pinch, up: no turn)
    add(tp, [(i, "the turn's travel " + n) for i, n in te])
    R2 = rot_between(R1 @ pk.pilot.approach_w, a) @ R1
    pp = glide_poses(spot, R1, spot, R2, dt, speed=0.03)
    add(pp + [(spot, R2)] * 6, [(len(pp), "the turn about the closing axis"), (len(pp) + 6, "the hang")])
    ps, Rs = env.item_pose(it)
    rel = Rs.T @ (np.asarray(pin.p, float) - ps)          # the grasp point in the screw's frame
    Rf = R2 @ R_p.T @ Rs
    d = max(-YAW_TRIM_MAX, min(YAW_TRIM_MAX, phase_turn(env, k, e)))
    Rd = axis_angle(ad, d) @ rot_between(Rf[:, 2], ad)
    f = face_point(env, k)
    above = f + ad * (TIP_ABOVE_FACE - SCREW_TIP)
    above = above + (ap - above) - ad * float((ap - above) @ ad)
    low = above - ad * (NUT_BELOW_FACE + TIP_ABOVE_FACE + NUT_ENTRY)
    g_over, g_low, R3 = above + ad * 0.03 + Rd @ Rf @ rel, low + Rd @ Rf @ rel, Rd @ R2
    tp, te = travel_poses(pk, spot, mat_to_quat(R2), g_over, mat_to_quat(R3),
                          z_clear=max(float(spot[2]), float(f[2]) + 0.06))
    add(tp, [(i, "the travel over the hole " + n) for i, n in te])
    dp = glide_poses(g_over, R3, g_low, R3, dt, speed=0.01)
    hp_ = glide_poses(g_low, R3, g_low, axis_angle(ad, -TAKE_TURN) @ R3, dt, t_min=max(0.3, TAKE_TURN / TAKE_RATE))
    add(dp + hp_, [(len(dp), "the way down onto the nut"), (len(dp) + len(hp_), "the held turn")])
    return out, ends


def stand_check(env, pk: Picker, it, k: int, pin: Pinch, sg: float, a, e: float) -> tuple:
    """``stand_poses``'s path for the sense ``sg`` and the approach ``a`` on the arm controller's own IK from the
    measured joints, step by control step, held CTRL_SETTLE steps at its end (``CtrlIK``, the episode's own for
    this, ``stand_ik``): (the joints' least margin to their limits, joint 7's least room to its own, the farthest
    the grasp point is predicted off its target, the move where joint 7 has the least room)."""
    poses, ends = stand_poses(env, pk, it, k, pin, sg, a, e)
    kin, ik = franka(env), stand_ik(env)
    lo7, hi7 = float(kin.lo[6]), float(kin.hi[6])
    _, qs, lags = ik.run(pk, ik.start(), poses + poses[-1:] * CTRL_SETTLE)
    room = [min(float(q[6]) - lo7, hi7 - float(q[6])) for q in qs]
    i = int(np.argmin(room))
    where = next((name for j, name in ends if i < j), "the hold at the end")
    return min(kin.margin(q, joints=7) for q in qs), room[i], max(lags), where


def stand_slack(chk) -> float:
    """How far a ``stand_check`` is inside SENSE_MIN, STAND_ROOM and CTRL_LAG at the closest (rad; the lag as a turn
    at the hand's 0.1 m): it passes at 0 and over."""
    return min(chk[0] - SENSE_MIN, chk[1] - STAND_ROOM, (CTRL_LAG - chk[2]) / 0.1)


def stand_choice(env, pk: Picker, it, k: int, hp) -> tuple:
    """``head_plan``'s choice ``hp`` checked on the arm controller's own IK along the moves as they are commanded
    (``stand_check``); if it fails, the next in ``head_plan``'s ranking that passes (``skip``: its other sense, then
    the reversed approach where it allows that; four at most); with none, the one that comes nearest.  (the choice,
    its check, [(each one turned down, its check)])  (Seeds 0, 1 and 4, md5 e5a3230e: the second screw's pinch,
    sense +1 for hole 1, wanted the hand's yaw 163-180 deg from its home orientation; ``Picker.travel`` turned it
    through home and from there the shorter way round, anticlockwise, and joint 7 ran into its limit, -166 deg, the
    grasp point 27-30 mm off its target, and the phase stopped.  ``head_plan``'s plain least-squares IK
    (``path_margin``) had turned it the other way, clockwise, joint 7 to 123-136 deg, and passed it, 0.68 rad
    inside, over the sense -1, 0.67 rad: on hole 1 the two land the screw in the same phase.  On a replay of seed 4
    the controller's IK foresaw joint 7 at its limit and the grasp point 429 mm off with the sense +1, and with the
    sense -1 joint 7 -110 to 10 deg (56 deg from its limit), the joints 0.67 rad inside, 1.2 mm; on the first
    screw it matched the measured joint 7 within 1-5 deg at every move's end.)"""
    seen, cur = [], hp
    while cur is not None and len(seen) < 4:
        chk = stand_check(env, pk, it, k, cur[0], cur[1], cur[3], cur[4])
        seen.append((cur, chk))
        if stand_slack(chk) >= 0.0:
            break
        cur = head_plan(env, pk, it, k, skip=tuple((h[1], h[3]) for h, _ in seen))
    ok = [hc for hc in seen if stand_slack(hc[1]) >= 0.0]
    pick = ok[0] if ok else max(seen, key=lambda hc: stand_slack(hc[1]))
    return pick[0], pick[1], [hc for hc in seen if hc is not pick]


def stand_said(chk) -> str:
    """A ``stand_check`` in words."""
    return (f"joint 7 {math.degrees(chk[1]):.0f} deg from its limit at the least ({chk[3]}), the joints "
            f"{chk[0]:.2f} rad inside their limits, the grasp point {chk[2] * 1e3:.1f} mm off its target "
            f"at the most")


def stand_screw(env, pk: Picker, plan: Plan, it, k: int):
    """Take a screw lying on its side so that it hangs tip down, for hole k: pinched from above across its head (the
    closing axis square to it, the pads over the head alone), lifted, carried to STAND_Z over hole k turned about the
    vertical so that its tip points back along the approach-to-be (``stand_approach``), and turned there with the
    hand about the closing axis until the approach is that: the screw turns with the pads (their grip holds it in
    the hand's frame), its tip down.  The pinch's sense is the one that keeps the arm's joints furthest inside their
    limits through the turns, or the one that lands the screw in phase with the hole's thread start
    (``head_plan``).  The closing axis square to the screw, or else turned 8 deg (the hang's
    tilt is the insertion's to take out).  Returns whether it hangs within STAND_TILT of the vertical, held;
    None with no such pinch (``head_plan``: another part by its head, or no turn that keeps the joints SENSE_MIN
    inside their limits) or if that pinch missed."""
    hp = head_plan(env, pk, it, k)
    if hp is None or hp[2] < SENSE_MIN:
        p, _ = env.item_pose(it)
        near = sorted((float(np.linalg.norm((env.item_pose(o)[0] - p)[:2])), o.label) for o in env.active()
                      if o is not it and not env.parked(o))[:2]
        why = "no pinch across its head" if hp is None else f"the turn keeps the joints {hp[2]:.2f} rad inside"
        _log(env, f"screw {it.label}: {why} (at {np.round(p, 3).tolist()}, its tip along "
                  f"{np.round(tip_dir(env, it), 2).tolist()}; nearest "
                  f"{[(lab, round(d * 1e3)) for d, lab in near]} mm)")
        return None
    hp, chk, down = stand_choice(env, pk, it, k, hp)
    pin, sg, m, a, e = hp
    ap = env.holes[k].axis_p[0]
    spot = np.array([ap[0], ap[1], table_z(env) + STAND_Z])
    _log(env, f"screw {it.label}: pinch sense {sg:+.0f}, the joints {m:.2f} rad inside their limits at the closest, "
              f"approach {np.round(a, 2).tolist()}, landing phase {e * 1e3:+.2f} mm (planned); on the controller's "
              f"IK: {stand_said(chk)}" + ("" if stand_slack(chk) >= 0.0 else " (none passes: the nearest taken)")
              + "".join(f"; turned down: the sense {h[1]:+.0f} with the approach {np.round(h[3], 2).tolist()}, "
                        f"{stand_said(c)}" for h, c in down))
    held = yield from pinch_exact(pk, it, replace(pin, c=sg * pin.c), SCREW_SQUEEZE)
    if not held:                     # met something on the way down, or closed on nothing
        plan.failed.append(pin.p.copy())
        _log(env, f"screw {it.label}: the pinch across its head missed")
        return None
    yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.03)
    if not pk.holds(it):
        return False
    u = tip_dir(env, it)
    turn = wrap(yaw_of(-a) - yaw_of(unit(u - UP * float(u @ UP))))      # as measured in the hand
    yield from pk.travel(spot, mat_to_quat(rz(turn) @ quat_to_mat(pk.q)), pk.gap, z_clear=float(spot[2]))
    yield from pitch(pk, a, speed=0.03)
    yield from pk.hold(0.3)
    u = tip_dir(env, it)
    tilt = math.acos(max(-1.0, min(1.0, float(u @ DOWN))))
    _log(env, f"screw {it.label}: turned to hang tip down, {math.degrees(tilt):.2f} deg off the vertical, held "
              f"{pk.holds(it)}")
    return pk.holds(it) and tilt < STAND_TILT


def take_screw(env, pk: Picker, plan: Plan, it, k: int):
    """Take a screw so that it hangs tip down from a pinch across its head, for hole k: lying, turned with the hand
    (``stand_screw``, the approach then horizontal; with another part by its head, laid down by itself first,
    ``lay_screw``); standing on its tip, pinched across its head from above (the approach down); any other way, laid
    down first."""
    u = tip_dir(env, it)
    if float(u[2]) < -math.sin(60.0 * DEG):
        pin = head_from_above(env, pk, it)
        held = yield from pinch_exact(pk, it, pin, SCREW_SQUEEZE)
        if held:
            yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.02)
        return held and pk.holds(it)
    if abs(float(u[2])) > math.sin(30.0 * DEG):
        if not (yield from lay_screw(env, pk, plan, it, k)):
            return False
    ok = yield from stand_screw(env, pk, plan, it, k)
    if ok is None:                     # its head crowded (or the pinch on it missed): laid down by itself first
        ok = (yield from lay_screw(env, pk, plan, it, k)) and (yield from stand_screw(env, pk, plan, it, k))
    if not ok:
        yield from let_go_over(pk, it)
    return bool(ok)


def let_go_over(pk: Picker, it):
    """Let the screw go where the hand holds it (its hang off the vertical, or no way into its hole that keeps the
    arm's links clear, ``insert_clear``): the pads opened, the hand up 50 mm, the screw left to come to rest."""
    yield from pk.open_to(pk.gap + 0.010, seconds=0.4)
    yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
    yield from pk.wait_still([it], timeout=2.0)


def link_hulls(env) -> list:
    """The arm's links 5-7: the convex hull of each of their collision pieces (link5's three, link6's, link7's) in
    its joint's frame (``Franka.frames``), read once from the measured state: [(frame index, the facets' unit
    normals, their offsets, the hull's vertices)]."""
    hs = getattr(env, "_c01_link_hulls", None)
    if hs is not None:
        return hs
    F, hs = franka(env).frames(arm_q(env)), []
    for i, name in ((4, "link5"), (5, "link6"), (6, "link7")):
        T = F[i]
        for g in env.robot.arm_ent.get_link(name).geoms:
            V = np1(g.init_verts).reshape(-1, 3)
            if len(V) < 4:
                continue
            W = V @ quat_to_mat(np1(g.get_quat())[:4]).T + np1(g.get_pos())[:3]
            L = (W - T[:3, 3]) @ T[:3, :3]
            h = ConvexHull(L)
            E = np.asarray(h.equations, float)
            E = E / np.linalg.norm(E[:, :3], axis=1, keepdims=True)
            hs.append((i, E[:, :3].copy(), E[:, 3].copy(), L[h.vertices].copy()))
    env._c01_link_hulls = hs
    return hs


def links_near(env, kin: Franka, qs, it) -> tuple:
    """How near the arm's links 5-7 (``link_hulls``) come at the joints ``qs`` to the parts on the table but ``it``
    (their surface points, 1.5 mm apart), to the bins (theirs, 2 mm) and to the table: (m, the step, the link, what),
    the least.  For a point, each hull's facet plane it lies farthest outside: never farther than the hull itself
    (a point further than 50 mm out of a hull's bounds is left out)."""
    hs, tz = link_hulls(env), table_z(env)
    tg = [(o.label, env.item_surface(o)) for o in env.active() if o is not it and not env.parked(o)]
    tg = [(lab, pts, pts.min(0), pts.max(0)) for lab, pts in tg + [(b.label, env.bin_surface(b)) for b in env.bins]]
    best = (math.inf, -1, "", "")
    for j, q in enumerate(qs):
        F = kin.frames(q)
        for i, n, b, Vh in hs:
            T = F[i]
            W = Vh @ T[:3, :3].T + T[:3, 3]
            lo, hi = W.min(0), W.max(0)
            if float(lo[2]) - tz < best[0]:
                best = (float(lo[2]) - tz, j, f"link{i + 1}", "the table")
            lo, hi = lo - 0.05, hi + 0.05
            for lab, pts, plo, phi in tg:
                if bool(np.any(plo > hi)) or bool(np.any(phi < lo)):
                    continue
                near = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
                if len(near):
                    d = float((((near - T[:3, 3]) @ T[:3, :3]) @ n.T + b).max(1).min())
                    if d < best[0]:
                        best = (d, j, f"link{i + 1}", lab)
    return best


def insert_clear(env, pk: Picker, it, k: int, R_t, *, above, low, turn_max: float) -> tuple:
    """How near the arm's links 5-7 come (``links_near``) along ``insert_screw``'s moves for the held screw.
    The screw ``it`` turned R_t over hole k: the travel over the hole, the way down to ``above`` and on to ``low``
    (onto the nut), the held turn of ``turn_max``, held CTRL_SETTLE steps; on the arm controller's own IK from the
    measured joints (``insert_ik``), the hand targets from the screw's pose in the hand as measured
    (``hand_target_for``): (m, the link, what, the move).  The screw's tilt in the pads, 9-11 deg as pinched, holds
    the wrist up (the hand pitched to set the screw upright); a hang that slipped toward the vertical lowers it onto
    the part beside the hole on the wrist's side: the screwdriver at hole 1, the wrench at hole 0.  The pinch's
    other sense moves joint 7 alone, and the turn about the hole's axis swings the wrist sideways past the part.  (A
    debug start, seed 0's layout, hole 1, the approach +y, on the controller's IK along the take as planned: as
    hung, links 6-7 23 mm from the screwdriver and 27 mm over the table, and with the tool 15 mm nearer 20.6 mm,
    22.4 mm as flown; hung 4 deg nearer the vertical, 9 mm and 15 mm, and turned -22 deg about the hole's axis 14
    mm; 8 deg nearer, link 6 into the tool and link 7 3 mm over the table)."""
    ad = np.asarray(env.holes[k].axis_d[0], float)
    fz = float(face_point(env, k)[2])
    g0, q0 = hand_target_for(pk, it, above + ad * 0.03, R_t)
    tp, te = travel_poses(pk, pk.p, pk.q, g0, q0, z_clear=max(float(pk.p[2]), fz + 0.06), j=j7(env))
    R0 = quat_to_mat(q0)
    g1, _ = hand_target_for(pk, it, above, R_t)
    g2, _ = hand_target_for(pk, it, low, R_t)
    sp = glide_poses(g0, R0, g1, R0, pk.dt, speed=0.03)
    dp = glide_poses(g1, R0, g2, R0, pk.dt, speed=INSERT_SPEED)
    hp = glide_poses(g2, R0, g2, axis_angle(ad, -turn_max) @ R0, pk.dt, t_min=max(0.3, turn_max / TAKE_RATE))
    poses = tp + sp + dp + hp
    ends = ([(i, "the travel over the hole, " + n) for i, n in te]
            + [(len(tp) + len(sp) + len(dp), "the way down onto the nut"), (len(poses), "the held turn")])
    ik = insert_ik(env)
    _, qs, _ = ik.run(pk, ik.start(), poses + poses[-1:] * CTRL_SETTLE)
    d, j, link, what = links_near(env, franka(env), qs, it)
    return d, link, what, next((name for e, name in ends if j < e), "the hold at the end")


def insert_screw(env, pk: Picker, plan: Plan, it, k: int) -> bool:
    """Take a screw to hang tip down from the pads (``take_screw``), turn it about hole k's axis into phase with the
    hole's thread start (``land_phase``, ``phase_turn``: at most YAW_TRIM_MAX, the arm's joints SENSE_MIN inside
    their limits), put its tip into hole k on the hole's axis and lower it until it bears on its nut or the finger
    frames are FINGER_OVER_FACE over the top face.  Bearing on the nut, it is turned clockwise there, held upright
    in the pads, until the thread start takes it (``take_thread``).  Then it is let go: on its thread, or else
    standing in the hole on its nut (``screw_down`` takes it from there either way).  Before it is carried over the
    hole, the arm's links 5-7 are foreseen along the moves left from the hold as measured (``insert_clear``): where
    they come nearer than LINK_CLEAR to a part, a bin or the table, the turn about the hole's axis is the nearest of
    LINK_TURNS that keeps them so and passes the reach and bin tests (out of phase, the thread start may then not be
    tried in the pads: ``screw_down`` takes the screw from its nut's mouth); with none, the screw is let go over the
    hole (``let_go_over``) and False returned."""
    if not (yield from take_screw(env, pk, plan, it, k)):
        return False
    ap, ad = env.holes[k].axis_p[0], env.holes[k].axis_d[0]
    f = face_point(env, k)
    fz = float(f[2])
    _, R = env.item_pose(it)
    R_t = rot_between(R[:, 2], ad) @ R
    above = f + ad * (TIP_ABOVE_FACE - SCREW_TIP)
    above = above + (ap - above) - ad * float((ap - above) @ ad)          # on the hole's axis
    low = above - ad * (NUT_BELOW_FACE + TIP_ABOVE_FACE + NUT_ENTRY)

    def over(R_s) -> list:                   # the bins the hand would be over, the screw lowered turned R_s
        g_, q_ = hand_target_for(pk, it, low, R_s)
        return hand_over_bins(env, pk, g_, quat_to_mat(q_))

    def held_max(R) -> float:                # the held turn from R that the arm makes, the hand off the bins
        t = TAKE_TURN
        while t > 2.0 * DEG and (not reachable(env, pk, it, above, axis_angle(ad, -t) @ R)
                                 or over(axis_angle(ad, -t) @ R)):
            t *= 0.5
        return t

    e0 = land_phase(env, k, R_t)
    d = max(-YAW_TRIM_MAX, min(YAW_TRIM_MAX, phase_turn(env, k, e0)))
    while abs(d) > 2.0 * DEG and (not reachable(env, pk, it, above, axis_angle(ad, d) @ R_t)
                                  or over(axis_angle(ad, d) @ R_t)):
        d *= 0.5
    d = d if abs(d) > 2.0 * DEG else 0.0
    R_up = R_t
    R_t = axis_angle(ad, d) @ R_up
    turn_max = held_max(R_t)
    near = insert_clear(env, pk, it, k, R_t, above=above, low=low, turn_max=turn_max)
    if near[0] < LINK_CLEAR:                 # the nearest other turn that keeps the arm's links LINK_CLEAR
        seen = [(d, near)]
        for d2 in sorted((t for t in LINK_TURNS if abs(t - d) > 2.0 * DEG), key=lambda t: abs(t - d)):
            R2 = axis_angle(ad, d2) @ R_up
            if not reachable(env, pk, it, above, R2) or over(R2):
                continue
            t2 = held_max(R2)
            seen.append((d2, insert_clear(env, pk, it, k, R2, above=above, low=low, turn_max=t2)))
            if seen[-1][1][0] >= LINK_CLEAR:
                d, R_t, turn_max, near = d2, R2, t2, seen[-1][1]
                break
        _log(env, f"screw {it.label} over hole {k}: the arm's links 5-7 foreseen nearer than "
                  f"{LINK_CLEAR * 1e3:.0f} mm, turned " + "; ".join(
                      f"{math.degrees(t):+.0f} deg: {c[1]} {c[0] * 1e3:.1f} mm from {c[2]} ({c[3]})" for t, c in seen)
                  + ("" if near[0] >= LINK_CLEAR else "; none keeps them clear: let go over the hole"))
        if near[0] < LINK_CLEAR:
            yield from let_go_over(pk, it)
            return False
    hit = over(R_t)
    _log(env, f"screw {it.label} over hole {k}: landing phase {e0 * 1e3:+.2f} mm, turned {math.degrees(d):+.0f} deg "
              f"about the axis: {land_phase(env, k, R_t) * 1e3:+.2f} mm (the held turn up to "
              f"{math.degrees(turn_max):.0f} deg; the arm's links 5-7 foreseen {near[0] * 1e3:.1f} mm clear at the "
              f"least, {near[1]} from {near[2]} in {near[3]})"
              + (f"; lowered, the hand would be over {hit}" if hit else ""))
    g, q = hand_target_for(pk, it, above + ad * 0.03, R_t)
    yield from pk.travel(g, q, pk.gap, z_clear=max(float(pk.p[2]), fz + 0.06))
    depth = lambda: fz - float((screw_pose(env, it)[0]  # noqa: E731
                                + screw_pose(env, it)[1] @ np.array([0.0, 0.0, SCREW_TIP]))[2])
    r = "end"
    for attempt in range(SCREW_TRIES):
        ok = yield from servo_part(pk, it, above, R_t, 0.0001, 0.3 * DEG, timeout=3.0)
        off, tilt = screw_in_hole(env, it, k)
        _log(env, f"screw {it.label} over hole {k}: {ok}, axis {off * 1e3:.3f} mm off, tilt "
                  f"{math.degrees(tilt):.2f}")
        r = yield from lower_part(pk, it, above - ad * (NUT_BELOW_FACE + TIP_ABOVE_FACE + NUT_ENTRY), R_t,
                                  NUT_BELOW_FACE + TIP_ABOVE_FACE + NUT_ENTRY, INSERT_SPEED, INSERT_JAM_N,
                                  lambda: finger_low(env) < fz + FINGER_OVER_FACE)
        off, tilt = screw_in_hole(env, it, k)
        short = r == "jam" and depth() < NUT_BELOW_FACE
        cts = robot_contacts(env) if short else []
        _log(env, f"screw {it.label} lowered: {r}, the tip {depth() * 1e3:.2f} mm in, axis {off * 1e3:.3f} mm off, "
                  f"fingers {(finger_low(env) - fz) * 1e3:.2f} mm over the face"
                  + (f"; contacts {cts}" if short else ""))
        if not short or attempt == SCREW_TRIES - 1 or any("bin" in n for n, _ in cts):
            break           # on its nut (or the pads let it go, or the frames are over the face), the last try, or
                            # the hand on a bin (the next try meets it again: a debug start, 8.5 mm in three times)
        # stopped short of its nut, on the face or in the hole (8.5-9.2 mm in: seed 100 and a debug start, the
        # axis 0.02-0.06 mm off; let go there, it fell onto the nut's mouth leaning 2.3-3.1 deg): up out of the
        # hole's first 4 mm and again from over the hole
        yield from pk.glide(pk.p + UP * 0.004, pk.q, pk.gap, speed=0.01)
    if r == "jam" and depth() > NUT_BELOW_FACE and on_thread(env, it) is None:      # on the nut's mouth
        e = land_phase(env, k, screw_pose(env, it)[1])
        off, tilt = screw_in_hole(env, it, k)
        if TAKE_BAND[0] <= e <= TAKE_BAND[1]:
            took, bore = yield from take_thread(env, pk, it, k, turn_max)
            how = (f"taken by the thread start, held, after a turn of {math.degrees(took):.1f} deg"
                   if took is not None else
                   f"not taken by the thread start in a held turn of {math.degrees(turn_max):.0f} deg"
                   + ("" if bore is None
                      else f" (stopped short, the wrist at {bore:.1f} N: the screw no longer turned)"))
        else:                                 # out of the capture's reach: the turn would only press the screw on
            how = (f"not turned on the nut's mouth, its phase out of the thread start's reach (TAKE_BAND "
                   f"{TAKE_BAND[0] * 1e3:+.2f}..{TAKE_BAND[1] * 1e3:+.2f} mm)")
        _log(env, f"screw {it.label}: {how} (on the nut's mouth: phase {e * 1e3:+.2f} mm at its twist, axis "
                  f"{off * 1e3:.3f} mm off, tilt {math.degrees(tilt):.2f} deg)")
    yield from pk.open_to(pk.gap + 0.008, seconds=0.4)
    yield from pk.hold(0.3)
    yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.04)
    yield from pk.wait_still([it], timeout=1.5)
    off, tilt = screw_in_hole(env, it, k)
    _log(env, f"screw {it.label} let go in hole {k}: axis {off * 1e3:.3f} mm off, tilt {math.degrees(tilt):.2f} "
              f"deg, the tip {depth() * 1e3:.2f} mm in, on the thread {on_thread(env, it) == k}")
    return on_thread(env, it) == k or (off < IN_HOLE_OFF and tilt < IN_HOLE_TILT and depth() > 0.005)


def take_thread(env, pk: Picker, it, k: int, turn_max: float):
    """With the screw held upright in the pads on its nut's mouth, turn the hand clockwise about hole k's axis (the
    engaging way) at TAKE_RATE, at most ``turn_max``, until the hole's thread start takes the screw (its capture:
    coaxial, sitting on the nut, in phase and turning the engaging way).  The turn stops, the hand held where it is
    measured, once the wrist bears TAKE_N: the screw has stopped turning with the hand.  (Not taken in a turn of
    20 deg, its thread out of phase, the head turned in the pads onto a finger's frame: 22-26 N at the turn's end on
    debug starts g53 and g56, 24-30 N on seeds 0 and 3, and 30.2 N on seed 100, md5 cfc62c5e, where the guard
    stopped the phase.)  Returns (the turn it took, rad, or None; the wrist's force where it stopped, N, or None)."""
    ad = np.asarray(env.holes[k].axis_d[0], float)
    q0, p0 = pk.q.copy(), pk.p.copy()
    step = TAKE_RATE * pk.dt
    n = max(1, int(math.ceil(turn_max / step)))

    def bearing() -> float | None:            # the wrist's force, past TAKE_N: the hand then held where it is
        f = float(np.linalg.norm(pk.pilot.hand_force()))
        if f <= TAKE_N:
            return None
        pk.p, pk.q = pk.pilot.grasp_now() - pk.pilot.bias, pk.pilot._wrist()[1]
        return f

    for j in range(1, n + 1):
        if on_thread(env, it) == k:
            return (j - 1) * step, None
        f = bearing()
        if f is not None:
            return None, f
        pk.q = mat_to_quat(axis_angle(ad, -step * j) @ quat_to_mat(q0))
        yield pk.pilot.action(p0, pk.q, pk.gap)
    for _ in range(int(0.5 / pk.dt)):          # the arm's lag: the hand still turning
        if on_thread(env, it) == k:
            return turn_max, None
        f = bearing()
        if f is not None:
            return None, f
        yield pk.pilot.action(p0, pk.q, pk.gap)
    return (turn_max if on_thread(env, it) == k else None), None


def pad_thickness(env, pilot: Pilot) -> float:
    """The pads' thickness along the closing axis, from the collision vertices (as the threads tasks measure it)."""
    _, q = pilot._wrist()
    c = quat_to_mat(q) @ pilot.closing_w
    hand = env.robot.hand_ent
    pads = [np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in hand.get_link(n).geoms])
            for n in env.robot.gripper.tactile_links]
    return float(min(np.ptp(v @ c) for v in pads))


def rigid_forces(env) -> dict:
    """The net contact force on each of the hand's links but the pads (N, by the link's name): its finger frames,
    its fingers and its body."""
    hand = env.robot.hand_ent
    f = np1(hand.get_links_net_contact_force()).reshape(-1, 3)
    pads = set(env.robot.gripper.tactile_links)
    return {link.name: float(np.linalg.norm(f[i])) for i, link in enumerate(hand.links) if link.name not in pads}


class HoleView:
    """The task as the threads family's ``Screwing`` reads a thread task, for hole ``k``: ``start`` the hole's
    thread start (``HoleThread``, read after every step), ``seated`` and ``preload`` the hole's; the rest the
    task's."""

    FLATS = 0                        # the head is round: the pads may take it at any turn

    def __init__(self, env, k: int, pilot: Pilot):
        self.__dict__.update(_env=env, k=k, start=env.holes[k], geo=env.geo, pad_t=pad_thickness(env, pilot))

    def __getattr__(self, name):
        return getattr(self.__dict__["_env"], name)

    def seated(self) -> np.ndarray:
        return np.array([self._env.seated(self.k)])

    def preload(self) -> np.ndarray:
        h = self._env.threads[self.k]
        mem = np.asarray(getattr(h, "F_mem", 0.0), float).reshape(-1)[:1]
        load = np.asarray(getattr(h, "axial_load", 0.0), float).reshape(-1)[:1]
        return np.maximum(mem, load if self._env.seated(self.k) else 0.0)


class ScrewAbort(Exception):
    """The hand screw-down's watchdog fired (``HandScrewing.step``)."""


class HandScrewing(TH.Screwing):
    """``Screwing`` with the hand kept level (the family's tilt follows a part that pivots in the pinch: a free screw
    leaning up to 2 deg in the hole's clearance was followed to the tilt's 3 deg limit, and it stayed leaning; tilted
    so, the finger frames' corners stand 1 mm lower and they met the top half at the seat with 8 N), the hand turned
    back on a free screw with joint 7 kept above -J7_TURN_LOW, a watchdog (the wrist over WATCH_N for WATCH_STEPS
    steps, or over WATCH_CATCH_N in one step while the screw is off its thread; the grasp point WATCH_OFF off the
    hole's axis, the hand's target WATCH_CMD_OFF off it, joint 7 past WATCH_J7, or one of the hand's links but the
    pads pressed over WATCH_RIGID_N, or those over WATCH_RIGID_SUM together, ``rigid_forces``: the screw-down stops,
    ``ScrewAbort``), the admittance's sideways offset taken into the trim while a free screw is in the pinch
    (``track``), and a short release: the arm unloaded along the axis, off the head, up 5 mm, open, up to 50 mm, the
    trim held (``release``; the next phase moves on), a free screw stalled up to TURN_ON_UNDER under the thread
    start's capture turned on into it (``rewind_goal``), and the yaw command going back PULL_BACK_MAX at most from
    its furthest in a stroke on a free screw (``psi``), the trim's height held through a regrasp begun with the
    hand REGRASP_LAG over its target (``regrasp``), and a free screw gripped again before a stroke where the pads
    overlap its head less than PADS_ON_HEAD (``regrip``).  (Only this task's expert uses it.)"""

    stroking = False

    def __init__(self, env, pilot: Pilot, done):
        super().__init__(env, pilot, done)
        self.hard = 0
        self.releasing = self.holding = False

    @property
    def psi(self) -> float:
        """The hand's yaw command (rad)."""
        return self._psi

    @psi.setter
    def psi(self, v: float) -> None:
        """In a stroke on a free screw the command goes back (up) PULL_BACK_MAX at most from the furthest it turned
        on in the stroke (``psi_far``): the family's hold sets it back onto the measured screw in one step, and its
        lead bound (the command at most LAG_MAX ahead of the screw) then follows the screw back as the hand drags
        it, the hand and the screw running back together (seed 100, md5 e5a3230e, hole 0: turned on 41 deg, then
        66 deg back in 2.2 s, the screw not coaxial, near the thread start; on the threads family's bulb, 164 deg
        back at 76 deg/s and the bulb flung, 197 N; bounded at 30 deg it engaged, 14.6 N)."""
        if self.stroking and not self.H.engaged and v > self.psi_far + PULL_BACK_MAX:
            self.pulled += 1                   # (counted for the stroke's log)
            self.pull_max = max(self.pull_max, v - self.psi_far)
            v = self.psi_far + PULL_BACK_MAX
        if self.stroking:
            self.psi_far = min(self.psi_far, v)
        self._psi = v

    def stroke(self):
        """The family's stroke, its yaw command going back PULL_BACK_MAX at most from its furthest while the screw is
        free (logged where it bound the command); on a free screw the hand grips it again first where the pads
        overlap its head too little (``regrip``)."""
        if not self.H.engaged:
            yield from self.regrip()
        self.stroking, self.pulled, self.pull_max, self.psi_far = True, 0, 0.0, self.psi
        try:
            return (yield from super().stroke())
        finally:
            self.stroking = False
            if self.pulled:
                _log(self.env, f"hand screw-down, hole {self.env.k}: the stroke's yaw command held "
                               f"{math.degrees(PULL_BACK_MAX):.0f} deg back from its furthest on the free screw, "
                               f"{self.pulled} steps (asked up to {math.degrees(self.pull_max):.0f} deg back)")

    def step(self, gap: float | None = None):
        yield from super().step(gap)
        f = float(np.linalg.norm(self.pilot.hand_force()))
        self.hard = self.hard + 1 if f > WATCH_N else 0
        off = float(np.linalg.norm(self.H.grasp()[:2] - self.thread))
        cmd = np.asarray(self.pilot.last_p, float) + self.pilot.bias
        off_cmd = float(np.linalg.norm(cmd[:2] - self.thread))
        j = abs(self.H.j7())
        catch = not bool(self.H.engaged)
        if (self.hard >= WATCH_STEPS or (catch and f > WATCH_CATCH_N) or off > WATCH_OFF or off_cmd > WATCH_CMD_OFF
                or j > WATCH_J7):
            raise ScrewAbort(f"|F| {f:.1f} N ({self.hard} steps{', off its thread' if catch else ''}), the grasp "
                             f"point {off * 1e3:.1f} mm off the axis, the target {off_cmd * 1e3:.1f} mm, joint 7 "
                             f"{math.degrees(j):.0f} deg")
        rig = rigid_forces(self.env)
        top = max(rig, key=rig.get)
        if rig[top] > WATCH_RIGID_N or sum(rig.values()) > WATCH_RIGID_SUM:
            raise ScrewAbort(f"the hand's {top} pressed {rig[top]:.1f} N, its links but the pads "
                             f"{sum(rig.values()):.1f} N together (|F| {f:.1f} N)")

    def head_cover(self) -> tuple[float, float]:
        """The pads' overlap with the free screw's head along its axis, and the lowest of the hand's other links
        (the finger frames' ends) over its underside (m; their collision vertices on the screw's measured
        pose)."""
        hand = self.env.robot.hand_ent
        R = quat_to_mat(np.asarray(self.H.st("part_quat"), float))
        p, a = np.asarray(self.H.st("part_pos"), float), R[:, 2]
        pads = set(self.env.robot.gripper.tactile_links)
        low = {}
        for link in hand.links:
            if link.n_geoms:
                h = float(((np1(link.get_verts()).reshape(-1, 3) - p) @ a).min())
                key = "pads" if link.name in pads else "rigid"
                low[key] = min(low.get(key, math.inf), h)
        return SCREW_HEAD_TOP - low["pads"], low["rigid"] - SCREW_UNDER

    def regrip(self):
        """A free screw whose head the pads overlap less than PADS_ON_HEAD: the family's regrasp at the yaw the
        hand has (open, along the axis, close and squeeze), to where the finger frames' ends stand
        TIPS_OVER_UNDER over the head's underside."""
        cover, tips = self.head_cover()
        if cover >= PADS_ON_HEAD:
            return
        _log(self.env, f"hand screw-down, hole {self.env.k}: the pads over {cover * 1e3:.2f} mm of the free "
                       f"screw's head, the finger frames' ends {tips * 1e3:.2f} mm over its underside: gripped "
                       f"again")
        part_z = float(np.asarray(self.H.st("part_pos"), float)[2])
        self.grip_z = float(self.H.grasp()[2]) - part_z - (tips - TIPS_OVER_UNDER)
        yield from self.regrasp(self.psi, TH.SQUEEZE_N)
        cover, tips = self.head_cover()
        _log(self.env, f"hand screw-down, hole {self.env.k}: gripped again, the pads over {cover * 1e3:.2f} mm "
                       f"of the head, the frames' ends {tips * 1e3:.2f} mm over its underside (the pads "
                       f"{np.round(self.pilot.pad_forces(), 1).tolist()} N)")

    def turn_to(self, goal: float, gap: float | None = None, low: float = TH.J7_SAFE, rate: float = TH.SWING_RATE):
        yield from super().turn_to(goal, gap, min(low, J7_TURN_LOW), rate)

    def rewind_goal(self, psi0: float, stalled: bool) -> float:
        """The family's, with a free screw whose stroke stalled up to TURN_ON_UNDER under the thread start's capture
        window turned on, lifted, to where it is E_AHEAD over the helix, as the family turns on one stalled within
        NEAR of a lead under it (0.24 mm on this kit's 2.4 mm lead).  (Seeds 100 and 105, md5 e5a3230e, the screw let
        go off its thread in hole 0 and screwed down from above: every stroke stalled 0.19-0.29 mm under the window,
        the helix offset -0.64 to -0.74 mm, just past NEAR's band; turned back BACKOFF, the next stroke stalled at
        the same place, four times a screw-down, while the trim wound up 3.3 mm sideways and the grasp point ran
        WATCH_OFF off the axis: seed 105's three screw-downs never took the thread, and seed 100's first did not.)"""
        if stalled:
            L, e = self.env.start.L, self.helix_offset()
            on = (TH.E_AHEAD - e) / L
            if -TH.RISE_TOL - TURN_ON_UNDER <= e < -TH.RISE_TOL and self.H.j7() + on < TH.J7_REACH:
                _log(self.env, f"hand screw-down, hole {self.env.k}: the stalled stroke's screw {e * 1e3:+.2f} mm "
                               f"off the helix, under the thread start's capture window: turned on "
                               f"{math.degrees(on):.1f} deg into it")
                return self.psi - on
        return super().rewind_goal(psi0, stalled)

    def track(self) -> None:
        """The family's ``track``, the hand kept level.  While a free screw is in the pinch (not aligning) the
        admittance's sideways offset is first moved into the trim, and into the trim's value at the last light
        contact (a hard contact's bleed then leaves it, as it leaves the admittance): the command is unchanged, and
        the trim, on the screw's axis error then (``axis_error``), is the one sideways integrator.  As two, the
        admittance giving way to the pads' force and the trim holding the screw on the axis wound up against each
        other, the hand staying put: the watchdog's target (the admittance's, not the trim's) ran off, and a fold
        turned the wound-up offset with the hand (seeds 2, 100 and 102, md5 c4b33bb1: five screw-downs stopped with
        the target 4.0 mm off the hole's axis, WATCH_CMD_OFF, the grasp point 0.5-2.9 mm off it; debug start g68b,
        md5 9ec9095a: the admittance -2.7 mm and the trim +2.8 mm in 4 s).  Through the release's hold and ease the
        whole trim is held (``holding``: on a seated screw its sideways part only wound up, 0.9 mm in 0.6 s on debug
        start g62, hole 0, md5 e0a512e1, the head pushed 3.4 N the other way and the top half tilted 0.38 deg), along
        the axis to the release's end (``releasing``)."""
        pil = self.pilot
        if not self.H.engaged and not getattr(self, "aligning", False) and min(pil.pad_forces()) > 0.5:
            side = pil.bias.copy()
            side[2] = 0.0
            pil.trim = pil.trim + side
            self.trim_ok = self.trim_ok + side
            pil.bias = pil.bias - side
        trim = pil.trim.copy()
        super().track()
        self.lean = self.roll = 0.0
        if getattr(self, "holding", False):
            pil.trim = trim
        elif getattr(self, "releasing", False) or getattr(self, "regrasping", False):
            pil.trim[2] = trim[2]

    def regrasp(self, psi0: float, squeeze: float):
        """The family's, the trim's height held to its end (``track``: ``regrasping``, as through the release) where
        the hand stands REGRASP_LAG or more over its target along the axis as it begins: with the pads open the
        family's ``track`` takes that lag into the trim, KI a step, and the hand comes down that far, near the seat
        onto the top half.  (Seed 104, md5 e5a3230e, hole 1: the hand came down 1.13 mm in 0.35 s as the pads let
        go, its finger frames from 1.15 mm over the top face onto it, and they pressed on it at up to 11 N through
        the regrasp's turn back, 3 s, as hole 0's seated screw's preload jumped three times, to 98, 106, 131 N.)"""
        lag = float(self.lag()[2])
        if lag < REGRASP_LAG:
            return (yield from super().regrasp(psi0, squeeze))
        _log(self.env, f"hand screw-down, hole {self.env.k}: the regrasp holds the trim's height, the hand "
                       f"{lag * 1e3:.2f} mm over its target along the axis")
        self.regrasping = True
        try:
            return (yield from super().regrasp(psi0, squeeze))
        finally:
            self.regrasping = False

    def release(self):
        """Hold the squeeze, the target servoed along the axis on the wrist's vertical force (GIVE_HOLD a step, at
        most RELEASE_LIFT_MAX from where it was) until that is within FZ_HOLD of 0 for 3 steps (TH.T_HOLD at least,
        T_HOLD_MAX at most): the arm then neither presses on the seated screw nor pulls it; open the pads EASE per
        side (T_EASE) until both are off the head (under PADS_OFF_N, waited for T_EASE_WAIT at most); rise RISE_CLEAR
        (T_CLEAR), the pads beside the head; open them OPEN per side (T_OPEN) and rise the rest of 50 mm (1 s).  The
        whole trim is held through the hold and the ease, along the axis to the end (``track``).  (Debug start g62,
        hole 1, md5 c4b33bb1: as the pads let go the family's ``track`` took the hand's lag along the axis, 1.0 mm at
        the seat, into the trim, KI a step:
        the hand came down 1.1 mm in 0.35 s, the finger frames' ends from 1.15 to 0.06 mm over the top face (they
        stand TIPS_OVER_UNDER, 1.0 mm, over it at the seat; hole 0: onto it, 1.6 N).  On seed 101 (md5 cfc62c5e and
        c4b33bb1) a finger frame met the top half 0.25 s after the pads let go, 1.4-12 N for 0.3 s, and turned it
        0.62 deg: wedged between the bottom half and hole 0's head it stayed so, the head bearing 215 N, then 45-53
        N.  Brought up by that lag instead (md5 470eb697) the hand did not come down, but it pulled the seated screw
        up 9 N through the hold.  Servoed on the wrist's force with the trim held (md5 9ec9095a) the hold took 0.45 s
        on both holes, the force +0.65 to +0.06 N (hole 1) and +1.7 to -0.1 N (hole 0); as the pads let go the hand
        came down 0.48 and 0.40 mm, the frames' ends 0.86 and 0.90 mm over the face, and the top half tilted 0.15 deg
        at most.)"""
        pil, dt = self.pilot, self.dt
        self.releasing = self.holding = True
        self.fold()
        z0, calm = self.z, 0
        self.hold_fz = []
        for k in range(max(1, int(T_HOLD_MAX / dt))):
            fz = float(pil.hand_force() @ UP)
            self.hold_fz.append(round(fz, 2))
            calm = calm + 1 if abs(fz) <= FZ_HOLD else 0
            if k >= int(TH.T_HOLD / dt) and calm >= 3:
                break
            self.z = z0 + max(-RELEASE_LIFT_MAX, min(RELEASE_LIFT_MAX, self.z - z0 + GIVE_HOLD * fz))
            yield from self.step()
        self.hold_dz = self.z - z0
        held = pil.gap_now()
        g_ease = min(held + 2 * EASE, pil.max_gap)
        n = max(1, int(T_EASE / dt))
        for k in range(n):
            yield from self.step(held + (g_ease - held) * smooth((k + 1) / n))
        for _ in range(int(T_EASE_WAIT / dt)):
            if max(pil.pad_forces()) <= PADS_OFF_N:
                break
            yield from self.step(g_ease)
        self.holding = False
        self.fold()
        z0, n = self.z, max(1, int(T_CLEAR / dt))
        for k in range(n):
            self.z = z0 + RISE_CLEAR * smooth((k + 1) / n)
            yield from self.step(g_ease)
        g_open = min(held + 2 * TH.OPEN, pil.max_gap)
        n = max(1, int(TH.T_OPEN / dt))
        for k in range(n):
            yield from self.step(g_ease + (g_open - g_ease) * smooth((k + 1) / n))
        z0, n = self.z, max(1, int(1.0 / dt))
        for k in range(n):
            self.z = z0 + (0.05 - RISE_CLEAR) * smooth((k + 1) / n)
            yield from self.step(g_open)
        self.releasing = False
        self.g_open = g_open


def head_from_above(env, pk: Picker, it, j7_goal: float = -125.0 * DEG, axis=None, longer: bool = False) -> Pinch:
    """A pinch from above on the head of a screw standing on its tip, the hand level (the approach straight down),
    the fingertips TIPS_OVER_UNDER over the head's underside.  A screw leaning more than LEAN_PINCH (in its hole's
    clearance, on the nut's mouth) is pinched across its lean: the pads' upright faces then stand it up in the one
    plane it leans in, and with ``axis`` (a point and the direction of the hole's axis) the pinch is centred on that
    axis, so the pads close the head onto it.  Of the closing axes the lean allows (or any, upright, the hand turned
    PINCH_TURN_MAX at most the shorter way round, or with ``longer`` PINCH_TURN_LONG either way, ``pinch_turn``) the
    one that starts joint 7 nearest ``j7_goal`` (the strokes turn it up) within J7_PINCH, else up to J7_SAFE.
    Joint 7 goes with the hand's turn about the vertical, which ``screw_down`` makes in place (``turn_level``) before
    the travel down.  (Seed 4, md5 cfc62c5e and c4b33bb1, and seed 3, md5
    cfc62c5e: after the let-go in hole 1 and the turn back to pointing down joint 7 stood near 130 deg; the plan,
    which counted the turn the long way, asked for some 255 deg to start joint 7 at -125 deg, the travel turned the
    hand through its home orientation the other way, joint 7 ran into its limit, 165-166 deg, the grasp point 27 mm
    off, and the phase stopped.)"""
    p, R = screw_pose(env, it)
    tip_pt = p + R @ np.array([0.0, 0.0, SCREW_UNDER + TIPS_OVER_UNDER])
    if axis is not None:
        ap, ad = (np.asarray(v, float) for v in axis)
        tip_pt = ap + ad * float((tip_pt - ap) @ ad / ad[2]) if abs(ad[2]) > 0.5 else tip_pt
    g = tip_pt + UP * pk.grip.tip
    psi_now, j_now = math.atan2(*(pk.closing()[[1, 0]])), j7(env)

    turn_max = PINCH_TURN_LONG if longer else PINCH_TURN_MAX

    def j7_at(psi: float) -> float:            # joint 7 rises as the hand turns clockwise (psi falls)
        return j_now - pinch_turn(env, pk, psi, longer)

    lean = R[:2, 2]
    if float(np.linalg.norm(lean)) > math.sin(LEAN_PINCH):
        base = math.atan2(lean[1], lean[0])
        cands = [base, base + math.pi]
        cands = [s for s in cands if abs(pinch_turn(env, pk, s, longer)) <= turn_max] or cands
    else:
        cands = [psi_now + max(-turn_max, min(turn_max, j_now - j7_goal))]
    ok = ([s for s in cands if J7_PINCH[0] <= j7_at(s) <= J7_PINCH[1]]
          or [s for s in cands if J7_PINCH[0] <= j7_at(s) <= TH.J7_SAFE] or cands)
    psi = min(ok, key=lambda s: abs(j7_at(s) - j7_goal))
    c = np.array([math.cos(psi), math.sin(psi), 0.0])
    return Pinch(p=g, a=DOWN.copy(), c=c, gap=HEAD_D + 2 * 0.003, width=HEAD_D, cover=0.7, station=tip_pt,
                 depth=SCREW_HEAD_TOP - SCREW_UNDER - TIPS_OVER_UNDER)


def pinch_turn(env, pk: Picker, psi: float, longer: bool = True) -> float:
    """The hand's turn about the vertical (rad, anticlockwise seen from above) from its closing axis now onto the
    yaw ``psi``: the shorter way round, or with ``longer`` the longer where only that leaves joint 7 (which falls as
    the hand turns anticlockwise) inside J7_PINCH; made in place (``turn_level``) it meets no other limit on the
    way.  (A travel turns the hand the shorter way round: ``take_screw``'s pinch from above has ``longer`` off.)"""
    psi_now, j_now = math.atan2(*(pk.closing()[[1, 0]])), j7(env)
    d = wrap(psi - psi_now)
    for t in ((d, d - math.copysign(2.0 * math.pi, d)) if longer else ()):
        if J7_PINCH[0] <= j_now - t <= J7_PINCH[1]:
            return t
    return d


def turn_level(env, pk: Picker, c, label: str):
    """Turn the hand, pointing down, in place about the vertical until its closing axis is ``c`` (horizontal), the
    way ``head_from_above`` plans joint 7 (``pinch_turn``), in glides of PINCH_TURN_STEP at most: the travel to the
    pinch then has no turn through the home orientation to make (``Picker.travel``'s VIA_HOME), whose shorter way
    round need not be the planned way.  (Seed 4, md5 c4b33bb1, and a debug start of it on md5 58ee3110: joint 7 at
    135 deg after the turn back, half a turn from its home (-45 deg); the travel turned the hand toward home
    clockwise, the shorter way by 0.2 deg, joint 7 ran into its limit, 166 deg, the grasp point 27-30 mm off, and the
    phase stopped.)"""
    d = pinch_turn(env, pk, math.atan2(float(c[1]), float(c[0])))
    n = int(math.ceil(abs(d) / PINCH_TURN_STEP - 1e-9))
    if n == 0:
        return
    R0, j_0 = quat_to_mat(pk.q), j7(env)
    for i in range(1, n + 1):
        yield from slow_turn(pk, rz(d * i / n) @ R0)
    _log(env, f"screw {label}: the hand turned {math.degrees(d):+.0f} deg about the vertical in place for the pinch "
              f"from above, joint 7 {math.degrees(j_0):.0f} -> {math.degrees(j7(env)):.0f} deg")


def pinch_exact(pk: Picker, it, pin: Pinch, squeeze: float, held=None):
    """``Picker.pinch`` with the closing axis as planned (not turned half a turn toward the home orientation): over
    the pre-grasp point, down the approach (guarded), close to a squeeze; returns whether the part is held
    (``held(it)``, by default ``Picker.holds``)."""
    pk.pilot.bias[:] = 0.0
    q = pk.pilot.quat_for(pin.a, pin.c)
    pre = pin.p - pin.pre * pin.a
    if (yield from pk.travel(pre, q, pin.gap, guard=3.0)):        # met something on the way down to the pre-grasp
        yield from pk.back_off(pin)
        return False
    hit = yield from pk.guarded(pin.p, pin.gap, guard=3.0)
    if hit:
        yield from pk.back_off(pin)
        return False
    yield from pk.pilot.reach(pin.p, q, pin.gap, tol=0.0008, rot_tol=0.7 * DEG, timeout=1.5)
    pk.p, pk.q = pin.p.copy(), q
    yield from pk.pilot.close(pk.p, q, pin.gap, squeeze=squeeze)
    pk.gap = pk.pilot.grip_gap
    if (held or pk.holds)(it):
        return True
    yield from pk.back_off(pin)
    return False


def top_offset(env) -> tuple[float, float]:
    """The top half off its assembled pose on the fixed bottom half: (m, rad; either way round, as ``top_on_bottom``
    reads it)."""
    pb, Rb = env.fixed_half_pose()
    pt, Rt = env.part_pose(env.top.part)
    rel = Rb.T @ Rt
    flip = np.diag([-1.0, -1.0, 1.0]) @ rel
    rot = min(math.acos(max(-1.0, min(1.0, (float(np.trace(m)) - 1.0) / 2.0))) for m in (rel, flip))
    return float(np.linalg.norm(Rb.T @ (pt - pb))), rot


def screw_down(env, pk: Picker, plan: Plan, it, k: int) -> bool:
    """Pinch the screw standing in hole k on its head from above and screw it down to its seat (``HandScrewing``),
    then let go and rise."""
    env.holes[k].watched = it
    p, _ = screw_pose(env, it)
    if float((quat_to_mat(pk.q) @ pk.pilot.approach_w) @ DOWN) < math.cos(UPRIGHT_FIRST):   # from the let-go
        top = max(float(pk.p[2]), float(p[2]) + 0.08, table_z(env) + TURN_BACK_Z)
        if top > float(pk.p[2]) + 0.002:
            yield from pk.glide(np.array([pk.p[0], pk.p[1], top]), pk.q, pk.gap)
        yield from pitch_back(pk)              # (``C01Picker.travel``), the closing axis then the one it leaves
    q_down = pk.pilot.quat_for(DOWN, pk.closing() - UP * float(pk.closing() @ UP))
    yield from pk.travel(np.array([p[0], p[1], p[2] + 0.08]), q_down, pk.gap, z_clear=float(pk.p[2]))
    pin = head_from_above(env, pk, it, axis=(env.holes[k].axis_p[0], env.holes[k].axis_d[0]), longer=True)
    yield from turn_level(env, pk, pin.c, it.label)
    held = yield from pinch_exact(pk, it, pin, TH.SQUEEZE_N, held=lambda o: holds_screw(env, pk, o))
    dp, rot = top_offset(env)
    _log(env, f"screw {it.label}: pinched from above {held}, joint 7 {math.degrees(j7(env)):.0f} deg (the top half "
              f"{dp * 1e3:.2f} mm and {math.degrees(rot):.2f} deg off its seat)")
    if not held:
        return False
    view = HoleView(env, k, pk.pilot)
    S = HandScrewing(view, pk.pilot, lambda H: H.seated)
    try:
        yield from S.run()
    except ScrewAbort as e:            # open where the hand is (its trim kept), rise 50 mm, then the trim off
        _log(env, f"screw {it.label}: the screw-down stopped: {e}")
        pk.p = np.asarray(pk.pilot.last_p, float) + pk.pilot.bias
        pk.q, pk.gap = np.asarray(pk.pilot.last_q, float).copy(), pk.pilot.gap_now()
        pk.pilot.bias[:] = 0.0
        yield from pk.open_to(pk.gap + 0.008, seconds=0.4)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.04)
        pk.pilot.trim[:] = 0.0
        yield from pk.hold(0.5)
        return False
    pk.pilot.trim[:] = 0.0
    pk.pilot.bias[:] = 0.0
    pk.p, pk.q, pk.gap = np.asarray(pk.pilot.last_p, float).copy(), np.asarray(pk.pilot.last_q, float).copy(), \
        getattr(S, "g_open", pk.gap)
    fz = getattr(S, "hold_fz", None)
    if fz:
        _log(env, f"screw {it.label}: the release's hold {len(fz) * S.dt:.2f} s, the wrist's vertical force "
                  f"{fz[0]:+.1f} N at its start, {min(fz):+.1f} to {max(fz):+.1f}, {fz[-1]:+.1f} at its end "
                  f"(the target moved {S.hold_dz * 1e3:+.2f} mm)")
    _log(env, f"screw {it.label}: on the thread {bool(env.holes[k].engaged[0])}, seated {env.seated(k)}")
    return env.seated(k)


def place_screws(env, pk: Picker, plan: Plan):
    """For each hole: a screw from the table stood on its tip in the pads and put in the hole (``insert_screw``),
    screwed down to its seat.  A screw on the hole's thread, or standing in it (IN_HOLE_OFF, IN_HOLE_TILT: leaning
    3.1 deg on its nut's mouth, it was sent another screw into the hole), is screwed down from where it is; of the
    others, the screws tried least first, of those the highest (the top of a pile)."""
    tried: dict = {}

    def in_hole(o, k: int) -> bool:
        if on_thread(env, o) is not None:
            return on_thread(env, o) == k
        off, tilt = screw_in_hole(env, o, k)
        return o in loose(env) and off <= IN_HOLE_OFF and tilt <= IN_HOLE_TILT

    for k in range(2):
        done = False
        for _ in range(SCREW_TRIES):
            there = [o for o in env.screws if in_hole(o, k)]
            todo = [o for o in env.screws if o in loose(env) and on_thread(env, o) is None
                    and screw_in_hole(env, o, 1 - k)[0] > 0.003]
            if there:
                it = there[0]
            elif todo:
                it = sorted(highest_first(env, todo), key=lambda o: tried.get(o.label, 0))[0]
            else:
                break
            tried[it.label] = tried.get(it.label, 0) + 1
            if not there and not (yield from insert_screw(env, pk, plan, it, k)):
                continue
            if (yield from screw_down(env, pk, plan, it, k)):
                done = True
                break
        if not done:
            return False
    return True


# ── 5: the screwdriver ───────────────────────────────────────────────────────────────────────────────────────────
def take_driver(env, pk: Picker, plan: Plan) -> bool:
    """Pinch the screwdriver's handle from above (it lies tip toward the robot), lift it and turn it to hang tip
    down, the approach horizontal.  The pads at DRIVER_STATION first; where that has no pinch, or its pinch misses,
    at the next of DRIVER_STATIONS, planned on the tool as it lies then (a loose part by the handle: a spare screw
    between the pads leaves no pinch, one under a finger stops its way down), DRIVER_MISSES misses at most.  The
    lift, and the poses over the heads the pinch's sense is planned through, from the station taken: the lift as
    much higher as the pads sit farther from the tip than at DRIVER_STATION (the tip as high over the table at the
    turn to hang down); the drive follows the hold as measured (``hand_target_for``)."""
    it = env.tools[TOOL_NAMES.index("screwdriver")]
    a = np.asarray(DRIVER_APPROACH, float)
    misses = 0
    for x in DRIVER_STATIONS:
        p, R = env.item_pose(it)
        ax = R[:, 0]
        axh = unit(ax - UP * float(ax @ UP))
        c0 = unit(np.cross(UP, axh))
        st = p + R @ np.array([x, 0.0, 0.0])
        cands = []
        for turn in (0.0, 6.0, -6.0):
            cands += candidates(pk.grip, env.item_surface(it), [(DOWN.copy(), axis_angle(UP, turn * DEG) @ c0)],
                                [st], depths_bottom, margin=0.003)
        pin = best_pinch(pk.grip, clutter_for(env, it), cands, pk.table_z, prefer=free_preference(env, it))
        if pin is None:
            _log(env, f"screwdriver: no pinch with the pads {x * 1e3:.0f} mm along the handle")
            continue
        if x != DRIVER_STATION:
            _log(env, f"screwdriver: the pads {x * 1e3:.0f} mm along the handle")
        # turned about the vertical until its tip points back along DRIVER_APPROACH, then about the closing axis
        # until the approach is that (at the lift); the pinch's sense the one that keeps the arm's joints furthest
        # inside their limits on the way (Picker.pinch takes the sense nearer the home orientation: joint 7 was at
        # its limit there)
        turn = wrap(yaw_of(-a) - yaw_of(axh))
        up = 0.10 + max(0.0, DRIVER_STATION - x)
        lift = pin.p + UP * up
        over = [screw_link(env, k)[0] + UP * (SCREW_HEAD_TOP + DRIVER_TIP - x) for k in range(2)]
        sg, m = turn_sense(env, pk, pin, turn, a, lift, lift, after=over)
        _log(env, f"screwdriver: pinch sense {sg:+.0f}, the joints {m:.2f} rad inside their limits at the closest")
        held = yield from pinch_exact(pk, it, replace(pin, c=sg * pin.c), DRIVER_SQUEEZE)
        if held:
            break
        misses += 1
        _log(env, f"screwdriver: the pinch with the pads {x * 1e3:.0f} mm along the handle missed"
                  + (f" ({misses} misses: not tried again)" if misses >= DRIVER_MISSES else ""))
        if misses >= DRIVER_MISSES:
            return False
    else:
        _log(env, "screwdriver: no pinch")
        return False
    yield from pk.lift(UP, up)
    if not pk.holds(it):
        return False
    _, R = env.item_pose(it)
    axh = unit(R[:, 0] - UP * float(R[:, 0] @ UP))
    yield from pk.glide(pk.p, mat_to_quat(rz(wrap(yaw_of(-a) - yaw_of(axh))) @ quat_to_mat(pk.q)), pk.gap,
                        speed=0.05)
    yield from pitch(pk, a)
    _, R = env.item_pose(it)
    _log(env, f"screwdriver: held, its axis {np.round(R[:, 0], 3).tolist()}, the approach "
              f"{np.round(pk.approach(), 3).tolist()}")
    return float(R[2, 0]) < -0.95


def screw_link(env, k: int):
    link = env.pairs[k].entity.get_link(env.geo.role)
    return np1(link.get_pos()).reshape(-1, 3)[0], quat_to_mat(np1(link.get_quat()).reshape(-1, 4)[0])


def drive_turn(env, pk: Picker, tool, k: int, d: float, R, ad, frame) -> int:
    """The quarter turns about the tool's axis added to ``drive``'s turn ``d`` onto screw k's flats (the tool's
    measured rotation ``R``, the hole's axis ``ad``, the tool's frame ``frame(h)`` with the tip h over the head):
    0 where the arm controller's own IK (``CtrlIK``, from the measured joints) foresees the grasp point under
    DRIVE_LAG off its target with the travel over the head made (``travel_poses``) and the centring's target held
    DRIVE_SETTLE steps; else of -1, +1 and 2 the one foreseen nearest with the joints SENSE_MIN inside their limits
    and joint 7 STAND_ROOM inside its own all along, the travel turning the hand VIA_HOME at most (not through the
    home orientation, which points the hand down and the tool across), where that is DRIVE_GAIN nearer than 0 at
    least (logged, with what was foreseen)."""
    kin, ik = franka(env), ctrl_ik(env)
    lo7, hi7 = float(kin.lo[6]), float(kin.hi[6])
    j0 = j7(env)
    seen = []
    for n in (0, -1, 1, 2):
        R_t = axis_angle(ad, d + n * SOCKET_SQUARE) @ rot_between(R[:, 0], -ad) @ R
        g, q = hand_target_for(pk, tool, frame(0.02), R_t)
        g_h, q_h = hand_target_for(pk, tool, frame(DRIVER_HOVER), R_t)
        poses, _ = travel_poses(pk, pk.p, pk.q, g, q, z_clear=float(pk.p[2]), j=j0)
        _, qs, lags = ik.run(pk, ik.start(), poses + [(g_h, quat_to_mat(q_h))] * DRIVE_SETTLE)
        room = min(min(float(x[6]) - lo7, hi7 - float(x[6])) for x in qs)
        seen.append((n, lags[-1], min(kin.margin(x, joints=7) for x in qs), room, float(qs[-1][6]),
                     quat_angle(pk.q, q)))
        if n == 0 and lags[-1] < DRIVE_LAG:
            break
    ok = [s for s in seen[1:] if s[2] >= SENSE_MIN and s[3] >= STAND_ROOM and s[5] <= VIA_HOME]
    best = min(ok, key=lambda s: s[1], default=None)
    pick = best if best is not None and best[1] <= seen[0][1] - DRIVE_GAIN else seen[0]
    said = "; ".join(f"{90 * s[0]:+d} deg: {s[1] * 1e3:.1f} mm, joint 7 {math.degrees(s[4]):.0f} deg and "
                     f"{math.degrees(s[3]):.0f} from its limit at the least, the joints {s[2]:.2f} rad inside, the "
                     f"travel's turn {math.degrees(s[5]):.0f} deg" for s in seen)
    _log(env, f"screwdriver over screw {k}: the grasp point foreseen off its target on the arm controller's IK, the "
              f"hand turned about the tool's axis by {said}; turned {90 * pick[0]:+d} deg")
    return pick[0]


def drive(env, pk: Picker, k: int) -> bool:
    """Put the screwdriver's tip into screw k's socket (its flats turned onto the socket's, the approach's yaw in
    DRIVER_YAW, or a quarter turn from there where the arm controller's IK foresees the hand nearer its target,
    ``drive_turn``) and turn it clockwise about the screw's axis, the hand orbiting it, until the tool's torque has
    held SNUG for SNUG_HOLD; then lift it out."""
    tool = env.tools[TOOL_NAMES.index("screwdriver")]
    ap, ad = env.holes[k].axis_p[0], env.holes[k].axis_d[0]
    for attempt in range(DRIVE_TRIES):
        ps, Rs = screw_link(env, k)
        head_top = ps + Rs @ np.array([0.0, 0.0, SCREW_HEAD_TOP])
        p, R = env.item_pose(tool)
        d = wrap(yaw_of(Rs[:, 1]) - yaw_of(R[:, 1]), SOCKET_SQUARE) + (0.0, 1.5, -1.5)[attempt] * DEG
        psi = yaw_of(pk.approach())
        d += SOCKET_SQUARE * math.floor((DRIVER_YAW[1] - (psi + d)) / SOCKET_SQUARE)   # the turn onto the flats
        on_axis = head_top + (ap - head_top) - ad * float((ap - head_top) @ ad)
        frame = lambda h: on_axis + ad * (h + DRIVER_TIP)  # noqa: E731  (the tool's frame, its tip h over the head)
        turn = drive_turn(env, pk, tool, k, d, R, ad, frame)
        if turn:
            d += SOCKET_SQUARE * turn
        R_t = axis_angle(ad, d) @ rot_between(R[:, 0], -ad) @ R
        depth = lambda: float((head_top - (env.item_pose(tool)[0] + env.item_pose(tool)[1]  # noqa: E731
                                           @ np.array([DRIVER_TIP, 0.0, 0.0]))) @ ad)
        g, q = hand_target_for(pk, tool, frame(0.02), R_t)
        yield from pk.travel(g, q, pk.gap, z_clear=float(pk.p[2]))
        acc = np.zeros(3)
        ok = yield from servo_part(pk, tool, frame(DRIVER_HOVER), R_t, 0.00015, ALIGN_TOL, timeout=3.0, acc=acc)
        p, R = env.item_pose(tool)
        err = wrap(yaw_of(Rs[:, 1]) - yaw_of(R[:, 1]), SOCKET_SQUARE)
        tip = p + R @ np.array([DRIVER_TIP, 0.0, 0.0])
        off = tip - on_axis - ad * float((tip - on_axis) @ ad)
        _log(env, f"screwdriver over screw {k}: {ok}, the tip {np.linalg.norm(off) * 1e3:.3f} mm off the axis, "
                  f"{depth() * 1e3:+.2f} mm in, flats {math.degrees(err):.2f} deg off (the arm's offset "
                  f"{np.round(acc * 1e3, 2).tolist()} mm)")
        # in: the tip's target lowered on the axis to SOCKET_IN past the head's top, the tool's measured position
        # error integrated into the hand target (carried on from the centring) while the hand bears on nothing
        r = "end"
        n = max(2, int((DRIVER_HOVER + SOCKET_IN) / DRIVER_IN_SPEED / pk.dt))
        for j in range(n + int(1.0 / pk.dt)):
            pt = frame(DRIVER_HOVER - (DRIVER_HOVER + SOCKET_IN) * min(1.0, (j + 1) / n))
            g_t, q_t = hand_target_for(pk, tool, pt, R_t)
            pk.p, pk.q = g_t + acc, q_t
            yield pk.pilot.action(pk.p, pk.q, pk.gap)
            f = float(pk.pilot.hand_force()[2])
            if f < 0.5:
                acc[:] = np.clip(acc + 0.3 * (pt - env.item_pose(tool)[0]), -0.004, 0.004)
            if depth() >= SOCKET_IN - 0.0003:
                r = "in"
                break
            if not pk.holds(tool):
                r = "lost"
                break
            if f > DRIVER_JAM_N:
                r = "jam"
                break
        _log(env, f"screwdriver into the socket: {r}, the tip {depth() * 1e3:.2f} mm in")
        if r == "lost":
            return False
        if r != "in":
            yield from pk.glide(pk.p + UP * 0.006, pk.q, pk.gap, speed=0.01)
            continue
        # the orbit: clockwise about the screw's axis (seen from above), paced on the measured torque
        c = np.array([ap[0], ap[1], 0.0])
        p0, q0 = pk.p.copy(), pk.q.copy()
        phi, hold_t, t = 0.0, 0.0, 0.0
        while t < 8.0 and phi < SNUG_TURN_MAX:
            tight = env.tool_torque(k)
            step = max(-SNUG_STEP, min(SNUG_STEP, SNUG_GAIN * (SNUG - tight)))
            step = min(step, SNUG_RATE * pk.dt)
            phi = max(0.0, phi + step)
            Rz = axis_angle(UP, -phi)
            pk.p = c + Rz @ (p0 - c)
            pk.q = mat_to_quat(Rz @ quat_to_mat(q0))
            yield pk.pilot.action(pk.p, pk.q, pk.gap)
            t += pk.dt
            hold_t = hold_t + pk.dt if env.tool_torque(k) >= 0.9 * SNUG else 0.0
            if hold_t >= SNUG_HOLD:
                break
        _log(env, f"screwdriver on screw {k}: turned {math.degrees(phi):.1f} deg, torque "
                  f"{env.tool_torque(k) * 1e3:.1f} mN m, peak {env._peak_seat[k] * 1e3:.1f}, tightened "
                  f"{env.tightened(k)}")
        # ease off, lift out
        for _ in range(int(0.4 / pk.dt)):
            phi = max(0.0, phi - 0.5 * DEG)
            Rz = axis_angle(UP, -phi)
            pk.p, pk.q = c + Rz @ (p0 - c), mat_to_quat(Rz @ quat_to_mat(q0))
            yield pk.pilot.action(pk.p, pk.q, pk.gap)
        yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.02)
        return env.tightened(k)
    return False


def tighten(env, pk: Picker, plan: Plan):
    if not (yield from take_driver(env, pk, plan)):
        return False
    ok = True
    for k in range(2):
        ok = (yield from drive(env, pk, k)) and ok
    # away from the block and still, the screwdriver in the hand
    yield from pk.glide(pk.p + UP * 0.06, pk.q, pk.gap, speed=0.05)
    yield from pk.glide(pk.p + np.array([-0.06, 0.0, 0.0]), pk.q, pk.gap, speed=0.05)
    yield from pk.hold(2.0)
    return ok


# ── the policy ───────────────────────────────────────────────────────────────────────────────────────────────────
def _geom_names(env) -> dict:
    """Each collision geom's owner (a part's label; the arm's and the hand's with the link's name)."""
    if getattr(env, "_c01_gnames", None) is None:
        ents = [(it.label, it.entity) for it in env.items] + [(b.label, b.entity) for b in env.bins]
        ents += [("bottom_fixed", env.bottom_fixed.entity), ("table", env.arena.table_ent)]
        ents += [(f"static_nut_{k}", p.entity) for k, p in enumerate(env.static_nuts)]
        ents += [(f"pair_{k}", p.entity) for k, p in enumerate(env.pairs)]
        ents += [("arm", env.robot.arm_ent), ("hand", env.robot.hand_ent)]
        env._c01_gnames = {g.idx: (f"{lab}:{g.link.name}" if lab in ("arm", "hand") else lab)
                           for lab, e in ents for g in e.geoms}
    return env._c01_gnames


def robot_contacts(env, top: int = 6) -> list:
    """The robot's contacts now, summed per pair of owners (``_geom_names``), the largest first: [(pair, N)]."""
    names = _geom_names(env)
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np1(c["force"]).reshape(-1, 3)
    out: dict = {}
    for i in range(len(ga)):
        pair = sorted((names.get(int(ga[i]), "?"), names.get(int(gb[i]), "?")))
        if any(n.startswith(("arm:", "hand:")) for n in pair):
            key = " / ".join(pair)
            out[key] = out.get(key, 0.0) + float(np.linalg.norm(f[i]))
    return [(k, round(v, 1)) for k, v in sorted(out.items(), key=lambda kv: -kv[1])[:top]]


def phase_guard(env, pk: Picker, gen):
    """``gen``'s actions (a phase), stopped when the wrist's 10 ms force (the bar's) passes GUARD_N, or when one of
    the arm's joints is within JOINT_GUARD of its limit with the grasp point LOST_M off its target (the arm cannot
    follow: joint 7 at the end of its range in a wrist turn, seed 2, or another joint at its limit, seeds 1 and 4,
    and the other joints swing the hand away): the phase's moves end there, the hand holds where it is
    measured (its grasp point and orientation, the pilot's bias and trim off), rises 30 mm in 1.5 s, and the phase
    returns False (the expert stops).  The wrist's 10 ms and raw peaks so far and when each was reached are kept
    in ``pk.peaks`` (``policy`` logs them at each phase's end).  With CB_C01_LOG, the episode's raw wrist peak is
    logged each time it passes FORCE_LOG and then each time it grows by half, with the filtered peak, the wrist
    force now, the commanded grasp point (with the bias and trim) and its speed over the last 4 steps, the measured
    one, joint 7, the joints' least margin to their limits, the gap, and the robot's contacts
    (``robot_contacts``)."""
    pilot = pk.pilot
    pk.peaks = list(pk.peaks)
    mark, hist = FORCE_LOG, []
    while True:
        try:
            a = next(gen)
        except StopIteration as e:
            return e.value
        yield a
        hist = (hist + [np.asarray(pilot.last_p, float) + pilot.bias + pilot.trim])[-5:]
        raw, peak = float(np1(env._peak_raw)[0]), float(np1(env._peak_force)[0])
        t = float(getattr(env, "_t_ep", 0.0))
        if peak > pk.peaks[0]:
            pk.peaks[:2] = [peak, t]
        if raw > pk.peaks[2]:
            pk.peaks[2:] = [raw, t]
        if LOG and raw > mark:
            kin = franka(env)
            v = (hist[-1] - hist[0]) / ((len(hist) - 1) * env.control_dt) if len(hist) > 1 else np.zeros(3)
            g = pilot.grasp_now()
            _log(env, f"wrist peak raw {raw:.1f} N (filtered {peak:.1f}); F now "
                      f"{np.round(pilot.hand_force(), 1).tolist()}; target {np.round(hist[-1], 4).tolist()} moving "
                      f"{np.round(v, 3).tolist()} m/s, grasp point {np.round(g, 4).tolist()} "
                      f"({np.linalg.norm(hist[-1] - g) * 1e3:.1f} mm off), joint 7 {math.degrees(j7(env)):.0f} deg, "
                      f"margin {kin.margin(arm_q(env), joints=7):.2f} rad, gap {pilot.gap_now() * 1e3:.1f} mm; "
                      f"contacts {robot_contacts(env)}")
            mark = 1.5 * raw
        off = float(np.linalg.norm(hist[-1] - pilot.grasp_now()))
        jm = joint_margins(env) if off > LOST_M else None
        lost = jm is not None and float(jm.min()) < JOINT_GUARD
        if peak > GUARD_N or lost:
            why = (f"the wrist's 10 ms force reached {peak:.1f} N" if peak > GUARD_N else
                   f"joint {int(np.argmin(jm)) + 1} {math.degrees(float(jm.min())):.1f} deg from its limit "
                   f"(joint 7 at {math.degrees(j7(env)):.0f} deg), the grasp point {off * 1e3:.0f} mm off its "
                   f"target")
            print(f"[{float(getattr(env, '_t_ep', 0.0)):7.2f}] guard: {why}; the phase stops", flush=True)
            gen.close()
            g, q, gap = pilot.grasp_now(), np.asarray(pilot._wrist()[1], float), pilot.gap_now()
            pilot.bias[:] = 0.0
            pilot.trim[:] = 0.0
            n = int(1.5 / env.control_dt)
            for k in range(n):
                yield pilot.action(g + UP * 0.03 * smooth((k + 1) / n), q, gap)
            pk.p, pk.q, pk.gap = g + UP * 0.03, q, gap
            return False


def policy(env, pilot: Pilot):
    env.robot.tactile_summary_only = True    # the expert reads no tactile grid (the full grid costs 30 ms a step)
    # hold_on_hit: a guarded move that stops holds the hand where it is measured; without it the target stays up to
    # a few mm past the contact, and set_down / the bin's put-back open the fingers with the arm still pressing
    pk = C01Picker(env, pilot, hold_on_hit=True)
    pk.peaks = [0.0, 0.0, 0.0, 0.0]
    plan = Plan(p=np.array([SITE[0], SITE[1], table_z(env) + FRAME_Z]), R=rz(SITE_YAW))
    for name, phase in (("pour", pour), ("nuts", place_nuts), ("bottom", place_bottom), ("top", place_top),
                        ("screws", place_screws), ("driver", tighten)):
        ok = yield from phase_guard(env, pk, phase(env, pk, plan))
        f, tf, r, tr = pk.peaks
        _log(env, f"phase {name}: {ok} (the wrist's peaks so far: 10 ms {f:.2f} N at {tf:.2f} s, raw {r:.2f} N at "
                  f"{tr:.2f} s)")
        if not ok or UPTO == name:
            break
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    ap.add_argument("--horizon-s", type=float, default=None,
                    help="run each episode up to this much simulated time (s) instead of the task's HORIZON: to "
                         "measure how long the slowest seeds take when that is more")
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    from scripts.contactbench.experts._common import make_env

    env = make_env(TASK, arm=ARM)
    if a.horizon_s is not None:
        env.horizon = int(round(a.horizon_s / env.control_dt))
    results = []
    for e in range(a.episodes):
        r = Episode(TASK, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r), flush=True)
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
