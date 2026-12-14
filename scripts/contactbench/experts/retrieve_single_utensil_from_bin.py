"""Scripted expert for ``cb_retrieve_single_utensil_from_bin`` (website task 02) on DexSuite's Franka + UMI.

  0  plan a pinch on every copy of the target on their measured poses and keep the best clear one, checked with
     the gripper's own collision surface swept along its approach against the other utensils and the bin (2 mm
     from the walls, or CLOSE_WALL if none fits), with the fingers closed onto the copy inside the bin's opening
     (CLOSED_IN) and, open and closed, inside the bin below its rim (``fingers_in_bin``), pushing into the others
     at most PLAN_PUSH, NO_REPEAT or more from the pinches that missed: on the
     copy's upper end, the approach down its axis (or blended towards straight down), the fingertips 12-34 mm past
     its end (a spoon's in the vertical bin 12-56 mm, ranked by ``spoon_cost``; a knife's across its thickness,
     FACE_ON, until nothing else is left: ``facing``); in the horizontal bin also across
     the copy from above, the pads over ROUND_COVER of its height or more, and with none of those, across the faces
     of a knife, fork or spoon standing on its edge (its face EDGE_TILT or more off flat) from above, the fingertips
     EDGE_DEPTHS past its upper edge;
  1  if no copy has a clear pinch, or SINGLE_MISSES of them missed: in the horizontal bin (unless a copy has a pinch
     pushing into the others at most CLEAR_PUSH, or none missed yet: that pinch first) move the utensil most in the
     way of the copies' pinches to the far side of the bin (``dig``; it stays in the bin), or else move the utensils
     lying over a copy to the table (``uncover``, at most UNCOVERS pinches; they go back in step 5), or else roll a
     copy across the bin into the room beside it (``roll``; with no room beside one, by its own width towards the
     bin's middle), the pinches pushing into the others at most PLAN_PUSH before any pushing harder (``rearrange``);
     in the vertical bin, with no pinch on a copy (or after a knife's SLACK_N hold missed), move aside a utensil
     leaning on a copy's upper end (``unblock``), or else pinch a knife's upper end across more than its thickness
     (at most WIDES), or else nudge the upper end of a copy 8 mm sideways with the closed fingers (``stir``; after
     a nudge that moved no copy's upper end STIR_MOVED, none until something else moves a utensil that far), or
     else take a copy out with the utensils boxing it in (``take_out``: pinched together on its upper end, pulled
     out and laid down on the table together, at most TAKE_OUTS times; each of them goes back in step 5, 12-20 s);
     and plan again; with none of these left to try, a pinch on a copy pushing harder into the others (in the
     horizontal bin at most HARD_PUSH); with none of that either, start over on the pile as it is now (the misses
     and moves counted afresh) if anything was tried since the last start, and otherwise, in the horizontal bin,
     drag a copy with no room beside it DRAG towards the bin's middle (``roll``, at most DRAGS times) and plan
     again; with nothing left to try, rest clear of the bin (NO_ACTION_WAIT at a time) until a utensil moves
     STIR_MOVED, and start over then; nothing starts once the time left covers no move (OUT_MOVE_S and
     RETURN_SPARE);
  2  execute the pinch (the hand travels to it TRAVEL_OVER over the highest utensil), the grasp point following
     the copy's measured motion since the plan (a copy that moved more than TRACK_MAX, 8 mm, is planned again):
     guarded descent, slow close to a squeeze, the hold checked on
     both pads and no other utensil on a pad (on an upper end, a fork, spoon or chopstick with a pad under WEAK_N
     is let go at once, until WEAK_UNTIL missed; a knife on both pads with SLACK_N each counts as held until the
     firm-up), then firmed up (to EXTRACT_N on an upper end, ACROSS_FIRM_N across)
     as long as no other utensil comes onto a pad (``firm_hold``); plan again from the new state after a miss;
  3  pull it out until its lowest point clears the rim: from the vertical bin along its own axis, from the
     horizontal bin straight up;
  4  put it on a free place on the table, clear of the bin: a utensil held by its upper end is turned to lean away
     from the bin, lowered to just over the table and tipped about its lowest point towards lying (as far as the
     arm follows) before it is let go; one held from above is set down flat;
  5  put every utensil out of the bin back into it but one copy on the table (``sort_back``): each is picked off
     the table (link 7 clear of the bins and the others on the way down: ``arm_clear``) and laid along the
     horizontal bin, or stood up and lowered upright into the vertical one; a copy on
     the table that does not rest there clear of the bin is picked again and set down flat (``keep_on_table``); then
     rest clear of everything: the robot stops and touches nothing (the task checks that one copy rests on the table
     and every other utensil is in the bin).  Utensils out of the bin but a copy go back the same way as soon as
     the time left covers no move with their put-back after it (``roomy``: OUT_MOVE_S, RETURN_S each and
     RETURN_SPARE), and the expert starts over then; a move that may put utensils on the table (``uncover``,
     ``take_out``) starts only while the time left covers it and putting those back too; before the expert stops
     (the time left covering no move, or a utensil that did not go back), every utensil but a copy out of the bin
     is put back.

    python scripts/contactbench/experts/retrieve_single_utensil_from_bin.py [variant tokens...] [--seed N]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, CLEAR_SELF, CLEAR_WALL, DEG, DOWN, EXTRACT_N, FIRM_MAX, FIRM_STEP, GUARD_N, OPEN_MARGIN, OTHER_N,
    STIR_BELOW, STIR_CLEAR, STIR_GAP, STIR_PUSH, STIR_SPEED, TIP_ABOVE_TABLE, UP, Picker, avoiding, best_pinch,
    bin_candidates, bin_frames, candidates, check, clutter_for, com_world, depths_bottom, dig, extract_along,
    frames_lying, highest_first, hull_points, in_opening, insert_upright, lay_down, let_go, lying_candidates,
    lying_preference, pick, place_on_table, put_in_bin, stand_up, standing_candidates, standing_preference,
    push_path, stations_along, SWEEP, top_of_scene, up_axis, wait_settled)
from scripts.contactbench.experts._common import Episode, Pilot, axis_angle, quat_to_mat  # noqa: E402

UNBLOCKS = 2                 # utensils moved aside from a copy's upper end (``unblock``) when no copy has a clear pinch
STIRS = 2                    # nudges of a copy's upper end when none has a clear pinch (after those)
STIR_MOVED = 0.002           # m, a nudge that moves no copy's upper end (its highest point) this far is not made
                             # again until something else moves a utensil this far (a start over does not count, nor
                             # the pile settling after the nudge): of 63 nudges (13 starts,
                             # every arrangement), the 39 that moved the copies less (34 under 1 mm) were followed by
                             # no pinch, the 24 that moved them 2-8 mm by 4 (3 held); each took 5-7 s (vertical knife
                             # n12, seed 1: 0.7 mm, then 0.1 mm eight times)
NO_ACTION_WAIT = 2.0         # s, with nothing left to try, the robot rests clear of the bin this long at a time until
                             # a utensil moves STIR_MOVED or the time left covers no move, and then starts over
CLOSE_WALL = 0.0005          # m, the fingers' clearance from the bin's walls when none fits at CLEAR_WALL (2 mm): the
                             # horizontal bin is 50 mm wide and the fingers 2 x 9-18 mm thick where they enter it
TRACK_ACROSS = 0.0015        # m, a copy pinched across that moves more than this between the plan and the close is
                             # planned again: the fingers come down 2-3 mm from its neighbours (a chopstick on the top
                             # layer settled 4.8 mm while the hand travelled, the descent followed it and the fingers
                             # met the layer under it, seed 1)
SETTLE_WAIT = 4.0            # s, the longest the expert waits for the utensils to come to rest before it plans (at
                             # the start a fill can still be settling: ``wait_settled``)
ACROSS_MARGIN = 0.001        # m, the pads' clearance each side of a utensil pinched across in the horizontal bin, in
                             # a second set of pinches: settled, the chopsticks of the upper layer lie 0.3-3 mm apart
                             # (n12, seed 1), and only those within 5 mm of the bin's centre line leave room for the
                             # flaring fingers at the rim; with OPEN_MARGIN (3 mm) the fingers' opening alone is 12 mm
ACROSS_REACH = 0.04          # m, that set's stations: within this of the utensil's centre of mass, along it
ACROSS_STEP = 0.008          # m, apart
PUSH_GUARD_N = 6.0           # N on the hand that stops a descent planned to push a neighbour aside (it rolls on the
                             # layer under it)
ACROSS_FIRM_N = 2.0          # N per pad a hold across a utensil is firmed up to before the lift (chopstick n12, seed 2:
                             # a chopstick held with 0.86 and 0.38 N slid out of the pads as it was lifted)
PLACE_GUARD_N = 5.0          # N on the hand that ends the set-down on the table and the tipping towards lying, where
                             # the utensil is let go (mixed knife n12, seed 1: the tipping pressed the gripper on the
                             # table with 33 N; a utensil pivoting on the table puts its weight, 0.05-0.08 N, on it)
FIRM_BACK = 0.0004           # m, the gap command opened back by this when the firm-up brings another utensil onto a
                             # pad (vertical knife n14, seed 0: a knife held alone with 1.2 and 0.9 N, firmed up to
                             # 3.4 N, turned in the pads by 2.4 mm of gap and two chopsticks pressed on them with 2.2 N
                             # each: the hold was refused and the pinch counted as a miss)
ROUND_COVER = 0.6            # a utensil pinched across is held this much of its height between the pads, at least:
                             # a chopstick is squeezed out of a pinch above its middle (n12, seed 2: pads closed 2.7 mm
                             # down a 6.4 mm chopstick, and it rolled away from under them), and so are the rounded
                             # edges of a handle (knife n12, seed 1: 1.2 mm down a 4.6 mm handle; spoon n12, seed 0:
                             # 1.1-2.1 mm down the handle four times; the pads closed on nothing)
DIGS = 6                     # utensils moved off the copies of the target in the horizontal bin (``dig``) when none
                             # has a clear pinch (fork and knife n12, seeds 0-2: the copy lay under chopsticks)
CLEAR_PUSH = 10.0            # a pinch on a copy in the horizontal bin pushing into the others at most this (PUSH_COST's
                             # sum, mm), or any before a miss, is tried before anything is moved (horizontal fork n12,
                             # seed 0: after a miss a pinch on the fork's upper end pushing 0 was found, and a
                             # chopstick was moved to the table first, 9.5 s, after which the fork had no pinch)
PLAN_PUSH = 60.0             # a pinch pushes into the utensils it does not take at most this (PUSH_COST's sum, mm)
                             # until nothing else is left to try: horizontal spoon n12, seed 0, four pinches moving
                             # chopsticks off the spoon pushed 32-87, met the chopsticks beside them on the way down
                             # and stopped (21 s), one pushing 41 held; a take-out of a copy with its neighbours from
                             # the vertical bin pushes at most this even then: none of the 18 planned to push more held
                             # (vertical and mixed runs, seeds 0-2; 2 of 12 pushing less did)
HARD_PUSH = 120.0            # in the horizontal bin, a pinch pushes into the others at most this even when nothing
                             # else is left: none of the 25 pinches there planned to push more held (runs of n12 and
                             # n14, seeds 0-2; 4 of 14 planned to push 80-120 did), each cost 5-7 s
UNBLOCK_LIFT = 0.03          # m, a utensil moved aside is first pulled this far up its own axis (its lower end stays
                             # in the bin: the vertical bin is 92 mm deep)
UNBLOCK_SHIFT = 0.025        # m, then its upper end is carried this far away from the copy's upper end
UNBLOCK_GUARD_N = 6.0        # N on the hand that stops that carry
ROLLS = 4                    # rolls of a copy across the horizontal bin (``roll``) when none has a clear pinch
ROLL_ROOM = 0.008            # m, the least free width beside a copy, over its middle, that it is rolled into: the
                             # fingers need 4-5 mm each side of it where they pass its middle
ROLL_BAND = 0.04             # m, along the bin each side of its centre of mass, where that room is measured
ROLL_EDGE = 0.25             # the closed fingertips this fraction of its width off its centre line, on the side
                             # away from the roll: pressing there pushes it down and towards the room
ROLL_OVER = 0.004            # m, the fingertips over its top before they come down onto it
ROLL_TOUCH = 0.003           # m/s, how fast they come down (at 10 mm/s the stop on the layer under it came at
                             # 22-34 N on the hand)
ROLL_BACK = 0.001            # m, they go back up this much once they touch it, before the roll (pressed on, it
                             # was held fast and the roll stopped at 9-12 N within 0-4 mm)
ROLL_RUN = 0.004             # m, the fingertips move this much more than its centre should (to the middle of the
                             # room): rolling under them, it moves less than they do
ROLL_SINK = 0.002            # m, and this much lower on the way (it goes down into the groove beside it)
ROLL_SPEED = 0.01            # m/s
ROLL_GUARD_N = 8.0           # N on the hand that ends the roll
SINGLE_MISSES = 1            # pinches of a copy alone that miss before the horizontal bin is rearranged although a
                             # copy has a pinch (pushing more than CLEAR_PUSH); in the vertical bin the take-outs wait
                             # until no copy has one: each utensil taken out with the copy goes back by a stand-up and
                             # an insert, 12-20 s (mixed knife n14, seed 0: the time ran out during those, 27.6 s)
TAKE_OUTS = 2                # take-outs of a copy with the utensils boxing it in, in the vertical bin
BOX_MAX = 2                  # utensils taken out with it, at most
UNCOVERS = 4                 # utensils lying over a copy in the horizontal bin moved to the table, at most
COVER_BAND = 0.04            # m, along the bin each side of the copy's centre of mass, where what lies over it is
                             # looked for
RETURNS = 4                  # picks of utensils off the table to put them back into the bin
RETURN_S = {"horizontal": 12.0, "vertical": 20.0, "mixed": 20.0}   # s, putting one back into each arrangement's bin:
                             # into the vertical one by a stand-up and an insert, 12-20 s (mixed knife n14, seed 0)
RETURN_SPARE = 2.0           # s, left over once everything is back, for the robot to come to rest
OUT_MOVE_S = 16.0            # s, a move that may put utensils on the table (a pinch, the lift and the set-down).
                             # ``roomy`` asks for this, RETURN_S for each utensil that move may put out and for each
                             # one out already, and RETURN_SPARE: a take-out with one mate in the vertical bin, 16 +
                             # 20 + 2 s.  It is under most moves, not all: from its plan to the success, a copy
                             # pulled out of the vertical or mixed bin and laid on the table took 13.0-32.9 s, a
                             # median of 17.9 s, 12 of 48 under 16 s, and the one take-out that ended an episode
                             # 14.7 s (seeds 0-2).  So it may start a move that will not fit, and refuse one that
                             # would
INSERT_DEPTH = 0.03          # m, a utensil put back into the vertical bin is let go with its lowest point this under
                             # the rim (task 10's)
STAND_TURN_MAX = 50.0 * DEG  # the wrist turns at most this on the way to that pocket (``pocket``'s ``max_turn``)
RETURN_ABOVE = 0.008         # m, a chopstick put back into the horizontal bin, along it, is let go with its lowest
                             # point this over the rim (task 10's)
RETURN_GUARD_N = 5.0         # N on the hand that stops the way down over the horizontal bin
# a pinch's travel to its pre-grasp point passes this far over the highest part and the bins' rims: at the pre-grasp
# height, a pinch tilted 72 deg on the far side of the mixed bin carried the hand across the standing utensils' tops
# and pressed into them at 218 N (mixed fork n20, seed 0)
TRAVEL_OVER = 0.03           # m
SET_LOW = 0.010              # m, utensils moved to the table together are let go this far over it
ROLL_TILTS = (0.0, 12.0, -12.0, 24.0, -24.0)   # deg, the closed fingers turned about the bin's length (tried in
                             # turn): together they are a wedge 4.4 mm thick at the tips that widens by 0.9 mm per mm
                             # (31 mm at the rim of the horizontal bin), so upright they reach no closer than 12 mm to
                             # the bin's centre line; turned by 24 deg one face of the wedge is upright, along a wall
CLOSED_IN = 0.001            # m, a pinch's fingers are also checked against the bin closed this far past the
                             # utensil's width (``fitting``, as task 03's): ``best_pinch`` checks them open, and a
                             # finger outside the horizontal bin's long wall passes that, then closes onto the rim
                             # (fork n12, seed 0: on the fork's end over the rim one pad met the rim 1.4 mm into the
                             # close, 8.8 N rising to 16.9 N on the bin, and the pinch missed)
NO_REPEAT = 0.004            # m, a pinch whose grasp point is this close to one that missed or lost the copy is not
                             # planned again (``fitting``): ``avoiding``'s cost of 2 per miss left one pinch across the
                             # fork the best, and it missed 8 times in 35 s (horizontal fork n14, seed 0)
WEAK_N = {"fork": 1.5, "spoon": 1.5, "chopstick": 0.5}   # N, a copy pinched on its upper end with a pad pressing
                             # less than this after the close is let go at once, as task C04's expert does (there such
                             # spoons came out of the pile 4 times in 16): here 11 of 32 spoons held so came out (up
                             # to 1.34 N on the weaker pad, vertical and mixed bins), against 12 of 19 held with more
WEAK_UNTIL = 4               # pinches of a copy that missed (or were let go so), after which a weak pinch is pulled
                             # all the same (C04's)
KEEP_TRIES = 2               # picks of the copy left out of the bin, set down again when it does not rest on the
                             # table clear of the bin (``keep_on_table``)
SPOON_DEPTHS = (0.012, 0.018, 0.026, 0.034, 0.045, 0.056)   # m, the fingertips past the upper end of a spoon standing
                             # in the vertical bin: the others' depths and two deeper, the pads over the whole bowl
                             # and the neck under it (task C04's STAND_DEPTHS); the bowl stands out of the bin, 45 mm
                             # wide, and pinched 12-34 mm deep it slid out of the pads (``spoon_cost``)


EDGE_TILT = 60.0 * DEG       # a copy in the horizontal bin whose face is turned this far or more from lying flat
                             # (on its edge) is also pinched across its faces, when no pinch on its end or across it
                             # passes (``edge_candidates``): the knife 63 deg off flat against a wall had none, 70 of
                             # those passed and it came out (horizontal knife n12, seed 0); with no gate (0 deg) they
                             # were planned on the fork lying 23 deg off flat and missed 6 times (fork n12, seed 0)
EDGE_DEPTHS = (0.004, 0.006, 0.009, 0.012)   # m, those pinches' fingertips past the copy's upper edge (the knife's
                             # blade is 17.5 mm high; pinched 4 mm deep, it held)
FACE_AXIS = {"knife": 1, "fork": 2, "spoon": 2}   # the body axis normal to each one's face: its thinnest extent in
                             # the kit (knife 4.0 mm along y; fork 18.3 mm and spoon 25.3 mm along z, their curve)
DRAG = 0.005                 # m, a copy with no room beside it and no roll by its own width fitting is dragged this
                             # far towards the bin's middle (``roll``; the fingertips ROLL_RUN more) when nothing else
                             # is left to try: the fork lying 2.5 mm from the long wall had no pinch, dragged so it
                             # moved 1.4 mm and 4 pinches across it passed (horizontal fork n12, seed 0)
DRAGS = 2                    # drags per episode (that fork needed one)
FACE_ON = 20.0 * DEG         # a knife is pinched on its upper end with the closing axis at most this far from its
                             # face normal (FACE_AXIS: across its 4 mm thickness; ``facing``) until nothing else is left
                             # but a pinch across more of it (``standing_candidates`` turn the axis every 30 deg: one or
                             # two turns lie this close): of the knives pinched so on their upper end 6 mm wide or
                             # less, 10 of 12 came out, 6-9 mm wide 0 of 4, wider 5 of 15 (vertical and mixed bins,
                             # seeds 0-2)
WIDES = 1                    # pinches on a knife's upper end across more than that per start, in the vertical bin
                             # once nothing is left to move aside (``unblock``), before a stir or a take-out
SLACK_N = 0.05               # N on each pad: a knife pinched on its upper end that still presses this on both after
                             # the close (and no other utensil on a pad) is firmed up (``firm_hold``) before it counts
                             # as a miss: pinched across its width, 27-44 deg off its thickness, it turned about its
                             # axis as the fingers closed, 1.2-2.4 mm narrower between the pads, which undid the
                             # squeeze (1.25 mm past the first touch), and the pads, on it at the fingertips only,
                             # pressed 0.09-0.14 N (vertical knife n12, seed 0)
ARM_CLEAR = 0.01             # m, link 7 (the arm's last link, which turns with the hand) keeps this from the bins and
                             # the other utensils from the pre-grasp point to the grasp point of a pinch on a utensil
                             # out of the bin (``arm_clear``; task C04's ARM_CLEAR): picked straight down, a knife
                             # lying against the mixed bin's wall had link 7, 10 mm behind the hand's mount and 58 mm
                             # off its axis, meet a chopstick standing in the bin, unseen by the wrist's force sensor
                             # (2.3 N, mixed fork n20, seed 2; 15 N, mixed spoon n20, seed 2)
ARM_STEP = 0.01              # m, the steps of that check along the approach
ARM_SPACING = 0.008          # m, the spacing of the points on link 7's surface it uses (``hull_points``)
SELF_CLEAR = 0.040           # m, a glide stops once two links of the arm three or more apart in its chain come this
                             # close and closer than the step before (``ArmPicker``): tipping a fork towards the
                             # robot's base, link 2 and link 5 came 5-8 mm closer each control step, 41.6 mm apart
                             # 7 steps before they met, and pressed on each other at 274-295 N, unseen by the wrist's
                             # force sensor (1.2 N; mixed fork n20, seed 1)
SELF_SPACING = 0.004         # m, the spacing of the points on the arm links' surfaces it measures (``hull_points``):
                             # over that approach, within 0.1 mm of the distances with the points 2.5 mm apart


def depths_edge(top: float, bot: float) -> list:
    """The fingertips EDGE_DEPTHS past a part's upper edge (along the approach), clear of its lower one."""
    return [top + d for d in EDGE_DEPTHS if top + d < bot - 0.001]


def edge_candidates(pk: Picker, it) -> list:
    """Pinches across the faces of a knife, fork or spoon on its edge (its face EDGE_TILT or more off flat) from
    above: the closing axis across its length (``frames_lying``), the pads at ``stations_along`` it and
    ``depths_edge``, ACROSS_MARGIN each side; none on a chopstick (round)."""
    env = pk.env
    k = FACE_AXIS.get(it.kind)
    if k is None:
        return []
    _, R = env.item_pose(it)
    if float(np.arccos(min(1.0, abs(float(R[2, k]))))) < EDGE_TILT:
        return []
    return candidates(pk.grip, env.item_surface(it), frames_lying(R[:, 0]), stations_along(env, it), depths_edge,
                      margin=ACROSS_MARGIN)


def facing(env, it, cands: list) -> list:
    """Of ``cands`` on a knife, the pinches across its thickness: the closing axis FACE_ON or less from its face
    normal (FACE_AXIS); on the other kinds, all of them."""
    if it.kind != "knife":
        return cands
    n = env.item_pose(it)[1][:, FACE_AXIS["knife"]]
    return [pin for pin in cands if abs(float(pin.c @ n)) >= np.cos(FACE_ON)]


def slack(env, it) -> bool:
    """``it`` on both pads with SLACK_N or more each, and no other utensil on a pad (more than OTHER_N)."""
    return min(env.pad_force(it)) >= SLACK_N and not any(max(env.pad_force(o)) > OTHER_N
                                                          for o in env.active() if o is not it)


def link7_points(pk: Picker) -> np.ndarray:
    """Points on link 7's collision surface (the arm's last link; it turns with the hand) in the wrist frame,
    ARM_SPACING apart (``hull_points``)."""
    arm = pk.env.robot.arm_ent
    verts = arm.get_verts()
    verts = np.asarray(verts.cpu() if hasattr(verts, "cpu") else verts, float).reshape(-1, 3)
    rng = np.random.default_rng(0)
    pts = [hull_points(verts[g.vert_start - arm.vert_start:g.vert_start - arm.vert_start + g.n_verts],
                       np.asarray(g.init_faces), ARM_SPACING, rng) for g in arm.geoms if g.link.name == "link7"]
    wp, wq = pk.pilot._wrist()
    return (np.vstack(pts) - wp) @ quat_to_mat(wq)


def arm_link_points(env) -> dict:
    """Points on each arm link's collision surface, SELF_SPACING apart (``hull_points``), in the link's own frame:
    {link index: points}."""
    arm = env.robot.arm_ent
    verts = arm.get_verts()
    verts = np.asarray(verts.cpu() if hasattr(verts, "cpu") else verts, float).reshape(-1, 3)
    pos, quat = arm.get_links_pos(), arm.get_links_quat()
    pos = np.asarray(pos.cpu() if hasattr(pos, "cpu") else pos, float).reshape(-1, 3)
    quat = np.asarray(quat.cpu() if hasattr(quat, "cpu") else quat, float).reshape(-1, 4)
    names = [link.name for link in arm.links]
    rng = np.random.default_rng(0)
    out: dict = {}
    for g in arm.geoms:
        k = names.index(g.link.name)
        P = hull_points(verts[g.vert_start - arm.vert_start:g.vert_start - arm.vert_start + g.n_verts],
                        np.asarray(g.init_faces), SELF_SPACING, rng)
        out.setdefault(k, []).append((P - pos[k]) @ quat_to_mat(quat[k]))
    return {k: np.vstack(v) for k, v in out.items()}


def arm_self_gap(env, links: dict) -> float:
    """The least distance (m) between the surfaces (``links``: ``arm_link_points``) of two arm links three or more
    apart in its chain, measured."""
    arm = env.robot.arm_ent
    pos, quat = arm.get_links_pos(), arm.get_links_quat()
    pos = np.asarray(pos.cpu() if hasattr(pos, "cpu") else pos, float).reshape(-1, 3)
    quat = np.asarray(quat.cpu() if hasattr(quat, "cpu") else quat, float).reshape(-1, 4)
    W = {k: P @ quat_to_mat(quat[k]).T + pos[k] for k, P in links.items()}
    best = np.inf
    for a in sorted(W):
        far = [b for b in W if b >= a + 3]
        if not far:
            continue
        tree = cKDTree(W[a])
        for b in far:
            best = min(best, float(tree.query(W[b], distance_upper_bound=best)[0].min()))
    return best


class ArmPicker(Picker):
    """``Picker`` whose glides (``glide``) stop, the hand held where it is measured, once two links of the arm three or
    more apart in its chain come within SELF_CLEAR of each other and closer than the step before
    (``arm_self_gap``)."""

    def __init__(self, env, pilot: Pilot, hold_on_hit: bool = False):
        super().__init__(env, pilot, hold_on_hit=hold_on_hit)
        self.links = arm_link_points(env)

    def glide(self, p1, q1, gap: float, *args, **kwargs):
        """``Picker.glide``, stopped (returns True) once ``arm_self_gap`` falls under SELF_CLEAR and below the step
        before."""
        inner = super().glide(p1, q1, gap, *args, **kwargs)
        last = arm_self_gap(self.env, self.links)
        try:
            a = next(inner)
            while True:
                r = yield a
                d = arm_self_gap(self.env, self.links)
                if d < SELF_CLEAR and d < last:
                    inner.close()
                    self.p, self.gap = self.pilot.grasp_now() - self.pilot.bias, gap
                    return True
                last = d
                a = inner.send(r)
        except StopIteration as e:
            return e.value


def arm_clear(pk: Picker, it, cands: list) -> list:
    """The pinches of ``cands`` on ``it`` that keep link 7 (``link7_points``) ARM_CLEAR from the bins and the other
    utensils at every ARM_STEP from the pre-grasp point to the grasp point, the wrist turned as ``Picker.quat``
    turns it.  The planner checks the gripper's own surface only."""
    env = pk.env
    tree = cKDTree(np.vstack([env.bin_surface(b) for b in env.bins]
                             + [env.item_surface(o) for o in env.active() if o is not it]))
    link = link7_points(pk)
    mid = link.mean(0)
    rad = float(np.linalg.norm(link - mid, axis=1).max()) + ARM_CLEAR
    out = []
    for pin in cands:
        rot = quat_to_mat(pk.quat(pin.a, pin.c))
        at = (link - pk.pilot.grasp_w) @ rot.T + pin.p      # link 7 with the grasp point at the pinch's
        centre = rot @ (mid - pk.pilot.grasp_w) + pin.p
        clear = True
        for s in np.arange(0.0, pin.pre + 1e-9, ARM_STEP):
            back = -s * pin.a
            if tree.query(centre + back)[0] >= rad:          # nothing within link 7's bounding sphere
                continue
            if np.isfinite(tree.query(at + back, distance_upper_bound=ARM_CLEAR)[0]).any():
                clear = False
                break
        if clear:
            out.append(pin)
    return out


def lying_clear(pk: Picker, it) -> list:
    """``lying_candidates`` on a utensil out of the bin whose gripper (its surface points, as ``check`` samples it)
    keeps CLEAR_WALL from the utensils in the bin along its approach (``check``'s SWEEP), as from the bin's walls,
    and that are ``arm_clear``.  Planned to push into them, picks of a knife lying against the mixed bin's wall came
    down on two chopsticks standing in it (3.3 and 3.4 N on the hand); one of them later lay out of the bin against
    the knife, and neither had a pinch (mixed knife n20, seed 2)."""
    env = pk.env
    cands = lying_candidates(pk, it)
    inside = [env.item_surface(o) for o in env.active() if o is not it and env.where(o) >= 0]
    if inside:
        tree = cKDTree(np.vstack(inside))
        cands = [pin for pin in cands
                 if all(np.isinf(tree.query(pk.grip.world(pin.p - s * pin.a, pin.a, pin.c, pin.gap),
                                            distance_upper_bound=CLEAR_WALL)[0]).all() for s in SWEEP)]
    return arm_clear(pk, it, cands)


def give_along(pin) -> list:
    """The directions the arm yields along while the fingers close across a utensil in the horizontal bin: the
    approach and the fingers' width, not the closing axis.  Yielding along it the hand moves towards the side the
    utensil lies off centre, and the fingers, 0.5-2 mm from the walls, met them (horizontal fork n12, seed 0: 16 N
    on the bin as the fingers closed across the fork's head)."""
    return [pin.a, pin.w]


def spoon_cost(pin) -> float:
    """What a pinch on the upper end of a spoon standing in the vertical bin counts against it, as task C04's
    ``kind_cost`` from how such pinches came out of its pile bin: 56 mm deep across 10-18 mm (the bowl held across its
    thickness, down to the neck) 22 times in 24, 56 mm deep across more 9 in 16, 45 mm deep 7 in 15, less deep 1 in
    18.  Here 4 of 7 pulls of spoons pinched 12-34 mm deep lost the spoon (seed 0 and 1 runs)."""
    if pin.depth >= 0.05:
        return 0.0 if pin.width < 0.018 else (0.6 if pin.width >= 0.024 else 1.5)
    if pin.depth >= 0.04:
        return 0.8 if pin.width < 0.018 else 1.5
    return 2.5


def end_candidates(pk: Picker, it, horizontal: bool) -> list:
    """Pinches on a copy's upper end (``standing_candidates``; a spoon's in the vertical bin also deeper,
    SPOON_DEPTHS)."""
    if it.kind == "spoon" and not horizontal:
        return standing_candidates(pk, it, depths=SPOON_DEPTHS)
    return standing_candidates(pk, it)


def end_preference(env, it, horizontal: bool):
    """``standing_preference``; for a spoon in the vertical bin, as C04's: pinches deeper than 20 mm preferred too,
    up to 45 mm (more of the pads on it), less ``spoon_cost``."""
    base = standing_preference(env, it)
    if it.kind != "spoon" or horizontal:
        return base

    def f(pin) -> float:
        return base(pin) + 20.0 * max(0.0, min(pin.depth, 0.045) - 0.02) - spoon_cost(pin)
    return f


def fingers_in_bin(pk: Picker, b, H: list) -> bool:
    """Every vertex of the fingers' hulls (``H``: each hull's vertices, world, in the order of the gripper's
    hulls) that is below bin ``b``'s rim is inside its inner footprint at that height (task 03's test).
    ``in_opening`` tests only the vertices over the bin's outer footprint, so that fingers may pass over its walls
    above the rim; it passed a pinch on a spoon's upper end whose fingers, below the rim, were up to 19.5 mm outside
    the inner footprint open and 16.7 mm closed onto it.  On its way down to the pre-grasp point the hand pressed
    on a chopstick with 39.4 N (36.9 N over 10 ms, 51.4 N raw), the copy moved 72 mm and another chopstick 124 mm,
    and the pinch missed, nothing on the pads (vertical spoon n12, seed 2)."""
    o, R = pk.env.bin_pose(b)
    g = b.geom
    for (_, finger, *_), V in zip(pk.grip.hulls, H, strict=True):
        if not finger:
            continue
        Q = (V - o) @ R
        Q = Q[Q[:, 2] < g.rim]
        z = np.clip(Q[:, 2], 0.0, g.rim)
        if np.any((np.abs(Q[:, 0]) > g.half_width(0, z)) | (np.abs(Q[:, 1]) > g.half_width(1, z))):
            return False
    return True


def fitting(pk: Picker, it, cl, cands: list, failed=()) -> list:
    """The pinches of ``cands`` on utensil ``it`` worth planning: with the fingers closed CLOSED_IN past its width,
    still inside the bin's opening where they are over the bin (CLOSE_WALL from the walls, and the hulls' sections
    at the rim: ``in_opening`` on clutter ``cl``), on a utensil in a bin the fingers open and closed inside that bin
    below its rim (``fingers_in_bin``), and their grasp point NO_REPEAT or more from each of ``failed``."""
    k = pk.env.where(it)
    out = []
    for pin in cands:
        if any(float(np.linalg.norm(pin.p - q)) < NO_REPEAT for q in failed):
            continue
        H = pk.grip.hull_vertices(pin.p, pin.a, pin.c, max(pin.width - CLOSED_IN, 0.0))
        if not in_opening(cl, np.vstack(H), CLOSE_WALL, hulls=H):
            continue
        if k < 0 or (fingers_in_bin(pk, pk.env.bins[k], H)
                     and fingers_in_bin(pk, pk.env.bins[k], pk.grip.hull_vertices(pin.p, pin.a, pin.c, pin.gap))):
            out.append(pin)
    return out


def across_fitting(pk: Picker, it) -> list:
    """``across_candidates`` that are ``fitting``."""
    return fitting(pk, it, clutter_for(pk.env, it), across_candidates(pk, it))


def depths_across(top: float, bot: float) -> list:
    """``depths_bottom`` and the fingertips 0.5-2.5 mm past a part's middle (along the approach): a round part held
    at its widest, the fingertips clear of the layer it lies on."""
    m = 0.5 * (top + bot)
    return depths_bottom(top, bot) + [m + d for d in (0.0005, 0.0015, 0.0025) if m + d < bot - 0.0005]


def across_candidates(pk: Picker, it) -> list:
    """Pinches across a utensil in the horizontal bin from above: ``lying_candidates``, the bin-aligned ones
    (``bin_candidates``, the closing axis across the bin), and the bin-aligned ones near its centre of mass with
    ACROSS_MARGIN and ``depths_across``; only those that hold ROUND_COVER of its height."""
    env = pk.env
    b = env.bins[0]
    com = com_world(env, it)
    st = stations_along(env, it)
    near = [s for s in stations_along(env, it, step=ACROSS_STEP) if float(np.linalg.norm(s - com)) < ACROSS_REACH]
    out = (lying_candidates(pk, it) + bin_candidates(pk, it, b, along=(1,), stations=st, margin=OPEN_MARGIN)
           + candidates(pk.grip, env.item_surface(it), bin_frames(env, b, 1), near, depths_across,
                        margin=ACROSS_MARGIN))
    return [pin for pin in out if pin.cover >= ROUND_COVER]


def room_beside(env, b, it):
    """In the frame of bin ``b`` (lying), near ``it``'s centre of mass (ROLL_BAND along the bin): its centre of
    mass, the centre line and width of its section, its top, and the free width on each side of it over its middle
    to the nearest other utensil or the wall ({+1: towards +y, -1: towards -y}); None if another utensil lies over
    it."""
    S = env.to_bin(b, env.item_surface(it))
    c = env.to_bin(b, com_world(env, it))[0]
    band = S[np.abs(S[:, 0] - c[0]) < ROLL_BAND]
    ylo, yhi = float(band[:, 1].min()), float(band[:, 1].max())
    top, bot = float(band[:, 2].max()), float(band[:, 2].min())
    X = np.vstack([env.to_bin(b, env.item_surface(o)) for o in env.active() if o is not it])
    X = X[(np.abs(X[:, 0] - c[0]) < ROLL_BAND) & (X[:, 2] > 0.5 * (top + bot))]
    if np.any((X[:, 1] > ylo) & (X[:, 1] < yhi) & (X[:, 2] > top - 0.0005)):
        return None
    hw = float(b.geom.half_width(1, top))
    right, left = X[X[:, 1] >= yhi, 1], X[X[:, 1] <= ylo, 1]
    room = {1: min(float(right.min()) if len(right) else hw, hw) - yhi,
            -1: ylo - max(float(left.max()) if len(left) else -hw, -hw)}
    return c, 0.5 * (ylo + yhi), yhi - ylo, top, room


def roll(pk: Picker, items, drag: bool = False):
    """Roll one of ``items`` lying in the horizontal bin sideways: into the free room beside it (ROLL_ROOM or more,
    on one side; ``room_beside``), so that the fingers find room on both sides of it, the room shared between its
    two sides (the one with the most room); or, with no such room beside any, the one nearest a wall towards the
    bin's middle by its own width, up onto its neighbour.  The closed fingers, the closing axis across the bin
    (turned about the bin's length by one of ROLL_TILTS), come down onto it at ROLL_EDGE of its width off its centre
    line on the side away from the roll (at ROLL_TOUCH, stopping at GUARD_N, then ROLL_BACK up), move across the bin
    by ROLL_RUN more than it should move, ROLL_SINK lower, at ROLL_SPEED (stopping at ROLL_GUARD_N) and leave
    upwards.  The start is checked with the gripper's hulls against the other utensils, and the way down and across
    (``push_path``) against the walls.  With ``drag``, instead: with no room beside any, a copy of the target among
    ``items`` is dragged the same way by DRAG only.  Returns whether one was made."""
    env = pk.env
    b = env.bins[0]
    o, Rb = env.bin_pose(b)
    d = Rb[:, 1]
    walls = np.vstack([env.bin_surface(bb) for bb in env.bins])
    moves, drags = [], []
    for it in items:
        r = room_beside(env, b, it)
        if r is None:
            continue
        c, yc, w, top, room = r
        for s in (1, -1):
            if room[s] >= ROLL_ROOM:
                moves.append((room[s], it, c, yc - s * ROLL_EDGE * w, top, s, 0.5 * (room[s] - room[-s])))
    if not moves:
        for it in items:
            r = room_beside(env, b, it)
            if r is not None:
                c, yc, w, top, room = r
                s = -1 if yc > 0 else 1
                moves.append((abs(yc), it, c, yc - s * ROLL_EDGE * w, top, s, w))
                if env.is_target(it):
                    drags.append((abs(yc), it, c, yc - s * ROLL_EDGE * w, top, s, DRAG))
    for _, it, c, yf, top, s, shift in sorted(drags if drag else moves, key=lambda m: -m[0]):
        others = [env.item_surface(o_) for o_ in env.active() if o_ is not it]
        X = np.vstack(others) if others else np.full((1, 3), 1e3)
        f0 = o + Rb @ np.array([c[0], yf, top + ROLL_OVER])          # the fingertips' middle, over it
        f1 = f0 + s * d * (shift + ROLL_RUN) - UP * (ROLL_OVER + ROLL_SINK)
        for tilt in ROLL_TILTS:
            R = axis_angle(Rb[:, 0], tilt * DEG)
            a, cl = R @ DOWN, R @ d
            p0, p1 = f0 - a * pk.grip.tip, f1 - a * pk.grip.tip
            if (pk.grip.clearance(X, p0, a, cl, 0.0) >= 0.001
                    and min(pk.grip.clearance(walls, p, a, cl, 0.0, fingers=False)
                            for p in push_path(p0, p1, ROLL_OVER + 0.004)) >= 0.001):
                yield from push_across(pk, p0, p1, pk.quat(a, cl))
                return True
    return False


def push_across(pk: Picker, p0, p1, q):
    """The closed fingers from over a utensil (grasp point ``p0``) down onto it and across to ``p1``, then up."""
    env = pk.env
    yield from pk.travel(p0, q, 0.0, z_clear=top_of_scene(env) + 0.03)
    if (yield from pk.guarded(p0 - UP * (ROLL_OVER + 0.004), 0.0, speed=ROLL_TOUCH, guard=GUARD_N)):
        yield from pk.glide(pk.p + UP * ROLL_BACK, pk.q, 0.0, speed=0.01)
        yield from pk.guarded(np.array([p1[0], p1[1], min(p1[2], pk.p[2])]), 0.0, speed=ROLL_SPEED,
                              guard=ROLL_GUARD_N)
    yield from pk.glide(pk.p + UP * 0.06, pk.q, 0.0, speed=0.05)


def blocking(pk: Picker, it, clear_wall: float = CLOSE_WALL, face: bool = False) -> Counter:
    """For the pinches on copy ``it``'s upper end (``end_candidates``; with ``face``, on a knife only those across
    its thickness, ``facing``) that fit the walls (``clear_wall``), the copy and the table but would close on other
    utensils too (``check``'s ``between``): how many there are for each set of those utensils ({sorted labels:
    count})."""
    env = pk.env
    cl = clutter_for(env, it)
    others = [(o.label, env.item_surface(o)) for o in env.active() if o is not it]
    out: Counter = Counter()
    cands = fitting(pk, it, cl, end_candidates(pk, it, False))
    for pin in facing(env, it, cands) if face else cands:
        f = check(pk.grip, cl, pin, pk.table_z, steps=(0.0,), near=True)
        if not f.between or f.wall < clear_wall or f.self_ < CLEAR_SELF or f.table < TIP_ABOVE_TABLE:
            continue
        blk = []
        for lab, S in others:
            Q = S - pin.p
            A, C, W = Q @ pin.a, np.abs(Q @ pin.c), Q @ pin.w
            if np.any((A > pk.grip.pad_a[0]) & (A < pk.grip.tip) & (np.abs(W) < pk.grip.pad_w)
                      & (C > 0.5 * pin.width - 0.0005) & (C < 0.5 * pin.gap + 0.0005)):
                blk.append(lab)
        out[tuple(sorted(blk))] += 1
    return out


def unblock(pk: Picker):
    """Move aside a utensil that keeps the fingers from a copy's upper end: over the copies, the smallest set of
    utensils that the most pinches on a copy's upper end would close on too (``blocking``; on a knife, those across
    its thickness), the smallest and most common set first, then the others in that order; of those, the first
    with a clear pinch on its own upper end is pinched (squeezed to EXTRACT_N),
    pulled UNBLOCK_LIFT up its axis, its upper end carried UNBLOCK_SHIFT away from the copy's (horizontally, stopping
    at UNBLOCK_GUARD_N), lowered back until it rests on something (GUARD_N) and let go; it stays in the bin.  Other
    utensils that are not copies may come along: the utensils round a copy lean on one another, and a pinch on one
    alone closed on its neighbours too (vertical knife n12, seed 0: no pinch on any of the four).  Returns whether
    one was moved."""
    env = pk.env
    sets = [((len(blk), -n), it, blk) for it in env.targets() for blk, n in blocking(pk, it, face=True).items() if blk]
    sets.sort(key=lambda s: s[0])

    def mates(_, x) -> bool:
        return not env.is_target(x)
    tried = set()
    for _, it, blk in sets:
        top = env.item_verts(it)[np.argmax(env.item_verts(it)[:, 2])]
        for o in (o for o in env.active() if o.label in blk and o.label not in tried):
            tried.add(o.label)
            cl = clutter_for(env, o, mates=lambda x: not env.is_target(x))
            pin = best_pinch(pk.grip, cl, fitting(pk, o, cl, standing_candidates(pk, o)), pk.table_z,
                             prefer=standing_preference(env, o), clear_wall=CLOSE_WALL, max_push=PLAN_PUSH, rim=True)
            if pin is None:
                continue
            if not (yield from pk.pinch(o, pin, squeeze=EXTRACT_N, track=True, mates=mates,
                                        z_clear=top_of_scene(env) + TRAVEL_OVER)):
                return True
            V = env.item_verts(o)
            u = V[np.argmax(V[:, 2])] - top
            u[2] = 0.0
            u = u / max(float(np.linalg.norm(u)), 1e-6)
            yield from pk.lift(up_axis(env, o), UNBLOCK_LIFT)
            yield from pk.guarded(pk.p + u * UNBLOCK_SHIFT, pk.gap, speed=0.03, guard=UNBLOCK_GUARD_N)
            yield from pk.guarded(pk.p - UP * UNBLOCK_LIFT, pk.gap, speed=0.03, guard=GUARD_N)
            yield from pk.open_to(pin.gap)
            yield from pk.glide(pk.p - pk.approach() * 0.06, pk.q, pk.gap, speed=0.05)
            return True
    return False


def wall_room(env, P: np.ndarray) -> float:
    """The least gap (m) in the horizontal between the points ``P`` and the walls of the bins' openings (at the
    rim; negative outside them)."""
    gap = np.inf
    for b in env.bins:
        Q = env.to_bin(b, P)
        for ax in (0, 1):
            gap = min(gap, float((b.geom.half_width(ax, b.geom.rim) - np.abs(Q[:, ax])).min()))
    return gap


def stir(pk: Picker, items):
    """``_bins.stir``, the room counting the bins' walls: nudge the upper end of one of ``items`` (standing in a
    bin) sideways with the closed fingers, STIR_PUSH at STIR_SPEED and stopping at GUARD_N: the highest with a place
    beside its upper end, on the side away from the push, that the fingers reach from above 2 mm clear of
    everything, the hand clear of the bins, pushing it where there is the most room from the other utensils and, in
    the horizontal, from the walls of the bin's opening (``wall_room``; counting the utensils only, two nudges
    pushed a knife's upper end 6.7 and 6.2 mm towards the wall, after which none fitted: vertical knife n14, seed
    1).  Returns whether a nudge was made."""
    env = pk.env
    walls = np.vstack([env.bin_surface(bb) for bb in env.bins])
    for it in highest_first(env, items):
        S = env.item_surface(it)
        top = S[np.argmax(S[:, 2])]
        z_tip = float(top[2]) - STIR_BELOW
        sec = S[S[:, 2] > z_tip - 0.005]
        others = [env.item_surface(o) for o in env.active() if o is not it]
        X = np.vstack(others) if others else np.full((1, 3), 1e3)
        X = X[np.linalg.norm(X[:, :2] - top[:2], axis=1) < 0.15]
        otree = cKDTree(X) if len(X) else None
        best = None
        for k in range(8):
            d = np.array([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4), 0.0])
            g = np.array([top[0], top[1], z_tip + pk.grip.tip])
            P = pk.grip.world(g, DOWN, d, STIR_GAP)
            P = P[(P[:, 2] > z_tip - 0.005) & (P[:, 2] < float(top[2]) + 0.005)]     # the fingers beside the section
            g = g + d * (float(((sec - top) @ d).min()) - STIR_CLEAR - float(((P - g) @ d).max()))
            run = STIR_CLEAR + STIR_PUSH
            if any(pk.grip.clearance(X, g + UP * s, DOWN, d, STIR_GAP) < 0.002 for s in (0.0, 0.02, 0.05, 0.08)):
                continue
            if any(pk.grip.clearance(walls, g + d * s, DOWN, d, STIR_GAP, fingers=False) < CLEAR_WALL
                   for s in (0.0, run)):
                continue
            pushed = sec + d * STIR_PUSH
            room = min(float(otree.query(pushed)[0].min()) if otree else 1.0, wall_room(env, pushed))
            if best is None or room > best[0]:
                best = (room, g, d)
        if best is None:
            continue
        _, g, d = best
        yield from pk.travel(g + UP * 0.08, pk.quat(DOWN, d), STIR_GAP, z_clear=top_of_scene(env) + 0.03)
        if not (yield from pk.guarded(g, STIR_GAP, guard=GUARD_N)):
            yield from pk.guarded(g + d * (STIR_CLEAR + STIR_PUSH), STIR_GAP, speed=STIR_SPEED, guard=GUARD_N)
        yield from pk.glide(pk.p + UP * 0.08, pk.q, STIR_GAP, speed=0.1)
        yield from pk.wait_still(list(env.active()), timeout=2.0)
        return True
    return False


def firm_hold(pk: Picker, it, newtons: float, mates=None):
    """Close further, FIRM_STEP of the gap command per control step, until each pad presses with ``newtons`` on
    ``it`` (with ``mates``, as in ``Picker.holds``: on ``it`` or a utensil taken out with it; at most FIRM_MAX past
    the squeeze), stopping, and opening back by FIRM_BACK, once another utensil presses on a pad (more than
    OTHER_N); hold 0.2 s.  Returns whether it is then held (``Picker.holds``)."""
    env = pk.env
    ours = [o for o in env.active() if o is it or (mates is not None and mates(it, o))]
    closed = 0.0
    while closed < FIRM_MAX and float(np.max([env.pad_force(o) for o in ours], axis=0).min()) < newtons:
        if any(max(env.pad_force(o)) > OTHER_N for o in env.active() if not any(o is x for x in ours)):
            pk.gap += min(FIRM_BACK, closed)
            break
        pk.gap = max(0.0, pk.gap - FIRM_STEP)
        closed += FIRM_STEP
        yield pk.pilot.action(pk.p, pk.q, pk.gap)
    yield from pk.hold(0.2)
    return pk.holds(it, mates)


def time_left(env) -> float:
    """Seconds left in the episode."""
    return (float(env.horizon) - float(env._t[0])) * env.control_dt


def strays(env) -> list:
    """The utensils out of the bin that must go back: all of them but one copy of the target (``keeper``)."""
    out = [o for o in env.active() if env.where(o) < 0]
    keep = keeper(env, out)
    return [o for o in out if o is not keep]


def roomy(env, extra: int) -> bool:
    """Whether the time left covers a move that may put ``extra`` utensils on the table and putting back those and
    what is out already (OUT_MOVE_S, RETURN_S each, RETURN_SPARE)."""
    per = RETURN_S[env.arrangement]
    return time_left(env) >= OUT_MOVE_S + per * (len(strays(env)) + extra) + RETURN_SPARE


def held_parts(env) -> list:
    """The utensils on a pad (more than OTHER_N)."""
    return [o for o in env.active() if max(env.pad_force(o)) > OTHER_N]


def bundle_plan(pk: Picker, failed=(), max_push: float = np.inf):
    """Over the copies: the best pinch on a copy's upper end (at CLOSE_WALL, pushing into the others at most
    ``max_push``) that closes on the utensils boxing it in too, one of the sets of utensils that pinches on its upper
    end would close on (``blocking``), the smallest and most common first, of at most BOX_MAX: (copy, their labels,
    pinch) or None."""
    env = pk.env
    for it in env.targets():
        sets = blocking(pk, it)
        cands = None
        for blk in sorted((k for k in sets if 0 < len(k) <= BOX_MAX), key=lambda k: (len(k), -sets[k])):
            cl = clutter_for(env, it, mates=lambda o, blk=blk: o.label in blk)
            cands = fitting(pk, it, cl, end_candidates(pk, it, False), failed) if cands is None else cands
            pin = best_pinch(pk.grip, cl, cands, pk.table_z,
                             prefer=avoiding(end_preference(env, it, False), list(failed)), clear_wall=CLOSE_WALL,
                             max_push=max_push, rim=True)
            if pin is not None:
                return it, blk, pin
    return None


def take_out(pk: Picker, b, failed: list):
    """Take a copy boxed in by other utensils in the vertical bin out with them (``bundle_plan``, pushing into the
    others at most PLAN_PUSH): pinch its upper end
    and them together (coming down slowly past the others, stopping at PUSH_GUARD_N; squeezed and firmed up to
    EXTRACT_N, the hold checked on the copy and on both pads), pull
    them out along the copy's axis until all of them clear the rim, lay them down on the table together
    (``lay_down``) and let go; only while the time left covers it and putting them back (``roomy``).  Returns
    whether the copy came out of the bin."""
    env = pk.env
    o, _ = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    choice = bundle_plan(pk, failed, PLAN_PUSH)
    if choice is None:
        return False
    it, blk, pin = choice
    if not roomy(env, len(blk)):
        return False

    def mates(_, x) -> bool:
        return x.label in blk
    held = yield from pk.pinch(it, pin, squeeze=EXTRACT_N, track=True, mates=mates, slow_push=True,
                               push_guard=PUSH_GUARD_N, z_clear=top_of_scene(env) + TRAVEL_OVER)
    if held and not (yield from firm_hold(pk, it, EXTRACT_N, mates)):
        held = False
        yield from pk.back_off(pin)
    if not held:
        failed.append(pin.p.copy())
        return False
    up = up_axis(env, it)
    held = yield from extract_along(pk, it, b, mates=mates)
    low = min(float(env.lowest(x)[2]) for x in held_parts(env) + [it])
    if held and low < rim + 0.02:
        yield from pk.glide(pk.p + up * (rim + 0.02 - low) / max(float(up[2]), 0.3), pk.q, pk.gap, speed=0.05)
    if held:
        yield from lay_down(pk, it, guard=PLACE_GUARD_N, mates=mates, follow=True)
    if held_parts(env):
        yield from let_go(pk, pin.gap)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap)
    return env.where(it) < 0


def covering(env, b, it) -> list:
    """The utensils lying over ``it`` in the horizontal bin near its centre of mass (COVER_BAND along the bin): a
    point of theirs over its top, within its width; highest first."""
    S = env.to_bin(b, env.item_surface(it))
    c = env.to_bin(b, com_world(env, it))[0]
    band = S[np.abs(S[:, 0] - c[0]) < COVER_BAND]
    ylo, yhi, top = float(band[:, 1].min()), float(band[:, 1].max()), float(band[:, 2].max())
    out = []
    for o in env.active():
        if o is it:
            continue
        X = env.to_bin(b, env.item_surface(o))
        X = X[np.abs(X[:, 0] - c[0]) < COVER_BAND]
        if len(X) and np.any((X[:, 1] > ylo) & (X[:, 1] < yhi) & (X[:, 2] > top - 0.0005)):
            out.append(o)
    return highest_first(env, out)


def cover_stack(env, b, it, levels: int = 2) -> list:
    """The utensils lying over ``it`` (``covering``) and, ``levels`` deep, those lying over them; highest first (the
    top of the stack is the one free to be moved: horizontal knife n12, seed 0, the chopstick over the knife had
    no pinch, another lying over it)."""
    out, level = [], [it]
    for _ in range(levels):
        nxt = []
        for x in level:
            for o in covering(env, b, x):
                if o is not it and all(o is not y for y in out + nxt):
                    nxt.append(o)
        out += nxt
        level = nxt
    return highest_first(env, out)


def uncover(pk: Picker, b, most: int, max_push: float = np.inf):
    """Move to the table the utensils lying over a copy in the horizontal bin and those lying over them
    (``cover_stack``; the copy with the fewest first), highest first, at most ``most`` pinches, each while the time
    left covers it and putting it back (``roomy``): each pinched across
    from above as a copy is (``across_candidates``, pushing into the others at most ``max_push``; other utensils
    that are not copies may come along, as in ``dig``), firmed up to ACROSS_FIRM_N, lifted and set down SET_LOW
    over a free place on the table.  Returns how many pinches held."""
    env = pk.env

    def mates(_, x) -> bool:
        return not env.is_target(x)
    covers = sorted((cover_stack(env, b, t) for t in env.targets()), key=len)
    cover = next((c for c in covers if c), [])
    moved = 0
    for o in cover[:most]:
        if env.where(o) < 0:
            continue
        if not roomy(env, 1):
            break
        cl = clutter_for(env, o, mates=lambda x: not env.is_target(x))
        cands = fitting(pk, o, cl, across_candidates(pk, o))
        pin = None
        for cw in (CLEAR_WALL, CLOSE_WALL):
            pin = best_pinch(pk.grip, cl, cands, pk.table_z, prefer=lying_preference(env, o), clear_wall=cw,
                             max_push=max_push, rim=True)
            if pin is not None:
                break
        if pin is None:
            continue
        held = yield from pk.pinch(o, pin, track=True, track_max=TRACK_ACROSS, slow_push=True,
                                   push_guard=PUSH_GUARD_N, mates=mates, give=give_along,
                                   z_clear=top_of_scene(env) + TRAVEL_OVER, two_stage=True)
        if held and not (yield from firm_hold(pk, o, ACROSS_FIRM_N, mates)):
            held = False
            yield from pk.back_off(pin)
        if not held:
            continue
        yield from pk.lift(UP, 0.03)
        if not pk.holds(o, mates):
            yield from let_go(pk, pin.gap)
            yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap)
            continue
        yield from pk.lift(UP, 0.07)
        yield from place_on_table(pk, o, low=SET_LOW, guard=PLACE_GUARD_N)
        if held_parts(env):
            yield from let_go(pk, pin.gap)
        moved += 1
    return moved


def keeper(env, out: list):
    """Of the utensils out of the bin, the copy of the target left on the table: one resting on it if any, the one
    farthest from the others; or None."""
    copies = [o for o in out if env.is_target(o)]
    if not copies:
        return None

    def room(o) -> tuple:
        c = com_world(env, o)[:2]
        return env.on_table(o), min((float(np.linalg.norm(com_world(env, x)[:2] - c)) for x in out if x is not o),
                                    default=1.0)
    return max(copies, key=room)


def sort_back(pk: Picker, b, horizontal: bool):
    """Put every utensil out of the bin back into it but one copy of the target (``keeper``), highest first: each
    picked off the table across from above (``pick``, link 7 clear: ``lying_clear``) and laid along the horizontal
    bin over its middle
    (``put_in_bin``, let go RETURN_ABOVE over the rim, guarded at RETURN_GUARD_N), or stood up (``stand_up``) and
    lowered upright into a pocket of the vertical bin (``insert_upright``, let go INSERT_DEPTH under the rim); at
    most RETURNS picks.  Returns whether a copy is out of the bin."""
    env = pk.env
    o_b, _ = env.bin_pose(b)
    yield from pk.wait_still(list(env.active()), timeout=2.0)
    for _ in range(RETURNS):
        out = [o for o in env.active() if env.where(o) < 0]
        keep = keeper(env, out)
        extra = highest_first(env, [o for o in out if o is not keep])
        if not extra:
            break
        o = extra[0]
        if (yield from pick(pk, o, lying_clear, prefer=lying_preference(env, o),
                            z_clear=top_of_scene(env) + TRAVEL_OVER)) is None:
            continue
        if horizontal:
            yield from put_in_bin(pk, o, b, along=True, above=RETURN_ABOVE, guard=RETURN_GUARD_N)
        elif (yield from stand_up(pk, o, over=o_b[:2])):
            yield from insert_upright(pk, o, b, depth=INSERT_DEPTH, max_turn=STAND_TURN_MAX)
        if held_parts(env):
            yield from let_go(pk, pk.gap)
            yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap)
    yield from keep_on_table(pk)
    return keeper(env, [o for o in env.active() if env.where(o) < 0]) is not None


def keep_on_table(pk: Picker):
    """See that the copy left out of the bin (``keeper``) rests on the table clear of the bin, as the task checks
    (``on_table``): one that does not (horizontal spoon n12, seed 0: laid down leaning on the bin, 81 deg from
    upright) is picked across from above (``pick``, ``lying_clear``) and set down flat on a free place
    (``place_on_table``), at most
    KEEP_TRIES times."""
    env = pk.env
    for _ in range(KEEP_TRIES):
        keep = keeper(env, [o for o in env.active() if env.where(o) < 0])
        if keep is None:
            return
        yield from pk.wait_still([keep], timeout=2.0)
        if env.on_table(keep):
            return
        if (yield from pick(pk, keep, lying_clear, prefer=lying_preference(env, keep),
                            z_clear=top_of_scene(env) + TRAVEL_OVER)) is None:
            continue
        yield from place_on_table(pk, keep, guard=PLACE_GUARD_N)
        if held_parts(env):
            yield from let_go(pk, pk.gap)
            yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap)


def rearrange(pk: Picker, b, n: Counter, dug: Counter, used: list):
    """Change the horizontal bin so that a copy can be pinched: move the utensil most in the way of the copies'
    pinches to the far side of the bin (``dig``: nothing to put back afterwards), else move the utensils lying over
    a copy to the table (``uncover``; they go back in ``sort_back``), else roll a copy sideways (``roll``), else
    roll a utensil lying over a copy off it.  Each pinch pushes into the others at most PLAN_PUSH, and only with
    none such, at most HARD_PUSH.  ``n`` counts the tries of each (at most DIGS, UNCOVERS, ROLLS), ``used`` is given
    their names.  Returns whether something was tried."""
    env = pk.env
    if n["dig"] < DIGS:
        n["dig"] += 1
        for most in (PLAN_PUSH, HARD_PUSH):
            if (yield from dig(pk, b, across_fitting, across_fitting, lying_preference, dug,
                               clear_walls=(CLEAR_WALL, CLOSE_WALL), max_push=most, track=True,
                               track_max=TRACK_ACROSS, slow_push=True, push_guard=PUSH_GUARD_N, give=give_along,
                               z_clear=top_of_scene(pk.env) + TRAVEL_OVER, two_stage=True)):
                used.append("dig")
                return True
    for most in (PLAN_PUSH, HARD_PUSH):
        if n["uncover"] < UNCOVERS:
            k = yield from uncover(pk, b, UNCOVERS - n["uncover"], max_push=most)
            if k:
                n["uncover"] += k
                used.extend(["uncover"] * k)
                return True
    covers = [o for t in env.targets() for o in cover_stack(env, b, t)]
    for items in (env.targets(), covers):
        if n["roll"] < ROLLS and items and (yield from roll(pk, items)):
            n["roll"] += 1
            used.append("roll")
            return True
    return False


def plan(pk: Picker, horizontal: bool, failed=(), clear_wall: float = CLEAR_WALL, max_push: float = np.inf, *,
         wide: bool = False):
    """The best clear pinch over every copy of the target, away from the grasp points in ``failed``, the fingers
    ``clear_wall`` from the bin's walls, pushing into the others at most ``max_push``: (copy, "end", "across" or
    "edge", pinch) or None.  On the upper end of a copy, the approach down its axis (or blended towards straight
    down; on a knife across its thickness only, ``facing``, unless ``wide``); in the horizontal bin also across a
    copy from above, and with none of those, across one on its edge (``edge_candidates``)."""
    env = pk.env
    best = None
    for it in env.targets():
        cl = clutter_for(env, it)
        ends = fitting(pk, it, cl, end_candidates(pk, it, horizontal), failed)
        options = [("end", ends if wide else facing(env, it, ends), end_preference(env, it, horizontal))]
        if horizontal:
            options.append(("across", fitting(pk, it, cl, across_candidates(pk, it), failed),
                            lying_preference(env, it)))
        for kind, cands, pref in options:
            pin = best_pinch(pk.grip, cl, cands, pk.table_z, prefer=avoiding(pref, list(failed)),
                             clear_wall=clear_wall, max_push=max_push, rim=True)
            if pin is not None and (best is None or pin.score > best[2].score):
                best = (it, kind, pin)
    if best is None and horizontal:
        for it in env.targets():
            cl = clutter_for(env, it)
            pin = best_pinch(pk.grip, cl, fitting(pk, it, cl, edge_candidates(pk, it), failed), pk.table_z,
                             prefer=avoiding(lying_preference(env, it), list(failed)), clear_wall=clear_wall,
                             max_push=max_push, rim=True)
            if pin is not None and (best is None or pin.score > best[2].score):
                best = (it, "edge", pin)
    return best


def choose(pk: Picker, horizontal: bool, failed=(), max_push: float = np.inf, wide: bool = False):
    """``plan`` with the fingers 2 mm from the walls, or CLOSE_WALL when that pushes less into the others."""
    choice = plan(pk, horizontal, failed, max_push=max_push, wide=wide)
    if choice is None or choice[2].push > 0:
        close = plan(pk, horizontal, failed, CLOSE_WALL, max_push=max_push, wide=wide)
        if close is not None and (choice is None or close[2].push < choice[2].push):
            choice = close
    return choice


def policy(env, pilot: Pilot, used: list | None = None):
    """The expert; ``used`` (a list) is given the name of each step-1 fallback that moved something ("uncover",
    "dig", "roll", "drag", "take_out", "unblock", "stir"), "start_over" for each start over, "no_action" each time
    nothing was left to try, "left_bin" for each utensil but the copies that was out of the bin at some point and
    "put_back" for each one put back before a start over or the stop."""
    pk = ArmPicker(env, pilot, hold_on_hit=True)
    b = env.bins[0]
    horizontal = env.arrangement == "horizontal"
    failed: list = []            # grasp points of pinches that missed or lost the utensil, planned around afterwards
    dug: Counter = Counter()     # utensils tried to move off the copies, by label
    stirs = unblocks = misses = takeouts = drags = wides = 0
    knife = any(o.kind == "knife" for o in env.targets())
    slacked = False              # a knife's hold taken with SLACK_N missed: something is moved aside first
    moves: Counter = Counter()   # rearrangements of the horizontal bin tried, by kind
    acted = False                # a pinch on a copy was tried or something moved since the start (or last start over)
    out = False                  # a copy is out of the bin, the rest in it
    used = [] if used is None else used
    gone: set = set()            # the utensils but the copies seen out of the bin, by label
    still = None                 # every utensil's points once the pile has settled after a nudge that moved no
                                 # copy's upper end STIR_MOVED ("next": at the next settle): no nudge until one of
                                 # them moves that far from there

    def note() -> list:
        for x in env.active():
            if env.where(x) < 0 and not env.is_target(x) and x.label not in gone:
                gone.add(x.label)
                used.append("left_bin")
        return strays(env)

    def points() -> dict:
        return {x.label: env.item_verts(x).copy() for x in env.active()}

    def shift(V: dict) -> float:
        return max((float(np.linalg.norm(env.item_verts(x) - V[x.label], axis=1).max())
                    for x in env.active() if x.label in V), default=0.0)

    def tops() -> dict:
        return {x.label: env.item_verts(x)[np.argmax(env.item_verts(x)[:, 2])] for x in env.targets()}

    def start_over() -> None:
        nonlocal acted, misses, takeouts, unblocks, stirs, wides
        acted, misses, takeouts, unblocks, stirs, wides = False, 0, 0, 0, 0, 0
        used.append("start_over")
        failed.clear()
        dug.clear()
        moves.clear()

    while not out:
        yield from wait_settled(pk, list(env.active()), timeout=SETTLE_WAIT)
        if still == "next":
            still = points()
        elif still is not None and shift(still) >= STIR_MOVED:
            still = None
        stray = note()
        if stray and not roomy(env, 0):  # no move fits before their put-back: they go back first
            out = yield from sort_back(pk, b, horizontal)
            used.extend(["put_back"] * (len(stray) - len(strays(env))))
            if out or strays(env) or time_left(env) < OUT_MOVE_S + RETURN_SPARE:
                break
            start_over()
            continue
        if time_left(env) < OUT_MOVE_S + RETURN_SPARE:
            break                    # the time left covers no move
        choice = choose(pk, horizontal, failed, PLAN_PUSH)
        stuck = choice is None or misses >= SINGLE_MISSES
        if horizontal and (choice is None or (stuck and choice[2].push > CLEAR_PUSH)):
            if (yield from rearrange(pk, b, moves, dug, used)):
                acted = True
                if any(env.where(o) < 0 for o in env.targets()):    # a copy came out with what was moved
                    note()
                    out = yield from sort_back(pk, b, horizontal)
                continue
        if not horizontal and slacked and unblocks < UNBLOCKS:
            slacked = False
            unblocks += 1
            if (yield from unblock(pk)):
                acted = True
                used.append("unblock")
                continue
        if choice is None and not horizontal:
            if unblocks < UNBLOCKS:
                unblocks += 1
                if (yield from unblock(pk)):
                    acted = True
                    used.append("unblock")
                    continue
            if knife and wides < WIDES:
                wides += 1
                choice = choose(pk, horizontal, failed, PLAN_PUSH, wide=True)
        if choice is None and not horizontal:
            if stirs < STIRS and still is None:
                stirs += 1
                T = tops()
                if (yield from stir(pk, env.targets())):
                    acted = True
                    used.append("stir")
                    if max(float(np.linalg.norm(p - T[k])) for k, p in tops().items()) < STIR_MOVED:
                        still = "next"
                    continue
            if takeouts < TAKE_OUTS:
                takeouts += 1
                if (yield from take_out(pk, b, failed)):
                    acted = True
                    used.append("take_out")
                    note()
                    out = yield from sort_back(pk, b, horizontal)
                    continue
        if choice is None:           # nothing else left to try: a pinch pushing harder
            choice = choose(pk, horizontal, failed, HARD_PUSH if horizontal else np.inf, wide=True)
        if choice is None:
            if not horizontal and (takeouts < TAKE_OUTS or unblocks < UNBLOCKS or (stirs < STIRS and still is None)):
                continue
            if not acted and not failed:    # nothing moved and no pinch missed since the last start over
                if horizontal and drags < DRAGS and (yield from roll(pk, env.targets(), drag=True)):
                    drags += 1
                    acted = True
                    used.append("drag")
                    continue
                used.append("no_action")    # nothing fits: rest until a utensil moves
                V = points()
                while time_left(env) >= OUT_MOVE_S + RETURN_SPARE and shift(V) < STIR_MOVED:
                    yield from pk.rest(NO_ACTION_WAIT)
            if time_left(env) < OUT_MOVE_S + RETURN_SPARE:
                break                       # the time left covers no move
            start_over()                    # on the pile as it is
            continue
        acted = True
        it, kind, pin = choice
        moved = pk.motion_since(it, pin.station)
        across = kind in ("across", "edge")
        weak = WEAK_N.get(it.kind, 0.0) if not across and misses < WEAK_UNTIL else 0.0
        held = yield from pk.pinch(it, pin, squeeze=None if across else EXTRACT_N, track=True,
                                   track_max=TRACK_ACROSS if across else None, slow_push=across,
                                   push_guard=PUSH_GUARD_N if across else None, give=give_along if across else None,
                                   z_clear=top_of_scene(env) + TRAVEL_OVER, two_stage=across,
                                   held_check=lambda it=it, weak=weak, loose=kind == "end" and it.kind == "knife": (
                                       pk.holds(it) and min(env.pad_force(it)) >= weak) or (loose and slack(env, it)))
        soft = held and not pk.holds(it)     # a knife held with SLACK_N only
        if held and not (yield from firm_hold(pk, it, ACROSS_FIRM_N if across else EXTRACT_N)):
            held = False
            yield from pk.back_off(pin)
        slacked = slacked or (soft and not held)
        if not held:
            if kind == "end" or float(np.linalg.norm(moved())) <= TRACK_ACROSS:
                failed.append(pin.p.copy())
                misses += 1
            continue
        if kind == "end":
            held = yield from extract_along(pk, it, b, direction=UP if horizontal else None)
        else:
            yield from pk.lift(UP, 0.03)
            held = pk.holds(it)
            if held:
                yield from pk.lift(UP, 0.07)
        if not held:
            failed.append(pin.p.copy())
            misses += 1
            slacked = slacked or soft
            yield from let_go(pk, pin.gap)
            yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap)
            continue
        yield from (lay_down(pk, it, guard=PLACE_GUARD_N, follow=True) if kind == "end"
                    else place_on_table(pk, it, guard=PLACE_GUARD_N))
        if held_parts(env):
            yield from let_go(pk, pin.gap)
        note()
        out = yield from sort_back(pk, b, horizontal)
    stray = note()
    if stray:                        # before the expert stops: every utensil but a copy out of the bin goes back
        yield from sort_back(pk, b, horizontal)
        used.extend(["put_back"] * (len(stray) - len(strays(env))))
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. mixed fork n14")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_retrieve_single_utensil_from_bin", *a.tokens])
    from scripts.contactbench.experts._common import make_env

    env = make_env(task, arm=ARM)
    results = []
    for e in range(a.episodes):
        used: list = []
        r = Episode(task, seed=a.seed + e, out=a.out).run(
            lambda env_, pilot_, used=used: policy(env_, pilot_, used), env=env)
        results.append(r)
        print(json.dumps({**r, "fallbacks": used}), flush=True)
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
