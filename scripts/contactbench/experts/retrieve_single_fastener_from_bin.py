"""Scripted expert for ``cb_retrieve_single_fastener_from_bin`` (website task 03) on DexSuite's Franka + UMI.

  0  wait until the fasteners are at rest (``wait_settled``), then plan a pinch on the copies of the target on
     their measured poses, highest first, and take the first that has a clear one: from above or tilted up to
     24 deg, the closing axis at any turn, the pads centred on the fastener's centre of mass, head or shank (a screw
     or bolt standing or leaning steeply also on its upper end), checked with the gripper's own collision hulls
     swept along its approach against the other fasteners and the bin's walls (open, and closed onto the copy),
     2 mm clear of the walls, else MID_WALL, else CLOSE_WALL, and below the rim inside the bin (a finger crosses a
     wall only above the rim: ``fingers_in_bin``), pushing into the others at most PLAN_PUSH;
  1  execute the pinch (over the pre-grasp point, an offset of the arm's that the trim could not follow taken
     into it at once (``settle``), guarded descent, slower for a pinch that pushes into the others from PUSH_ZONE above
     where the fingers first come near one (``two_stage``), the grasp point following the copy's measured motion,
     slow close to a light squeeze with the arm yielding only along the approach and the fingers' width (``give``)
     and the hand following the first pad to touch so that the other one meets the fastener too
     (``close_centred``), the hold checked on both pads and no other fastener on a pad, firmed up to FIRM_N unless
     the copy starts to turn out of the pads (FIRM_SLIP) or the hand feels PINCH_GUARD_N); after a miss the fingers
     open with the hand held where it is measured (``back_off``) and the expert plans again from the new state;
  2  if no copy has a pinch of its own, or SINGLE_MISSES of them missed: take a copy out with the fasteners beside
     it, a pinch that may hold them too (the copy on a pad, the fingers BUNDLE_WALL from the walls); with no pinch
     at all, first push a copy lying against a wall towards the bin's middle with the closed fingers
     (``push_off_wall``), then of the fasteners most in the way of the copies' pinches that only other fasteners
     block (``freeable``) move one lying over a copy away from them, let go in the bin where its footprint keeps
     DIG_SPOT_CLEAR from theirs and from the room those pinches need under the rim, and set on the table only where
     no place does (``dig_out``, up to DIG_OUTS times), else move one lying beside a copy to the far side of the bin
     (``dig``, up to DIGS times; it stays in the bin), never one under a copy (``layer``: taken away, the copy
     sinks); with none of that either, start over on the fill as it is now (the misses and digs counted afresh) if
     anything was tried since the last start; else the round ends: the fasteners out of the bin go back
     (``sort_out``) and a new round plans again with every count afresh (after a round with nothing to try at all,
     once the robot, resting clear of the bin, sees a fastener move MOVED); a move starts only while the time left
     covers it and putting back what is out of the bin (``time_for``: OUT_MOVE_S, and RETURN_S each), and a
     fastener goes onto the table only while it covers putting that one back too;
  3  lift what is held straight up until the copy's lowest point is CLEAR_RIM over the rim (if the copy stayed
     behind, let the rest go back into the bin and plan again), carry it to a free place on the table clear of the
     bin, set it down and let go;
  4  put every fastener out of the bin back into it but one copy on the table (``sort_out``): what came out with
     the copy, held with it or riding on it, is pinched off the table and let go over the bin's middle (one longer
     than the opening is wide turned to lie along the bin); with no copy left out, plan again from step 0; before
     the expert stops (the time left covering no move and putting back what is out, or a fastener that did not go
     back), every fastener but a copy out of the bin is put back the same way;
  5  rest clear of everything: the robot stops and touches nothing (the task checks that one copy rests on the
     table and every other fastener is in the bin).

The kit's fastener bin is 52 x 37 mm inside and 45 mm deep, and the UMI's fingers are 25 mm thick and 33 mm wide
45 mm from their tips (their convex hulls): with the pads 2 mm clear of a 10 mm shank, the fingers fit into the
bin's opening only as far as 12 mm above its floor, at its middle.  The fills (nine or twelve fasteners, two or
three layers) keep copies above that.

    python scripts/contactbench/experts/retrieve_single_fastener_from_bin.py [variant tokens...] [--seed N]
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
    ARM, CLEAR_SELF, CLEAR_WALL, DEG, DIG_CANDIDATES, DIG_CLEAR, DIG_MARGIN, DIG_SPEED, DIG_STEP, DOWN, FIRM_MAX,
    FIRM_SLIP_BACK, FIRM_STEP, GUARD_N, HELD_N, OTHER_N, TIP_ABOVE_TABLE, UP, Clutter, Picker, avoiding, best_pinch,
    bin_candidates, check, clutter_for,
    com_world, depths_upper, dig, drop_spot, exact_fit, first_over, free_candidates, free_preference, highest_first,
    in_opening, in_the_way, let_go, place_on_table, push_path, put_in_bin, top_of_scene, wait_settled)
from scripts.contactbench.experts._common import Episode, Pilot, axis_angle  # noqa: E402

SINGLE_MISSES = 2            # pinches of a copy alone that miss before the copy is taken out with its neighbours
CLEAR_RIM = 0.02             # m, the fastener's lowest point over the rim before it is carried off
CLOSE_WALL = 0.0005          # m, the fingers' clearance from the bin's walls when none fits at MID_WALL (six
                             # fasteners with l7 the target, seed 0: the best pinches on its two copies clear them by
                             # 0.56 and 0.59 mm)
PUSH_GUARD_N = 8.0           # N on the hand that stops a descent planned to push fasteners aside (at 3 N it stopped
                             # on the first one, a bolt beside a nut, seed 1 of nut-n9)
BACK_RIM = 0.003             # m, fasteners lifted with a copy that is not held are lowered to this over the rim and
                             # let go into the bin
BACK_GUARD_N = 5.0           # N on the hand that stops that descent
BACK_OPEN = 0.004            # m, the fingers open by this to let them go (raised 15 mm or more, each finger is 6.7 mm
                             # thinner where it passes the rim, and the walls are 0.5-2 mm from it)
SET_LOW = 0.010              # m, fasteners taken out together are let go this far over the table: they come apart as
                             # they land
RETURNS = 4                  # picks of fasteners off the table to put them back into the bin
RETURN_S = 12.0              # s, putting one back (a pinch off the table, the lift, the carry over the bin, let go):
                             # 8.6 to 10.5 s measured (l7p5-n9, seed 100; l6p5-n9, seed 101)
RETURN_SPARE = 2.0           # s, left over once everything is back, for the robot to come to rest
OUT_MOVE_S = 16.0            # s, a move that may put fasteners on the table (l6p5-n9, seed 101: a dig planned at
                             # 0.5 s set its bolt on the table at 15.8 s)
RETURN_ABOVE = 0.005         # m, a fastener put back is let go over the bin's middle, its lowest point this over the
                             # rim
RETURN_GUARD_N = 5.0         # N on the hand that stops the way over the bin (on a fastener standing out of it)
SETTLE_WAIT = 4.0            # s, the longest the expert waits for the fasteners to come to rest before it plans (at
                             # the start a bolt lying on the pile still slid 7 mm and turned 12 deg over 7 s, seed 1
                             # of l8-n9, and the pinch planned at the start closed beside it)
TRACK = 0.0015               # m, a copy that moves more than this between the plan and the close is planned again
                             # (the grasp point follows its measured motion until then; the pads come down 0.5-2 mm
                             # from it)
FIRM_N = 2.0                 # N per pad the hold is firmed up to before the lift (l7-n12, seed 1: a bolt leaning 37
                             # deg, held with 0.44 and 0.49 N, slid out of the pads as it was lifted from the pile)
AXIS_COST = 2.0              # score per unit of the closing axis along a screw's or bolt's own axis: closed along it,
                             # the pads meet a leaning one at different heights and turn it out of the pinch (l7-n12,
                             # seed 1: a bolt leaning 37 deg, pinched from above 6 mm down its upper end, turned to 46
                             # deg as the pads closed and was left between the fingertips' corners)
COVER_GAIN = 1.0             # score per unit of the fastener's depth between the pads, on top of ``rate``'s
DIGS = 4                     # fasteners moved off the copies of the target (``dig``) when no copy has a pinch of its
                             # own (l7p5-n12, seed 0: the three copies lay under a long bolt, and the only pinches
                             # took others along; pushing down past the bolt stopped at 11 N three times)
DIG_OUTS = 3                 # tries to move a fastener lying over a copy away from it (``dig_out``; each fastener
                             # at most twice, its hold firmed up as a copy's) in a round of the expert's, when no
                             # copy has a pinch of its own, before any lying beside one is moved: let go on
                             # the bin's far side, a long bolt lay over the copies again (l6p5-n12, seed 0: the same
                             # bolt moved seven times in 120 s), so it goes onto the table (``sort_out`` puts it back)
                             # unless a place in the bin keeps it DIG_SPOT_CLEAR from them and from the room their
                             # pinches need there (``pinch_room``; the fingers, 25 mm thick, fill most of the bin's
                             # opening, so in this bin such a place is rare)
DIG_SPOT_CLEAR = 0.003       # m, such a place keeps the footprint of what is moved this far from the copies' and
                             # that room (in the horizontal; ``drop_spot``'s ``clear``): DIG_MARGIN, as from the rim
REST_NEAR = 0.003            # m, a fastener's point within this of a copy's point, in the horizontal, lies over or
                             # under the copy (``layer``)
REST_TOL = 0.002             # m, under it: no higher than this over the copy's lowest point; over it: this or more
                             # over the copy's point there.  Only those over a copy are taken out, and none under one:
                             # with the two bolts the nuts rested on taken out, the nuts sank to the bin's floor (their
                             # lowest points from 8-10 mm to 0.3 mm), out of the fingers' reach (nut-n9, seed 0)
CLOSED_IN = 0.001            # m, a pinch's fingers are also checked against the bin closed this far past the
                             # fastener's width: on a tilted approach the closing fingers move along it too, and one
                             # whose upper part was over the rim came down onto it (l7-n12, seed 1: 12-40 N on the bin
                             # as the fingers closed, the pads on nothing)
PLACE_GUARD_N = 5.0          # N on the hand that ends the set-down on the table (a fastener weighs 0.01-0.03 N)
PLAN_PUSH = 60.0             # a pinch pushes into the fasteners it does not take at most this (``check``'s push, mm
                             # summed over the gripper's points), even when nothing else is left: l7-n9, seed 2, a
                             # take-out pushing 46 held; of 40 pinches planned to push more (every variant, seeds 0-1)
                             # one held, in an episode that failed (l7p5-n9, seed 0), each cost about 7 s and they
                             # pressed the copy deeper into the fill (there its lowest point sank 15 mm over six)
MID_WALL = 0.001             # m, the fingers' clearance from the walls tried after CLEAR_WALL, before CLOSE_WALL: the
                             # arm comes down within 1.5 mm of its target, and fingers planned 0.5 mm from a wall met
                             # it as they closed (l7-n9, seed 1: 5-36 N on the bin, four misses)
BUNDLE_WALL = MID_WALL       # m, the walls' clearance of a take-out pinch (a single pinch may come CLOSE_WALL): one
                             # at 0.5 mm, pushing 57 into the others, came down onto the bin's wall, 43.7 N on the
                             # hand within one control step at 10 mm/s and 64.5 N over 10 ms (l9-n9, seed 2); coming
                             # down at 3 mm/s it still met it at 60.4 N
FIRM_SLIP = 0.5              # the firm-up stops, opening back, once the weaker pad's force falls below this fraction of
                             # the most it reached: pressed harder, a bolt turned out of the pads (l7-n9, seed 1: 0.5
                             # and 0.92 N after the close, 0.0 and 1.25 N after 2.7 mm more)
MOVED = 0.002                # m, with nothing left to try, the robot rests clear of the bin (NO_ACTION_WAIT at a
                             # time) until a fastener moves this far or the time left covers no move
NO_ACTION_WAIT = 2.0         # s
SQUASH = 0.002               # m, a single pinch also takes no other fastener within this of the copy's sides: squeezed,
                             # the pads sink 1.5-2 mm into what they hold (the contacts are soft), and one lying
                             # beside the copy there is pressed too (l7-n9, seed 2: a bolt beside the copy on both
                             # pads with 0.07 and 0.04 N went up with it and fell out of the bin)


WALL_NEAR = 0.003            # m, a copy with no pinch this close to a wall is pushed off it (``push_off_wall``): a pad
                             # needs FASTENER_MARGIN, 1.8 mm, and a fingertip is 2.2 mm thick (l7p5-n9, seed 0: a screw
                             # 1.5 mm from the end wall had no pinch in the bin-aligned frames tilted up to 44 deg)
PUSH_OFF = 0.012             # m, how far towards the bin's middle the closed fingertips push it
PUSH_EDGE = 0.25             # they come down onto its top this fraction of its width off its middle, on the wall's side
PUSH_OVER = 0.004            # m, over its top before they come down
PUSH_TOUCH = 0.003           # m/s, how fast they come down (stopping at GUARD_N)
PUSH_BACK = 0.001            # m, back up once they touch it, before the push
PUSH_SINK = 0.002            # m, and this much lower at the end of the push
PUSH_SPEED = 0.01            # m/s
PUSH_GUARD_END = 8.0         # N on the hand that ends the push
PUSH_TILTS = (0.0, 12.0, -12.0, 24.0, -24.0)   # deg, the closed fingers turned about the bin's other horizontal axis
                                               # (tried in turn until one clears the others and the walls)
PINCH_GUARD_N = 10.0         # N on the hand that ends a firm-up (``GuardedPicker``): with a fastener on both pads it
                             # felt at most 3.4 N after the close and 7.0 N after the firm-up (54 and 60 pinches,
                             # seeds 0-2 of every variant and the failing starts); closed on nothing up to 14.3 and
                             # 27.4 N, and there the firm-up pressed the fingers into the bin, 8.6 to 30.5 N on the
                             # hand (l6p5-n12, seed 0: 53.5 N over 10 ms in all)
TRIM_WINDOW = 0.004          # m, ``Pilot.reach`` takes the error into the trim only within this of the target (a
                             # literal there: _common.py line 230)
TRIM_MAX = 0.010             # m, an error past this after a settle is not taken into the trim: carried trims left the
                             # hand 4.4 and 5.3 mm off its target (l9-n9, seed 1, ``GuardedPicker.settle``)
FREE_N = 0.5                 # N on the hand under which ``Pilot.reach`` counts it in free space (a literal there:
                             # _common.py line 230)


class GuardedPicker(Picker):
    """``Picker`` whose firm-up (``firm_up``) stops once the hand feels PINCH_GUARD_N, whose back-off after a pinch
    (``back_off``) holds the hand where it is measured and whose settle (``settle``) takes into the trim an error it
    could not follow.  The opening itself is ``Picker``'s: stopped at PINCH_GUARD_N too, the fingers left along the
    approach partly open and dragged along the bin's wall (l8-n12, seed 1: 67.3 N over 10 ms)."""

    def firm_up(self, it, newtons: float, step: float = FIRM_STEP, max_close: float = FIRM_MAX,
                slip: float | None = None):
        closed = top = 0.0
        while closed < max_close and min(self.env.pad_force(it)) < newtons:
            if float(np.linalg.norm(self.pilot.hand_force())) > PINCH_GUARD_N:
                break
            f = min(self.env.pad_force(it))
            top = max(top, f)
            if slip is not None and f < slip * top:
                self.gap += min(FIRM_SLIP_BACK, closed)
                break
            self.gap = max(0.0, self.gap - step)
            closed += step
            yield self.pilot.action(self.p, self.q, self.gap)
        yield from self.hold(0.2)

    def back_off(self, pin):
        """``Picker.back_off`` (open, then leave back along the approach) with the hand held where it is measured:
        the target the measured grasp point less the bias and the trim, so that the command is that point.
        ``Picker``'s hold after a stopped descent (``hold_on_hit``: the measured point less the bias) adds the trim
        again: with a trim of 5.9 mm, 5.9 mm under the hand.  Held there while the fingers opened, the hand went 2.2
        mm further down, and a finger's frame, wider where it crosses the rim's plane the lower it is, pressed on the
        bin's rim with 33-37 N for 0.4 s (l9-n9, seed 1: 54.7 N over 10 ms)."""
        self.p = self.pilot.grasp_now() - self.pilot.bias - self.pilot.trim
        yield from super().back_off(pin)

    def settle(self, tol: float = 0.002, timeout: float = 1.5):
        """``Picker.settle``; if the hand then rests TRIM_WINDOW to TRIM_MAX off its target in free space (under
        FREE_N), the error goes into the trim at once and it settles again.  ``Pilot.reach`` takes the error into
        the trim only within TRIM_WINDOW, so a trim carried from a pose where the arm sat otherwise stays (l9-n9,
        seed 1): with a trim of 5.9 mm the hand settled 5.3 mm off a pre-grasp point over the bin and came down
        2.9-3.5 mm under its target; with 5.3 mm, 4.4 mm under the pre-grasp point of a pick off the table, and the
        fingertips, planned 2 mm over the table, met it with 110.8 N over 10 ms."""
        yield from super().settle(tol, timeout)
        e = self.pilot.grasp_now() - self.p - self.pilot.bias
        free = float(np.linalg.norm(self.pilot.hand_force())) < FREE_N
        if free and TRIM_WINDOW <= float(np.linalg.norm(e)) < TRIM_MAX:
            self.pilot.trim = self.pilot.trim - e
            yield from super().settle(tol, timeout)


def give_along(pin) -> list:
    """The directions the arm yields along while the fingers close on a fastener in the bin: the approach and the
    fingers' width, not the closing axis.  Yielding along it the hand moves towards the side the fastener lies off
    centre, and a finger 0.5-2 mm from a wall met it (l7-n9, seed 0: 16-21 N on the bin, 28 N on the hand)."""
    return [pin.a, pin.w]


def fingers_in_bin(pk: Picker, b, H: list) -> bool:
    """Every vertex of the fingers' hulls (``H``: each hull's vertices, world, in the order of the gripper's
    hulls) that is below bin ``b``'s rim is inside its inner footprint at that height.  ``in_opening`` tests only
    the vertices over the bin's outer footprint, so that fingers may pass over its walls above the rim; a finger
    beside the wall below the rim, its pad above the rim on a copy leaning on the wall, passed it and closed onto
    the wall (l6p5-n12, seed 0: 4.3 mm past the wall's outer face, the fingers stopped 10.4 mm apart on nothing, 16 N
    on each finger from the bin and 53.5 N on the hand over 10 ms)."""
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


def pinches(pk: Picker, it) -> list:
    """Pinches on a copy: from above or tilted, the closing axis at any turn (``free_candidates``), and lined up
    with the bin, the pads also centred on its long centre line (``bin_candidates``); the fingertips at or past its
    far side or 6-12 mm past its near side (``depths_upper``).  Only those whose fingers fit into the bin's opening
    CLOSE_WALL from its walls (``in_opening`` with the rim-plane sections) and keep inside the bin below its rim
    (``fingers_in_bin``), open and closed onto the fastener (CLOSED_IN), are kept: the test is the slow part of the
    planning, and every plan below checks them at CLOSE_WALL or more."""
    env = pk.env
    b = env.bins[0]
    cl = clutter_for(env, it)
    out = []
    for pin in free_candidates(pk, it, depths=depths_upper) + bin_candidates(pk, it, b, depths=depths_upper):
        H = pk.grip.hull_vertices(pin.p, pin.a, pin.c, pin.gap)
        if not (in_opening(cl, np.vstack(H), CLOSE_WALL, hulls=H) and fingers_in_bin(pk, b, H)):
            continue
        H = pk.grip.hull_vertices(pin.p, pin.a, pin.c, max(pin.width - CLOSED_IN, 0.0))
        if in_opening(cl, np.vstack(H), CLOSE_WALL, hulls=H) and fingers_in_bin(pk, b, H):
            out.append(pin)
    return out


def open_pinches(pk: Picker, it) -> list:
    """The copy's pinches (``pinches``) that only other fasteners block, at the grasp pose: MID_WALL clear of the
    walls, clear of the copy itself and of the table (what ``dig``ging a fastener out of the way could open); all of
    them if none is."""
    cands = pinches(pk, it)
    cl = clutter_for(pk.env, it)
    keep = []
    for pin in cands:
        f = check(pk.grip, cl, pin, pk.table_z, steps=(0.0,), near=True)
        if f.wall >= MID_WALL and f.self_ >= CLEAR_SELF and f.table >= TIP_ABOVE_TABLE:
            keep.append(pin)
    return keep or cands


def freeable(pk: Picker, it) -> list:
    """The copy's pinches that only other fasteners keep from passing: those of ``open_pinches`` that pass every
    test with no other fastener there (the walls at MID_WALL swept along the approach, ``exact_fit``, the copy and
    the table); none if no pinch is clear of the walls, the copy and the table at the grasp pose.  A ``dig`` counts
    what is in their way and keeps its drop clear of them: where no copy had a pinch of its own, every such pinch
    on the top copy had two to four fasteners between its pads, most often the longest bolts (l9, llong), in eight
    starts (nine fasteners: l6p5 seeds 101 and 103, l7 103, l7p5 100, l8 0, l9 100, nut 0; twelve: l7p5 100); the
    copies under it had none (the walls)."""
    env = pk.env
    cands = open_pinches(pk, it)
    cl = clutter_for(env, it)
    bare = Clutter(cl.walls, np.zeros((0, 3)), cl.target, cl.boxes, None)
    return [pin for pin in cands if check(pk.grip, bare, pin, pk.table_z).ok(MID_WALL)
            and exact_fit(pk.grip, bare, pin, pk.table_z, MID_WALL)]


def squashed(pk: Picker, it, pin) -> bool:
    """Another fastener in the pads' area, down to the fingertips, within SQUASH inside the copy's sides along the
    closing axis (where ``check``'s double-grasp test, which starts 0.5 mm inside them, does not look)."""
    env = pk.env
    g = pk.grip
    for o in env.active():
        if o is it:
            continue
        Q = env.item_surface(o) - pin.p
        A, C, W = Q @ pin.a, np.abs(Q @ pin.c), Q @ pin.w
        if np.any((A > g.pad_a[0]) & (A < g.tip) & (np.abs(W) < g.pad_w) & (C > 0.5 * pin.width - SQUASH)
                  & (C <= 0.5 * pin.width - 0.0005)):
            return True
    return False


def fastener_preference(env, it):
    """``free_preference``, and pinches deeper on the fastener (COVER_GAIN) and, on a screw or bolt, with the closing
    axis across its own axis (AXIS_COST)."""
    base = free_preference(env, it)
    u = env.item_pose(it)[1][:, 0]
    axis = 0.0 if it.kind == "nut" else AXIS_COST

    def f(pin) -> float:
        return base(pin) + COVER_GAIN * pin.cover - axis * abs(float(pin.c @ u))
    return f


def plan(pk: Picker, failed=(), alone: bool = True, max_push: float = PLAN_PUSH, walls=(CLEAR_WALL, MID_WALL),
         bundle_wall: float = 0.0):
    """Over the copies, highest first: the first copy's best pinch that takes no other fastener along (nor
    presses one, ``squashed``), its fingers each of ``walls`` in turn from the walls, as (copy, pinch, False); if no
    copy has one (or not ``alone``), the first copy's best pinch at the last of ``walls`` (or ``bundle_wall``, if
    farther) that may take fasteners beside it along, as (copy, pinch, True); or None.  Either pushes into the
    others at most ``max_push``."""
    env = pk.env
    bundles = None
    for it in highest_first(env, env.targets()):
        cands = pinches(pk, it)
        if not cands:
            continue
        prefer = avoiding(fastener_preference(env, it), list(failed))
        cl = clutter_for(env, it)
        single = [pin for pin in cands if not squashed(pk, it, pin)] if alone else []
        for cw in walls:
            pin = best_pinch(pk.grip, cl, single, pk.table_z, prefer=prefer, clear_wall=cw, max_push=max_push,
                             rim=True)
            if pin is not None:
                return it, pin, False
        if bundles is None:
            pin = best_pinch(pk.grip, clutter_for(env, it, mates=lambda o: True), cands, pk.table_z, prefer=prefer,
                             clear_wall=max(walls[-1], bundle_wall), max_push=max_push, rim=True)
            if pin is not None:
                bundles = (it, pin, True)
    return bundles


def wall_gaps(env, b, it) -> dict:
    """The least gap (m) between ``it`` and each of bin ``b``'s four walls at the height of each of its points:
    {(axis, side): gap}, axis 0 the bin's length, side +1 or -1."""
    P = env.to_bin(b, env.item_verts(it))
    out = {}
    for ax in (0, 1):
        hw = b.geom.half_width(ax, P[:, 2])
        out[(ax, 1)] = float((hw - P[:, ax]).min())
        out[(ax, -1)] = float((hw + P[:, ax]).min())
    return out


def push_off_wall(pk: Picker, b, tried: Counter):
    """Push a copy lying against a wall of bin ``b`` (WALL_NEAR or less) towards the bin's middle, so that the
    fingers fit on both sides of it: highest first, each copy once (``tried``, by label), the closed fingers, the
    closing axis along the push (turned by one of PUSH_TILTS), come down onto its top PUSH_EDGE of its width off its
    middle on the wall's side (from PUSH_OVER at PUSH_TOUCH, stopping at GUARD_N, then PUSH_BACK up), move PUSH_OFF
    towards the bin's middle and PUSH_SINK lower at PUSH_SPEED (stopping at PUSH_GUARD_END) and leave upwards.  The
    start is checked with the fingers' hulls against the other fasteners, and the way down and across
    (``push_path``) with all the gripper's hulls against the walls, 1 mm.  Returns whether a push was made."""
    env = pk.env
    o, Rb = env.bin_pose(b)
    walls = np.vstack([env.bin_surface(bb) for bb in env.bins])
    for it in highest_first(env, env.targets()):
        (ax, side), gap = min(wall_gaps(env, b, it).items(), key=lambda kv: kv[1])
        if tried[it.label] or gap > WALL_NEAR:
            continue
        tried[it.label] += 1
        S = env.to_bin(b, env.item_surface(it))
        lo, hi = float(S[:, ax].min()), float(S[:, ax].max())
        x = 0.5 * (lo + hi) + side * PUSH_EDGE * (hi - lo)
        band = S[np.abs(S[:, ax] - x) < 0.003]
        if not len(band):
            continue
        f = np.zeros(3)
        f[ax], f[1 - ax], f[2] = x, float(band[:, 1 - ax].mean()), float(band[:, 2].max()) + PUSH_OVER
        f0 = o + Rb @ f
        d = -side * Rb[:, ax]
        f1 = f0 + d * PUSH_OFF - UP * (PUSH_OVER + PUSH_SINK)
        X = np.vstack([env.item_surface(x_) for x_ in env.active() if x_ is not it])
        for tilt in PUSH_TILTS:
            R = axis_angle(Rb[:, 1 - ax], tilt * DEG)
            a, c = R @ DOWN, R @ d
            p0, p1 = f0 - a * pk.grip.tip, f1 - a * pk.grip.tip
            if (pk.grip.clearance(X, p0, a, c, 0.0) >= 0.001
                    and min(pk.grip.clearance(walls, p, a, c, 0.0, fingers=False)
                            for p in push_path(p0, p1, PUSH_OVER + 0.004)) >= 0.001):
                q = pk.quat(a, c)
                yield from pk.travel(p0, q, 0.0, z_clear=top_of_scene(env) + 0.03)
                if (yield from pk.guarded(p0 - UP * (PUSH_OVER + 0.004), 0.0, speed=PUSH_TOUCH, guard=GUARD_N)):
                    yield from pk.glide(pk.p + UP * PUSH_BACK, pk.q, 0.0, speed=0.01)
                    yield from pk.guarded(np.array([p1[0], p1[1], min(p1[2], pk.p[2])]), 0.0, speed=PUSH_SPEED,
                                          guard=PUSH_GUARD_END)
                yield from pk.glide(pk.p + UP * 0.06, pk.q, 0.0, speed=0.05)
                return True
    return False


def layer(env, o) -> str:
    """Where fastener ``o`` lies against the copies of the target: "under" one if a point of ``o`` within
    REST_NEAR of the copy's points, in the horizontal, is no higher than REST_TOL over the copy's lowest point (it
    holds the copy up), else "over" one if such a point is REST_TOL or more over the copy's point there, else
    "beside"."""
    W = env.item_surface(o)
    over = False
    for it in env.targets():
        if it is o:
            continue
        V = env.item_surface(it)
        d, k = cKDTree(V[:, :2]).query(W[:, :2], distance_upper_bound=REST_NEAR)
        near = np.isfinite(d)
        if np.any(near & (W[:, 2] < float(V[:, 2].min()) + REST_TOL)):
            return "under"
        over |= bool(np.any(near & (W[:, 2] > V[np.minimum(k, len(V) - 1), 2] + REST_TOL)))
    return "over" if over else "beside"


def lying(where: str):
    """A ``dig`` plan for the fasteners in the way: ``pinches`` on one that lies ``where`` against the copies
    (``layer``), none on the others."""
    def plan_part(pk: Picker, o) -> list:
        return pinches(pk, o) if layer(pk.env, o) == where else []
    return plan_part


def put_back(pk: Picker, pin, rim: float):
    """Lower what is held until its lowest point is BACK_RIM over the rim (if it is higher; stopping at
    BACK_GUARD_N), let it go into the bin and leave upwards."""
    env = pk.env
    held = [o for o in env.active() if max(env.pad_force(o)) > OTHER_N]
    low = min((float(env.lowest(o)[2]) for o in held), default=rim)
    if low > rim + BACK_RIM:
        yield from pk.guarded(pk.p - UP * (low - rim - BACK_RIM), pk.gap, speed=0.03, guard=BACK_GUARD_N)
    yield from let_go(pk, pin.gap, step=BACK_OPEN, tries=2)
    yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
    yield from pk.wait_still(list(env.active()), timeout=2.0)


def keeper(env, out: list):
    """Of the fasteners out of the bin, the copy of the target left there: one resting on the table if any, the
    one farthest from the others; or None."""
    copies = [o for o in out if env.is_target(o)]
    if not copies:
        return None

    def room(o) -> tuple:
        c = com_world(env, o)[:2]
        return env.on_table(o), min((float(np.linalg.norm(com_world(env, x)[:2] - c)) for x in out if x is not o),
                                    default=1.0)
    return max(copies, key=room)


def sort_out(pk: Picker, b, picks: int = RETURNS):
    """Put every fastener out of the bin back into it but one copy of the target (``keeper``): each is pinched off
    the table (planned as on the table, the others in the way), lifted, carried over the bin's middle and let go
    with its lowest point RETURN_ABOVE over the rim (``put_in_bin``, guarded at RETURN_GUARD_N), one longer than the
    opening is wide turned to lie along the bin (let go across it, a long bolt, 43 mm in an opening 37 mm wide, came
    to rest on the rims three times and the episode ended with it out of the bin: nut-n9, seed 2); at most
    ``picks`` picks.  Returns whether a copy is out of the bin."""
    env = pk.env
    failed: list = []
    yield from pk.wait_still(list(env.active()), timeout=2.0)
    for _ in range(picks):
        out = [o for o in env.active() if env.where(o) < 0]
        keep = keeper(env, out)
        if keep is not None:
            c = com_world(env, keep)[:2]
            out.sort(key=lambda o: -float(np.linalg.norm(com_world(env, o)[:2] - c)))
        extra = [o for o in out if o is not keep]
        if not extra:
            break
        choice = first_over(pk, extra, free_candidates, free_preference, failed=failed)
        if choice is None:
            break
        o, pin = choice
        if not (yield from pk.pinch(o, pin, slow_push=True, two_stage=True)):
            failed.append(pin.p.copy())
            continue
        yield from pk.lift(UP, 0.04)
        if pk.holds(o):
            g = b.geom
            along = float(o.hi[0] - o.lo[0]) > 2.0 * min(float(g.half_width(0, g.rim)), float(g.half_width(1, g.rim)))
            yield from put_in_bin(pk, o, b, along=along, above=RETURN_ABOVE, guard=RETURN_GUARD_N)
        else:
            yield from let_go(pk, pin.gap)
            yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
    return keeper(env, [o for o in env.active() if env.where(o) < 0]) is not None


def pinch_room(pk: Picker, cands, below: float, limit: int = DIG_CANDIDATES) -> np.ndarray:
    """The room pinches ``cands`` need (at most ``limit`` of them, evenly spread, as ``in_the_way`` takes them): the
    points of the fingers at the grasp pose and a grid over the pads' area between them, those lower than ``below``
    (world z)."""
    g = pk.grip
    A, W = np.linspace(g.pad_a[0], g.tip, 3), np.linspace(-g.pad_w, g.pad_w, 3)
    out = [np.zeros((0, 3))]
    for pin in cands[::max(1, len(cands) // limit)]:
        grid = [pin.p + x * pin.a + y * pin.c + z * pin.w for x in A
                for y in np.linspace(-0.5 * pin.gap, 0.5 * pin.gap, 7) for z in W]
        X = np.vstack([g.world(pin.p, pin.a, pin.c, pin.gap, near=True), np.array(grid)])
        out.append(X[X[:, 2] < below])
    return np.vstack(out)


def clear_spot(env, b, held, copies, clear: float, avoid=None):
    """As ``drop_spot`` (of a DIG_STEP grid over bin ``b``'s opening that keeps the footprint of the parts ``held``
    DIG_MARGIN inside the rim, the point farthest from ``copies``, bin frame x and y), only the points where that
    footprint, moved there, keeps ``clear`` (m) from the copies' footprints and from the world points ``avoid``
    (``pinch_room``), in the horizontal; None if there is none."""
    g = b.geom
    P = env.to_bin(b, np.vstack([env.item_verts(o) for o in held]))
    half = 0.5 * (P.max(0) - P.min(0))
    lim = [max(0.0, float(g.half_width(ax, g.rim)) - float(half[ax]) - DIG_MARGIN) for ax in (0, 1)]
    xs = np.arange(-lim[0], lim[0] + 1e-9, DIG_STEP) if lim[0] > 0 else np.zeros(1)
    ys = np.arange(-lim[1], lim[1] + 1e-9, DIG_STEP) if lim[1] > 0 else np.zeros(1)
    G = np.array([(x, y) for x in xs for y in ys])
    C = np.array([env.to_bin(b, com_world(env, o))[0][:2] for o in copies]) if copies else np.zeros((1, 2))
    far = np.linalg.norm(G[:, None, :] - C[None, :, :], axis=2).min(1)
    if copies:
        K = [env.to_bin(b, env.item_verts(o))[:, :2] for o in copies]
        if avoid is not None and len(avoid):
            K.append(env.to_bin(b, avoid)[:, :2])
        tree = cKDTree(np.vstack(K))
        Q = P[:, :2] - 0.5 * (P.min(0) + P.max(0))[:2]
        ok = np.array([bool(np.isinf(tree.query(Q + p, distance_upper_bound=clear)[0]).all()) for p in G])
        if not ok.any():
            return None
        far = np.where(ok, far, -np.inf)
    return G[int(np.argmax(far))]


def dig_out(pk: Picker, b, plan_copy, plan_part, prefer, tried: Counter, spot_clear: float,
            clear_walls=(CLEAR_WALL,), tries: int = 2, max_push: float = np.inf, table: float | None = None,
            place_guard: float | None = None, **pinch):
    """``dig`` (``_bins``) for a fastener lying over a copy, let go where the copies stay pinchable: of the parts in
    the way of the copies' pinches (``plan_copy(pk, copy)``, ``in_the_way``; with none planned, those lying over a
    copy), the one in the way of the most that is not a copy, was tried fewer than ``tries`` times before
    (``tried``, by label) and has a clear pinch of its own (``plan_part(pk, part)``, ``prefer(env, part)``, the
    fingers each of ``clear_walls`` in turn from the walls, pushing into the others at most ``max_push``; other
    parts that are not copies may come along) is pinched (``pinch``: ``Picker.pinch``'s keywords), lifted until
    what is held and the fingers are DIG_CLEAR over the rim, carried over the place in the bin where its footprint
    keeps ``spot_clear`` (m) from the copies' and from the room their pinches need under the rim (``pinch_room``,
    ``clear_spot``) and let go (``let_go``).  With no such place: ``table`` (m), lifted until its lowest point is
    this over the rim and set down on a free place on the table (``place_on_table``, guarded at ``place_guard``),
    out of the copies' way for good (the expert puts it back later); ``table`` None, let go over the place in the
    bin farthest from the copies (``drop_spot``).  Returns whether one was tried."""
    env = pk.env
    copies = env.targets()
    rim = float(env.bin_pose(b)[0][2] + b.geom.rim)

    def mates(it, o) -> bool:
        return not env.is_target(o)
    plans = [plan_copy(pk, it) for it in copies]
    count: Counter = Counter()
    for it, cands in zip(copies, plans, strict=True):
        count.update(in_the_way(pk, it, cands))
    if not count:
        for it in copies:
            V = env.item_verts(it)
            for o in env.active():
                if o is not it and not env.is_target(o):
                    W = env.item_verts(o)
                    near = np.linalg.norm(W[:, None, :2] - V[None, ::8, :2], axis=2).min(1) < 0.008
                    if np.any(near & (W[:, 2] > float(V[:, 2].max()) - 0.002)):
                        count[o.label] += 1
    for lab, _ in count.most_common():
        o = next((x for x in env.active() if x.label == lab), None)
        if o is None or env.is_target(o) or tried[lab] >= tries:
            continue
        cands, cl = plan_part(pk, o), clutter_for(env, o, mates=lambda x, o=o: mates(o, x))
        pin = None
        for cw in clear_walls:
            pin = best_pinch(pk.grip, cl, cands, pk.table_z, prefer=prefer(env, o), clear_wall=cw, max_push=max_push,
                             rim=True)
            if pin is not None:
                break
        if pin is None:
            continue
        tried[lab] += 1
        if not (yield from pk.pinch(o, pin, mates=mates, **pinch)):
            return True
        held = [x for x in env.active() if max(env.pad_force(x)) > OTHER_N] or [o]
        room = np.vstack([pinch_room(pk, cands, rim) for cands in plans])
        spot = clear_spot(env, b, held, copies, spot_clear, avoid=room)
        if table is not None and spot is None:
            yield from pk.lift(UP, max(0.03, rim + table - min(float(env.lowest(x)[2]) for x in held)))
            if pk.holds(o, mates):
                several = len([x for x in env.active() if max(env.pad_force(x)) > OTHER_N]) > 1
                yield from place_on_table(pk, o, low=0.010 if several else 0.003, guard=place_guard)
            yield from let_go(pk, pin.gap)
            yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap, speed=0.05)
            return True
        low = min(min(float(env.lowest(x)[2]) for x in held),
                  pk.grip.lowest(pk.pilot.grasp_now(), pk.approach(), pk.closing(), pk.gap))
        yield from pk.lift(UP, max(0.0, rim + DIG_CLEAR - low))
        if pk.holds(o, mates):
            held = [x for x in env.active() if max(env.pad_force(x)) > OTHER_N] or [o]
            P = env.to_bin(b, np.vstack([env.item_verts(x) for x in held]))
            here = 0.5 * (P.min(0) + P.max(0))
            to = clear_spot(env, b, held, copies, spot_clear, avoid=room)
            if to is None:
                to = drop_spot(env, b, held, copies)
            d = env.from_bin(b, np.array([to[0], to[1], here[2]]))[0] - env.from_bin(b, here)[0]
            yield from pk.guarded(pk.p + d, pk.gap, speed=DIG_SPEED, guard=GUARD_N)
        yield from let_go(pk, pin.gap)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
        yield from pk.wait_still(list(env.active()), timeout=2.0)
        return True
    return False


def time_left(env) -> float:
    """Seconds left in the episode."""
    return (float(env.horizon) - float(env._t[0])) * env.control_dt


def strays(env) -> list:
    """The fasteners out of the bin that must go back: all of them but one copy of the target (``keeper``)."""
    out = [o for o in env.active() if env.where(o) < 0]
    keep = keeper(env, out)
    return [o for o in out if o is not keep]


def bundle_on_pads(env, it) -> bool:
    """A take-out pinch holds: the copy ``it`` on a pad, and both pads on fasteners (HELD_N)."""
    f = np.array([env.pad_force(o) for o in env.active()], float)
    return max(env.pad_force(it)) >= HELD_N and bool(np.all(f.max(0) >= HELD_N))


def held_parts(env) -> list:
    """The fasteners on a pad (more than OTHER_N)."""
    return [o for o in env.active() if max(env.pad_force(o)) > OTHER_N]


def policy(env, pilot: Pilot, used: list | None = None):
    """The expert; ``used`` (a list) is given the name of each step-2 fallback tried ("take_out", "push_off_wall",
    "dig_out", "dig"), "start_over" for each start over, "round" for each new round, "no_action" each time nothing
    was left to try, "left_bin" for each fastener but the copies that was out of the bin at some point and
    "put_back" for each one put back at the end of a round or before the stop."""
    pk = GuardedPicker(env, pilot, hold_on_hit=True)
    b = env.bins[0]
    rim = float(env.bin_pose(b)[0][2] + b.geom.rim)
    walls = (CLEAR_WALL, MID_WALL, CLOSE_WALL)
    failed: list = []            # grasp points of pinches that missed, planned around afterwards
    dug: Counter = Counter()     # fasteners tried to move off the copies, by label
    taken: Counter = Counter()   # fasteners tried to take out onto the table, by label
    pushed: Counter = Counter()  # copies pushed off a wall, by label
    digs = misses = outs = 0
    acted = False                # something was tried since the start (or the last start over)
    tried = False                # something was tried since the round began
    out = False                  # a copy is out of the bin
    gone: set = set()            # the fasteners but the copies seen out of the bin, by label
    used = [] if used is None else used

    def note() -> list:
        for o in env.active():
            if env.where(o) < 0 and not env.is_target(o) and o.label not in gone:
                gone.add(o.label)
                used.append("left_bin")
        return strays(env)

    def time_for(new: int) -> bool:
        """The time left covers a move that may put ``new`` fasteners on the table, and putting back those and the
        fasteners out of the bin."""
        return time_left(env) >= OUT_MOVE_S + RETURN_S * (len(strays(env)) + new) + RETURN_SPARE

    def points() -> dict:
        return {o.label: env.item_verts(o).copy() for o in env.active()}

    def shift(V: dict) -> float:
        return max((float(np.linalg.norm(env.item_verts(o) - V[o.label], axis=1).max())
                    for o in env.active() if o.label in V), default=0.0)

    while not out:
        yield from wait_settled(pk, list(env.active()), timeout=SETTLE_WAIT)
        note()
        end = not time_for(0)        # the time left covers no move (and putting back what is out)
        choice = None
        if not end:
            choice = plan(pk, failed, alone=misses < SINGLE_MISSES, walls=walls, bundle_wall=BUNDLE_WALL)
            if choice is None and misses >= SINGLE_MISSES:
                choice = plan(pk, failed, walls=walls, bundle_wall=BUNDLE_WALL)
        if not end and choice is None and (yield from push_off_wall(pk, b, pushed)):
            acted = True
            used.append("push_off_wall")
            continue
        if not end and choice is None and outs < DIG_OUTS:
            outs += 1
            if (yield from dig_out(pk, b, freeable, lying("over"), fastener_preference, taken,
                               clear_walls=(CLEAR_WALL, MID_WALL), tries=2, max_push=PLAN_PUSH,
                               table=CLEAR_RIM if time_for(1) else None, spot_clear=DIG_SPOT_CLEAR,
                               place_guard=PLACE_GUARD_N, slow_push=True, push_guard=PUSH_GUARD_N, track=True,
                               track_max=TRACK, firm=FIRM_N, firm_slip=FIRM_SLIP, give=give_along, centre=True,
                               two_stage=True)):
                acted = True
                used.append("dig_out")
                continue
        if not end and choice is None and digs < DIGS:
            digs += 1
            if (yield from dig(pk, b, freeable, lying("beside"), fastener_preference, dug,
                               clear_walls=(CLEAR_WALL, MID_WALL), max_push=PLAN_PUSH, slow_push=True,
                               push_guard=PUSH_GUARD_N, track=True, track_max=TRACK, give=give_along, centre=True,
                               two_stage=True)):
                acted = True
                used.append("dig")
                continue
        if not end and choice is None and acted:
            acted, digs, misses, tried = False, 0, 0, True      # start over on the fill as it is now
            used.append("start_over")
            failed.clear()
            dug.clear()
            pushed.clear()
            continue
        if choice is None:           # the round ends: what is out goes back, and a new round plans again
            stray = note()
            if stray:
                yield from sort_out(pk, b, picks=RETURNS + len(stray))
                used.extend(["put_back"] * (len(stray) - len(strays(env))))
            elif not end and not (tried or acted):  # a round with nothing to try: rest until a fastener moves
                used.append("no_action")
                V = points()
                while time_for(0) and shift(V) < MOVED:
                    yield from pk.rest(NO_ACTION_WAIT)
            if strays(env) or not time_for(0):
                break                # the time left covers no move
            acted, digs, misses, outs, tried = False, 0, 0, 0, False
            used.append("round")
            failed.clear()
            dug.clear()
            pushed.clear()
            taken.clear()
            continue
        acted = True
        it, pin, bundle = choice
        moved = pk.motion_since(it, pin.station)
        used.extend(["take_out"] if bundle else [])
        if bundle:                   # no pinch of the copy alone: take it out with what comes along
            held = yield from pk.pinch(it, pin, slow_push=True, push_guard=PUSH_GUARD_N, give=give_along,
                                       held_check=lambda it=it: bundle_on_pads(env, it), centre=True,
                                       two_stage=True)
        else:
            held = yield from pk.pinch(it, pin, slow_push=True, push_guard=PUSH_GUARD_N, track=True,
                                       track_max=TRACK, firm=FIRM_N, firm_slip=FIRM_SLIP, give=give_along,
                                       centre=True, two_stage=True)
        if not held:
            if float(np.linalg.norm(moved())) <= TRACK:     # (a copy that moved away is planned again)
                failed.append(pin.p.copy())
                misses += not bundle
            continue
        yield from pk.lift(UP, max(0.03, rim + CLEAR_RIM - float(env.lowest(it)[2])))
        if float(env.lowest(it)[2]) < rim or max(env.pad_force(it)) < OTHER_N:
            yield from put_back(pk, pin, rim)       # the copy stayed behind: what came up goes back
            failed.append(pin.p.copy())
            misses += not bundle
            continue
        yield from place_on_table(pk, it, low=SET_LOW if bundle or len(held_parts(env)) > 1 else 0.003,
                                  guard=PLACE_GUARD_N)
        if held_parts(env):          # still on a pad after the release
            yield from let_go(pk, pin.gap)
        note()
        out = yield from sort_out(pk, b, picks=RETURNS + outs)
    stray = note()
    if stray:                        # before the expert stops: every fastener but a copy out of the bin goes back
        yield from sort_out(pk, b, picks=RETURNS + len(stray))
        used.extend(["put_back"] * (len(stray) - len(strays(env))))
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. nut n9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_retrieve_single_fastener_from_bin", *a.tokens])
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
