"""Scripted expert for ``cb_sort_utensils`` (website task C04) on DexSuite's Franka + UMI.

A utensil type gets its sorting bin when its first utensil is put away: the empty bin nearest the robot's base, or
a bin that already holds utensils of that type only (one fell in there; ``Homes``).  Until every utensil is in its
type's bin, each round picks one:

  0  a utensil standing in a bin (the pile, or a wrong bin): a pinch on its upper end (``upper_candidates``: the
     approach down its axis or blended towards straight down, the closing axis at any turn about it or square to its
     body's faces, the fingertips 12-56 mm past its end), checked with the gripper's own collision surface swept
     along the approach against the other utensils and the bins.  A utensil of the same type may be pinched along
     with it (``same``: it goes to the same bin).  Ranked by ``deep_preference`` (along its axis, deep on its end,
     the closing axis square to it; less ``kind_cost``, by how such pinches came out of the pile in earlier runs: a
     spoon 56 mm deep across its handle, a fork 12 mm deep across its tines' tips with the approach down its axis
     (TIP_SLANT) or 56 mm deep across its head, a knife or a chopstick across less than 8 mm), less ``squeeze_cost``
     (another utensil where the squeezed pads reach) and less ITEM_FAIL_COST per failed pick of that utensil, so
     that the others go first; the opening grows by SELF_MARGIN per descent that stopped on the utensil itself, and
     pinches on the line of a descent that stopped, or of a pull that lost the utensil with the same closing axis,
     count against it (``best_standing``, ``line_cost``); pinches that bring link 7 within BASE_NEAR of the arm's
     shoulder are left out (the elbow folds to its limit there and the forearm meets the arm's base: ``base_dist``),
     as are pinches less than PILE_CLEAR clear of the other utensils and those with the approach ARM_PILE_TILT or
     more from straight down and the arm's last links not clear of the bins and the other utensils at the grasp or
     pre-grasp point (``pile_rules``, ``arm_free``), and, here and in 3, those that bring link 7's own hull within
     LINK7_CLEAR of a bin or another utensil at the grasp or pre-grasp point or on the way between (``link7_rule``);
     a utensil whose pinch was not taken DEPRIO_SKIPS times with the hand off it (OFF_XY) since the scene last
     changed is picked only when nothing else can be;
  1  pinch it (``grab``: there with every move guarded, first up from among the parts (slowly at first), over the
     parts and bins on the way (``path_clear``), down to the pre-grasp point only with the arm over it and on only
     with the hand there (``carry``, OFF_XY), a guarded descent following its measured motion (slowly where the
     gripper passes near another part or a bin, ``near_along``), close (guarded: with the hand feeling
     CLOSE_GUARD_N the fingers open and back off, and the pick has failed, ``close_guarded``); a spoon, fork or
     chopstick with a pad then pressing under WEAK_N is let go at once, as such pinches nearly always lost it on
     the pull; firm up to EXTRACT_N per pad but no further once either pad presses FIRM_CAP_N, both pads checked;
     a pinch let go is opened back to its planned opening and left as in 2, the fingers backed out past the upper
     ends of the utensils around, ``leave``) and pull it out along its axis (``pull_out``), guarded on the force on
     the hand, on the robot pressing a utensil not in the hand (PRESS_N) and on the utensil's slip and turn in the
     pads (firmed up and pulled again), and on another utensil rising with it (lowered back and let go: that one
     is caught on it);
  2  put it away (``put_away``; a fork or a spoon hanging STRAIGHT_TILT off the vertical is first turned to hang
     upright, slowly and over the bin it came from, ``straighten``): a pocket in its bin for everything in the hand
     (``pocket_for``: each held utensil's lower end inside the bin's opening, the most clearance from what is
     already in, the gripper clear of the other parts all the way down; with a level approach the arm's last links
     clear of the bins and parts there and link 7 within the arm's reach: ``arm_free``, ``shoulder_dist``), carried
     over everything (every move guarded, the last 5 cm down slowly), planned again over the bin if it swung in the
     pads on the way, lowered in and let go only with every lower end in the bin (``put_in``); the fingers open past
     their measured opening, are moved off a utensil still caught on one and back out past the upper ends of the
     utensils around (``leave``, ``free_fingers``).  With no pocket for it as it hangs, or with the arm not taking
     it where the pocket wants it (unless far off), it is turned to hang upright and tried again, then stood back in
     the pile bin, and failing that set on the table with guarded moves to be picked again (``set_down``; one stood
     up from the table is turned back to lying and laid there, ``lay_back``);
  3  when no standing utensil has a pinch, one outside the bins (``pick_loose``, up to LOOSE_TRIES each, the fewest
     tries and then the nearest first): leaning steeply on a bin, pinched on its upper end as in 0 with the gripper
     closed on it CLOSE_WALL clear of the bins all along the pull (``pull_clear``) and pulled up its axis, guarded
     as a pull is (``pull_loose``); lying, pinched across it from above near its centre of mass (a spoon or a fork
     on its handle rather than its head), lifted, carried lying towards its bin, turned upright on the way, at most
     STAND_R from the robot's base, with the wrist beside it (``stand_sideways``), and put away as in 2, or, with
     the arm lagging the pose it was stood up in by STAND_LAG, stood in the pile bin to be pinched on its upper end
     from there;
  4  with neither, the upper end of a standing utensil is nudged sideways (``stir``) and the round planned again;
     after three stirs, or a stir with nothing to nudge, a pinch as in 0 but only PILE_CLEAR_LOW clear of the other
     utensils is taken before the policy gives up.

Once all eight are sorted the hand rests clear of everything and still, and the episode ends; if a utensil moves
out of its bin meanwhile, the work goes on.  The expert's trace (logger ``cb.sort_utensils``, off by default) says
why each pick, pull or put failed.

    python scripts/contactbench/experts/sort_utensils.py [--seed N] [--episodes N] [--out DIR] [--trace DIR]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, CLEAR_WALL, DEG, DESCEND_SPEED, EXTRACT_N, FIRM_MAX, FIRM_STEP, GUARD_N, HELD_N, OPEN_MARGIN, OTHER_N,
    POCKET_FOLLOW, POCKET_GUARD_N, POCKET_WALL, SQUEEZE_N, STAND_SETTLE_S, STAND_TURN_S, SWEEP, THIN, TRACK_MAX,
    TRAVEL_SPEED, UP, VIA_HOME, WRIST_MAX, Picker, avoiding, candidates, check, clutter_for, depths_top,
    exact_fit, frames_axial, grip_world, in_opening, lying_candidates, lying_preference, quat_angle, rate, stand_up,
    standing_preference, stir, table_spot, tilt_of, top_station, up_axis, yaw_onto)
from scripts.contactbench.experts._common import Episode, Pilot, axis_angle, mat_to_quat, quat_to_mat, unit  # noqa: E402

ROUNDS = 48                  # actions before giving up
LOOSE_TRIES = 8              # picks of a utensil outside the bins
INSERT_DEPTH = 0.045         # m, a utensil's lowest point under the rim of its bin when let go (at most)
INSERT_ABOVE = 0.015         # m, its lowest point over the rim where the descent into the bin starts
INSIDE = 0.01                # m, a utensil is let go only with its lowest point this far under the rim, in the bin
OVER = 0.03                  # m, the fingertips over everything on the way to a utensil outside the bins
LEANING = 60.0 * DEG         # a utensil outside the bins whose axis is closer than this to the vertical leans
REACH_R = 0.66               # m, the farthest a pinch on the table is from the robot's base (horizontally)
LOOSE_LIFT = 0.05            # m, a leaning utensil pinched on its upper end is pulled this far up its axis
LOOSE_SPEED = 0.05           # m/s, at this speed, guarded (``pull_loose``): lifted unguarded, 30 mm at 0.05 m/s and
                             # the rest at 0.15 m/s, a fork leaning on a bin's outer wall, pinched on its upper end
                             # after a weak close, slipped out of the pads, and a pad then struck the bin with 196 N
                             # (162.2 N over 10 ms and 185.1 N raw at the wrist; a debug start on seed 0)
LOOSE_LAG = 0.008            # m, the hand this far behind the pull's target stops it (it runs about 5 mm behind at
                             # LOOSE_SPEED)
LOOSE_EASE = 0.004           # m, how far at most the hand then eases back down the axis (as in ``pull_out``)
STRAIGHTEN_S = 2.0           # s, the least time the turn that makes a held utensil hang upright takes
POCKET_REACH = 0.68          # m, the farthest the grasp point goes from the robot's base to lower a utensil in
CARRY_SPEED = 0.18           # m/s, carrying a utensil held by its upper end
FREE_SPEED = 0.28            # m/s, the hand moving with nothing in it
PULL_GUARD_N = 8.0           # N, a pull out of a bin stops once the force on the hand changes by this (a jam): at
                             # 2.5 N a fork pinched in the pile tripped it within 2 mm three times (3.4-5.9 N) and was
                             # left there (v2, seed 0), where pulled unguarded such forks came out
PULL_SLIP = 0.004            # m, or once the utensil has slid this far in the pads
PULL_TRIES = 3
PULL_PIVOT = 5.0 * DEG       # the utensil turning this far in the pads stops a pull
PULL_SLOW, PULL_SLOW_FOR, PULL_FAST = 0.03, 0.04, 0.06   # m/s for the first m, then m/s
STAND_DEPTHS = (0.012, 0.018, 0.026, 0.034, 0.045, 0.056)   # m, the fingertips past a standing utensil's upper end
CLOSE_WALL = 0.0005          # m, the fingers' clearance from the walls when none fits at CLEAR_WALL
LYING_FIRM_N = 3.0           # N per pad a utensil pinched lying is firmed up to before it is lifted
SET_LOW = 0.015              # m, a utensil being set down is carried with its lowest point this far over the table
SET_TIP = 30.0 * DEG         # and tipped this far towards lying before it is let go
SQUEEZE_IN = 0.0012          # m, how far a squeezed pad goes into the part's section: chopsticks and knives firmed
                             # up to 5 N per pad were held 0.4-1.1 mm into them each side, spoons 0.2-0.4 mm (v6)
SQUEEZE_COST = 1.5           # score of a pinch with another utensil in the pads' footprint within that of the part
DRAG_RISE = 0.02             # m, another utensil rising this much during a pull is being dragged up with it (a
                             # spoon lifted 25-38 mm by a fork's pulls fell out of the pile bin, v7 seed 100)
RELEASE_N = 0.1              # N, a utensil still pressing a pad this much after the fingers opened is caught on them
SELF_MARGIN = 0.0015         # m, the opening's margin grows by this per descent stopped on the utensil itself
ITEM_FAIL_COST = 0.7         # score per failed pick of a utensil, when choosing which utensil to pick
INSERT_SPEED = 0.045         # m/s, lowering a utensil into its bin
POCKET_DRIFT = 0.012         # m, a descent into a bin stops if the lowest point is this far off the pocket over the rim
REPLAN_OFF = 0.006           # m, the pocket is planned again over the bin if the lowest point is this far off it
STAND_R = 0.52               # m, a utensil picked lying is stood up at most this far from the robot's base (on the
                             # way to its bin): stood up over its bin, 0.65 m out, the arm stayed 23 deg short of the
                             # turn and then strayed 150-200 mm from the pockets' poses, hitting at 39-81 N (v7 seeds
                             # 2, 106)
TRANSIT_GUARD_N = 8.0        # N, the force on the hand that stops a carry's moves across
FIRM_CAP_N = 8.0             # N, firming up a hold stops once a pad presses this (or the hand feels it): with one pad
                             # on the part and the other off it, closing on pushed a fork with 29 N and a spoon with
                             # 15 N into what was behind them (v6 seeds 109, 102)
WEAK_N = {"fork": 1.5, "spoon": 1.5, "chopstick": 0.5}   # N, a standing utensil whose weaker pad (each pad on it or
                             # on its mate) presses less than this after the close is let go at once: of the pulls in
                             # the v6-v8 traces such forks came out 3 times in 40, spoons 4 in 16, chopsticks none in
                             # 4 (knives under 0.5 N 4 in 6: pulled)
WEAK_UNTIL = 4               # failed picks of a utensil after which a weak pinch on it is pulled all the same
SELF_LINE_COST = 1.0         # score per descent that stopped on the utensil itself along a pinch's approach line
STAND_LAG = 0.03             # m, a utensil stood up with the hand this far off its pose goes into the pile bin
FAR_OFF = 0.04               # m, a utensil this far off its pocket over its bin is not turned upright and tried again
PATH_NEAR = 0.05             # m, the parts this near the way across to a pinch (horizontally) are cleared by OVER
PATH_SKIP = 0.04             # m, but not those this near the pinch's pre-grasp point (the approach is planned there)
LAST_DOWN = 0.05             # m, the last of a carry's way down to a pocket, taken at LAST_SPEED
LAST_SPEED = 0.05            # m/s
OFF_XY = 0.02                # m, a hand this far off its target horizontally where a carry's moves across end has
                             # not got there, and the way down is not taken (``carry``); nor is a pinch with the hand
                             # this far off its pre-grasp point after the settle (``grab``).  The arm stopped 31 mm
                             # short of a knife's pre-grasp point 0.58 m out, the way down went 60 mm in 0.25 s and
                             # the hand came down on the knife's top while it caught up, pressing on it at 24 N in
                             # the unguarded settle and the glide after it (31 N, 41.5 N raw, seed 107, where the
                             # hand ended 27-162 mm off in six carries).  A move that gets there ends within LAG_MAX
                             # of it (``Picker.glide`` waits for the arm)
ARM_BACK = 0.30              # m, the arm behind the wrist along its axis with a level approach (link 7 to 0.06,
                             # link 6 0.04-0.19, the forearm on to 0.36: their AABBs, the open hand at five poses)
ARM_R = 0.12                 # m, how far they reach from that axis (link 6 up to 0.14 on one side)
ARM_CLEAR = 0.01             # m, their clearance from the bins and the other parts where a utensil is let go
ARM_TILT = 45.0 * DEG        # an approach this far from straight down has the arm checked (``arm_free``); nearer
                             # it, the arm is over the hand (no arm link touched anything in 12 of 13 v11 runs)
TIP_SLANT = 10.0 * DEG       # a fork's pinch on its tines' tips (12 mm deep) with the approach this far off its axis
TIP_COST = 2.1               # counts this much more against it: the pads hold only the tines' last millimetres, and a
                             # fork so pinched 16 deg off its axis slid out of them as it was turned upright (v13 seed
                             # 0)
STRAIGHT_SPEED = 0.08        # m/s, the raise and the move over its bin before that turn (a fork turned upright 0.09 m
                             # outside the pile bin slid out of the pads and came to rest between two sorting bins,
                             # where no pinch reaches it, v13 seed 0)
STRAIGHT_TILT = 15.0 * DEG   # a fork or a spoon hanging this far off the vertical is turned upright before it is
                             # carried to its bin: a fork pinched on its tines' tips hanging 30 deg off turned out of
                             # the pads on the way down to its pocket and fell beyond reach (v12 seed 0; a spoon fell
                             # on the way, v12 seed 107)
SHOULDER = np.array([0.0, 0.0, 0.333])   # m, the arm's shoulder (joint 2's axis), over the robot's base
LINK7_BACK = 0.2604          # m, link 7's origin behind the grasp point along the approach (the grasp point 0.1534 m
                             # past the hand's mount, the mount 0.107 m past link 7)
LINK7_CLEAR = CLOSE_WALL     # m, link 7's own hull (rigid with the hand) from the bins and the other utensils at a
                             # pinch's grasp and pre-grasp points and on the way between (SWEEP, ``link7_rule``): the
                             # planner checks the gripper's hulls, and a loose pick of spoon_1, leaning 55 deg on the
                             # pile bin from outside it, came down with link 7 onto the handle of knife_1 standing in
                             # its sorting bin, 8 mm into it for 6.2 s and up to 163 N, the wrist reading 0 N (seed
                             # 125)
BASE_NEAR = 0.30             # m, the least distance from the shoulder to link 7's origin for a pinch (at the grasp
                             # and pre-grasp points): a knife pinched down its axis, leaning towards the base, had it
                             # at 0.24-0.26 m, the elbow at its limit and the forearm on link 1 with up to 1659 N,
                             # unseen by the wrist's force sensor (v12 seed 0)
BASE_SOFT = 0.34             # m, pinches with it nearer than this score up to BASE_COST less
BASE_COST = 1.0
LEVEL_NEAR = 0.34            # m, the same with a level approach (a part stood up from the table), for a pocket or a
LEVEL_FAR = 0.70             # stand-up: nearer, the arm folded onto itself (link 1 and link 0 on the forearm at
                             # 0.23-0.28 m, v12 seed 106); farther, out of the arm's reach (the shoulder to the wrist
                             # is at most 0.70 m)
SWEEP_CLEAR = 0.004          # m, the gripper's clearance from the other parts on its way down into a pocket
SWEEP_UP = 0.15              # m, how far above the pocket's pose that is checked
NEAR_CLEAR = 0.005           # m, the gripper this near another part or a bin on its way down to a pinch: the descent
NEAR_ZONE = 0.008            # comes down at NEAR_SPEED from this far before that point on (at DESCEND_SPEED, 2 mm per
NEAR_SPEED = 0.02            # control step, it met a knife beside a fork with 23 and 47 N and the pile bin's wall
                             # with 25 and 44 N before the 3 N guard could stop it, v10 seeds 107 and 108)
PILE_CLEAR = 0.002           # m, the least clearance from the other utensils of a pinch on one standing in a bin
                             # (``pile_rules``): planned 0.95 mm clear of them, the close on spoon_1 put a pad on
                             # spoon_0, 46.7 N over 10 ms and 73.2 N raw (seed 107)
PILE_CLEAR_LOW = 0.0004      # m, where no pinch passes PILE_CLEAR and the policy would otherwise stop (three
                             # stirs made, or a stir with nothing to nudge), a pinch this clear of the other
                             # utensils is taken: the least clearance a close was measured at, twice (chopstick_0
                             # and knife_1, seed 111), both held with the hand at 5.3 N or less
CLOSE_GUARD_N = 8.0          # N, the net force on the hand that stops the close of such a pinch (``close_guarded``)
ARM_PILE_TILT = 30.0 * DEG   # such pinches with the approach this far from straight down or more have the arm's last
                             # links checked at the grasp and pre-grasp points (``arm_free``, the utensil itself left
                             # out): pinching spoon_0 on the pile bin's far side, 54 deg from straight down with link
                             # 7 0.72 m from the shoulder, link 7 met knife_1 standing in its bin at 46.9 N, unseen
                             # by the wrist's sensor (seed 107).  Checked at all 64 pinches of seeds 2 and 107, the
                             # test failed 10 of the 55 under 30 deg, none of which touched the arm (the nearest part
                             # 98-130 mm from its axis, against ARM_R + ARM_CLEAR), and 7 of the 9 from 30 deg on
DEPRIO_SKIPS = 2             # pinches of a utensil not taken with the hand off them (OFF_XY) since the scene last
                             # changed, after which it is picked only when nothing else can be, until the scene
                             # changes again (knife_0's pinch was not taken six times, seed 107)
SCENE_MOVE = 0.010           # m, the scene has changed: a utensil was put away, or a point of a part moved this far
# a pinch let go in a bin (weak, a close stopped, not held: opened back to its planned opening; a failed pull) is
# left with the fingers backed out along the approach past the upper ends of it and of every utensil within
# LEAVE_NEAR of the hand (``leave``), and a carry first rises from among the parts (``carry``): backed out only as
# far as its approach (60 mm) after a weak close on fork_0 pinched 56 mm deep in the pile bin, the next carry went
# across through the tops of the utensils standing beside it, 5.9 N over 10 ms and 18.6 N raw, five of them pushed
# 1.6-4.1 mm (seed 0)
LEAVE_NEAR = 0.05            # m, horizontally
LEAVE_CAP_N = 25.0           # N, the force on the hand that stops that back-out, whatever it started with
# a utensil left within WEDGE_CLEAR of both fingers once they are open is wedged between them (``leave``): let
# go 21 mm over bin 1's floor, fork_1 dropped and the flare of its head (22.3-24.6 mm across) came down between
# the fingertips, opened to 21.4 mm, 0.21 and 0.07 mm from the two; the back-out dragged it 25.5 mm of its 41 and
# the rise to rest lifted it out of the bin (seed 125); of the 307 leaves on 29 recorded runs, the next closest
# to both fingers touched one and came 1.38 mm from the other
WEDGE_CLEAR = 0.0005         # m, from both fingers
WEDGE_OPEN = 0.004           # m, the fingers open to its width across them and this much more
WEDGE_STEP = 0.0005          # m, the openings tested on the way there
START_RISE = 0.02            # m, the first of a carry's rise from among the parts, at START_SPEED (2 mm per control
START_SPEED = 0.04           # m/s  step) and guarded at TRANSIT_GUARD_N, as the rest of it
EASE_RISE_N = 1.0            # N, the ease-back after a stopped pull stops once the force on the hand rises this much
                             # over what it read when the pull stopped: a pull that lifted the hand off a bundle it
                             # pressed read the fall (8.1 N) as a jam, and the ease-back, pushing back down towards
                             # the force the pull began at, pressed the bundle with 15.7 N, which firm_up (stopped
                             # at once by its cap) then held for 0.2 s at up to 18.1 N over 10 ms (seed 0)
PRESS_N = 10.0               # N, the robot pressing a utensil other than the pulled ones this much stops a pull,
                             # as a jam does (``pull_out``)

log = logging.getLogger("cb.sort_utensils")


def note(env, fmt: str, *args) -> None:
    """A line of the expert's trace (off unless the logger is enabled), stamped with the episode's time."""
    if log.isEnabledFor(logging.INFO):
        log.info("t=%6.2f " + fmt, float(env._t[0]) * env.control_dt, *args)




def same(it, o) -> bool:
    """Utensils of one type go to one bin: one of the same type may be pinched along with ``it``."""
    return o.kind == it.kind


def snapshot(env) -> dict:
    """Every part's points (world) by label: the scene as it is, for ``moved_since``."""
    return {o.label: np.array(env.item_verts(o), float) for o in env.active()}


def moved_since(env, snap: dict) -> float:
    """How far any point of a part has moved since ``snap`` (m)."""
    most = 0.0
    for o in env.active():
        V0 = snap.get(o.label)
        V = np.asarray(env.item_verts(o), float)
        if V0 is not None and V.shape == V0.shape:
            most = max(most, float(np.linalg.norm(V - V0, axis=1).max()))
    return most


class Homes:
    """Which sorting bin takes which utensil type: a type gets the empty bin nearest the robot's base when its first
    utensil is put away, and a bin that holds utensils of one type only, that type having no bin yet, is that
    type's (a utensil that fell into an empty bin stays there)."""

    def __init__(self, env):
        self.env = env
        self.bins = env.sorting_bins()
        self.of: dict[str, object] = {}

    def taken(self) -> set:
        return {b.label for b in self.of.values()}

    def update(self) -> None:
        env = self.env
        for b in self.bins:
            if b.label in self.taken():
                continue
            kinds = {it.kind for it in env.active() if env.in_bin(it, b)}
            if len(kinds) == 1 and next(iter(kinds)) not in self.of:
                self.of[next(iter(kinds))] = b
                note(env, "bin %s adopted for %s", b.label, next(iter(kinds)))

    def home(self, kind: str):
        env = self.env
        if kind not in self.of:
            free = [b for b in self.bins if b.label not in self.taken()]
            empty = [b for b in free if not any(env.in_bin(it, b) for it in env.active())] or free
            self.of[kind] = min(empty, key=lambda b: float(np.linalg.norm(env.bin_pose(b)[0][:2])))
            note(env, "bin %s for %s", self.of[kind].label, kind)
        return self.of[kind]

    def done(self, it) -> bool:
        b = self.of.get(it.kind)
        return b is not None and self.env.in_bin(it, b)

    def state(self) -> str:
        env = self.env
        out = []
        for it in env.active():
            k = env.where(it)
            low = env.lowest(it)
            tag = "ok" if self.done(it) else ("pile" if k == 0 else (f"bin{k}" if k > 0 else "out"))
            r = float(np.hypot(*env.item_pose(it)[0][:2]))
            out.append(f"{it.label}:{tag}@r{r:.3f},z{float(low[2]) + 0.006:.3f}")
        return " ".join(out)


def held_set(pk: Picker, it) -> list:
    """``it`` and every other utensil on a pad (a mate pinched along with it)."""
    env = pk.env
    return [it] + [o for o in env.active() if o is not it and max(env.pad_force(o)) > OTHER_N]


def scene_top(env, held) -> float:
    """The highest point of the parts not in ``held`` and of the bins (world z)."""
    ids = {o.label for o in held}
    tops = [float(env.item_verts(o)[:, 2].max()) for o in env.active() if o.label not in ids]
    tops += [float(env.bin_pose(b)[0][2] + b.geom.rim) for b in env.bins]
    return max(tops)


def held_lowest(env, held) -> np.ndarray:
    pts = [env.lowest(o) for o in held]
    return pts[int(np.argmin([p[2] for p in pts]))]


def near_along(pk: Picker, cl, pin, clear: float = NEAR_CLEAR, step: float = 0.003) -> float:
    """How far back along the approach from the grasp point the gripper's surface first comes within ``clear`` of
    another part or a bin on the way down from the pre-grasp point (m; 0 if it never does)."""
    for s in np.arange(pin.pre, -1e-9, -step):
        X = pk.grip.world(pin.p - s * pin.a, pin.a, pin.c, pin.gap)
        if float(cl.ptree.query(X, distance_upper_bound=clear)[0].min()) < clear or \
                float(cl.wtree.query(X, distance_upper_bound=clear)[0].min()) < clear:
            return float(s)
    return 0.0


def arm_axis(pk: Picker, p, q, step: float = 0.03) -> np.ndarray:
    """Points on the axis of the arm's last links (from the wrist back ARM_BACK along the approach) for grasp point
    ``p`` and wrist orientation ``q`` (world)."""
    R = quat_to_mat(q)
    w = np.asarray(p, float) - R @ pk.pilot.grasp_w
    a = R @ pk.pilot.approach_w
    return np.array([w - a * s for s in np.arange(0.0, ARM_BACK + 1e-9, step)])


def level(pk: Picker, q) -> bool:
    """Whether wrist orientation ``q`` points the approach ARM_TILT or more from straight down."""
    return tilt_of(quat_to_mat(q) @ pk.pilot.approach_w) >= ARM_TILT


def arm_tree(env, held=()) -> cKDTree:
    """The bins' and the parts' surface points (but ``held``'s) for ``arm_free``."""
    ids = {h.label for h in held}
    pts = [env.bin_surface(bb) for bb in env.bins] + [env.item_surface(o) for o in env.active() if o.label not in ids]
    return cKDTree(np.vstack(pts))


def arm_free(tree: cKDTree, A) -> bool:
    """Whether arm axis points ``A`` keep ARM_R + ARM_CLEAR from everything in ``tree``.  The planner checks the
    gripper's surface only; with a utensil stood up from the table the approach is level and the wrist and link 6
    are at the hand's height: lowered into the pile bin with the wrist on its far side, they met the sorting bins
    and a chopstick standing there with 535 N, unseen by the wrist's force sensor (v11 seed 1)."""
    r = ARM_R + ARM_CLEAR
    return float(tree.query(A, distance_upper_bound=r)[0].min()) >= r


def shoulder_dist(p, a) -> float:
    """The distance from the shoulder to link 7's origin for grasp point ``p`` and approach ``a`` (world, m)."""
    return float(np.linalg.norm(np.asarray(p, float) - LINK7_BACK * np.asarray(a, float) - SHOULDER))


def base_dist(pin) -> float:
    """``shoulder_dist`` for pinch ``pin``, the less of its grasp and pre-grasp points."""
    return min(shoulder_dist(pin.p, pin.a), shoulder_dist(pin.p - pin.pre * pin.a, pin.a))


def base_cost(pin) -> float:
    """Score off a pinch with link 7 nearer the shoulder than BASE_SOFT."""
    return BASE_COST * max(0.0, BASE_SOFT - base_dist(pin)) / (BASE_SOFT - BASE_NEAR)


def arm_reaches(pk: Picker, p, q) -> bool:
    """Whether the arm takes grasp point ``p`` and wrist orientation ``q``: with a level approach, link 7's origin
    LEVEL_NEAR to LEVEL_FAR from the shoulder (``shoulder_dist``); any other approach passes."""
    if not level(pk, q):
        return True
    return LEVEL_NEAR <= shoulder_dist(p, quat_to_mat(q) @ pk.pilot.approach_w) <= LEVEL_FAR


def path_clear(pk: Picker, p1, ignore=()) -> float:
    """The grasp point's height on the way across from the hand to ``p1`` that keeps the fingertips OVER above every
    part and bin within PATH_NEAR of that way (horizontally), but for those within PATH_SKIP of ``p1``: on its way to
    a pinch in the pile bin the open hand crossed a sorting bin at the height it left it at and pressed a chopstick
    standing there with 48 N (v9 seed 108)."""
    env = pk.env
    a, b = pk.pilot.grasp_now()[:2], np.asarray(p1, float)[:2]
    ab = b - a
    L2 = max(float(ab @ ab), 1e-9)
    ids = set(ignore)
    pts = [env.item_surface(o) for o in env.active() if o.label not in ids]
    pts += [env.bin_surface(bb) for bb in env.bins]
    P = np.vstack(pts)
    s = np.clip(((P[:, :2] - a) @ ab) / L2, 0.0, 1.0)
    d = np.linalg.norm(P[:, :2] - (a + s[:, None] * ab), axis=1)
    m = (d < PATH_NEAR) & (np.linalg.norm(P[:, :2] - b, axis=1) > PATH_SKIP)
    if not m.any():
        return 0.0
    return float(P[m, 2].max()) + pk.grip.tip + OVER


# ── the pinch ──────────────────────────────────────────────────────────────────────────────────────────────────────
def grab(pk: Picker, it, pin, z_clear: float = 0.0, track: bool = True, mates=None, squeeze: float = EXTRACT_N,
         firm: float | None = EXTRACT_N, speed: float = FREE_SPEED, weak: float | None = None,
         close_guard: float | None = None):
    """``Picker.pinch`` with the reason for a miss in the trace and in ``pk.miss`` ("moved", "self": the descent
    stopped on the utensil itself, "hit": on something else, or the hand not getting over the pre-grasp point or
    to it, OFF_XY, "weak", "not held"): over the pre-grasp point (``carry``; the glide after it to the part's
    measured motion guarded at TRANSIT_GUARD_N too), down the approach (guarded, following the part's measured
    motion), the fingertips touched down on the table for a thin part lying there, close to ``squeeze``, let go at
    once if a pad then presses less than ``weak`` on the utensil and its mates (``WEAK_N``), firm up and check the
    hold.  With ``close_guard`` (N) the close stops once the hand feels that (``close_guarded``), the fingers open
    and back off ("close").  ``pk.off_skip``: the pinch was not taken with the hand off it (OFF_XY)."""
    env = pk.env
    pk.miss = None
    pk.off_skip = False
    pk.pilot.bias[:] = 0.0
    q = pk.quat(pin.a, pin.c)
    moved = pk.motion_since(it, pin.station) if track else (lambda: np.zeros(3))
    pre = pin.p - pin.pre * pin.a
    z_clear = max(z_clear, path_clear(pk, pre, ignore=[it.label]))
    stopped = yield from carry(pk, pre, q, pin.gap, z_clear=z_clear, speed=speed, guard=TRANSIT_GUARD_N, last=0.0,
                               over=OFF_XY)
    d = moved()
    if not stopped and 0.0005 < float(np.linalg.norm(d)) <= TRACK_MAX:
        stopped = yield from pk.glide(pre + d, q, pin.gap, speed=0.03, t_min=0.1, guard=TRANSIT_GUARD_N)
        if stopped:
            note(env, "grab %s: the glide to its measured motion stopped at %.1f N", it.label,
                 float(np.linalg.norm(pk.pilot.hand_force())))
    off = off_across(pk)
    if not stopped and off > OFF_XY:
        note(env, "grab %s: the hand %.1f mm off the pre-grasp point across after the settle, not on", it.label,
             1e3 * off)
        pk.p = pk.pilot.grasp_now() - pk.pilot.bias
        pk.off_skip = True
    if stopped or off > OFF_XY:
        touch = {k: round(v, 2) for k, v in env.robot_contact_force().items() if v > 0.05}
        note(env, "grab %s: stopped on the way at %.1f N, touching %s", it.label,
             float(np.linalg.norm(pk.pilot.hand_force())), touch)
        pk.miss = "hit"
        yield from pk.glide(pk.p + UP * 0.03, pk.q, pk.gap, speed=0.05)
        return False
    if float(np.linalg.norm(d)) > TRACK_MAX:
        note(env, "grab %s: moved %.1f mm before the descent", it.label, 1e3 * float(np.linalg.norm(d)))
        pk.miss = "moved"
        return False
    s_near = near_along(pk, clutter_for(env, it, mates=None if mates is None else (lambda o: mates(it, o))), pin)
    hit = False
    if s_near + NEAR_ZONE < pin.pre - 0.002:
        hit = yield from pk.guarded(pin.p - (s_near + NEAR_ZONE) * pin.a, pin.gap, speed=DESCEND_SPEED, guard=GUARD_N,
                                    follow=moved if track else None)
    if not hit:
        hit = yield from pk.guarded(pin.p, pin.gap, speed=NEAR_SPEED if s_near > 0 else DESCEND_SPEED, guard=GUARD_N,
                                    follow=moved if track else None)
    if hit:
        touch = {k: round(v, 2) for k, v in env.robot_contact_force().items() if v > 0.05}
        pk.miss = "self" if touch and max(touch, key=touch.get) == it.label else "hit"
        note(env, "grab %s: descent stopped at %.1f N, touching %s", it.label,
             float(np.linalg.norm(pk.pilot.hand_force())), touch)
        yield from pk.back_off(pin)
        return False
    d = moved()
    if float(np.linalg.norm(d)) > TRACK_MAX:
        note(env, "grab %s: moved %.1f mm during the descent", it.label, 1e3 * float(np.linalg.norm(d)))
        pk.miss = "moved"
        yield from pk.back_off(pin)
        return False
    yield from pk.pilot.reach(pin.p + d, q, pin.gap, tol=0.0008, rot_tol=0.7 * DEG, timeout=1.5)
    pk.p = pin.p + d
    tip = pk.pilot.grasp_now() + pk.approach() * pk.grip.tip
    V = env.item_verts(it)
    near = V[np.linalg.norm(V[:, :2] - pk.p[:2], axis=1) < 0.015]          # the section between the pads
    top = float((near if len(near) else V)[:, 2].max()) - pk.table_z
    if float(tip[2]) - pk.table_z < 0.004 and tilt_of(pin.a) < 20 * DEG and top < THIN:
        yield from pk.touch()
    if close_guard is None:
        yield from pk.pilot.close(pk.p, q, pin.gap, squeeze=squeeze)
    elif (yield from close_guarded(pk, pk.p, q, pin.gap, squeeze, close_guard)):
        pk.gap = pk.pilot.grip_gap
        touch = {k: round(v, 2) for k, v in env.robot_contact_force().items() if v > 0.05}
        note(env, "grab %s: the close stopped at %.1f N on the hand, gap %.1f mm, pads %s, touching %s: "
             "open, back off",
             it.label, float(np.linalg.norm(pk.pilot.hand_force())), 1e3 * pk.pilot.gap_now(),
             [round(v, 2) for v in env.pad_force(it)], touch)
        pk.miss = "close"
        yield from leave(pk, back=pin.pre, parts=[it], gap=pin.gap)
        return False
    pk.gap = pk.pilot.grip_gap
    pads0 = [round(v, 2) for v in env.pad_force(it)]
    if weak is not None:
        per = np.zeros(2)
        for o in env.active():
            if o is it or (mates is not None and mates(it, o)):
                per = np.maximum(per, np.asarray(env.pad_force(o), float))
        if float(per.min()) < weak:
            others = {o.label: [round(v, 2) for v in env.pad_force(o)] for o in env.active() if o is not it
                      and max(env.pad_force(o)) > 0.05}
            note(env, "grab %s: weak, pads %s after the close (%s with its mates), under %.1f N, others on pads %s:"
                 " let go", it.label, pads0, [round(float(x), 2) for x in per], weak, others)
            pk.miss = "weak"
            yield from leave(pk, back=pin.pre, parts=[it], gap=pin.gap)
            return False
    if firm is not None:
        yield from firm_up(pk, it, firm)
    ok = pk.holds(it, mates)
    others = {o.label: round(max(env.pad_force(o)), 2) for o in env.active() if o is not it
              and max(env.pad_force(o)) > 0.05}
    note(env, "grab %s: %s, pads %s after the close, %s firmed, gap %.1f mm (width %.1f), others on pads %s",
         it.label, "held" if ok else "not held", pads0, [round(v, 2) for v in env.pad_force(it)],
         1e3 * pk.pilot.gap_now(), 1e3 * pin.width, others)
    if ok:
        return True
    pk.miss = "not held"
    yield from leave(pk, back=pin.pre, parts=[it], gap=pin.gap)
    return False


def close_guarded(pk: Picker, p, q, gap_from: float, squeeze, guard: float, speed: float = 0.03, hold: float = 0.3):
    """``Pilot.close`` (the same commands: the gap closed from ``gap_from`` at ``speed`` m/s at a fixed grasp target,
    squeezing with ``squeeze`` once both pads are on the part, then held ``hold`` s, the arm yielding along all three
    axes) that stops once the net force on the hand, read after each control step, passes ``guard``: a finger that
    lands on another utensil presses it down with the arm.  The gap command reached is left in ``grip_gap``.
    Returns whether it stopped."""
    pilot = pk.pilot
    dt = pk.env.control_dt
    n = max(1, int(gap_from / speed / dt))
    g, held = gap_from, None
    for k in range(n + max(1, int(hold / dt))):
        if held is None:
            g = max(0.0, gap_from - speed * dt * (k + 1))
            if squeeze is not None and min(pilot.pad_forces()) > 0.5:   # both pads on the object
                held = g = pilot.squeeze_gap(squeeze, pilot.gap_now())
        yield pilot.action(p, q, g)
        f = pilot.give(np.eye(3))
        if float(np.linalg.norm(f)) > guard:
            pilot.grip_gap = g
            return True
    pilot.grip_gap = g
    return False


def firm_up(pk: Picker, it, newtons: float, cap: float = FIRM_CAP_N, max_close: float = FIRM_MAX):
    """``Picker.firm_up`` (close FIRM_STEP per control step until both pads press ``newtons``, at most
    ``max_close`` past the squeeze, then hold 0.2 s) that also stops once a pad presses ``cap`` on ``it`` or the
    hand feels ``cap``: a pinch with one pad off the part only pushes the part harder into its neighbours."""
    env = pk.env
    closed = 0.0
    while closed < max_close:
        f = env.pad_force(it)
        if min(f) >= newtons or max(f) >= cap or float(np.linalg.norm(pk.pilot.hand_force())) >= cap:
            break
        pk.gap = max(0.0, pk.gap - FIRM_STEP)
        closed += FIRM_STEP
        yield pk.pilot.action(pk.p, pk.q, pk.gap)
    yield from pk.hold(0.2)


# ── out of a bin ───────────────────────────────────────────────────────────────────────────────────────────────────
def pull_out(pk: Picker, it, b, mates=None, margin: float = 0.02):
    """Pull the held utensil out of bin ``b`` along its own axis until its lowest point is ``margin`` over the rim,
    guarded: the pull stops once the force on the hand changes by PULL_GUARD_N (it is caught on another utensil) or
    the robot presses a utensil not in the hand more than PRESS_N (a finger's frame on a neighbour),
    the utensil slides PULL_SLIP in the pads or turns PULL_PIVOT in them (pinched at a line per pad, a round or
    narrow utensil turns about the pinch axis under a small sideways push on its lower end); the hand then goes back
    down 4 mm, the hold is firmed up and the pull is tried again along the utensil's axis as it is then, then
    straight up.  It also stops once another utensil (one not on the pads) has risen DRAG_RISE since the pull
    began: it is caught on the pulled one and is being dragged up with it (a fork pulled from the pile lifted a
    knife and a chopstick by 60 mm, light enough not to show on the hand's force, and they toppled over the rim onto
    the table, v4 seed 105); then the utensil is lowered back to where the pull began, so that what it lifted
    settles back into the bin.  Returns "out" (held, its lowest point over the rim), "stuck" (held, still in the
    bin), "drag" (held, lowered back) or "lost" (with its mates: ``Picker.bundle_held``).  After a jam the hand
    eases back down only until the force the pull built up is gone (``Picker.guarded`` with a stop)."""
    env = pk.env
    o, _ = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    dt = pk.dt
    ids = {h.label for h in held_set(pk, it)}
    others = [x for x in env.active() if x.label not in ids]
    for attempt in range(PULL_TRIES):
        up = up_axis(env, it) if attempt < 2 else UP
        dist = (rim + margin - float(env.lowest(it)[2])) / max(float(up[2]), 0.3)
        if dist <= 0:
            break
        f0 = pk.pilot.hand_force().copy()
        g0 = pk.pilot.grasp_now().copy()
        z0 = {x.label: float(env.item_pose(x)[0][2]) for x in others}
        V = env.item_verts(it)
        st = V[np.argmax(V @ up_axis(env, it))]
        moved = pk.motion_since(it, st)
        ax0 = quat_to_mat(pk.pilot._wrist()[1]).T @ up_axis(env, it)
        p0 = pk.p.copy()
        s, jam, fmax, amax, rmax, pmax = 0.0, None, 0.0, 0.0, 0.0, 0.0
        while s < dist:
            v = PULL_SLOW if s < PULL_SLOW_FOR else PULL_FAST
            s = min(dist, s + v * dt)
            pk.p = p0 + up * s
            yield pk.pilot.action(pk.p, pk.q, pk.gap)
            df = float(np.linalg.norm(pk.pilot.hand_force() - f0))
            fmax = max(fmax, df)
            slip = float(np.linalg.norm((pk.pilot.grasp_now() - g0) - moved()))
            ax = quat_to_mat(pk.pilot._wrist()[1]).T @ up_axis(env, it)
            ang = math.acos(max(-1.0, min(1.0, float(ax @ ax0))))
            amax = max(amax, ang)
            rise, who = max(((float(env.item_pose(x)[0][2]) - z0[x.label], x.label) for x in others),
                            default=(0.0, None))
            rmax = max(rmax, rise)
            touch = env.robot_contact_force()
            press, whom = max(((touch.get(x.label, 0.0), x.label) for x in others), default=(0.0, None))
            pmax = max(pmax, press)
            if df > PULL_GUARD_N:
                jam = f"force {df:.2f} N"
            elif press > PRESS_N:
                jam = f"press {whom} {press:.1f} N"
            elif rise > DRAG_RISE:
                jam = f"drag {who} {1e3 * rise:.0f} mm"
            elif slip > PULL_SLIP:
                jam = f"slip {1e3 * slip:.1f} mm"
            elif ang > PULL_PIVOT:
                jam = f"pivot {ang / DEG:.1f} deg"
            if jam is not None:
                pk.p = pk.pilot.grasp_now() - pk.pilot.bias
                break
            if not (env.held(it, HELD_N) if mates is None else pk.bundle_held(it, mates)):
                jam = "lost"
                break
        note(env, "pull %s (try %d): %.0f of %.0f mm, peak change %.2f N, turn %.1f deg, others up %.0f mm, others "
             "pressed %.1f N, %s, pads %s", it.label, attempt, 1e3 * s, 1e3 * dist, fmax, amax / DEG, 1e3 * rmax,
             pmax, jam or "out", [round(x, 2) for x in env.pad_force(it)])
        if jam is None or jam == "lost":
            break
        if jam.startswith("drag"):
            yield from pk.guarded(p0, pk.gap, speed=0.03, guard=GUARD_N)
            yield from pk.hold(0.3)
            if not (env.held(it, HELD_N) if mates is None else pk.bundle_held(it, mates)):
                return "lost"
            return "drag"
        # ease back down (at most 4 mm) only until the force the pull built up is gone: pushed back down 4 mm three
        # times onto a fork caught in the pile, the hand pressed on it with 42 N (v10 seed 102); and only while that
        # does not raise the force on the hand (EASE_RISE_N)
        f_rel = float(np.linalg.norm(f0)) + 1.0
        f_up = float(np.linalg.norm(pk.pilot.hand_force())) + EASE_RISE_N
        yield from pk.guarded(pk.p - up * 0.004, pk.gap, speed=0.02, guard=min(f_rel + PULL_GUARD_N, f_up),
                              stop=lambda f0=f0: float(np.linalg.norm(pk.pilot.hand_force() - f0)) < 1.0)
        yield from firm_up(pk, it, EXTRACT_N)
    if not (env.held(it, HELD_N) if mates is None else pk.bundle_held(it, mates)):
        return "lost"
    return "out" if float(env.lowest(it)[2]) > rim + 0.005 else "stuck"


# ── into a bin ─────────────────────────────────────────────────────────────────────────────────────────────────────
def pocket_for(pk: Picker, held, b, depth: float, step: float = 0.003, turns=(0.0, 45.0, 90.0, 135.0), avoid=(),
               max_turn=None, reach=None):
    """``_bins.pocket`` for the utensils in the hand (``held``, moved together): where to lower them into bin ``b``,
    their lowest point ``depth`` under the rim, each utensil's lowest point over the bin's inner footprint and their
    lower parts inside it under the rim, POCKET_WALL in from the walls (two forks held side by side as a V had one's
    lower end placed outside the bin's wall, 1.5 mm from it, and were stopped there, v4 seeds 1 and 100), the
    gripper SWEEP_CLEAR from the other parts all the way down from SWEEP_UP over the pose if any pocket allows it,
    and with a level approach the arm's last links clear of the bins and parts there (``arm_free``) and link 7
    within the arm's reach (``shoulder_dist``, LEVEL_NEAR to LEVEL_FAR).  Returns (grasp point, wrist orientation,
    score, the lowest point's place, world xy) or None."""
    env = pk.env
    o, Rb = env.bin_pose(b)
    gb = b.geom
    rim = float(o[2] + gb.rim)
    g = pk.pilot.grasp_now()
    Sh = [env.item_surface(h) for h in held]
    S = np.vstack(Sh)
    ids = {h.label for h in held}
    stored = [env.item_surface(x) for x in env.active() if x.label not in ids]
    obst = np.vstack(stored) if stored else np.full((1, 3), 1e3)
    obst = obst[np.linalg.norm(obst[:, :2] - o[:2], axis=1) < 0.30]
    otree = cKDTree(obst if len(obst) else np.full((1, 3), 1e3))
    W = np.vstack([env.bin_surface(bb) for bb in env.bins])
    wtree = cKDTree(W[np.linalg.norm(W[:, :2] - o[:2], axis=1) < 0.30])
    atree = arm_tree(env, held)
    hx, hy = (np.asarray(gb.inner_rim) - POCKET_WALL)
    best = best_any = None
    n_arm = n_reach = 0
    for t in turns:
        R_turn = axis_angle(UP, t * DEG)
        R_back = axis_angle(UP, (t - 180.0) * DEG)
        if pk.wrist_off(pk.turned(R_back)) < pk.wrist_off(pk.turned(R_turn)):
            R_turn = R_back
        St = (S - g) @ R_turn.T
        low = St[np.argmin(St[:, 2])]
        lower = St[St[:, 2] < low[2] + depth + 0.02]
        upper = St[St[:, 2] >= low[2] + depth + 0.02]
        lows = np.array([X[np.argmin(X[:, 2])] for X in ((Sx - g) @ R_turn.T for Sx in Sh)])
        # the points that must be inside the opening, in the bin's frame up to the shift of the grasp point
        need = np.vstack([lows, lower])
        Qn = need @ Rb
        q1 = mat_to_quat(R_turn @ quat_to_mat(pk.q))
        if max_turn is not None and quat_angle(pk.q, q1) > max_turn + 1e-6:
            continue
        if pk.wrist_off(q1) > WRIST_MAX:
            continue
        G = grip_world(pk, np.zeros(3), q1, pk.gap)
        A0 = arm_axis(pk, np.zeros(3), q1) if level(pk, q1) else None
        a1 = quat_to_mat(q1) @ pk.pilot.approach_w
        for x in np.arange(-hx, hx + 1e-9, step):
            for y in np.arange(-hy, hy + 1e-9, step):
                target = o + Rb @ np.array([x, y, 0.0])
                if any(np.hypot(*(target[:2] - np.asarray(a_))) < 0.008 for a_ in avoid):
                    continue
                p = np.array([target[0] - low[0], target[1] - low[1], rim - depth - low[2]])
                if reach is not None and float(np.linalg.norm(p[:2])) > reach:
                    continue
                if A0 is not None and not LEVEL_NEAR <= shoulder_dist(p, a1) <= LEVEL_FAR:
                    n_reach += 1
                    continue
                Q = Qn + (p - o) @ Rb
                zc = np.clip(Q[:, 2], 0.0, gb.rim)
                out = (np.abs(Q[:, 0]) > gb.half_width(0, zc) - POCKET_WALL) | \
                    (np.abs(Q[:, 1]) > gb.half_width(1, zc) - POCKET_WALL)
                out[len(lows):] &= Q[len(lows):, 2] < gb.rim
                if out.any():
                    continue
                if float(wtree.query(lower + p, distance_upper_bound=0.01)[0].min()) < POCKET_WALL or \
                        float(wtree.query(G + p, distance_upper_bound=0.01)[0].min()) < CLEAR_WALL:
                    continue
                if A0 is not None and not arm_free(atree, A0 + p):
                    n_arm += 1
                    continue
                d_low = float(otree.query(lower + p, distance_upper_bound=0.01)[0].min())
                d_up = float(otree.query(upper + p, distance_upper_bound=0.01)[0].min()) if len(upper) else 0.01
                d_grip = float(otree.query(G + p, distance_upper_bound=0.01)[0].min())
                score = min(d_low, 0.008) + 0.3 * min(d_up, 0.008) + 0.3 * min(d_grip, 0.008)
                if best_any is None or score > best_any[2]:
                    best_any = (p, q1, score, target[:2].copy())
                if (best is None or score > best[2]) and all(
                        float(otree.query(G + p + UP * dz, distance_upper_bound=0.01)[0].min()) >= SWEEP_CLEAR
                        for dz in np.arange(0.0, SWEEP_UP + 1e-9, 0.015)):
                    best = (p, q1, score, target[:2].copy())
    if best_any is None and (n_arm or n_reach):
        note(env, "pocket in %s: %d places left out, the arm's last links not clear there, %d out of the arm's reach",
             b.label, n_arm, n_reach)
    return best if best is not None else best_any


def carry(pk: Picker, p1, q1, gap: float, z_clear: float, speed: float, guard: float = POCKET_GUARD_N,
          last: float = LAST_DOWN, over: float | None = None):
    """``Picker.travel`` (up to a clear height, across turning on the way, through the home orientation for a turn
    past VIA_HOME, and down) with the moves up and across guarded at TRANSIT_GUARD_N and the way down at ``guard``,
    its ``last`` m at LAST_SPEED (carrying a fork down at 0.3 m/s onto a pocket, the hand met a chopstick standing
    in the next bin with 180 N within one control step, past the 4 N guard, v9 seed 106), and the settle after it
    guarded at ``guard`` too (``settle_guarded``).  With ``over`` (m; OFF_XY), the way down is not taken with the
    hand more than that off its target horizontally where the moves across end, the target then put where the hand
    is.  It first rises straight up from among the parts, if the fingertips are not OVER over every part (but those
    on the pads) and bin within PATH_NEAR of the hand: the first START_RISE of that at START_SPEED, all of it guarded
    at TRANSIT_GUARD_N (at 0.28 m/s a carry's first control steps went 14 mm each, through the tops of the
    utensils beside a fork just let go, 18.6 N raw before the guard could stop it, seed 0).  Returns whether a move
    stopped (or the way down was not taken)."""
    zs = start_height(pk)
    if zs > pk.p[2] + 0.002:   # the fingers kept as they are open while among the parts
        z1 = min(zs, pk.p[2] + START_RISE)
        if (yield from pk.glide(np.array([pk.p[0], pk.p[1], z1]), pk.q, pk.gap, START_SPEED,
                                guard=TRANSIT_GUARD_N)):
            return True
        if zs > pk.p[2] + 0.002 and (yield from pk.glide(np.array([pk.p[0], pk.p[1], zs]), pk.q, pk.gap, speed,
                                                         guard=TRANSIT_GUARD_N)):
            return True
    zc = max(pk.p[2], p1[2], z_clear)
    if zc > pk.p[2] + 0.002 and (yield from pk.glide(np.array([pk.p[0], pk.p[1], zc]), pk.q, gap, speed,
                                                     guard=TRANSIT_GUARD_N)):
        return True
    if quat_angle(pk.q, q1) > VIA_HOME and (yield from pk.glide(np.array([pk.p[0], pk.p[1], zc]), pk.home[1], gap,
                                                                speed, guard=TRANSIT_GUARD_N)):
        return True
    if (np.linalg.norm(pk.p[:2] - p1[:2]) > 0.002 or quat_angle(pk.q, q1) > 0.5 * DEG) and \
            (yield from pk.glide(np.array([p1[0], p1[1], zc]), q1, gap, speed, guard=TRANSIT_GUARD_N)):
        return True
    if over is not None and zc > p1[2] + 0.002:
        off = off_across(pk)
        if off > over:
            note(pk.env, "carry: the hand %.1f mm off its target across where the moves across end, not down",
                 1e3 * off)
            pk.p = pk.pilot.grasp_now() - pk.pilot.bias
            pk.off_skip = True
            return True
    stopped = False
    if zc > p1[2] + last + 0.002:
        stopped = yield from pk.glide(np.array([p1[0], p1[1], p1[2] + last]), q1, gap, speed, guard=guard)
    if not stopped and pk.p[2] > p1[2] + 0.002:
        stopped = yield from pk.glide(p1, q1, gap, min(speed, LAST_SPEED) if last > 0 else speed, guard=guard)
    hit = yield from settle_guarded(pk, guard)
    return stopped or hit


def start_height(pk: Picker) -> float:
    """The grasp point's height that puts the fingertips OVER over every part (but those on the pads) and bin within
    PATH_NEAR of the hand, horizontally (world z; -inf if none is)."""
    env = pk.env
    g = pk.pilot.grasp_now()
    pts = [env.item_surface(o) for o in env.active() if max(env.pad_force(o)) <= OTHER_N]
    pts += [env.bin_surface(b) for b in env.bins]
    P = np.vstack(pts)
    m = np.linalg.norm(P[:, :2] - g[:2], axis=1) < PATH_NEAR
    return float(P[m, 2].max()) + pk.grip.tip + OVER if m.any() else -np.inf


def off_across(pk: Picker) -> float:
    """How far the measured grasp point is off its target horizontally (m)."""
    e = pk.pilot.grasp_now() - pk.p - pk.pilot.bias
    return float(np.linalg.norm(e[:2]))


def settle_guarded(pk: Picker, guard: float, tol: float = 0.002, timeout: float = 1.5):
    """``Picker.settle`` (``Pilot.reach``) that stops once the contact force on the hand passes ``guard``, the target
    then put where the hand is measured (the Picker's ``hold_on_hit``).  Returns whether it stopped."""
    for act in pk.pilot.reach(pk.p, pk.q, pk.gap, tol=tol, rot_tol=1.0 * DEG, timeout=timeout):
        yield act
        f = float(np.linalg.norm(pk.pilot.hand_force()))
        if f > guard:
            note(pk.env, "settle: stopped at %.1f N, touching %s", f,
                 {k: round(v, 2) for k, v in pk.env.robot_contact_force().items() if v > 0.05})
            if pk.hold_on_hit:
                pk.p = pk.pilot.grasp_now() - pk.pilot.bias
            return True
    return False


def on_pads(env) -> float:
    """The largest force of a utensil on a pad (N)."""
    return max((max(env.pad_force(o)) for o in env.active()), default=0.0)


def free_fingers(pk: Picker, step: float = 0.001, most: int = 5):
    """With a utensil still pressing a pad after the fingers opened (caught on a finger: a fork's tines, v4 seed
    105, where the hand then carried it out of its bin and over the pile), move the hand along the closing axis in
    ``step`` steps, each way up to ``most`` steps, to where nothing presses the pads (or the least does).  Returns
    whether nothing does."""
    env = pk.env
    note(env, "release: %s still on the pads", {o.label: round(max(env.pad_force(o)), 2) for o in env.active()
                                                if max(env.pad_force(o)) > RELEASE_N})
    c, p0 = pk.closing(), pk.p.copy()
    best = (on_pads(env), p0.copy())
    for sgn in (1.0, -1.0):
        for k in range(1, most + 1):
            hit = yield from pk.glide(p0 + c * (sgn * step * k), pk.q, pk.gap, speed=0.02, t_min=0.06,
                                      guard=GUARD_N)
            f = on_pads(env)
            if f < best[0]:
                best = (f, pk.p.copy())
            if f < RELEASE_N or hit:
                break
        if best[0] < RELEASE_N:
            break
        yield from pk.glide(p0, pk.q, pk.gap, speed=0.02, t_min=0.1)
    if float(np.linalg.norm(pk.p - best[1])) > 1e-4:
        yield from pk.glide(best[1], pk.q, pk.gap, speed=0.02, t_min=0.1)
    note(env, "release: %.2f N left on the pads", on_pads(env))
    return on_pads(env) < RELEASE_N


def leave(pk: Picker, back: float = 0.04, up: float = 0.0, parts=(), gap: float | None = None):
    """Open the fingers to ``gap`` (a pinch let go in a bin: its planned opening, swept clear of the utensils
    around; opened 12 mm past the hold command there, the backs of the fingers pressed two spoons with 16.0 N over
    10 ms, 30.1 N raw, seed 0), else 12 mm past the hold command and at least 10 mm past their measured opening
    (squeezed, the pads sit up to 1 mm into a part each side and the command is under the measured gap); free a
    utensil caught on a finger (``free_fingers``); back out along the approach (stopped once the force on the hand
    rises TRANSIT_GUARD_N over what it was, or passes LEAVE_CAP_N), by ``back`` and at least until the fingertips
    are 10 mm past the upper ends of ``parts`` and of every utensil within LEAVE_NEAR of the hand, horizontally (at
    most 0.12 m: the hand goes straight up from there at the travel speed: with the fingertips still beside a spoon
    leaning in its bin it met it at 31 N, v6 seed 100; a utensil pinched on its upper end down its tilted axis is
    caught by a finger if the hand goes straight up); and up by ``up``.  The force on the hand as the back-out
    begins is in the trace.  A utensil WEDGE_CLEAR from both fingers once they are open is wedged between them
    (the back-out drags it and a rise takes it out of its bin, seed 125): the fingers open once more before the
    back-out, to its width along the closing axis and WEDGE_OPEN more, at most to the widest opening (in
    WEDGE_STEP steps) that keeps them CLOSE_WALL clear of the bins (``in_opening``) and of the other utensils,
    and only if that is 1 mm or more past their opening."""
    env = pk.env
    yield from pk.open_to(gap if gap is not None else
                          min(pk.grip.max_gap - 0.001, max(pk.gap + 0.012, pk.pilot.gap_now() + 0.010)))
    yield from pk.hold(0.15)
    if on_pads(env) > RELEASE_N:
        yield from free_fingers(pk)
    w_R = quat_to_mat(pk.pilot._wrist()[1])
    w_g, w_a, w_c = pk.pilot.grasp_now(), w_R @ pk.pilot.approach_w, w_R @ pk.pilot.closing_w
    w_gap, grip = pk.pilot.gap_now(), pk.grip
    w_rot = grip.rotation(w_a, w_c)
    wedged = None
    for o in env.active():
        Q = (env.item_surface(o) - w_g) @ w_rot + grip.g_w
        side = {-1.0: np.inf, 1.0: np.inf}               # left, right: as ``Gripper.clearance``, per finger
        for sd, finger, _, N, d in grip.hulls:
            if finger:
                Qs = Q - (sd * 0.5 * (w_gap - grip.gap0)) * grip.c_w
                side[sd] = min(side[sd], float((Qs @ N.T + d).max(1).min()))
        if max(side.values()) < WEDGE_CLEAR and (wedged is None or max(side.values()) < max(wedged[1].values())):
            wedged = (o, side)
    if wedged is not None:
        o, side = wedged
        s = env.item_surface(o) @ w_c
        across = float(s.max() - s.min())
        want = min(across + WEDGE_OPEN, grip.max_gap - 0.001)
        cl = clutter_for(env, o)
        reach = w_gap
        for k in range(1, int(math.ceil((want - w_gap) / WEDGE_STEP - 1e-9)) + 1):
            nxt = min(want, w_gap + k * WEDGE_STEP)
            H = grip.hull_vertices(w_g, w_a, w_c, nxt)
            if not in_opening(cl, np.vstack(H), CLOSE_WALL, hulls=H) or \
                    grip.clearance(cl.parts, w_g, w_a, w_c, nxt) < CLOSE_WALL:
                break
            reach = nxt
        if reach < w_gap + 0.001:
            note(env, "leave: %s wedged between the fingers (%.2f / %.2f mm), %.1f mm across: the fingers are "
                 "clear only to %.1f mm, not opened past %.1f mm", o.label, 1e3 * side[-1.0], 1e3 * side[1.0],
                 1e3 * across, 1e3 * reach, 1e3 * w_gap)
        else:
            yield from pk.open_to(reach)
            yield from pk.hold(0.15)
            note(env, "leave: %s wedged between the fingers (%.2f / %.2f mm), %.1f mm across: opened from %.1f "
                 "to %.1f mm (%.1f mm measured)", o.label, 1e3 * side[-1.0], 1e3 * side[1.0], 1e3 * across,
                 1e3 * w_gap, 1e3 * reach, 1e3 * pk.pilot.gap_now())
    a = pk.approach()
    g = pk.pilot.grasp_now()
    ids = {o.label for o in parts}
    parts = [*parts, *(o for o in env.active() if o.label not in ids and float(
        np.linalg.norm(env.item_verts(o)[:, :2] - g[:2], axis=1).min()) < LEAVE_NEAR)]
    if len(parts):
        tip = g + a * pk.grip.tip
        past = max(float(((env.item_verts(o) - tip) @ -a).max()) for o in parts) + 0.01
        back = min(max(back, past), 0.12)
    # guarded on what the hand meets on the way (a press it starts with eases as it backs out), never past
    # LEAVE_CAP_N
    f0 = float(np.linalg.norm(pk.pilot.hand_force()))
    guard = min(f0 + TRANSIT_GUARD_N, LEAVE_CAP_N)
    note(env, "leave: %.1f N on the hand, back out %.0f mm guarded at %.1f N", f0, 1e3 * back, guard)
    if back > 0.0 and (yield from pk.glide(pk.p - a * back, pk.q, pk.gap, speed=0.1, guard=guard)):
        note(env, "leave: the back-out stopped at %.1f N", float(np.linalg.norm(pk.pilot.hand_force())))
    if up > 0.0:
        yield from pk.glide(pk.p + UP * up, pk.q, pk.gap, speed=0.1)


def inside(env, held, b, under: float = INSIDE) -> bool:
    """Every utensil in ``held`` has its lowest point in bin ``b``, ``under`` under the rim."""
    rim = float(env.bin_pose(b)[0][2] + b.geom.rim)
    return all(env.in_bin(h, b) and float(env.lowest(h)[2]) < rim - under for h in held)


def put_in(pk: Picker, it, b, max_turn=None, tries: int = 3, depth: float = INSERT_DEPTH):
    """Lower the utensil held by its upper end (with any mate on the pads) into a pocket of bin ``b``
    (``pocket_for``): over it, its lowest point INSERT_ABOVE over the rim (planned again there if the utensil has
    swung in the pads on the way, its lowest point REPLAN_OFF off the pocket), then down at INSERT_SPEED (guarded at
    POCKET_GUARD_N, the hand following the lowest point's measured place, stopping if that is POCKET_DRIFT off the
    pocket while over the rim or the arm lags STAND_LAG) to ``depth`` under the rim.  It is let go only with every
    held utensil's lowest point in the bin and INSIDE under the rim; otherwise the hand goes back up and the next
    pocket is tried.  Returns "in" (let go in the bin), "held" (still held, not let go) or "lost" (also when it fell
    out on the way over)."""
    env = pk.env
    pk.put_off = 0.0
    held = held_set(pk, it)
    o, _ = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    avoid: list = []
    for k in range(tries):
        best = pocket_for(pk, held, b, depth, avoid=avoid, max_turn=max_turn, reach=POCKET_REACH)
        if best is None:
            note(env, "put %s in %s: no pocket (try %d)", it.label, b.label, k)
            return "held"
        p, q, score, xy = best
        g = pk.pilot.grasp_now()
        hang = float(g[2] - held_lowest(env, held)[2])
        lift = UP * (depth + INSERT_ABOVE)
        hit = yield from carry(pk, p + lift, q, pk.gap, z_clear=scene_top(env, held) + hang + 0.03,
                               speed=CARRY_SPEED)
        if not pk.bundle_held(it, same):
            # it fell out on the way (a fork pinched on its tines' tips, v12 seed 0): not taken for a swing
            note(env, "put %s in %s: lost on the way over (where %d)", it.label, b.label, env.where(it))
            yield from leave(pk)
            return "lost"
        off = float(np.linalg.norm(held_lowest(env, held)[:2] - xy))
        if not hit and off > REPLAN_OFF:
            again = pocket_for(pk, held, b, depth, avoid=avoid, max_turn=max_turn, reach=POCKET_REACH)
            note(env, "put %s in %s: %.1f mm off the pocket over it, planned again: %s", it.label, b.label,
                 1e3 * off, again is not None)
            if again is not None:
                p, q, score, xy = again
                hit = yield from pk.glide(p + lift, q, pk.gap, speed=0.05, guard=POCKET_GUARD_N)
                yield from pk.settle()
            off = float(np.linalg.norm(held_lowest(env, held)[:2] - xy))
            if not hit and off > POCKET_DRIFT:
                # the arm does not take the utensil where the plan puts it (planned again from where it is, a
                # chopstick hanging 26 deg off the vertical stayed 28-30 mm off three times, v6 seed 109): it is
                # turned upright first (put_away)
                note(env, "put %s in %s: still %.1f mm off, not lowered", it.label, b.label, 1e3 * off)
                pk.put_off = off
                return "held"
        planned = np.array([xy[0], xy[1], rim - depth]) - p

        def follow(planned=planned):
            d = planned - (held_lowest(env, held) - pk.pilot.grasp_now())
            d[2] = 0.0
            n = float(np.linalg.norm(d))
            return d if n <= POCKET_FOLLOW else d * (POCKET_FOLLOW / n)

        def drift(xy=xy):
            lo = held_lowest(env, held)
            return (float(lo[2]) > rim - 0.005 and float(np.linalg.norm(lo[:2] - xy)) > POCKET_DRIFT) or \
                pk.lag()[0] > STAND_LAG
        if not hit:
            hit = yield from pk.guarded(p, pk.gap, speed=INSERT_SPEED, guard=POCKET_GUARD_N, follow=follow,
                                        stop=drift)
        if not pk.bundle_held(it, same):
            note(env, "put %s in %s: lost on the way down (where %d)", it.label, b.label, env.where(it))
            yield from leave(pk, parts=held)
            return "lost"
        if inside(env, held, b) or (k == tries - 1 and inside(env, held, b, under=0.0)):
            note(env, "put %s in %s: inside (try %d, stopped %s, score %.4f), letting go", it.label, b.label, k,
                 hit, score)
            yield from leave(pk, parts=held)
            return "in"
        lo = held_lowest(env, held)
        note(env, "put %s in %s: not inside (try %d, stopped %s, lowest %.1f mm over the rim, off %.1f mm)",
             it.label, b.label, k, hit, 1e3 * (float(lo[2]) - rim),
             1e3 * float(np.linalg.norm(lo[:2] - xy)))
        avoid.append(xy)
        yield from pk.glide(pk.p + lift, pk.q, pk.gap, speed=0.05)
    return "held"


def straighten(pk: Picker, it, clear: float = 0.03, over=None, speed: float = TRAVEL_SPEED):
    """Turn a part held by its upper end about the grasp point until it hangs upright (raised first so that its
    lower end clears everything by ``clear``, and with ``over``, world xy, moved over there: a part that falls out
    in the turn falls there), if the wrist stays within WRIST_MAX of its home orientation; the raise and the move at
    ``speed``, guarded at TRANSIT_GUARD_N.  Returns whether it is still held."""
    env = pk.env
    up = up_axis(env, it)
    axis = np.cross(up, UP)
    if float(np.linalg.norm(axis)) < 1e-3:
        return pk.bundle_held(it, same)
    q1 = pk.turned(axis_angle(unit(axis), math.acos(max(-1.0, min(1.0, float(up[2]))))))
    if pk.wrist_off(q1) > WRIST_MAX:
        return pk.bundle_held(it, same)
    held = held_set(pk, it)
    reach = max(float(np.linalg.norm(pk.held_points(h) - pk.pilot.grasp_now(), axis=1).max()) for h in held)
    z = scene_top(env, held) + reach + clear
    if z > pk.p[2]:
        yield from pk.glide(np.array([pk.p[0], pk.p[1], z]), pk.q, pk.gap, speed=speed, guard=TRANSIT_GUARD_N)
    if over is not None and float(np.hypot(*(pk.p[:2] - np.asarray(over)[:2]))) > 0.005:
        yield from pk.glide(np.array([over[0], over[1], pk.p[2]]), pk.q, pk.gap, speed=speed, guard=TRANSIT_GUARD_N)
    yield from pk.glide(pk.p, q1, pk.gap, t_min=STRAIGHTEN_S, wait=2.0)
    yield from pk.pilot.reach(pk.p, pk.q, pk.gap, tol=0.002, rot_tol=1.0 * DEG, timeout=2.0)
    return pk.bundle_held(it, same)


def set_down(pk: Picker, it, tip_to: float = SET_TIP):
    """Put a utensil held by its upper or middle part on the table, every move guarded: carried upright (as it
    hangs) over a free place, its lowest point SET_LOW over the table; lowered until it touches (GUARD_N) or 12 mm;
    tipped about its lowest point towards where it is to lie, in 3 deg steps up to ``tip_to`` (each step stopping at
    GUARD_N, and the gripper kept 6 mm over the table); then let go: it falls over there.  (``lay_down`` tips it
    with unguarded moves: a chopstick held at its middle after a stand-up pressed the hand on something at 128-193
    N, base run seed 101.)  A part held with a level approach (stood up from the table) is laid back lying instead
    (``lay_back``).  Returns whether it was let go."""
    env = pk.env
    if level(pk, pk.q):
        return (yield from lay_back(pk, it))
    held = held_set(pk, it)
    up = up_axis(env, it)
    g = pk.pilot.grasp_now()
    X = np.vstack([pk.held_points(h) for h in held])
    L = float(np.ptp(X @ up))
    hang = float(g[2] - X[:, 2].min())
    low = X[np.argmin(X[:, 2])]
    lean = up - UP * float(up @ UP)
    lean_ang = math.atan2(float(lean[1]), float(lean[0])) if float(np.linalg.norm(lean)) > 0.05 else None
    best = None
    for ang in np.arange(0.0, 2 * math.pi, math.pi / 4):
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        lying = np.array([d * s_ for s_ in np.linspace(0.0, L, 12)])
        spot = table_spot(pk, lying)
        if spot is None:
            continue
        off = 0.0 if lean_ang is None else abs(math.atan2(math.sin(ang - lean_ang), math.cos(ang - lean_ang)))
        cost = float(np.hypot(*(spot - g[:2]))) + 0.03 * off
        if best is None or cost < best[0]:
            best = (cost, d, spot)
    if best is None:
        note(env, "set down %s: no place", it.label)
        return False
    _, d, spot = best
    p = np.array([spot[0] + g[0] - low[0], spot[1] + g[1] - low[1], pk.table_z + SET_LOW + hang])
    yield from pk.travel(p, pk.q, pk.gap, z_clear=scene_top(env, held) + hang + 0.03, speed=CARRY_SPEED,
                         guard=POCKET_GUARD_N)
    yield from pk.guarded(pk.p - UP * 0.012, pk.gap, speed=0.02, guard=GUARD_N)
    piv = held_lowest(env, held).copy()
    k = unit(np.cross(UP, d))
    p0, R0 = pk.p.copy(), quat_to_mat(pk.q)
    for th in np.arange(3.0 * DEG, tip_to + 1e-9, 3.0 * DEG):
        Rk = axis_angle(k, th)
        p1, q1 = piv + Rk @ (p0 - piv), mat_to_quat(Rk @ R0)
        if float(grip_world(pk, p1, q1, pk.gap)[:, 2].min()) < pk.table_z + 0.006:
            break
        if (yield from pk.glide(p1, q1, pk.gap, speed=0.05, t_min=0.1, guard=GUARD_N)):
            break
    yield from leave(pk)
    note(env, "set down %s at (%.3f, %.3f)", it.label, spot[0], spot[1])
    return True


def flatten(pk: Picker, it, clear: float = 0.03):
    """Turn a part held with a level approach (stood up from the table) back to lying, the approach down: raised so
    that its ends clear everything by ``clear``, then turned about the closing axis over STAND_TURN_S, both guarded
    at TRANSIT_GUARD_N.  Returns whether it turned (not if that turn takes the wrist past WRIST_MAX)."""
    env = pk.env
    held = held_set(pk, it)
    a, c = pk.approach(), pk.closing()
    ap = a - c * float(a @ c)
    down = -UP
    t = down - c * float(down @ c)
    if float(np.linalg.norm(ap)) < 1e-6 or float(np.linalg.norm(t)) < 1e-6:
        return False
    ap, t = unit(ap), unit(t)
    q1 = pk.turned(axis_angle(c, math.atan2(float(np.cross(ap, t) @ c), float(ap @ t))))
    if pk.wrist_off(q1) > WRIST_MAX:
        return False
    reach = max(float(np.linalg.norm(pk.held_points(h) - pk.pilot.grasp_now(), axis=1).max()) for h in held)
    z = scene_top(env, held) + reach + clear
    if z > pk.p[2] and (yield from pk.glide(np.array([pk.p[0], pk.p[1], z]), pk.q, pk.gap,
                                             guard=TRANSIT_GUARD_N)):
        return False
    if (yield from pk.glide(pk.p, q1, pk.gap, t_min=STAND_TURN_S, wait=2.0, guard=TRANSIT_GUARD_N)):
        return False
    yield from pk.settle(tol=0.003, timeout=STAND_SETTLE_S)
    return True


def lay_back(pk: Picker, it, low: float = 0.004):
    """Put a part held with a level approach (stood up from the table) back on the table lying, every move guarded:
    turned back to lying (``flatten``), carried over the nearest free place (``table_spot``) and lowered (``carry``)
    until it or the fingertips are ``low`` over the table, then down at 0.02 m/s until the hand feels the table
    (GUARD_N) or 8 mm, and let go.  (Set down as it stood, the hand at its middle 0.12 m over the table, link 6 met
    the table with 1327 N and the forearm link 0 and link 1, v12 seed 106.)  With no turn back or no free place it
    is let go where it is, over everything.  Returns whether it was let go."""
    env = pk.env
    held = held_set(pk, it)
    if not (yield from flatten(pk, it)):
        note(env, "lay %s back: no turn back to lying, let go at (%.3f, %.3f, %.3f)", it.label, *pk.p)
        yield from leave(pk)
        return True
    if not pk.bundle_held(it, same):
        note(env, "lay %s back: lost in the turn (where %d)", it.label, env.where(it))
        yield from leave(pk)
        return True
    g = pk.pilot.grasp_now()
    X = np.vstack([pk.held_points(h) for h in held])
    ctr = 0.5 * (X.min(0) + X.max(0))
    Xr = X - ctr
    Xr[:, 2] = 0.0
    spot = table_spot(pk, Xr)
    if spot is None:
        note(env, "lay %s back: no place, let go at (%.3f, %.3f, %.3f)", it.label, *pk.p)
        yield from leave(pk)
        return True
    hang = float(g[2] - X[:, 2].min())
    tip = float(g[2] - grip_world(pk, g, pk.q, pk.gap)[:, 2].min())
    p = np.array([spot[0] + g[0] - ctr[0], spot[1] + g[1] - ctr[1], pk.table_z + max(hang, tip) + low])
    yield from carry(pk, p, pk.q, pk.gap, z_clear=scene_top(env, held) + hang + 0.03, speed=CARRY_SPEED)
    yield from pk.guarded(pk.p - UP * 0.008, pk.gap, speed=0.02, guard=GUARD_N)
    yield from leave(pk)
    note(env, "laid %s back at (%.3f, %.3f)", it.label, spot[0], spot[1])
    return True


def put_away(pk: Picker, it, homes: Homes, max_turn=None, src=None):
    """Put the utensil held by its upper end into its type's bin (``put_in``; a fork or a spoon hanging
    STRAIGHT_TILT off the vertical is turned upright first, over ``src``, the bin it came from, ``straighten``);
    with no pocket for it as it hangs, turn it upright (``straighten``) and try again (not when the arm left a part
    stood up from the table FAR_OFF from the pocket over the bin: a fork stayed 41 and 89 mm off twice, turned
    upright or not, v8 and v9 seed 2); if it is still in the hand, stand it back in the pile bin, and failing that
    set it down on the table to be picked again (``set_down``).  Returns whether it was let go in its bin."""
    env = pk.env
    b = homes.home(it.kind)
    if it.kind in ("fork", "spoon") and not level(pk, pk.q) and tilt_of(-up_axis(env, it)) > STRAIGHT_TILT:
        over = None if src is None else env.bin_pose(src)[0][:2]
        if not (yield from straighten(pk, it, over=over, speed=STRAIGHT_SPEED)):
            note(env, "put away %s: lost turning it upright (where %d)", it.label, env.where(it))
            yield from leave(pk)
            return False
    r = yield from put_in(pk, it, b, max_turn=max_turn)
    if r != "held":
        return r == "in"
    if (pk.put_off <= FAR_OFF or not level(pk, pk.q)) and (yield from straighten(pk, it)):
        r = yield from put_in(pk, it, b, max_turn=max_turn)
        if r != "held":
            return r == "in"
    if pk.bundle_held(it, same):
        r = yield from put_in(pk, it, env.bins[0], max_turn=max_turn)
        note(env, "%s back into the pile bin: %s", it.label, r)
        if r != "held":
            return False
    if pk.bundle_held(it, same):
        yield from set_down(pk, it)
    return False


# ── utensils outside the bins ──────────────────────────────────────────────────────────────────────────────────────
def within_reach(cands) -> list:
    return [pin for pin in cands if float(np.linalg.norm(pin.p[:2])) <= REACH_R]


def pull_loose(pk: Picker, it, dist: float = LOOSE_LIFT):
    """Pull the leaning utensil pinched on its upper end ``dist`` up its axis at LOOSE_SPEED, guarded as
    ``pull_out`` is: the pull stops once the force on the hand changes by TRANSIT_GUARD_N, the robot presses a bin
    or a utensil not in the hand more than PRESS_N (a finger on the bin the utensil leaned on), the hand lags the
    pull's target LOOSE_LAG or the utensil is no longer held (``Picker.bundle_held``).  The target is then put
    where the hand is, and the hand eases back down the axis (at most LOOSE_EASE) only until the force the pull
    built up is gone, and only while the force on the hand does not rise (EASE_RISE_N).  Returns whether the pull
    went all the way with the utensil held."""
    env = pk.env
    up = up_axis(env, it)
    ids = {h.label for h in held_set(pk, it)}
    f0 = pk.pilot.hand_force().copy()
    p0 = pk.p.copy()
    s, why, fmax, pmax, lmax = 0.0, None, 0.0, 0.0, 0.0
    while s < dist and why is None:
        s = min(dist, s + LOOSE_SPEED * pk.dt)
        pk.p = p0 + up * s
        yield pk.pilot.action(pk.p, pk.q, pk.gap)
        df = float(np.linalg.norm(pk.pilot.hand_force() - f0))
        press, whom = max(((v, k) for k, v in env.robot_contact_force().items() if k not in ids),
                          default=(0.0, None))
        lag = pk.lag()[0]
        fmax, pmax, lmax = max(fmax, df), max(pmax, press), max(lmax, lag)
        if df > TRANSIT_GUARD_N:
            why = f"force {df:.2f} N"
        elif press > PRESS_N:
            why = f"press {whom} {press:.1f} N"
        elif lag > LOOSE_LAG:
            why = f"lag {1e3 * lag:.1f} mm"
        elif not pk.bundle_held(it, same):
            why = "lost"
    note(env, "pull %s up its axis: %.0f of %.0f mm, peak change %.2f N, pressed %.1f N, lag %.1f mm, %s, pads %s",
         it.label, 1e3 * s, 1e3 * dist, fmax, pmax, 1e3 * lmax, why or "out",
         [round(x, 2) for x in env.pad_force(it)])
    if why is None:
        return True
    pk.p = pk.pilot.grasp_now() - pk.pilot.bias
    f_rel = float(np.linalg.norm(f0)) + 1.0
    f_up = float(np.linalg.norm(pk.pilot.hand_force())) + EASE_RISE_N
    yield from pk.guarded(pk.p - up * LOOSE_EASE, pk.gap, speed=0.02, guard=min(f_rel + TRANSIT_GUARD_N, f_up),
                          stop=lambda: float(np.linalg.norm(pk.pilot.hand_force() - f0)) < 1.0)
    return False


def pull_clear(pk: Picker, cl, it, pin, dist: float = LOOSE_LIFT) -> bool:
    """Whether the gripper closed on the leaning utensil (``pin.width``) keeps CLOSE_WALL from the bins all along
    the pull up its axis (``pull_loose``), its hulls tested at each control step's place as a pinch's are
    (``in_opening`` with the rim sections, as in ``best_pinch``).  Pinched with the closing axis along the normal of
    the wall it leans on, a fork has a finger on the wall's side: closed on the fork, it sits in the wall or rises
    over the rim as the pull goes up the axis, and the pull's guard, read once per control step, stops it only after
    the first step that meets the bin (a pad struck the bin with 106.7 N, 92.8 N over 10 ms at the wrist; a debug
    start on seed 0).  Not CLEAR_WALL: the fingers closed on a fork leaning on a wall ran 0.78 and 1.42 mm from it in
    pulls that went the whole way clean (debug starts on seed 0)."""
    up = up_axis(pk.env, it)
    step = LOOSE_SPEED * pk.dt
    for k in range(int(math.ceil(dist / step - 1e-9)) + 1):
        H = pk.grip.hull_vertices(pin.p + up * min(dist, k * step), pin.a, pin.c, pin.width)
        if not in_opening(cl, np.vstack(H), CLOSE_WALL, hulls=H):
            return False
    return True


def link7_note(env, it, how: str, pin, plain, whys) -> None:
    """A note when ``link7_rule`` passed over the pinch ``best_pinch`` gives (``plain``) for loose ``it``."""
    if plain is not None and pin is not plain:
        note(env, "loose %s %s: link 7 leaves out %d pinches, the best (score %.2f) for %s; %s", it.label, how,
             len(whys), plain.score, whys[0], "no pinch" if pin is None else f"pinch {pin.score:.2f} instead")


def pick_loose(pk: Picker, it, homes: Homes, failed: list):
    """A utensil outside the bins: leaning steeply, pinched on its upper end where the gripper closed on it stays
    clear of the bins along the pull (``pull_clear``), pulled LOOSE_LIFT up its axis (``pull_loose``; a pull that
    stops lets it go, and its pinch goes into ``failed``, planned around afterwards as a miss is) and put away;
    lying, pinched across it from above near its centre of mass, lifted, carried lying towards its bin, stood
    upright on the way with the wrist beside it (``stand_sideways``) and put away.  Either way the pinches that
    bring link 7 within LINK7_CLEAR of a bin or another utensil are passed over (``link7_rule``; the trace says
    so).  Returns None if no pinch was found, else whether it was put in its bin."""
    env = pk.env
    z = scene_top(env, [it]) + pk.grip.tip + OVER
    b = homes.home(it.kind)
    if float(up_axis(env, it)[2]) > math.cos(LEANING):
        cl = clutter_for(env, it)
        pref = deep_preference(env, it)

        def prefer(pin, pref=pref, cl=cl):
            return pref(pin) - squeeze_cost(pk.grip, cl, pin)
        pin = None
        cands = [pin for pin in within_reach(upper_candidates(pk, it)) if base_dist(pin) >= BASE_NEAR]
        n_all = len(cands)
        cands = [pin for pin in cands if pull_clear(pk, cl, it, pin)]
        l7 = link7_rule(pk, it, cl)
        for cw in (CLEAR_WALL, CLOSE_WALL):
            pin, plain, whys = ruled_pinch(pk.grip, cl, cands, pk.table_z, prefer=avoiding(prefer, failed),
                                           clear_wall=cw, rim=True, rules=l7)
            link7_note(env, it, "leaning", pin, plain, whys)
            if pin is not None:
                break
        note(env, "loose %s leaning: pinch %s (%d of %d clear along the pull)", it.label,
             None if pin is None else f"{pin.score:.2f}", len(cands), n_all)
        if pin is None:
            return None
        if not (yield from grab(pk, it, pin, z_clear=z)):
            failed.append(pin.p.copy())
            return False
        if not (yield from pull_loose(pk, it)):
            # the same pinch on the same scene stops the same way (twice running, debug start on seed 0)
            failed.append(pin.p.copy())
            yield from leave(pk, back=pin.pre, parts=[it], gap=pin.gap)
            return False
        return (yield from put_away(pk, it, homes, max_turn=VIA_HOME))
    cl = clutter_for(env, it)
    base = lying_preference(env, it)
    wide = 40.0 if it.kind in ("spoon", "fork") else 0.0

    def prefer(pin, base=base, wide=wide):
        # a spoon lying pinched across its bowl (30 mm) slipped out of the closing pads four times running (v7 seed
        # 100): its handle is taken rather
        return base(pin) - wide * pin.width
    cands = [pin for pin in within_reach(lying_candidates(pk, it)) if base_dist(pin) >= BASE_NEAR]
    pin, plain, whys = ruled_pinch(pk.grip, cl, cands, pk.table_z, prefer=avoiding(prefer, failed),
                                   rules=link7_rule(pk, it, cl))
    link7_note(env, it, "lying", pin, plain, whys)
    note(env, "loose %s lying: pinch %s", it.label, None if pin is None else f"{pin.score:.2f} cover {pin.cover:.2f}")
    if pin is None:
        return None
    if not (yield from grab(pk, it, pin, z_clear=z, track=False, squeeze=SQUEEZE_N.get(it.kind, 2.0),
                            firm=LYING_FIRM_N)):
        failed.append(pin.p.copy())
        note(env, "loose %s lying: not held", it.label)
        return False
    note(env, "loose %s lying: pads %s", it.label, [round(v, 2) for v in env.pad_force(it)])
    yield from pk.lift(UP, 0.06)
    if not (yield from regrip(pk, it)):
        failed.append(pin.p.copy())
        note(env, "loose %s lying: lost on the lift", it.label)
        yield from leave(pk, parts=[it])
        return False
    bxy = env.bin_pose(b)[0][:2]
    up = yield from stand_sideways(pk, it, bxy * min(1.0, STAND_R / float(np.linalg.norm(bxy))))
    if not up:
        up = yield from regrip(pk, it)
    yield from pk.settle(tol=0.003, timeout=1.0)
    e, rot = pk.lag()
    if e > 0.01 or rot > 3.0 * DEG:
        note(env, "loose %s: stood up %.0f mm, %.1f deg off the pose", it.label, 1e3 * e, rot / DEG)
    note(env, "loose %s: stood up %s, pads %s", it.label, up, [round(v, 2) for v in env.pad_force(it)])
    if not up:
        yield from drop_low(pk, it)
        return False
    if e > STAND_LAG:
        # the arm does not hold the pose it was sent to here, nor then the pockets' (stood up 48 and 107 mm off the
        # pose, a fork stayed 41 and 89 mm off its pockets, v8 and v9 seed 2): it is stood in the pile bin, nearer
        # the base, to be pinched on its upper end from there
        r = yield from put_in(pk, it, env.bins[0], max_turn=VIA_HOME)
        note(env, "loose %s: into the pile bin: %s", it.label, r)
        if r == "held" and pk.bundle_held(it, same):
            yield from set_down(pk, it)
        return False
    return (yield from put_away(pk, it, homes, max_turn=VIA_HOME))


def stand_sideways(pk: Picker, it, over, clear: float = 0.03):
    """``stand_up`` with the wrist beside the grasp point: a part picked lying (pinched across it from above) is
    raised so that its ends clear everything by ``clear``, carried lying to ``over`` (world xy), turned on the way
    about the vertical so that the closing axis points at the robot's base, and there turned by 90 deg about the
    closing axis over STAND_TURN_S, the approach level and square to the line to the base (of the two yaws and the
    two turns, the one nearest the wrist's home orientation, within WRIST_MAX, with the arm reaching it:
    ``arm_reaches``; a yaw past VIA_HOME goes through the home orientation).  ``stand_up`` turns about the closing
    axis as it is and keeps the wrist on the base's side: 0.52 m out that put link 7 0.27 m from the shoulder, and
    the arm stayed 109 mm off the pose (v12 seed 106).  With no such turn, ``stand_up``.  Returns whether the part
    is still held.

    A fork is stood head up only: of each yaw's two turns, the one that leaves its tines up, and with neither,
    ``stand_head_up`` (never ``stand_up``, which takes its turn by the wrist alone).  Put in its bin tines first, a
    fork lands on them, and dropped tines first onto a bin's floor a fork flips from 0.75 m/s (2 ms steps), under
    the 0.94-1.25 m/s of a fall from ``put_in``.  Of the 21 stand-ups in 110 C04 logs, 6 were forks; of the 4 of
    those with state digests, 1 came up head down (seed 0, an earlier version) and went into the pile
    bin and then its own bin tines first, falls of 0.94-1.25 m/s.  Letting a head-down fork go lower in ``put_in``
    instead would also cover a fork that comes to lean on its tines by itself (the leaning pick takes it as it
    leans; it never ran in those 110 logs), but its grasp would have to come down to about 8 mm over the bin's
    floor, the fingers 35-70 mm into the 42 x 62 mm opening among the utensils there."""
    env = pk.env
    reach = float(np.linalg.norm(pk.held_points(it) - pk.pilot.grasp_now(), axis=1).max())
    z = scene_top(env, [it]) + reach + clear
    if z > pk.p[2]:
        yield from pk.glide(np.array([pk.p[0], pk.p[1], z]), pk.q, pk.gap)
    dest = np.array([over[0], over[1], max(z, pk.p[2])])
    radial = unit(np.array([over[0], over[1], 0.0]))
    R0 = quat_to_mat(pk.q)
    c = R0 @ pk.pilot.closing_w
    head = env.item_pose(it)[1][:, 0] if it.kind == "fork" else None          # a fork's tines: its body +x
    turns = []                       # (the wrist's offset, yawed, turned, whether a fork's head ends up)
    for d in (radial, -radial):
        Ry = yaw_onto(c, d)
        q_y = mat_to_quat(Ry @ R0)
        cy = Ry @ c
        for s in (1.0, -1.0):
            Rt = axis_angle(cy, s * 0.5 * math.pi) @ Ry
            q1 = mat_to_quat(Rt @ R0)
            off = max(pk.wrist_off(q_y), pk.wrist_off(q1))
            if off <= WRIST_MAX and arm_reaches(pk, dest, q1):
                turns.append((off, q_y, q1, head is None or float((Rt @ head)[2]) > 0.0))
    best = min((t for t in turns if t[3]), key=lambda t: t[0], default=None)
    if best is None:
        if head is not None:
            note(env, "stand %s: no head-up turn with the wrist beside it", it.label)
            return (yield from stand_head_up(pk, it, over))
        note(env, "stand %s: no turn with the wrist beside it", it.label)
        return (yield from stand_up(pk, it, over=over))
    if head is not None:
        low = min(turns, key=lambda t: t[0])
        note(env, "stand %s: head up, %.0f deg off the wrist's home%s", it.label, best[0] / DEG,
             "" if low is best else f" (the least, {low[0] / DEG:.0f} deg, head down)")
    _, q_y, q1, _ = best
    if quat_angle(pk.q, q_y) > VIA_HOME:
        yield from pk.glide(pk.p, pk.home[1], pk.gap)
    yield from pk.glide(dest, q_y, pk.gap)
    yield from pk.glide(pk.p, q1, pk.gap, t_min=STAND_TURN_S, wait=2.0)
    yield from pk.pilot.reach(pk.p, pk.q, pk.gap, tol=0.002, rot_tol=1.0 * DEG, timeout=STAND_SETTLE_S)
    return pk.holds(it)


def stand_head_up(pk: Picker, it, over, clear: float = 0.03):
    """``stand_up`` for a fork that ``stand_sideways`` has no head-up turn for: raised so that its ends clear
    everything by ``clear``, carried lying to ``over`` (world xy) and turned by 90 deg about the closing axis over
    STAND_TURN_S the way that leaves its tines up, whatever that does to the wrist (``stand_up`` takes the turn by
    the wrist alone).  Returns whether it is still held."""
    env = pk.env
    reach = float(np.linalg.norm(pk.held_points(it) - pk.pilot.grasp_now(), axis=1).max())
    z = scene_top(env, [it]) + reach + clear
    if z > pk.p[2]:
        yield from pk.glide(np.array([pk.p[0], pk.p[1], z]), pk.q, pk.gap)
    yield from pk.glide(np.array([over[0], over[1], max(z, pk.p[2])]), pk.q, pk.gap)
    c, head = pk.closing(), env.item_pose(it)[1][:, 0]
    s = 1.0 if float((axis_angle(c, 0.5 * math.pi) @ head)[2]) > 0.0 else -1.0
    yield from pk.glide(pk.p, pk.turned(axis_angle(c, s * 0.5 * math.pi)), pk.gap, t_min=STAND_TURN_S, wait=2.0)
    yield from pk.pilot.reach(pk.p, pk.q, pk.gap, tol=0.002, rot_tol=1.0 * DEG, timeout=STAND_SETTLE_S)
    return pk.holds(it)


def regrip(pk: Picker, it):
    """Whether ``it`` is held; if it is on a pad but not held, the hold is firmed up (LYING_FIRM_N) first: a spoon
    pinched lying with 0.7-0.9 N per pad sagged to 0.28 N in the stand-up turn, still hanging in the hand, and was
    then taken for a utensil outside the bins (base run, seed 100)."""
    env = pk.env
    if pk.holds(it):
        return True
    if max(env.pad_force(it)) < 0.05:
        return False
    yield from firm_up(pk, it, LYING_FIRM_N)
    return pk.holds(it)


def drop_low(pk: Picker, it):
    """Let go of a part that is in the hand but not held, low over a free place on the table (it falls from there
    rather than from the carrying height); held with a level approach, it is turned back to lying first
    (``flatten``)."""
    env = pk.env
    if level(pk, pk.q) and max(env.pad_force(it)) > 0.05:
        yield from flatten(pk, it)
    if max(env.pad_force(it)) > 0.05 and float(env.lowest(it)[2]) > pk.table_z + 0.01:
        X = pk.held_points(it)
        Xr = X - 0.5 * (X.min(0) + X.max(0))
        Xr[:, 2] = 0.0
        spot = table_spot(pk, Xr)
        if spot is not None:
            g = pk.pilot.grasp_now()
            hang = float(g[2] - X[:, 2].min())
            p = np.array([spot[0], spot[1], pk.table_z + hang + 0.01])
            if level(pk, pk.q) and not arm_free(arm_tree(env, [it]), arm_axis(pk, p, pk.q)):
                note(env, "drop %s: the arm not clear over the place, let go here", it.label)
            else:
                yield from pk.travel(p, pk.q, pk.gap, z_clear=scene_top(env, [it]) + hang + 0.03, speed=0.1,
                                     guard=POCKET_GUARD_N)
    yield from leave(pk)


def body_frames(env, it, blends=(0.0, 0.35, 0.7, 1.0), offsets=(-6.0, 0.0, 6.0)) -> list:
    """Grasp frames on a standing utensil's upper end with the closing axis along its body's y or z axis (across
    a knife's blade or a spoon's or fork's head, square to its faces), turned by each of ``offsets`` (deg) about the
    approach; the approach down its axis or blended towards straight down (``blends``).  ``frames_axial`` turns
    the closing axis in 15 deg steps, and a knife pinched 13 deg off its blade's normal was met on the blade's edges
    (a 7.7 mm section for a 3.6 mm blade), was pushed into a chopstick by the closing pads and let go (v2, seed 2)."""
    _, R = env.item_pose(it)
    up = up_axis(env, it)
    out = []
    for b in blends:
        a = unit((1 - b) * -up + b * np.array([0.0, 0.0, -1.0]))
        for axis in (R[:, 1], R[:, 2]):
            c0 = axis - a * float(axis @ a)
            if float(np.linalg.norm(c0)) < 0.3:
                continue
            c0 = unit(c0)
            for off in offsets:
                out.append((a, axis_angle(a, off * DEG) @ c0))
    return out


def upper_candidates(pk: Picker, it, margin: float = OPEN_MARGIN) -> list:
    """Pinches on a standing utensil's upper end, the fingertips STAND_DEPTHS past it and the pads ``margin``
    clear of its section each side as they come down: the approach down its axis or blended towards straight down
    with the closing axis at any turn about it (as ``standing_candidates``), and those of ``body_frames``."""
    env = pk.env
    P = env.item_surface(it)
    st = [top_station(env, it)]
    dp = depths_top(*STAND_DEPTHS)
    return (candidates(pk.grip, P, frames_axial(up_axis(env, it), (0.0, 0.35, 0.7, 1.0), 12), st, dp, margin=margin)
            + candidates(pk.grip, P, body_frames(env, it), st, dp, margin=margin))


def squeeze_cost(grip, cl, pin) -> float:
    """SQUEEZE_COST if a utensil that must not come along lies in the pads' footprint, down to the fingertips, where
    the squeezed pads reach: from SQUEEZE_IN inside the part's section to the opening (``check``'s double-grasp test
    stops at the section's edge, and the pads went 1.7 mm into it: a knife and a chopstick side by side were caught
    together twice, v2 seed 2), plus 0.2 per mm it reaches into that zone."""
    if cl.apart is None or not len(cl.apart):
        return 0.0
    idx = cl.atree.query_ball_point(pin.p, r=0.06)
    if not idx:
        return 0.0
    Q = cl.apart[idx] - pin.p
    A, C, W = Q @ pin.a, np.abs(Q @ pin.c), Q @ pin.w
    m = (A > grip.pad_a[0]) & (A < grip.tip) & (np.abs(W) < grip.pad_w + 0.001) \
        & (C > 0.5 * pin.width - SQUEEZE_IN) & (C < 0.5 * pin.gap + 0.001)
    if not m.any():
        return 0.0
    return SQUEEZE_COST + 200.0 * float((0.5 * pin.gap + 0.001 - C[m]).max())


def kind_cost(kind: str, depth: float, width: float) -> float:
    """What a pinch on a standing utensil's upper end counts against it, by how such pinches came out of the pile bin
    in the v6-v9 traces (pulls once held): spoons pinched 56 mm deep across 10-18 mm came out 22 times in 24, 56 mm
    deep across more 9 in 16, 45 mm deep 7 in 15, less deep 1 in 18; forks pinched 56 mm deep across 24 mm or more
    (the head across) 23 in 35, 56 mm deep across less none in 10, less deep 9 in 45.  Knives and chopsticks
    pinched across 8 mm or more (a knife's blade edge to edge, or a section cut obliquely) were put away 4 times in
    21 and 4 in 15, across less 55 in 79 and 62 in 68 (a knife pinched across its blade, 14.6 mm, slipped out of
    the pads on the way to its bin and fell 0.3 m, v9 seed 0).  In the v9-v11 traces (every pick, the weak ones
    let go included): a fork pinched 12 mm deep on its tines' tips across 18-24 mm came out 18 times in 26, 56 mm
    deep across its head 36 in 106, across less than 18 mm (its handle's end, or the head's section cut obliquely)
    2 in 41; a spoon 56 mm deep across 18-24 mm 1 in 12, 45 mm deep across less than 18 mm 6 in 13."""
    if kind in ("knife", "chopstick"):
        return 2.0 if width >= 0.008 else 0.0
    if kind == "spoon":
        if depth >= 0.05:
            return 0.0 if width < 0.018 else (0.6 if width >= 0.024 else 1.5)
        if depth >= 0.04:
            return 0.8 if width < 0.018 else 1.5
        return 2.5
    if kind == "fork":
        if width < 0.018:
            return 3.0
        if depth <= 0.014 and width < 0.024:
            return -0.6
        return (0.0 if width >= 0.024 else 2.0) if depth >= 0.05 else 1.5
    return 0.0


def line_cost(pin, lines) -> float:
    """SELF_LINE_COST per failed pinch in ``lines`` on the line ``pin`` comes down: the approach within 20 deg of
    that one's and the grasp point within 6 mm of its line, and given that pinch's closing axis (a pull that lost
    the utensil), the closing axis within 20 deg of it too.  The pads met a leaning knife on the way down at 4-13 N
    at each of the six depths of one approach in turn (v8 seed 101), and descents that met another utensil or a bin
    did so again on the same line (v10 seeds 107 and 108); a spoon pinched across 13.9 mm at 18-56 mm
    deep, 4-5 N on each pad, slid out of the pads within the first 2-9 mm of the pull seven times in 60 s (v10
    seeds 1 and 106)."""
    cost = 0.0
    cmin = math.cos(20.0 * DEG)
    for p, a, *c in lines:
        if float(pin.a @ a) > cmin and (not c or abs(float(pin.c @ c[0])) > cmin):
            r = pin.p - p
            if float(np.linalg.norm(r - float(r @ a) * a)) < 0.006:
                cost += SELF_LINE_COST
    return cost


def deep_preference(env, it):
    """``standing_preference``, with pinches deeper than 20 mm on the upper end preferred too, up to 45 mm (more of
    the pads' length on the utensil holds it against turning in them as it is pulled out), and the closing axis
    square to the utensil's axis (a chopstick pinched with the pads 19 mm apart across its oblique section was met
    at two points and slid out as it was pulled, base run seed 107).  A spoon's or a fork's pinches count
    ``kind_cost`` against them, and a fork's on its tines' tips TIP_COST more with the approach TIP_SLANT off its
    axis."""
    base = standing_preference(env, it)

    up = up_axis(env, it)

    def f(pin) -> float:
        slant = math.acos(max(-1.0, min(1.0, -float(np.asarray(pin.a) @ up))))
        tip = TIP_COST if it.kind == "fork" and pin.depth <= 0.014 and slant > TIP_SLANT else 0.0
        return base(pin) + 20.0 * max(0.0, min(pin.depth, 0.045) - 0.02) - 3.0 * abs(float(pin.c @ up)) \
            - kind_cost(it.kind, pin.depth, pin.width) - tip
    return f


def pile_rules(pk: Picker, it, clear: float = PILE_CLEAR):
    """Why a pinch on ``it``, standing in a bin, is left out (None: it is not): less than ``clear`` (PILE_CLEAR;
    PILE_CLEAR_LOW where nothing else is left) clear of the other utensils, or, with the approach ARM_PILE_TILT or
    more from straight down, the arm's last links not clear of the bins and the other utensils (``arm_free``,
    ``it`` left out) at its grasp or pre-grasp point."""
    tree = arm_tree(pk.env, [it])

    def why(pin) -> str | None:
        if pin.clear < clear:
            return f"clear {1e3 * pin.clear:.1f} mm"
        if tilt_of(pin.a) >= ARM_PILE_TILT:
            q = pk.quat(pin.a, pin.c)
            for s, at in ((0.0, "grasp"), (pin.pre, "pre-grasp")):
                if not arm_free(tree, arm_axis(pk, pin.p - s * pin.a, q)):
                    return f"arm at the {at} point, tilt {tilt_of(pin.a) / DEG:.0f} deg"
        return None
    return why


def link7_hull(pk: Picker):
    """Link 7's collision hull in the wrist frame: (vertices, face normals, face offsets, centre, radius about it),
    read from the arm once (rigid with the hand, it is the same at every pose)."""
    h = getattr(pk, "link7", None)
    if h is None:
        arm = pk.env.robot.arm_ent
        V = arm.get_verts()
        V = np.asarray(V.cpu() if hasattr(V, "cpu") else V, float).reshape(-1, 3)
        wp, wq = pk.pilot._wrist()
        k = [(g.vert_start - arm.vert_start, g.n_verts) for g in arm.geoms if g.link.name == "link7"]
        Vw = (np.vstack([V[k0:k0 + n] for k0, n in k]) - wp) @ quat_to_mat(wq)
        eq = ConvexHull(Vw).equations
        c = Vw.mean(0)
        h = pk.link7 = (Vw, eq[:, :3], eq[:, 3], c, float(np.linalg.norm(Vw - c, axis=1).max()))
    return h


def link7_rule(pk: Picker, it, cl):
    """Why a pinch on ``it`` is left out for link 7 (None: it is not): at the grasp point or back along the approach
    to the pre-grasp point (the gripper's own SWEEP), link 7's hull less than LINK7_CLEAR clear of a bin (the bins as
    boxes, ``in_opening``, and their surfaces) or of another utensil (their surfaces; face planes as
    ``Gripper.clearance`` takes them)."""
    env, grip = pk.env, pk.grip
    V, N, d, c0, rad = link7_hull(pk)
    others = [o for o in env.active() if o is not it]
    pts = [env.bin_surface(b) for b in env.bins] + [env.item_surface(o) for o in others]
    names = [b.label for b in env.bins] + [o.label for o in others]
    owner = np.concatenate([np.full(len(P), k) for k, P in enumerate(pts)])
    tree = cKDTree(np.vstack(pts))

    def why(pin) -> str | None:
        R = grip.rotation(pin.a, pin.c)
        for s in SWEEP:
            p = pin.p - s * pin.a
            W = (V - grip.g_w) @ R.T + p
            if not in_opening(cl, W, LINK7_CLEAR, hulls=[W]):
                return f"link 7 within {1e3 * LINK7_CLEAR:.1f} mm of a bin's wall {1e3 * s:.0f} mm back"
            idx = tree.query_ball_point((c0 - grip.g_w) @ R.T + p, r=rad + LINK7_CLEAR)
            if idx:
                h = (((tree.data[idx] - p) @ R + grip.g_w) @ N.T + d).max(1)
                j = int(np.argmin(h))
                if h[j] < LINK7_CLEAR:
                    return f"link 7 {1e3 * h[j]:.1f} mm from {names[owner[idx[j]]]} {1e3 * s:.0f} mm back"
        return None
    return why


def either(*rules):
    """The first reason any of ``rules`` gives to leave a pinch out (None: none does)."""
    def why(pin) -> str | None:
        return next((w for w in (r(pin) for r in rules) if w is not None), None)
    return why


def ruled_pinch(grip, cl, cands: list, table_z: float, prefer=None, keep: int = 40, clear_wall: float = CLEAR_WALL,
                rim: bool = False, rules=None):
    """``best_pinch`` (the same ranking, sweep and ``exact_fit``) passing over the pinches ``rules`` leaves out:
    (the best that passes, the one ``best_pinch`` gives, why the pinches before the first were left out)."""
    rough = []
    for pin in cands:
        if cl.boxes:
            H = grip.hull_vertices(pin.p, pin.a, pin.c, pin.gap)
            if not in_opening(cl, np.vstack(H), clear_wall, hulls=H if rim else None):
                continue
        fit = check(grip, cl, pin, table_z, steps=(0.0,), near=True)
        if not fit.ok(clear_wall):
            continue
        pin.score = rate(pin, fit, prefer)
        rough.append(pin)
    rough.sort(key=lambda p: -p.score)
    swept = []
    for pin in rough[:keep]:
        fit = check(grip, cl, pin, table_z)
        if not fit.ok(clear_wall):
            continue
        pin.clear, pin.push = fit.part, fit.push
        pin.score = rate(pin, fit, prefer)
        swept.append(pin)
    swept.sort(key=lambda p: -p.score)
    plain, whys = None, []
    for pin in swept:
        if not exact_fit(grip, cl, pin, table_z, clear_wall):
            continue
        plain = pin if plain is None else plain
        why = rules(pin) if rules is not None else None
        if why is None:
            return pin, plain, whys
        whys.append(why)
    return None, plain, whys


# ── the policy ─────────────────────────────────────────────────────────────────────────────────────────────────────
def best_standing(pk: Picker, items, failed, fails=None, self_hits=None, clear_wall: float = CLEAR_WALL,
                  rim: bool = False, lines=None, pile_clear: float = PILE_CLEAR):
    """The best pinch on the upper end of any utensil standing in a bin, with the walls' clearance and the rim test
    given: (utensil, pinch) or None.  A utensil's pinches are planned with SELF_MARGIN more opening per descent that
    stopped on it (``self_hits``: the pads met a spoon's bowl five times in a row with the 3 mm margin, v4 seed 100)
    and ``line_cost`` against each pinch on the approach line of such a descent (``lines``), and its failed picks
    (``fails``) count ITEM_FAIL_COST each against it, so that the others are picked first (a fork that turned in the
    pads four times running, pulled from a full pile, fell out; once the pile has thinned, it is free of its
    neighbours).  Pinches with link 7 within BASE_NEAR of the shoulder are left out, those within BASE_SOFT score
    less (``base_cost``).  The pile rules (``pile_rules``, at least ``pile_clear`` from the other utensils) and link
    7's clearance (``link7_rule``) leave pinches out; when that changes the pick, the trace says so ("pile rule")."""
    env = pk.env
    fails = fails if fails is not None else Counter()
    self_hits = self_hits if self_hits is not None else Counter()
    lines = lines if lines is not None else {}
    best = plain_best = None
    for it in items:
        cl = clutter_for(env, it, mates=lambda o, it=it: same(it, o))
        pref = deep_preference(env, it)
        ln0 = tuple(lines.get(it.label, ()))

        def prefer(pin, pref=pref, cl=cl, ln=ln0):
            return pref(pin) - squeeze_cost(pk.grip, cl, pin) - line_cost(pin, ln) - base_cost(pin)
        margin = OPEN_MARGIN + SELF_MARGIN * min(self_hits[it.label], 3)
        cands = [pin for pin in upper_candidates(pk, it, margin) if base_dist(pin) >= BASE_NEAR]
        pin, plain, whys = ruled_pinch(pk.grip, cl, cands, pk.table_z, prefer=avoiding(prefer, list(failed)),
                                       clear_wall=clear_wall, rim=rim,
                                       rules=either(pile_rules(pk, it, pile_clear), link7_rule(pk, it, cl)))
        if plain is not None:
            rank0 = plain.score - ITEM_FAIL_COST * fails[it.label]
            if plain_best is None or rank0 > plain_best[2]:
                plain_best = (it, plain, rank0, whys)
        if pin is None:
            continue
        rank = pin.score - ITEM_FAIL_COST * fails[it.label]
        if best is None or rank > best[2]:
            best = (it, pin, rank)
    if plain_best is not None and (best is None or best[1] is not plain_best[1]):
        it0, pin0, _, whys0 = plain_best
        note(env, "pile rule: %s's pinch (score %.2f, clear %.4f) left out: %s; %s", it0.label, pin0.score,
             pin0.clear, whys0[0] if whys0 else "?", "no pick" if best is None else
             f"{best[0].label}'s pinch instead (score {best[1].score:.2f}, clear {best[1].clear:.4f})")
    return None if best is None else best[:2]


def policy(env, pilot: Pilot):
    pk = Picker(env, pilot, hold_on_hit=True)
    homes = Homes(env)
    failed: list = []            # grasp points of pinches that missed or lost the utensil, planned around afterwards
    tries: Counter = Counter()   # picks of each utensil outside the bins
    fails: Counter = Counter()   # failed picks of each utensil standing in a bin
    self_hits: Counter = Counter()   # descents onto each utensil that stopped on it
    lines: dict = defaultdict(list)  # their grasp points and approaches, and those of pulls that lost it, by label
    stuck: dict = {}             # utensils outside the bins with no pinch, by label: the scene's version then
    version = 0                  # how many utensils have been put away (the scene changes)
    stirs = 0
    stir_none = -1               # the scene's version when a stir last found nothing to nudge
    offs: dict = {}              # utensils whose pinch was not taken with the hand off it:
                                 # (times, version, snapshot)
    low: dict = {}               # those deprioritized (DEPRIO_SKIPS): (version, snapshot) then
    for rnd in range(ROUNDS):
        homes.update()
        todo = [it for it in env.active() if not homes.done(it)]
        note(env, "round %d: %s", rnd, homes.state())
        if not todo:
            # rest clear of everything: the episode ends here once the robot has stopped; if it does not (a
            # utensil still moving, or one that leaves its bin), the work goes on
            yield from pk.rest(seconds=1.0)
            if any(not homes.done(it) for it in env.active()):
                continue
            if pk.p[2] < 0.4:
                yield from pk.glide(pk.p + UP * 0.02, pk.q, pk.gap, speed=0.05)
            yield from pk.hold(2.0)
            continue
        standing = [it for it in todo if env.where(it) >= 0]
        loose = [it for it in todo if env.where(it) < 0 and tries[it.label] < LOOSE_TRIES
                 and stuck.get(it.label, -1) != version]
        for lab in [lab for lab, (v0, snap) in low.items() if v0 != version or moved_since(env, snap) > SCENE_MOVE]:
            note(env, "deprioritize %s: off, the scene changed", lab)
            del low[lab]
            offs.pop(lab, None)
        first = [it for it in standing if it.label not in low]
        choice = best_standing(pk, first, failed, fails, self_hits, lines=lines) if first else None
        if choice is None and first:
            choice = best_standing(pk, first, failed, fails, self_hits, clear_wall=CLOSE_WALL, rim=True,
                                   lines=lines)
        rest = [it for it in standing if it.label in low]
        if choice is None and rest and not loose:
            choice = best_standing(pk, rest, failed, fails, self_hits, lines=lines)
            if choice is None:
                choice = best_standing(pk, rest, failed, fails, self_hits, clear_wall=CLOSE_WALL, rim=True,
                                       lines=lines)
            if choice is not None:
                note(env, "deprioritize %s: picked, nothing else to pick", choice[0].label)
        if choice is None and standing and not loose and (stirs >= 3 or stir_none == version):
            # the policy would stop here: a pinch PILE_CLEAR_LOW clear of the other utensils will do
            choice = best_standing(pk, standing, failed, fails, self_hits, lines=lines, pile_clear=PILE_CLEAR_LOW)
            if choice is None:
                choice = best_standing(pk, standing, failed, fails, self_hits, clear_wall=CLOSE_WALL, rim=True,
                                       lines=lines, pile_clear=PILE_CLEAR_LOW)
            if choice is not None:
                note(env, "pile rule: nothing passes at %.1f mm; %s's pinch %.2f mm clear taken", 1e3 * PILE_CLEAR,
                     choice[0].label, 1e3 * float(choice[1].clear))
        if choice is not None:
            it, pin = choice
            src = env.bins[env.where(it)]
            note(env, "pick %s from %s: score %.2f clear %.4f push %.1f depth %.3f width %.4f", it.label, src.label,
                 pin.score, pin.clear, pin.push, pin.depth, pin.width)
            weak = WEAK_N.get(it.kind) if fails[it.label] < WEAK_UNTIL else None
            if not (yield from grab(pk, it, pin, mates=same, weak=weak, close_guard=CLOSE_GUARD_N)):
                failed.append(pin.p.copy())
                fails[it.label] += 1
                if pk.miss in ("self", "hit"):
                    self_hits[it.label] += pk.miss == "self"
                    lines[it.label].append((pin.p.copy(), np.asarray(pin.a, float).copy()))
                if pk.off_skip:
                    n0, v0, snap0 = offs.get(it.label, (0, version, None))
                    if snap0 is None or v0 != version or moved_since(env, snap0) > SCENE_MOVE:
                        n0, v0, snap0 = 0, version, snapshot(env)
                    offs[it.label] = (n0 + 1, v0, snap0)
                    if n0 + 1 >= DEPRIO_SKIPS and it.label not in low:
                        low[it.label] = (version, snapshot(env))
                        note(env, "deprioritize %s: its pinch not taken %d times with the hand off it since the"
                             " scene changed", it.label, n0 + 1)
                continue
            r = yield from pull_out(pk, it, src, mates=same)
            if r != "out":
                # lost, or held but caught in the bin (or dragging another up, and lowered back): let go there
                failed.append(pin.p.copy())
                fails[it.label] += 2 if r == "drag" else 1
                if r == "lost":
                    lines[it.label].append((pin.p.copy(), np.asarray(pin.a, float).copy(),
                                            np.asarray(pin.c, float).copy()))
                if r == "stuck":
                    yield from pk.guarded(pk.p - up_axis(env, it) * 0.03, pk.gap, speed=0.02, guard=GUARD_N)
                yield from leave(pk, back=0.06, parts=[it])
                continue
            ok = yield from put_away(pk, it, homes, src=src)
            version += 1
            note(env, "put away %s: %s", it.label, ok)
            continue
        if loose:
            it = min(loose, key=lambda o: (tries[o.label], float(np.linalg.norm(env.item_pose(o)[0][:2]
                                                                                  - pk.pilot.grasp_now()[:2]))))
            r = yield from pick_loose(pk, it, homes, failed)
            if r is None:
                stuck[it.label] = version
                continue
            tries[it.label] += 1
            version += 1
            note(env, "loose %s: %s", it.label, r)
            continue
        if standing and stirs < 3:
            stirs += 1
            note(env, "no pinch on %s: stir", [it.label for it in standing])
            if (yield from stir(pk, standing)):
                version += 1
                continue
            if stir_none != version:
                stir_none = version
                continue
        note(env, "nothing to do: %s", [it.label for it in todo])
        break
    note(env, "rest: %s", homes.state())
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    ap.add_argument("--trace", type=Path, default=None, help="write the expert's trace to DIR/trace_seedN.log")
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "cb_sort_utensils"
    from scripts.contactbench.experts._common import make_env

    env = make_env(task, arm=ARM)
    results = []
    for e in range(a.episodes):
        h = None
        if a.trace is not None:
            a.trace.mkdir(parents=True, exist_ok=True)
            h = logging.FileHandler(a.trace / f"trace_seed{a.seed + e}.log", mode="w")
            h.setFormatter(logging.Formatter("%(message)s"))
            log.addHandler(h)
            log.setLevel(logging.INFO)
            log.propagate = False
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        if h is not None:
            log.removeHandler(h)
            h.close()
        results.append(r)
        print(json.dumps(r), flush=True)
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
