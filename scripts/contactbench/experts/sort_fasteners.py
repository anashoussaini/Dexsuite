"""Scripted expert for ``cb_sort_fasteners`` (website task C05) on DexSuite's Franka + UMI.

The two bins go to the two fastener types in the bins' order (ORDER).  Until every fastener is in its type's bin:

  0  plan a pinch on the fasteners not yet in their bin on their measured poses, highest first (the top of the
     pile is the clearest; after the others a fastener whose pinch missed while the scene is unchanged, and one
     whose pinch failed twice), and take the first that has a clear one pushing into the others at most LIGHT_PUSH
     (failing that, HEAVY_PUSH, but not on a fastener whose pinch pushing more than LIGHT_PUSH missed while the
     scene is unchanged; failing that and steps 3 and 4, any clear one): from above or tilted up to 24 deg,
     the closing axis at any turn, the pads centred on the fastener's centre of mass, head or shank, checked with
     the gripper's own collision hulls swept along its approach against the other fasteners, the bins and the
     table (a fastener of the same type may be pinched along with it: it goes to the same bin; ``same``);
  1  execute it (guarded descent, slower for a pinch that pushes into the others, slow close to a light squeeze,
     the hold checked on both pads and no fastener of the other type on a pad), lift it clear of the pile (or out
     of a wrong bin).  A descent that stopped on another fastener with nothing moved is not planned again while the
     scene is unchanged (``planner``), and that fastener's next rounds take these steps in this order: drop it
     apart from what it touches as in 3 (``scatter`` on it), plan it again, and if a descent stops on another
     fastener again, pinch it together with the fasteners of its type it touches and put them in its bin as one
     (``pair``, where the bundle fits the bin's opening).  A fastener is tried at most MISS_CAP times while the
     scene is unchanged (no fastener put away, no bundle dropped apart or shoved), so that the others are tried.
     No pinch is planned that the arm cannot reach (link 7 within REACH_FAR of the shoulder, ``in_reach``; a
     fastener with none is left where it lies, ``reachable``) or after which it could not reach to let the
     fastener go over its bin (``let_go_reach``), nor one like a pinch that missed while the fasteners it
     involved are still where they were then (``dead_out``), in any of these steps;
  2  carry it over its type's bin, its footprint centred over the place there farthest from the fasteners already
     in it (``drop_offset``), its lowest point RELEASE_ABOVE over the rim, let go, leave upwards and check where
     it came to rest; but if a fastener of the other type rose RIDE_RISE with it (caught on it), let them fall
     apart on the table instead, as in 3 (``let_fall``);
  3  if no fastener left on the table has a clear pinch pushing at most HEAVY_PUSH (they lie in touching groups
     of both types), pinch the highest of them (one whose pinch missed last) together with what it touches, the
     pads outside the bundle (``bundle_pinch``), raise the bundle, carry it away from the others and let it fall
     (``scatter``, if SCATTER_S + PICK_S are left in the episode; not on a fastener whose scatter was tried while
     the scene is unchanged): the fasteners come apart where they land, and the expert plans again;
  4  failing that, push a fastener lying on the table in a cluster out of it with the closed fingers, no pinch
     needed (``shove``, if SHOVE_S + PICK_S are left), and plan again;
  5  with nothing left to try, start afresh on the scene as it is (the misses, the grasp points planned around and
     the blocks forgotten) if anything was tried since the start or the last start afresh.  There is no count of
     picks: the expert stops when every fastener is in its bin, when the episode ends, or when a start afresh
     finds nothing to try.

Then rest clear of everything: the robot stops and touches nothing.

    python scripts/contactbench/experts/sort_fasteners.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scipy.spatial import cKDTree  # noqa: E402

from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, CLEAR_PART, CLEAR_WALL, DEG, DOWN, FASTENER_MARGIN, GUARD_N, HELD_N, OTHER_N, TIP_ABOVE_TABLE, UP, Clutter,
    Picker, avoiding, best_pinch, candidates, com_world, depths_bottom, drop_spot, first_over, fit_offset,
    frames_free, free_candidates, free_preference, highest_first, put_in_bin, quat_angle, top_of_scene)
from scripts.contactbench.experts._common import Episode, Pilot, mat_to_quat  # noqa: E402

ORDER = ("l6p5", "nut")      # the bins' fastener types, in the bins' order
# the pile is tight: a pinch planned to push into the other fasteners (PUSH_COST's sum, mm) met them on the way down and
# the guarded descent stopped (seed 0: 9 of 15 pinches, pushes 37-84); those within LIGHT_PUSH are tried first, and a
# fastener whose pinch failed twice waits until the others have been tried
LIGHT_PUSH = 10.0
HEAVY_PUSH = 30.0            # pinches pushing more than this wait until the bundles are dropped apart (``scatter``):
                             # seed 0, nuts standing in a touching group, four pinches pushing 89-198 missed one after
                             # the other; seed 101, one pushing 24 held, 21-114 missed
LIFT = 0.06                  # m, lifted clear of the pile
RELEASE_ABOVE = 0.008        # m, the fastener's lowest point over the rim when it is let go
SCATTER_LIFT = 0.05          # m, the bundle's lowest point over the table when it is let fall
SCATTER_SHIFT = 0.04         # m, how far it is carried from the middle of the other fasteners first
# planned on the fastener alone, a bundle's pinch put the pads beside it, where the fasteners it touched lay: the four
# pinches pushed 68-212 into them, every descent stopped on them and nothing was lifted (seed 100); a bundle is now
# planned with the pads outside it.  Fasteners touch when their surface points (1.5 mm apart) come this close
TOUCH_GAP = 0.003            # m
# seed 107 (the start at rest): five sorted, the planner's only pinch left pushed 23.7 into the nut lying beside its
# target on the table; the descent stopped on that nut at 3.3 N (GUARD_N), nothing moved, and the same pinch was tried
# 18 times running until the rounds ran out.  Such a plan is now left out while the scene is unchanged (a pinch whose
# grasp point is within BLOCK_NEAR and whose closing axis is within BLOCK_TURN of it, either way round), and the
# fastener's next rounds drop it apart from what it touches, plan it again, then pinch it with its neighbours of its
# type (policy)
BLOCK_NEAR = 0.004           # m
BLOCK_TURN = 10.0 * DEG
STILL = 0.001                # m, "nothing moved": the target and the fasteners the descent stopped on, centres
STILL_TURN = 2.0 * DEG       # and turned no more than this (``dead_out``)
MISS_CAP = 3                 # pinches on one fastener while the scene is unchanged
# MISS_CAP counts the pinches in one version of the scene, and the scatter's fallback pinch was not counted: a lone
# fastener whose pinch missed with nothing moved could be pinched the same way again in each scatter and, after a
# start afresh, in each version.  A pinch that missed with the fastener and the fasteners it involved (its bundle,
# what the descent stopped on, what touches it) left within STILL and STILL_TURN is now kept against their poses,
# and no pinch like it (grasp point within BLOCK_NEAR, approach and closing axis within BLOCK_TURN, the closing
# axis either way round) is planned in any step while they all stay there (``dead_out``); one of them moving lifts
# it for the pinches that involved that one, and a start afresh does not
# the arm's reach: link 7's origin is LINK7_BACK behind the grasp point along the approach.  A pinch with link 7
# farther than REACH_FAR from the shoulder at the grasp point or the pre-grasp point is not planned (``in_reach``;
# the arm stops short and the fingers close off the fastener), a fastener with no pinch within it is left where it
# lies (``reachable``), a pinch after which link 7 would be farther than that where the fastener is let go over its
# bin's middle is not planned for a put-away (``let_go_reach``: the hand keeps its turn on the way, and the arm
# would let it go short of the bin), and the place it is let go over its bin is drawn in towards the bin's middle
# until it is within it (``drop_offset``).  Measured with a reach probe (seed 0): the grasp point
# sent out station by station along rays 35 and 50 deg off the robot's front, the fingertips 6 and 60 mm over the
# table, the approach from above or tilted 24 deg outwards, inwards or sideways, the closing axis along, across or at
# 45 deg to the ray.  The arm put it within 0.8 mm of every target with link 7 up to 0.777-0.801 m from the shoulder
# (the least: tilted outwards, at the table), missed the next ones out (0.797-0.821 m) by 4.7-16.1 mm and never
# brought link 7 past 0.795-0.816 m; the closing axis made no difference.  REACH_FAR keeps 7 mm inside the least
SHOULDER = np.array([0.0, 0.0, 0.333])   # m, the arm's shoulder (joint 2's axis), over the robot's base
LINK7_BACK = 0.2604          # m (the grasp point 0.1534 m past the hand's mount, the mount 0.107 m past link 7)
REACH_FAR = 0.77             # m
# a fastener of the other type that rose this much with one lifted off the table, off the pads, is caught on it:
# carried on, it would go into the wrong bin (a test start, seed 5: a lying screw pinched end to end lifted the nut
# lying against it, with no robot contact on the nut, and both went into the screws' bin, one_type_per_bin failed);
# the two are let fall apart on the table instead (``let_fall``), as a scatter's bundle is
RIDE_RISE = 0.005            # m
# no count of picks or scatters: the expert goes on until every fastener is in its bin, the episode ends or, after
# a start afresh, nothing is left to try; a scatter (or a shove) is begun only with time left for it and a pick after
# it (seed 101: its scatter took 10.8 s, the five picks after it 10.0-12.9 s each)
SCATTER_S = 11.0             # s
SHOVE_S = 8.0                # s
PICK_S = 13.0                # s
# a fastener lying on the table with another within SHOVE_NEAR (surface to surface) and no pinch on any of them is
# pushed out of the cluster with the closed fingers, no pinch needed (``shove``).  In touching clusters there is no
# room for a finger between two parts at the table (a test start, seed 5: a lying screw with a nut against it on two
# sides, 0.1 and 0.5 mm off; none of 96 pushes per part, 24 ways, the closing axis along or across the push, the
# fingers 0 or 4 mm open, kept the gripper CLEAR_PART from the others), so a part taller than its neighbours is also
# pushed on its side over theirs: the fingertips SHOVE_OVER over the top of the neighbour, at least SHOVE_BITE under
# the part's own top
SHOVE_NEAR = 0.012           # m
SHOVE_DIST = 0.018           # m, how far it is pushed
SHOVE_CLEAR = 0.003          # m, the leading finger behind it before the push
SHOVE_TIP = 0.0025           # m, the fingertips over the table while they push
SHOVE_OVER = 0.0025          # m
SHOVE_BITE = 0.003           # m
SHOVE_SPEED = 0.02           # m/s
SHOVE_GAP = 0.004            # m, the fingers' opening while they push
SHOVE_TURNS = (0.0, 30.0, -30.0, 60.0, -60.0)   # deg, the push turned off the way away from the others' middle
# a part in a touching cluster starts nearer the others than SHOVE_WAY: pushed away from them it still slid past a
# neighbour 0.01-0.32 mm off a quarter of the way along (the test start above, every push that cleared the gripper
# checks), so its way keeps SHOVE_WAY from the others, or no less than it starts at less SHOVE_SLACK, and it ends
# SHOVE_ROOM from them
SHOVE_WAY = 0.001            # m
SHOVE_SLACK = 0.0002         # m
SHOVE_ROOM = 0.003           # m


log = logging.getLogger("cb.sort_fasteners")


def note(env, fmt: str, *args) -> None:
    """A line of the expert's trace (off unless the logger is enabled), stamped with the episode's time."""
    if log.isEnabledFor(logging.INFO):
        log.info("t=%6.2f " + fmt, float(env._t[0]) * env.control_dt, *args)


class FastenerPicker(Picker):
    """``Picker`` that records what the last guarded move that stopped touched (``stopped_on``: {label: N}, the
    parts and bins in contact with the robot then), to tell a descent that stopped on another fastener from the
    other misses; and keeps the pinches that missed with nothing moved (``dead``, see ``dead_out``) and the poses
    at which a fastener's pinches were found out of reach (``noted``, see ``note_once``) for the whole episode."""

    stopped_on: dict | None = None

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.dead: list = []
        self.noted: dict = {}

    def guarded(self, p1, gap, **kw):
        hit = yield from super().guarded(p1, gap, **kw)
        if hit:
            self.stopped_on = {k: v for k, v in self.env.robot_contact_force().items() if v > OTHER_N}
        return hit


def pose_of(env, o) -> tuple:
    """Fastener ``o``'s pose (position, rotation matrix), a copy."""
    p, R = env.item_pose(o)
    return np.array(p, float), np.array(R, float)


def moved_most(env, poses: dict) -> tuple:
    """The most any fastener of ``poses`` (label: pose) has moved since (m) and turned (rad); inf if one is gone."""
    now = {o.label: o for o in env.active()}
    d, t = 0.0, 0.0
    for lb, (p, R) in poses.items():
        if lb not in now:
            return np.inf, np.inf
        p1, R1 = env.item_pose(now[lb])
        d = max(d, float(np.linalg.norm(np.asarray(p1, float) - p)))
        t = max(t, quat_angle(mat_to_quat(R), mat_to_quat(np.asarray(R1, float))))
    return d, t


def unmoved(env, poses: dict) -> bool:
    d, t = moved_most(env, poses)
    return d < STILL and t < STILL_TURN


def touching(env, it, items) -> list:
    """The fasteners of ``items`` within TOUCH_GAP of ``it`` (surface to surface)."""
    tree = cKDTree(env.item_surface(it))
    return [o for o in items if o is not it and float(
        tree.query(env.item_surface(o), distance_upper_bound=TOUCH_GAP)[0].min()) < TOUCH_GAP]


def record_dead(pk: FastenerPicker, it, pin, involved, before: dict) -> None:
    """After a pinch ``pin`` on ``it`` missed: if neither it nor any of ``involved`` moved STILL or turned STILL_TURN
    since ``before`` (label: pose before the pinch), keep the pinch against their poses now (``dead_out``)."""
    env = pk.env
    parts = {o.label: o for o in [it, *involved]}
    d, t = moved_most(env, {lb: before[lb] for lb in parts if lb in before})
    if not (d < STILL and t < STILL_TURN):
        return
    t_miss = float(env._t[0]) * env.control_dt
    pk.dead.append((it.label, pin.p.copy(), np.asarray(pin.a, float).copy(), np.asarray(pin.c, float).copy(),
                    {lb: pose_of(env, o) for lb, o in parts.items()}, t_miss))
    note(env, "dead: the pinch on %s at %s missed with %s unmoved (%.2f mm, %.1f deg): not planned again while they "
         "stay", it.label, np.round(1e3 * pin.p, 1).tolist(), sorted(parts), 1e3 * d, t / DEG)


def dead_out(pk: FastenerPicker, it, cands) -> list:
    """``cands`` without the pinches on ``it`` like one that missed while every fastener it involved is still within
    STILL and STILL_TURN of where it was then (``record_dead``): the grasp point within BLOCK_NEAR, the approach and
    the closing axis (either way round) within BLOCK_TURN.  Each such cut is in the trace, with how far those
    fasteners have moved since."""
    env = pk.env
    rows = [r for r in pk.dead if r[0] == it.label and unmoved(env, r[4])]
    if not rows or not cands:
        return cands
    cos = float(np.cos(BLOCK_TURN))
    P = np.array([pin.p for pin in cands])
    A = np.array([pin.a for pin in cands])
    C = np.array([pin.c for pin in cands])
    cut = np.zeros(len(cands), bool)
    for lb, p, a, c, poses, t_miss in rows:
        k = (np.linalg.norm(P - p, axis=1) < BLOCK_NEAR) & (A @ a > cos) & (np.abs(C @ c) > cos) & ~cut
        if k.any():
            d, t = moved_most(env, poses)
            note(env, "dead: %d pinches on %s left out, like the miss at t=%.2f at %s (%s moved %.2f mm, %.1f deg "
                 "since)", int(k.sum()), lb, t_miss, np.round(1e3 * p, 1).tolist(), sorted(poses), 1e3 * d, t / DEG)
        cut |= k
    return [pin for pin, x in zip(cands, cut, strict=True) if not x]


def reach_of(p, a) -> float:
    """The distance from the shoulder to link 7's origin for grasp point ``p`` and approach ``a`` (world, m)."""
    return float(np.linalg.norm(np.asarray(p, float) - LINK7_BACK * np.asarray(a, float) - SHOULDER))


def in_reach(pin) -> bool:
    """Link 7 within REACH_FAR of the shoulder at the pinch and at its pre-grasp point."""
    return reach_of(pin.p, pin.a) <= REACH_FAR and reach_of(pin.p - pin.pre * pin.a, pin.a) <= REACH_FAR


def note_once(pk: FastenerPicker, it, kind: str, fmt: str, *args) -> None:
    """``note`` a finding of ``kind`` on fastener ``it`` once while it lies where it was noted (``unmoved``)."""
    seen = pk.noted.get((it.label, kind))
    if seen is None or not unmoved(pk.env, {it.label: seen}):
        pk.noted[it.label, kind] = pose_of(pk.env, it)
        note(pk.env, fmt, *args)


def reachable(pk: FastenerPicker, it, cands) -> list:
    """``cands`` within the arm's reach (``in_reach``).  A fastener with candidates but none within reach is out of
    reach where it lies; that, and pinches left out for reach, are noted once per pose (``note_once``)."""
    out = [pin for pin in cands if in_reach(pin)]
    if cands and not out:
        c = com_world(pk.env, it)
        note_once(pk, it, "unreachable", "unreachable: %s at x %.3f y %.3f (%.3f m out): link 7 %.3f m or more from "
                  "the shoulder in its %d pinches", it.label, c[0], c[1], float(np.linalg.norm(c[:2])),
                  min(reach_of(pin.p, pin.a) for pin in cands), len(cands))
    elif len(out) < len(cands):
        note_once(pk, it, "reach", "reach: %s, %d of its %d pinches left out", it.label, len(cands) - len(out),
                  len(cands))
    return out


def let_go_reach(pk: Picker, parts, b, cands) -> np.ndarray:
    """For each of ``cands`` (pinches on ``parts``, lying as they are): link 7's distance from the shoulder where
    ``put_in_bin`` would let them go over the middle of bin ``b`` (the hand turned as it pinched them, their
    footprint's centre over the bin's, their lowest point RELEASE_ABOVE over the rim)."""
    env = pk.env
    if not len(cands):
        return np.zeros(0)
    V = np.vstack([env.item_verts(o, full=True) for o in parts])
    mid = 0.5 * (V.min(0) + V.max(0))
    o, _ = env.bin_pose(b)
    there = np.array([o[0] - mid[0], o[1] - mid[1], float(o[2] + b.geom.rim) + RELEASE_ABOVE - float(V[:, 2].min())])
    P = np.array([pin.p for pin in cands]) + there
    A = np.array([pin.a for pin in cands])
    return np.linalg.norm(P - LINK7_BACK * A - SHOULDER, axis=1)


def planner(blocked: dict, version: int, home: dict | None = None):
    """The pinches planned on a fastener: ``free_candidates`` within reach (``reachable``), less those ``dead_out``
    leaves out, those like one whose descent stopped on another fastener in this version of the scene (``blocked``:
    per label, (version, grasp point, closing axis)), within BLOCK_NEAR and BLOCK_TURN, and, given ``home`` (type:
    bin), those after which the arm could not reach to let it go over its bin (``let_go_reach``, REACH_FAR)."""
    cos = float(np.cos(BLOCK_TURN))

    def plan(pk: Picker, it) -> list:
        out = dead_out(pk, it, reachable(pk, it, free_candidates(pk, it)))
        if home is not None and out:
            keep = let_go_reach(pk, [it], home[it.token], out) <= REACH_FAR
            if not keep.all():
                note_once(pk, it, "let go", "let go: %s, %d of its %d pinches in reach left out (%s)", it.label,
                          int((~keep).sum()), len(out), "all" if not keep.any() else "some")
            out = [pin for pin, k in zip(out, keep, strict=True) if k]
        bl = [(p, c) for v, p, c in blocked.get(it.label, ()) if v == version]
        if not bl:
            return out
        return [pin for pin in out if not any(float(np.linalg.norm(pin.p - p)) < BLOCK_NEAR
                                              and abs(float(pin.c @ c)) > cos for p, c in bl)]
    return plan


def drop_offset(pk: Picker, it, b, held, shift=(0.0, 0.0)) -> np.ndarray:
    """Where in bin ``b`` (bin frame, xy, as ``put_in_bin``'s offset) the footprint of ``it`` goes to let the held
    fasteners ``held`` go: the place farthest from the fasteners already in the bin (``drop_spot``, for the
    footprint of all of ``held``), ``it`` offset by ``shift`` from the middle of them.  If link 7 would be out of
    reach there (REACH_FAR), the place is drawn in towards the bin's middle until it is not."""
    env = pk.env
    there = [o for o in env.active() if env.in_bin(o, b) and all(o is not h for h in held)]
    spot = drop_spot(env, b, held, there)
    o, Rb = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    X = pk.held_points(it)
    shift = np.asarray(shift, float)
    for s in (1.0, 0.75, 0.5, 0.25, 0.0):
        off = fit_offset(env, it, b, X, s * spot + shift)
        p, _ = pk.carry_pose(it, np.eye(3), rim + RELEASE_ABOVE, (o + Rb @ np.array([off[0], off[1], 0.0]))[:2])
        if reach_of(p, pk.approach()) <= REACH_FAR:
            if s < 1.0:
                note(env, "drop: %s's place in its bin drawn in to %.0f%% for reach", it.label, 100 * s)
            return s * spot + shift
    note(env, "drop: %s's place in its bin out of reach even at the bin's middle", it.label)
    return shift


def same(it, o) -> bool:
    """Fasteners of one type go to one bin: one of the same type may be pinched along with ``it`` (seed 2: the last
    six lay on the table in touching groups, and every pinch on them that cleared the table had another fastener
    where the closing fingers would meet it)."""
    return o.token == it.token


def anyone(it, o) -> bool:
    """Any fastener may come along in a bundle that is only to be dropped apart (``scatter``)."""
    return True


def bundle_pinch(pk: Picker, it, loose, failed: list):
    """A pinch on ``it`` and the fasteners of ``loose`` it touches (TOUCH_GAP) together, all of them between the
    pads: ``free_candidates``' frames and depths on their surfaces as one part, the pads centred on the middle of
    their centres of mass or on one of them, checked with the bundle as the part to be pinched (the other fasteners
    may be pushed into, at most HEAVY_PUSH), away from the grasp points in ``failed``, within reach (``in_reach``)
    and not like one that missed on this bundle as it lies (``dead_out``, on ``it``).  (pinch, bundle), or None if
    ``it`` touches none or no such pinch is clear."""
    env = pk.env
    bundle = [it] + touching(env, it, loose)
    if len(bundle) < 2:
        return None
    S = np.vstack([env.item_surface(o) for o in bundle])
    coms = [com_world(env, o) for o in bundle]
    cands = candidates(pk.grip, S, frames_free((0.0, 12.0, 24.0)), [np.mean(coms, axis=0)] + coms, depths_bottom,
                       margin=FASTENER_MARGIN)
    cands = dead_out(pk, it, [pin for pin in cands if in_reach(pin)])
    c = S.mean(0)

    def near(X):
        return X[np.linalg.norm(X - c, axis=1) < 0.30]
    rest = [o for o in env.active() if all(o is not b for b in bundle)]
    walls = near(np.vstack([env.bin_surface(b) for b in env.bins]))
    parts = near(np.vstack([env.item_surface(o) for o in rest])) if rest else np.zeros((0, 3))
    cl = Clutter(walls, parts, S, [(*env.bin_pose(b), b.geom) for b in env.bins])
    pin = best_pinch(pk.grip, cl, cands, pk.table_z, prefer=avoiding(free_preference(env, it), list(failed)),
                     max_push=HEAVY_PUSH)
    return None if pin is None else (pin, bundle)


def on_both_pads(env, items) -> bool:
    """Some of ``items`` on each pad (HELD_N)."""
    per_pad = np.zeros(2)
    for o in items:
        per_pad = np.maximum(per_pad, np.asarray(env.pad_force(o), float))
    return bool(np.all(per_pad >= HELD_N))


def scatter(pk: Picker, items, failed: list, misses: dict, target=None, skip=(), tried=None):
    """Pinch the highest of ``items`` lying on the table that touches others (one whose pinch missed last) together
    with the fasteners it touches (any type), the pads outside them all (``bundle_pinch``; failing that, the highest
    with any clear pinch, away from the grasp points in ``failed``, with whatever it touches), raise the bundle until
    its lowest point is SCATTER_LIFT over the table, carry it SCATTER_SHIFT away from the middle of the other
    fasteners on the table and let it fall: the fasteners come apart where they land.  With ``target`` (lying on the
    table), only a bundle of it and what it touches is tried, or else one of a fastener it touches.  Without it, the
    fasteners labelled in ``skip`` are not tried (their bundles missed in this version of the scene); ``tried`` (a
    set) gets the label of the one tried.  The pinches are planned within reach and not like one that missed on the
    scene as it is (``planner``).  Returns None if no bundle was tried, False if its pinch missed, True if it was
    dropped apart."""
    env = pk.env
    loose = [it for it in items if env.where(it) < 0]
    order = sorted(highest_first(env, [o for o in loose if target is not None or o.label not in skip]),
                   key=lambda o: misses[o.label] > 0)
    if target is not None:
        if env.where(target) >= 0:
            return None
        order = [target] + touching(env, target, order)
    choice, held_check, bundle = None, None, []
    for it in order:
        found = bundle_pinch(pk, it, loose, failed)
        if found is not None:
            choice, held_check, bundle = (it, found[0]), (lambda: on_both_pads(env, loose)), found[1]
            break
    if choice is None and target is None:
        choice = first_over(pk, order, planner({}, 0), free_preference, failed=failed, mates=anyone)
    if choice is None:
        return None
    it, pin = choice
    if tried is not None:
        tried.add(it.label)
    before = {o.label: pose_of(env, o) for o in env.active()}
    if not (yield from pk.pinch(it, pin, mates=anyone, slow_push=True, held_check=held_check)):
        failed.append(pin.p.copy())
        misses[it.label] += 1
        record_dead(pk, it, pin, [o for o in bundle if o is not it] or touching(env, it, loose), before)
        return False
    held = [o for o in loose if max(env.pad_force(o)) > OTHER_N]
    low = min(float(env.lowest(o)[2]) for o in held) if held else float(env.lowest(it)[2])
    yield from pk.lift(UP, max(0.0, pk.table_z + SCATTER_LIFT - low))
    yield from let_fall(pk, held, loose)
    return True


def let_fall(pk: Picker, held, loose):
    """Carry the raised fasteners ``held`` SCATTER_SHIFT away from the middle of the others of ``loose`` and let
    them fall: they come apart where they land."""
    env = pk.env
    rest = [o for o in loose if o not in held]
    d = pk.p - (np.mean([com_world(env, o) for o in rest], axis=0) if rest else pk.p)
    d[2] = 0.0
    n = float(np.linalg.norm(d))
    if n > 1e-3:
        yield from pk.glide(pk.p + d / n * SCATTER_SHIFT, pk.q, pk.gap)
    yield from pk.open_to(pk.gap + 0.01)
    yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
    yield from pk.wait_still(loose, timeout=2.0)


def pair(pk: Picker, it, items, b, failed: list, misses: dict):
    """Pinch ``it`` (lying on the table) together with the fasteners of its type in ``items`` it touches, the pads
    outside them all (``bundle_pinch``), if the bundle as it lies fits bin ``b``'s opening 2 mm in from the rim; lift
    it and put it in ``b`` as one, the bundle's footprint centred over the place there farthest from the fasteners
    already in it (``drop_offset``, ``put_in_bin`` offset by ``it``'s place in the bundle; let fall apart on the
    table instead if a fastener of the other type rose with it, ``caught``).  Returns None if there is no such
    bundle or pinch, else whether the bundle went in."""
    env = pk.env
    if env.where(it) >= 0:
        return None
    mates = [o for o in items if o.token == it.token and env.where(o) < 0]
    found = bundle_pinch(pk, it, mates, failed)
    if found is None:
        return None
    pin, bundle = found
    if float(let_go_reach(pk, bundle, b, [pin])[0]) > REACH_FAR:
        note(env, "pair: %s's bundle could not be let go over its bin in reach", it.label)
        return None
    o, Rb = env.bin_pose(b)

    def footprint(parts):
        Q = np.vstack([env.item_verts(x, full=True) for x in parts]) @ Rb
        return 0.5 * (Q.min(0) + Q.max(0))[:2], 0.5 * (Q.max(0) - Q.min(0))[:2]
    c_all, half = footprint(bundle)
    if np.any(half > np.asarray(b.geom.inner_rim) - 0.002):
        return None
    c_it, _ = footprint([it])
    others = [x for x in env.active() if x.token != it.token]

    def held_check() -> bool:
        return on_both_pads(env, bundle) and not any(max(env.pad_force(x)) > OTHER_N for x in others)
    before = {x.label: env.item_pose(x)[0].copy() for x in env.active()}
    poses = {x.label: pose_of(env, x) for x in env.active()}
    if not (yield from pk.pinch(it, pin, mates=same, slow_push=True, held_check=held_check)):
        failed.append(pin.p.copy())
        misses[it.label] += 1
        record_dead(pk, it, pin, bundle[1:], poses)
        return False
    yield from pk.lift(UP, LIFT)
    if not pk.holds(it, same):
        yield from pk.open_to(pin.gap)
        yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
        return False
    rode = caught(env, it, before)
    if rode:
        loose = [x for x in env.active() if env.where(x) < 0]
        yield from let_fall(pk, [x for x in loose if max(env.pad_force(x)) > OTHER_N] + rode, loose)
        return False
    held = [x for x in env.active() if max(env.pad_force(x)) > OTHER_N] or bundle
    return (yield from put_in_bin(pk, it, b, drop_offset(pk, it, b, held, c_it - c_all), above=RELEASE_ABOVE))


def caught(env, it, before: dict) -> list:
    """The fasteners of the other type than ``it`` lying outside the bins and off the pads that rose RIDE_RISE
    since ``before`` (label: position): caught on what the hand lifted."""
    return [o for o in env.active() if env.where(o) < 0 and not same(it, o) and max(env.pad_force(o)) <= OTHER_N
            and float(env.item_pose(o)[0][2] - before[o.label][2]) > RIDE_RISE]


def turned_xy(v, deg: float) -> np.ndarray:
    """Horizontal vector ``v`` turned by ``deg`` about the vertical."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def shove(pk: Picker, items, skip=(), tried=None):
    """Push a fastener lying on the table out of a cluster with the closed fingers, no pinch needed: one of ``items``
    with another lying within SHOVE_NEAR of it (surface to surface), pushed SHOVE_DIST away from the middle of those
    (or that way turned by one of SHOVE_TURNS), the leading finger lowered from above to SHOVE_CLEAR behind it, the
    fingertips SHOVE_TIP over the table or SHOVE_OVER over the top of a neighbour lower than the fastener's own top
    by SHOVE_OVER + SHOVE_BITE, at SHOVE_SPEED; the way down and the push stop at GUARD_N.  A push is made
    only if on its way down and across the gripper keeps CLEAR_PART from the other fasteners and CLEAR_WALL from the
    bins, its fingertips TIP_ABOVE_TABLE over the table, link 7 within reach (REACH_FAR), and the fastener's way
    keeps SHOVE_WAY from the others (or no less than it starts at, less SHOVE_SLACK) and CLEAR_WALL from the bins and
    ends SHOVE_ROOM from the others; of those, the one that leaves it farthest from the others.  ``skip``: (label,
    turn index, height index) triples not to try (tried in this version of the scene); ``tried`` (a set) gets the
    one tried.  Returns None if no push is clear, else whether the fastener moved."""
    env = pk.env
    loose = [it for it in items if env.where(it) < 0]
    walls = np.vstack([env.bin_surface(b) for b in env.bins])
    wtree = cKDTree(walls)
    surf = {o.label: env.item_surface(o) for o in env.active()}
    run = SHOVE_CLEAR + SHOVE_DIST
    best = None
    for it in loose:
        S = surf[it.label]
        tree = cKDTree(S)
        near = [o for o in loose if o is not it and float(
            tree.query(surf[o.label], distance_upper_bound=SHOVE_NEAR)[0].min()) < SHOVE_NEAR]
        if not near:
            continue
        X = np.vstack([surf[o.label] for o in env.active() if o is not it])
        otree = cKDTree(X)
        floor = min(float(otree.query(S)[0].min()), SHOVE_WAY) - SHOVE_SLACK
        c = com_world(env, it)
        d0 = c - np.mean([com_world(env, o) for o in near], axis=0)
        d0[2] = 0.0
        if float(np.linalg.norm(d0)) < 1e-4:
            continue
        d0 = d0 / float(np.linalg.norm(d0))
        top = float(S[:, 2].max())
        tips = [pk.table_z + SHOVE_TIP] + sorted({float(surf[o.label][:, 2].max()) + SHOVE_OVER for o in near
                                                  if float(surf[o.label][:, 2].max()) + SHOVE_OVER
                                                  < top - SHOVE_BITE})
        for k, turn in enumerate(SHOVE_TURNS):
            d = turned_xy(d0, turn)
            for j, tip in enumerate(tips):
                if (it.label, k, j) in skip:
                    continue
                g0 = np.array([c[0], c[1], tip + pk.grip.tip])
                F = pk.grip.world(g0, DOWN, d, SHOVE_GAP)
                F = F[F[:, 2] < top + 0.002]          # the fingers' points level with the fastener
                g = g0 + d * (float(((S - g0) @ d).min()) - SHOVE_CLEAR - float(((F - g0) @ d).max()))
                if pk.grip.lowest(g, DOWN, d, SHOVE_GAP) - pk.table_z < TIP_ABOVE_TABLE or max(
                        reach_of(g, DOWN), reach_of(g + d * run, DOWN)) > REACH_FAR:
                    continue
                way = [g + UP * h for h in (0.08, 0.05, 0.02, 0.01, 0.0)]
                way += [g + d * x for x in np.linspace(0, run, 5)[1:]]
                if any(pk.grip.clearance(X, p, DOWN, d, SHOVE_GAP) < CLEAR_PART for p in way) or any(
                        pk.grip.clearance(walls, p, DOWN, d, SHOVE_GAP, fingers=False) < CLEAR_WALL for p in way):
                    continue
                moved = [S + d * x for x in np.linspace(0.25, 1.0, 4) * SHOVE_DIST]
                if any(float(otree.query(M)[0].min()) < floor or float(wtree.query(M)[0].min()) < CLEAR_WALL
                       for M in moved):
                    continue
                room = float(otree.query(moved[-1])[0].min())
                if room < SHOVE_ROOM:
                    continue
                if best is None or room > best[0]:
                    best = (room, it, k, j, g, d)
    if best is None:
        return None
    _, it, k, j, g, d = best
    if tried is not None:
        tried.add((it.label, k, j))
    before = env.item_pose(it)[0].copy()
    yield from pk.travel(g + UP * 0.08, pk.quat(DOWN, d), SHOVE_GAP, z_clear=top_of_scene(env) + 0.03)
    if not (yield from pk.guarded(g, SHOVE_GAP, guard=GUARD_N)):
        yield from pk.guarded(g + d * run, SHOVE_GAP, speed=SHOVE_SPEED, guard=GUARD_N)
    yield from pk.glide(pk.p + UP * 0.08, pk.q, SHOVE_GAP, speed=0.1)
    yield from pk.wait_still(list(env.active()), timeout=2.0)
    return float(np.linalg.norm(env.item_pose(it)[0] - before)) > STILL


def time_left(env) -> float:
    """Seconds left in the episode."""
    return (float(env.horizon) - float(env._t[0])) * env.control_dt


def policy(env, pilot: Pilot):
    pk = FastenerPicker(env, pilot, hold_on_hit=True)
    home = dict(zip(ORDER, env.sorting_bins(), strict=True))
    failed: list = []            # grasp points of pinches that missed, planned around afterwards
    misses = {it.label: 0 for it in env.active()}
    version = 0                  # the scene's version: one more per fastener put away, bundle dropped apart or shove
    blocked: dict = {}           # per label: (version, grasp point, closing axis) of descents stopped on another
    tries: Counter = Counter()   # (label, version): pinches on a fastener in that version of the scene
    missed: Counter = Counter()  # (label, version): those that missed; (label, version, "heavy"): those pushing more
                                 # than LIGHT_PUSH
    scattered: set = set()       # (label, version): the scatters tried
    shoved: set = set()          # (label, turn index, height index, version): the shoves tried
    step: dict = {}              # per label, after a descent stopped on another: "separate", "replan", "pair", "done"
    fresh = True                 # nothing tried since the start, or since the expert last started afresh
    while True:
        todo = [it for it in env.active() if not env.in_bin(it, home[it.token])]
        if not todo:
            break
        due = [it for it in todo if step.get(it.label) == "pair" or (
            step.get(it.label) == "separate" and time_left(env) >= SCATTER_S + PICK_S)]
        if due:
            it = due[0]
            if step[it.label] == "separate":
                step[it.label] = "replan"
                r = yield from scatter(pk, todo, failed, misses, target=it)
            else:
                step[it.label] = "done"
                r = yield from pair(pk, it, todo, home[it.token], failed, misses)
            if r is not None:
                fresh = False
                version += int(bool(r))
                continue
        # after a miss the other fasteners are tried first, and one whose pinch pushing more than LIGHT_PUSH missed
        # has no such pinch again until the scene changes
        order = sorted(highest_first(env, [it for it in todo if tries[it.label, version] < MISS_CAP]),
                       key=lambda o: (missed[o.label, version] > 0, misses[o.label] >= 2))
        heavy = [o for o in order if not missed[o.label, version, "heavy"]]
        plan = planner(blocked, version, home)
        choice = first_over(pk, order, plan, free_preference, failed=failed, max_push=LIGHT_PUSH, mates=same) or \
            first_over(pk, heavy, plan, free_preference, failed=failed, max_push=HEAVY_PUSH, mates=same)
        if choice is None and time_left(env) >= SCATTER_S + PICK_S:
            tried: set = set()
            r = yield from scatter(pk, todo, failed, misses, skip={lb for lb, v in scattered if v == version},
                                   tried=tried)
            scattered |= {(lb, version) for lb in tried}
            if r is not None:
                fresh = False
                version += int(r)
                continue
        if choice is None and time_left(env) >= SHOVE_S + PICK_S:
            tried = set()
            r = yield from shove(pk, todo, skip={(lb, k, j) for lb, k, j, v in shoved if v == version}, tried=tried)
            shoved |= {(lb, k, j, version) for lb, k, j in tried}
            if r is not None:
                fresh = False
                version += int(r)
                continue
        if choice is None:
            choice = first_over(pk, order, plan, free_preference, failed=failed, mates=same)
        if choice is None:
            if fresh:
                break
            # start afresh on the scene as it is: the misses, the grasp points planned around, the blocks forgotten
            failed.clear()
            blocked.clear()
            step.clear()
            tries.clear()
            missed.clear()
            scattered.clear()
            shoved.clear()
            misses = {it.label: 0 for it in env.active()}
            fresh = True
            continue
        fresh = False
        it, pin = choice
        tries[it.label, version] += 1
        before = {o.label: env.item_pose(o)[0].copy() for o in env.active()}
        poses = {o.label: pose_of(env, o) for o in env.active()}
        pk.stopped_on = None
        held = yield from pk.pinch(it, pin, mates=same, slow_push=True)
        if not held:
            failed.append(pin.p.copy())
            misses[it.label] += 1
            missed[it.label, version] += 1
            if pin.push > LIGHT_PUSH:
                missed[it.label, version, "heavy"] += 1
            on = [o for o in env.active() if o is not it and o.label in (pk.stopped_on or {})]
            record_dead(pk, it, pin, on + [o for o in touching(env, it, list(env.active())) if o not in on], poses)
            if on and all(float(np.linalg.norm(env.item_pose(o)[0] - before[o.label])) < STILL for o in [it, *on]):
                blocked.setdefault(it.label, []).append((version, pin.p.copy(), np.asarray(pin.c, float).copy()))
                step[it.label] = {None: "separate", "replan": "pair"}.get(step.get(it.label), step.get(it.label))
            continue
        k = env.where(it)
        lift = LIFT if k < 0 else max(LIFT, float(env.bin_pose(env.bins[k])[0][2] + env.bins[k].geom.rim) + 0.02
                                      - float(env.lowest(it)[2]))
        yield from pk.lift(UP, lift)
        if not pk.holds(it, same):
            yield from pk.open_to(pin.gap)
            yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
            continue
        rode = caught(env, it, before) if k < 0 else []
        if rode:
            loose = [o for o in env.active() if env.where(o) < 0]
            yield from let_fall(pk, [o for o in loose if max(env.pad_force(o)) > OTHER_N] + rode, loose)
            version += 1
            continue
        b = home[it.token]
        held_now = [o for o in env.active() if max(env.pad_force(o)) > OTHER_N] or [it]
        if (yield from put_in_bin(pk, it, b, drop_offset(pk, it, b, held_now), above=RELEASE_ABOVE)):
            version += 1
    for it in env.active():
        if not env.in_bin(it, home[it.token]):
            cands = free_candidates(pk, it)
            near = [pin for pin in cands if in_reach(pin)]
            ok = int((let_go_reach(pk, [it], home[it.token], near) <= REACH_FAR).sum())
            c = com_world(env, it)
            note(env, "left: %s at x %.3f y %.3f (%.3f m out), where %d: %d pinches, %d in reach, %d of those "
                 "letting it go over its bin in reach", it.label, c[0], c[1], float(np.linalg.norm(c[:2])),
                 env.where(it), len(cands), len(near), ok)
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "cb_sort_fasteners"
    from scripts.contactbench.experts._common import make_env

    env = make_env(task, arm=ARM)
    results = []
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r), flush=True)
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
