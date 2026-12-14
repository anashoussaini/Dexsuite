"""Scripted expert for ``cb_grasp_target_key_from_keychain`` (website 01; not in ContactBench's simulation).

The keychain lies on the table as it settled (the ring propped on the keys' bows).  The expert singulates the
target key by pinching it alone and lifting the whole keychain by it:

  0  read every part's MEASURED pose and collision hulls and plan the pinch (``plan_pinch``): the pads along the
     target's blade (across the fob's body) at one of its ``PINCH`` stations, the two fingers, swept from open to
     closed, touching no other part (each finger is the UMI's wedge: 2.2 mm behind the pad at the tip, 25 deg
     outward above it);
  1  come down over it with the fingers open OPEN_CLEAR past the key's edges, the fingertips TIP_OVER above the
     table (the pads begin 1.5 mm above the fingertips, and the finger frames below them are flush with them and
     grip too), re-aiming at each waypoint on the way down if the arm settled more than REAIM off it (``settle``),
     and at the bottom up off whatever the fingertips came down on (``touch_off``);
  2  close and squeeze (SQUEEZE_N per finger);
  3  lift LIFT at LIFT_SPEED: the target rises clear of the table, the ring and the other keys hanging from its
     bow or still resting on the table;
  4  hold still until the hold window has passed.

A key standing on its edge is pinched across its plate with level pads along its length.  The arm controller runs
with ARM's posture costs (joint 7 free, the others held, as in the bins and tools experts); recorded episodes carry
that controller config.

    python scripts/contactbench/experts/grasp_target_key_from_keychain.py key1 n4 [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot, make_env, np1, quat_to_mat  # noqa: E402
from scripts.contactbench.experts._pick_place import still  # noqa: E402

# the pinch candidates along each key: the pads' centre on the key's x (body frame, m).  Each puts the widest points
# under the 26 mm pads on the blade's straight edges (on the fob: at its widest, 31 mm), clear of the bow's shoulders
# (key_1: 6.3-6.7 mm half width at x -4.5..-2.7 mm), which a pad over them catches at its edge (measured: key_1
# pinched at its shoulder rolled 15 deg in the pads and dropped).  The blades' bitting edge is a 1 mm web (the
# keyway's), the other edge the full 2.5 mm.  On key_2 the pads also take the bump at the root of its blade (5.69 mm
# at x 4-6.3 mm, full height) and so bear on full-height faces on both sides: pinched on its web alone, key_2 rolled
# out of the pads 10-56 mm up with the ring and one or three keys hanging from it (at 3 or 6 N, lifted at 12 or
# 6 mm/s)
PINCH = {
    "key_1": (0.014, 0.016, 0.018, 0.020, 0.022),
    "key_2": (0.015, 0.016),
    "key_3": (0.016, 0.018, 0.020, 0.022),
    "key_fob": (-0.004, 0.000, 0.004, 0.008, 0.012),
}
PAD_HALF_W = 0.013           # m, half the pad's width (along the key)
FINGER_TIP_T = 0.0022        # m, the finger's thickness behind the pad face at the tip
FINGER_SLOPE = 0.475         # its outer face: m outward per m up (25 deg)
OPEN_CLEAR = 0.003           # m, each pad's opening past the key's edge
MARGIN = 0.001               # m, kept between the swept fingers and the other parts
EDGE_TOL = 0.0005            # m, the points of an edge this close to its outermost bear on the pad (a key rolled
                             # 10 deg moves its two plate corners 0.45 mm apart across the pads)
TIP_OVER = 0.0004            # m, the fingertips above the table
TOUCH_N = 0.5                # N on a finger at the bottom, before the close: it is on something (``touch_off``)
UNTOUCH = 0.0005             # m up at a time off it
SQUEEZE_N = 3.0              # N per finger
LIFT = 0.040                 # m (lifted 60 mm, key_2 slipped out of the pads at 51 mm in one n4 pile, as the last
                             # of the chain left the table: 1.8 -> 1.0 -> 0 N on each finger)
LIFT_SPEED = 0.012           # m/s
REAIM = 0.002                # m: an arm settled further than this off a waypoint re-aims once (``settle``)
# the arm IK's posture cost per joint (make_env's default: 0.02 on every joint), as in the bins and tools experts:
# joint 7 free, the others held.  With the default, on a long turn of the wrist joints 1 and 3 swung 1.5 and 1.9 rad
# over the hover (key1 n2, seed 108) and the arm settled 4.4 mm off; with these, joint 1 stayed within 0.2 rad
ARM = {"posture_cost": [0.1] * 6 + [0.0]}
REAIMED = [0]                # the re-aims ``settle`` made in the current episode (reported by the command line)
TOUCHED = [0]                # the steps up ``touch_off`` made in the current episode (reported likewise)


def _hulls(part) -> list[np.ndarray]:
    """The part's collision hulls, each its vertices in world (n, 3)."""
    return [np1(g.get_verts()).reshape(-1, 3) for g in part.entity.geoms]


def _overlap(poly: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """2D: do a convex point set (n, 2) and an axis-aligned box (u0, u1, v0, v1) overlap (separating axes)?"""
    from scipy.spatial import ConvexHull

    u0, u1, v0, v1 = box
    if poly[:, 0].max() < u0 or poly[:, 0].min() > u1 or poly[:, 1].max() < v0 or poly[:, 1].min() > v1:
        return False
    try:
        P = poly[ConvexHull(poly).vertices]
    except Exception:            # degenerate (a sliver): its bounding box overlaps
        return True
    corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
    for k in range(len(P)):
        e = P[(k + 1) % len(P)] - P[k]
        n = np.array([-e[1], e[0]])
        a, b = P @ n, corners @ n
        if a.max() < b.min() or b.max() < a.min():
            return False
    return True


def _blocked(others: list[np.ndarray], c, u, v, a, half: float, tip_w: float) -> int:
    """How many of the other parts' hulls the two fingers touch, swept from open to closed: the closing axis ``u``,
    the pads along ``v``, the fingers up along ``a`` from their tips at ``c + a * tip_w`` (5 mm slices)."""
    n = 0
    for H in others:
        d = H - c
        loc = np.stack([d @ u, d @ v], axis=1)
        hh = d @ a - tip_w
        for z0 in np.arange(0.0, 0.035, 0.005):
            m = (hh >= z0 - 0.0005) & (hh <= z0 + 0.0055)
            if not m.any():
                continue
            reach = half + OPEN_CLEAR + FINGER_TIP_T + FINGER_SLOPE * (z0 + 0.005) + MARGIN
            for box in ((half - MARGIN, reach, -PAD_HALF_W - MARGIN, PAD_HALF_W + MARGIN),
                        (-reach, -half + MARGIN, -PAD_HALF_W - MARGIN, PAD_HALF_W + MARGIN)):
                n += _overlap(loc[m], box)
    return n


def plan_pinch(env, tok: str):
    """The target's pinch as (the fingertips' centre (3,), closing axis (3,), half width, blocked).

    The fingers come down vertically with the pads along the key's length (level), so the closing axis is level and
    square to its edges however the key is tilted: across the blade of a key lying flat-ish, across the plate of
    one on its edge.  Each candidate (``PINCH``) is centred on the target's MEASURED hulls: the outermost points
    under the pads on either side give the centre and the half width.  ``blocked`` counts the other parts' hulls
    that the fingers would touch (``_blocked``; 0 is a clean pinch).  The fewest blocks win, then the candidate whose
    shorter edge bears on its pad over the longer stretch."""
    from dexsuite.environments.single.contactbench.pick_place import KEY_ASSETS, TABLE_Z

    asset = KEY_ASSETS[tok]
    part = env.keys[tok]
    p = np1(part.entity.get_pos()).reshape(3)
    R = quat_to_mat(np1(part.entity.get_quat()).reshape(4))
    own = np.concatenate(_hulls(part))
    others = [h for q in env.task_parts() if q is not part for h in _hulls(q)]
    ez = np.array([0.0, 0.0, 1.0])
    v = R[:, 0] - ez * R[2, 0]                                  # the pads along the key's length, level
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else np.cross(R[:, 1], ez)
    v /= np.linalg.norm(v)
    u = np.cross(ez, v)                                         # closing: level, square to the key's edges
    best = None
    for xp in PINCH[asset]:
        c = p + R @ np.array([xp, 0.0, 0.0])
        lu, lv = (own - c) @ u, (own - c) @ v
        under = np.abs(lv) <= PAD_HALF_W
        if not under.any():
            continue
        hi, lo = lu[under].max(), lu[under].min()
        on_hi, on_lo = lu[under] >= hi - EDGE_TOL, lu[under] <= lo + EDGE_TOL
        grip = min(np.ptp(lv[under][on_hi]), np.ptp(lv[under][on_lo]))   # the shorter edge stretch on a pad
        c = c + u * 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        tip_w = TABLE_Z + TIP_OVER - c[2]
        blocked = _blocked(others, c, u, v, ez, half, tip_w)
        score = (blocked, -grip)
        if best is None or score < best[0]:
            best = (score, (c + ez * tip_w, u, half, blocked))
    return best[1]


def _finger_forces(pilot: Pilot) -> list[float]:
    """The contact force on each finger, pad and frame together (N): what the finger drive's current reads."""
    hand = pilot.env.robot.hand_ent
    f = np1(hand.get_links_net_contact_force()).reshape(-1, 3)
    return [float(np.linalg.norm(f[[i for i, l in enumerate(hand.links) if side in l.name]].sum(0)))
            for side in ("left", "right")]


def close_on_key(pilot: Pilot, p, q, gap_from: float, squeeze: float, speed: float = 0.03, hold: float = 0.3):
    """``Pilot.close`` with the touch read on the whole fingers: a key lying flat (2.5 mm) meets the finger frames
    below the pads (they begin 1.5 mm above the fingertips) and may never load a pad, and the drive would then close
    on it with its full force.  Close at ``speed`` m/s of gap until both fingers bear on the key (0.5 N each), then
    squeeze it with ``squeeze`` N per finger and hold ``hold`` s, the arm yielding along all three axes."""
    dt = pilot.env.control_dt
    n = max(1, int(gap_from / speed / dt))
    g, held = gap_from, None
    for k in range(n + max(1, int(hold / dt))):
        if held is None:
            g = max(0.0, gap_from - speed * dt * (k + 1))
            if min(_finger_forces(pilot)) > 0.5:
                held = g = pilot.squeeze_gap(squeeze, pilot.gap_now())
        yield pilot.action(p, q, g)
        pilot.give(np.eye(3))
    pilot.grip_gap = g


def settle(pilot: Pilot, p, q, gap: float):
    """Re-aim on the measured error: ``Pilot.reach`` trims only errors under 4 mm into its target, and on a long turn
    of the wrist the arm's null space can drift and leave the grasp point further off (key1 n2, seed 108: joints 1
    and 3 swung 1.5 and 1.9 rad over the hover, the arm settled 4.4 mm off, every move then waited out its timeout
    and the pads closed 4 mm along the key from their station, on the bow's shoulder).  An error over REAIM goes
    into the trim at once and the waypoint is reached again."""
    e = pilot.grasp_now() - np.asarray(p, float) - pilot.bias
    if np.linalg.norm(e) > REAIM:
        REAIMED[0] += 1
        pilot.trim = pilot.trim - e
        yield from pilot.reach(p, q, gap)


def touch_off(pilot: Pilot, p, q, gap: float, tries: int = 4):
    """At the bottom of the way down, before the close: the fingertips must touch nothing.  The arm can settle up to
    0.4 mm under the bottom waypoint (the grasp point 35.0 and 35.1 mm over the table against the planned 35.4 mm,
    key3 n4 seeds 106 and 0), and TIP_OVER is 0.4 mm: on seed 106 both finger frames came down on the table with
    2.2 and 1.9 N, ``close_on_key`` took that for the key and squeezed at the open gap, and the lift took nothing.
    Hold 0.25 s; while a finger reads over TOUCH_N, come up UNTOUCH and hold again.  Returns the waypoint."""
    p = np.asarray(p, float)
    for _ in range(tries + 1):
        yield from pilot.hold(p, q, gap, 0.25)
        if max(_finger_forces(pilot)) <= TOUCH_N:
            break
        TOUCHED[0] += 1
        p = p + np.array([0.0, 0.0, UNTOUCH])
    return p


def pinch(env, pilot: Pilot, tok: str):
    """Plan the pinch of key ``tok`` (``plan_pinch``), come down onto it with the fingers open, close and squeeze.
    Returns the wrist quaternion and the open gap (``pilot.grip_gap`` holds the squeeze)."""
    tip, u, half, _ = plan_pinch(env, tok)
    if u[0] < 0:                 # either sign closes the same pinch: the one nearer the wrist's start
        u = -u
    q = pilot.quat_for([0.0, 0.0, -1.0], u)
    g_open = 2.0 * (half + OPEN_CLEAR)
    gp = tip + np.array([0.0, 0.0, pilot.tip_reach])
    start = pilot.grasp_now()
    above = gp + np.array([0.0, 0.0, 0.06])
    hover = np.array([above[0], above[1], max(above[2], start[2])])
    low = gp + np.array([0.0, 0.0, 0.012])
    yield from pilot.move(start, hover, q, g_open, 1.5)
    yield from settle(pilot, hover, q, g_open)
    yield from pilot.move(hover, above, q, g_open, 0.6)
    yield from settle(pilot, above, q, g_open)
    yield from pilot.move(above, low, q, g_open, 1.0)
    yield from settle(pilot, low, q, g_open)
    yield from pilot.move(low, gp, q, g_open, 1.2)
    gp = yield from touch_off(pilot, gp, q, g_open)
    yield from close_on_key(pilot, gp, q, g_open, SQUEEZE_N)
    return q, g_open


def policy(env, pilot: Pilot):
    q, _ = yield from pinch(env, pilot, env.chosen["Object geometry"])
    g = pilot.grip_gap
    p = pilot.last_p + pilot.bias
    pilot.bias = np.zeros(3)
    up = p + np.array([0.0, 0.0, LIFT])
    yield from pilot.move(p, up, q, g, LIFT / LIFT_SPEED)
    yield from still(pilot, up, q, g, 4.0)


def main(argv=None) -> int:
    """The command line: variant tokens, --seed, --episodes, --out (one verdict per episode), the arm controller with
    ARM's posture costs; each episode's printed verdict carries its number of re-aims (``reaims``) and of steps up
    off a touch at the bottom (``touch_offs``)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    name = "-".join(["cb_grasp_target_key_from_keychain", *a.tokens])
    env = make_env(name, arm=ARM)
    results = []
    for e in range(a.episodes):
        REAIMED[0] = TOUCHED[0] = 0
        r = Episode(name, seed=a.seed + e, out=a.out).run(policy, env=env)
        r["reaims"], r["touch_offs"] = REAIMED[0], TOUCHED[0]
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
