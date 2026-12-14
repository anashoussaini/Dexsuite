"""Scripted expert for ``cb_stack_cups`` (ContactBench's task 24 expert, on DexSuite's Franka + UMI).

The cup nearest the others' centroid is the stack's base and is never touched.  Then, for each other cup, nearest
first:

  0  WALL PINCH: of the rim's azimuths whose outside is at least CLEAR_OK from the other cups (the MEASURED poses;
     the clearest one if none is), take the one whose hand is turned least from the home orientation; tilt the hand
     by the wall's 12.6 deg so the pads lie along it, one finger inside the cup and one outside, the fingertips
     TIP_DEPTH down the wall, and squeeze SQUEEZE_N;
  1  lift until its base is LIFT_CLEAR above every rim, carry it over the stack's MEASURED axis;
  2  lower at DROP_SPEED to DROP_TO above its nested height, then at LOWER_SPEED (SLOW_SPEED for the last
     SLOW_FROM), servoing the carried cup's MEASURED axis onto the stack's, until its base is within RELEASE_ABOVE
     of its nested height or it touches the stack with more than 1 N (ContactBench); the speeds go by the height
     COMMANDED, as the arm lags its command by about 0.15 s of travel;
  3  stop the hand where it is (MEASURED), RELEASE_LIFT up, open the fingers (the cup settles under its own
     weight), back out along the wall and rise;

then hold still.  Every move to a cup, the lowering and the moves out are GUARDED: a MEASURED gripper force GUARD_N
over what it was at the move's start, or a grasp point ASTRAY off the path commanded so far (lagging along it is
not straying), stops the hand where it is (as it is turned); on the way to a cup it then backs off BACK_OFF and
tries another azimuth (TRIES in all).

ContactBench's expert opens its fingers inside each cup; the UMI's wedge fingers push a rim down along their 25 deg
outer faces with 0.47 of the grip, and the cup slides off (see the task 4 expert).  A pinch across the rim from
outside needs both fingers between the cups, which cups 75 mm apart (6.4 mm between rims) do not leave room for; the
wall pinch needs one finger outside, on whichever side is free.  The outer fingertip ends 6.85 - TIP_DEPTH mm above
the rim of the cup it nests into.  Picked for clearance alone, the azimuths of two cups in a row put their closing
axes 95-100 deg apart (55 and -40 deg in n5, 10 and -90 deg in n3, seed 100): on the turn between them the hand
fell off its path (50 mm off its command and diving; in n3 joint 6 at its 3.75 rad limit) and swept the stack over
at 138 and 369 N.  Turned least from home, the closing axis stays close to the cup's bearing from the robot
wherever there is room, and the turns between cups stay small.  The speeds of the lowering used to go by the
MEASURED height: the command then led the hand by 5-9 mm when the cup reached its nest, and the fingers opened at
that command, so the arm pressed the outer fingertip onto the rim below at 70-210 N (n3, seeds 102 and 109).

    python scripts/contactbench/experts/stack_cups.py [n2|n3|n5] [--seed N] [--episodes N]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot, np1, unit  # noqa: E402
from scripts.contactbench.experts._pick_place import move_gap, run_cli, still, turn_move  # noqa: E402

TIP_DEPTH = 0.005            # m, fingertips down the wall from the rim
SQUEEZE_N = 5.0              # N per finger
GAP_OPEN = 0.008             # m, pads open around the 1 mm wall
INNER_SHIFT = 0.0013         # m, pads' centre inside the wall's mid-surface (the inner pad meets the curved wall
                             # at its edges, 2.6 mm before its centre)
LIFT_CLEAR = 0.025           # m (ContactBench)
DROP_SPEED, DROP_TO = 0.050, 0.015   # m/s, m: the free descent over the stack (five cups in the one-minute limit)
LOWER_SPEED = 0.025          # m/s (ContactBench)
SLOW_FROM, SLOW_SPEED = 0.004, 0.005   # m, m/s: the last 4 mm slowly (the walls meet at the nested height)
RELEASE_ABOVE = 0.0008       # m (ContactBench)
SERVO = 0.2                  # of the axis error per step (ContactBench)
BETA = math.atan(0.2228)     # the cup wall's lean from the vertical
R_MID = 0.0343 - 0.00051     # m, the rim's mid-wall radius
FINGER_W = 0.013             # m, half the finger's width near the tip
CLEAR_OK = 0.010             # m between the outside finger and the other cups' rims: room enough
GUARD_N = 3.0                # N of gripper force (MEASURED) over a move's start: an unplanned contact (a cup: 0.2 N)
ASTRAY = 0.020               # m, grasp point off the path commanded so far (the descent to a cup lags 42 mm along it)
RELEASE_LIFT = 0.001         # m, the hand's stop over where it is when the cup is let go (28 N/mm of arm stiffness)
BACK_OFF = 0.015             # m
TRIES, TRIED_NEAR = 3, 20    # azimuths tried per cup, deg between them
DESCEND = 0.25               # m/s, the mean speed down to a cup (310 mm in 0.5 s lagged 116 mm, 44 mm sideways)


def cup_axis(env, k):
    """Base centre and axis of cup k (measured)."""
    _, R = env.part_pose(env.cups[k])
    return np1(env.cup_base(k)).reshape(3), np1(R).reshape(3, 3)[:, 2]


def wall_frame(env, k, rhat):
    """Approach, closing axis and rim mid-wall point of cup k's wall at the horizontal direction rhat."""
    from dexsuite.environments.single.contactbench.pick_place import CUP_H

    b, a = cup_axis(env, k)
    r = unit(rhat - a * float(rhat @ a))
    u = math.sin(BETA) * r + math.cos(BETA) * a                 # up along the wall
    c = math.cos(BETA) * r - math.sin(BETA) * a                 # the wall's outward normal
    m = b + CUP_H * a + R_MID * r
    return -u, c, m


def clearance(env, k, rhat, others, stack_rims):
    """Smallest gap (m) between the outside finger at azimuth rhat and the rims of the other cups."""
    from dexsuite.environments.single.contactbench.pick_place import CUP_H, CUP_RIM_R

    b, _ = cup_axis(env, k)
    lat = np.array([-rhat[1], rhat[0], 0.0])
    best = 1.0
    for j, rim_z in zip(others, stack_rims):
        cj, _ = cup_axis(env, j)
        h = rim_z - (b[2] + CUP_H) + TIP_DEPTH                 # that rim above the outside fingertip
        if h < 0:
            continue
        r0 = CUP_RIM_R + 0.0003 + h * math.tan(BETA)
        t = 0.0022 + 0.475 * h
        for rr in np.linspace(r0, r0 + t, 4):
            for ll in np.linspace(-FINGER_W, FINGER_W, 7):
                pt = b[:2] + rr * rhat[:2] + ll * lat[:2]
                best = min(best, float(np.linalg.norm(pt - cj[:2])) - CUP_RIM_R)
    return best


def turned(q0, q1) -> float:
    """Angle (rad) between two wrist orientations."""
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))


def off_path(x, p0, p1) -> float:
    """Distance (m) from x to the segment p0-p1."""
    d = p1 - p0
    u = min(1.0, max(0.0, float((x - p0) @ d) / float(d @ d))) if float(d @ d) > 1e-12 else 0.0
    return float(np.linalg.norm(x - p0 - u * d))


def guarded(pilot: Pilot, steps, gap: float):
    """Run a move's actions while the MEASURED gripper force stays within GUARD_N of its value at the start and the
    grasp point within ASTRAY of the path commanded so far (from where the hand was).  Otherwise stop: hold the
    hand where it is, as it is turned, for 0.3 s.  Returns whether the move ran to its end."""
    f0, p0 = pilot.hand_force(), pilot.grasp_now() - pilot.bias
    for a in steps:
        yield a
        here = pilot.grasp_now() - pilot.bias
        if np.linalg.norm(pilot.hand_force() - f0) > GUARD_N or off_path(here, p0, pilot.last_p) > ASTRAY:
            yield from pilot.hold(here, pilot._wrist()[1], gap, 0.3)
            return False
    return True


def wall_grasp(env, pilot: Pilot, k: int, others, rims, tried):
    """Azimuth (deg), hand orientation, approach and grasp target for cup k's wall pinch: of the azimuths TRIED_NEAR
    or more from those ``tried``, those whose outside finger is CLEAR_OK from the other cups (or the clearest), the
    one turned least from home (either way round: the fingers are symmetric)."""
    cands = []
    for ang in np.arange(0, 360, 5):
        if any(abs((ang - t + 180) % 360 - 180) < TRIED_NEAR for t in tried):
            continue
        rhat = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang)), 0.0])
        a, c, m = wall_frame(env, k, rhat)
        q = min((pilot.quat_for(a, c), pilot.quat_for(a, -c)), key=lambda x: turned(pilot.origin_q, x))
        cands.append((clearance(env, k, rhat, others, rims), turned(pilot.origin_q, q), ang, q, a, c, m))
    room = min(CLEAR_OK, max(x[0] for x in cands) - 1e-4)
    _, _, ang, q, a, c, m = min((x for x in cands if x[0] >= room), key=lambda x: x[1])
    return ang, q, a, m - a * (pilot.tip_reach - TIP_DEPTH) - INNER_SHIFT * c


def wall_pinch(env, pilot: Pilot, k: int, others, rims):
    """Pinch cup k's wall; returns the hand orientation, the grasp target and the approach (None if every try was
    stopped)."""
    tried = []
    for _ in range(TRIES):
        ang, q, a, gp = wall_grasp(env, pilot, k, others, rims, tried)
        tried.append(ang)
        above = gp - a * 0.04
        start = pilot.grasp_now()
        hover = np.array([above[0], above[1], max(above[2], start[2])])
        down = max(0.5, float(np.linalg.norm(above - hover)) / DESCEND)
        ok = yield from guarded(pilot, turn_move(pilot, start, hover, q, GAP_OPEN, 1.5), GAP_OPEN)
        ok = ok and (yield from guarded(pilot, pilot.move(hover, above, q, GAP_OPEN, down), GAP_OPEN))
        ok = ok and (yield from guarded(pilot, pilot.move(above, gp, q, GAP_OPEN, 0.6), GAP_OPEN))
        if ok:
            yield from pilot.close(gp, q, GAP_OPEN, squeeze=SQUEEZE_N)
            return q, gp, a
        # stopped: back off up the approach, as the hand is turned, and try another azimuth
        here, qh = pilot.last_p, pilot.last_q
        yield from pilot.move(here, here + np.array([0.0, 0.0, BACK_OFF]) - a * BACK_OFF, qh, GAP_OPEN, 0.5)
    return None


def policy(env, pilot: Pilot):
    from dexsuite.environments.single.contactbench.pick_place import CUP_H, NEST_STEP

    dt = env.control_dt
    n = len(env.cups)
    xy = np.array([cup_axis(env, k)[0][:2] for k in range(n)])
    base = int(np.argmin(np.linalg.norm(xy - xy.mean(0), axis=1)))
    order = sorted((k for k in range(n) if k != base), key=lambda k: float(np.linalg.norm(xy[k] - xy[base])))
    stack = [base]
    for k in order:
        top = stack[-1]
        others = [j for j in range(n) if j != k]
        rims = [cup_axis(env, j)[0][2] + CUP_H for j in others]
        pinch = yield from wall_pinch(env, pilot, k, others, rims)
        if pinch is None:
            continue
        q, p, a = pinch
        g = pilot.grip_gap
        # lift: the carried cup's base LIFT_CLEAR above every rim
        bk = cup_axis(env, k)[0]
        high = max(rims) + LIFT_CLEAR
        up = p + np.array([0.0, 0.0, max(0.0, high - bk[2])])
        yield from pilot.move(p, up, q, g, 1.2)
        # carry over the stack's axis
        bt = cup_axis(env, top)[0]
        bk = cup_axis(env, k)[0]
        dest = up + np.array([bt[0] - bk[0], bt[1] - bk[1], 0.0])
        yield from pilot.move(up, dest, q, g, 1.6)
        # lower, servoing the carried cup's axis onto the stack's
        goal = bt[2] + NEST_STEP
        p = dest.copy()
        h = cup_axis(env, k)[0][2] - goal          # the height commanded
        f0 = pilot.hand_force()
        for _ in range(int(6.0 / dt)):
            bk, bt = cup_axis(env, k)[0], cup_axis(env, top)[0]
            if (bk[2] - goal < RELEASE_ABOVE or float(np1(env.contact(env.cups[k], env.cups[top]))[0]) > 1.0
                    or np.linalg.norm(pilot.hand_force() - f0) > GUARD_N):
                break
            v = DROP_SPEED if h > DROP_TO else LOWER_SPEED if h > SLOW_FROM else SLOW_SPEED
            h -= v * dt
            e = bt[:2] - bk[:2]
            p = p + np.array([SERVO * e[0], SERVO * e[1], -v * dt])
            yield pilot.action(p, q, g)
        p = pilot.grasp_now() - pilot.bias + np.array([0.0, 0.0, RELEASE_LIFT])
        yield from move_gap(pilot, p, q, g, GAP_OPEN, 0.6)
        yield from pilot.hold(p, q, GAP_OPEN, 0.2)
        back = p + a * -0.02
        if not (yield from guarded(pilot, pilot.move(p, back, q, GAP_OPEN, 0.4), GAP_OPEN)):
            back = pilot.last_p                 # stopped backing out: rise straight up from here
        yield from guarded(pilot, pilot.move(back, back + np.array([0.0, 0.0, 0.05]), pilot.last_q, GAP_OPEN, 0.5),
                           GAP_OPEN)
        stack.append(k)
    yield from still(pilot, pilot.last_p, pilot.last_q, GAP_OPEN, 3.0)


if __name__ == "__main__":
    raise SystemExit(run_cli("stack_cups", policy, __doc__))
