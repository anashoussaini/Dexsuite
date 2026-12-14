"""Scripted expert for ``cb_turn_key`` (ContactBench's expert for task 27, on DexSuite's Franka + UMI).

  0  hover above the key's bow, the closing axis across the bow plate (of its two directions, the one nearer the
     hand's home yaw), fingers open; a small clockwise probe shows which way the wrist's last joint runs;
  1  descend until the fingertips are TIP_CLEAR above the lock's cone (the pads straddle the bow's 2.5 mm faces);
  2  close: the finger drives (4000 N/m) closed on the 2.5 mm bow pinch it with about 6 N per pad (ContactBench's
     band is 6-20 N);
  3  turn clockwise about the MEASURED plug axis, a bounded lead ahead of the MEASURED plug angle, until the MEASURED
     deadbolt is CLEAR_MARGIN past the strike jamb, yielding in the plane across the axis to the MEASURED force on
     the hand (ContactBench's pad-balance servo: the arm drifts off its target near the wrist's limit, and a hand
     off the plug axis pushes the key sideways and pinches it lopsided).  The key is free in the keyway (it turns
     the plug through the blade's contact; the keyway's lost motion is about 6.5 deg), so the pinch keeps it seated;
  4  a turn longer than the wrist's last joint allows REGRASPS (ContactBench does the same on its 360 deg lock):
     take the lead out (the key turns back inside its play, the plug stays), open, rise until the fingertips clear
     the bow, swing the open hand back 180 deg about the plug axis (the bow plate maps onto itself), come down and
     close again.  The swing takes T_SWING: the arm's IK moves each joint at most 0.05 rad per step, and a faster
     swing makes it turn the hand with the shoulder too, throwing the hand half a metre off the lock.  The lock's
     friction spring holds the plug meanwhile;
  5  take the lead out, open the fingers, rise RETREAT and stay still: the task then pushes the leaf open
     (door-can-be-opened probe).

    python scripts/contactbench/experts/turn_key.py [u90|u180|u270|u360] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import (  # noqa: E402
    Episode, Pilot, axis_angle, mat_to_quat, np1, quat_mul, quat_to_mat, smooth, unit)
from scripts.contactbench.experts._doors import leaf_top, wrist_joint  # noqa: E402

DEG = math.pi / 180
HOVER = 0.08
TIP_CLEAR = 0.003            # m, fingertips above the lock's cone face (ContactBench: 2.8 mm)
GAP_OPEN = 0.040             # m, open pads around the 20 mm wide bow (also while swinging back)
TURN_LEAD, TURN_RATE = 18 * DEG, 35 * DEG       # rad, rad/s (ContactBench's values)
CLEAR_MARGIN = 0.0003        # m, the deadbolt past the jamb face (ContactBench)
STROKE_MARGIN = 12 * DEG     # rad, wrist range kept in hand at the end of a stroke
PROBE_TURN = 4 * DEG         # rad, the probe of the wrist joint's direction
GIVE_GAIN = 2e-5             # m/N per step of admittance across the plug axis while turning
BOW_CLEAR = 0.008            # m, the fingertips above the bow's end while the open hand swings back
T_HOVER, T_DESC, T_RAMP = 1.5, 1.4, 0.6
T_RELAX, T_OPEN, T_LIFT = 0.3, 0.4, 0.6     # s, taking the lead out, opening (ContactBench), rising off the bow
T_SWING = 6.0                # s, the regrasp's half-turn swing (peak 45 deg/s on the wrist's last joint)
T_RELEASE = 0.6              # s, opening at the end
RETREAT, T_RETREAT = 0.12, 1.4   # m, s (ContactBench)
CONE_R = 0.022               # m, the lock cone's collision hulls ring the keyway, centred 14-16 mm off the plug axis


def policy(env, pilot: Pilot):
    dt = env.control_dt
    axis_p, up = (np1(x) for x in env.plug_axis())
    kq = np1(env.key_pose()[1])
    across = quat_to_mat(kq)[:, 2]                     # the bow plate's normal
    across = unit(across - up * float(across @ up))
    top = leaf_top(env, axis_p, up, CONE_R)
    grip = axis_p + up * (top - float(axis_p @ up) + TIP_CLEAR + pilot.tip_reach)
    jamb = env.lp["jamb_clear_mm"] * 1e-3 + CLEAR_MARGIN
    flat = [unit(np.cross(up, across)), across]        # the plane across the plug axis

    def plug() -> float:
        return float(np1(env.plug_turn())[0])

    def turned(q0, th):
        """Wrist orientation turned th clockwise (seen from above) about the plug axis from q0."""
        return quat_mul(mat_to_quat(axis_angle(up, -th)), q0)

    def let_go(q, g_from, seconds):
        """Take the turn's lead out (the hand back to the measured plug angle, the key turning back inside its play),
        then open the fingers where the hand is over ``seconds``."""
        yield from pilot.hold(grip, q, g_from, T_RELAX)
        n = int(seconds / dt)
        for j in range(n):
            yield pilot.action(grip, q, g_from + (GAP_OPEN - g_from) * smooth((j + 1) / n))

    # hover with the closing axis across the bow (the direction nearer the hand's home yaw); probe which way the
    # wrist's last joint runs as the hand turns clockwise
    start = pilot.grasp_now()
    above = grip + up * HOVER
    c_home = quat_to_mat(pilot.origin_q) @ pilot.closing_w
    q0 = pilot.quat_for(-up, across if float(c_home @ across) >= 0 else -across)
    yield from pilot.move(start, above, q0, GAP_OPEN, T_HOVER)
    q7a, lo, hi = wrist_joint(env)
    for _ in range(int(0.4 / dt)):
        yield pilot.action(above, turned(q0, PROBE_TURN), GAP_OPEN)
    sign = 1.0 if wrist_joint(env)[0] > q7a else -1.0
    yield from pilot.reach(above, q0, GAP_OPEN)
    yield from pilot.move(above, grip, q0, GAP_OPEN, T_DESC)
    yield from pilot.close(grip, q0, GAP_OPEN)
    g_hold = pilot.grip_gap

    # turn on the MEASURED plug with a bounded lead; regrasp when the wrist's last joint nears its limit
    th_cmd, swing, k, k0 = 0.0, 0.0, 0, 0
    while float(np1(env.deadbolt_retraction())[0]) < jamb and k < int(40.0 / dt):
        k += 1
        q7 = wrist_joint(env)[0]
        room = (hi - q7) if sign > 0 else (q7 - lo)
        if room < STROKE_MARGIN:
            th = plug() - swing
            yield from let_go(turned(q0, th), g_hold, T_OPEN)
            bow_end = float(np1(env.key_point(env.key_bow_local)) @ up)
            lift = bow_end + BOW_CLEAR - (float(grip @ up) - pilot.tip_reach)
            n = int(T_LIFT / dt)
            for j in range(n):
                yield pilot.action(grip + up * lift * smooth((j + 1) / n), turned(q0, th), GAP_OPEN)
            yield from pilot.reach(grip + up * lift, turned(q0, th), GAP_OPEN, tol=0.002, rot_tol=5 * DEG, timeout=1.0)
            n = int(T_SWING / dt)
            for j in range(n):
                yield pilot.action(grip + up * lift, turned(q0, th - math.pi * smooth((j + 1) / n)), GAP_OPEN)
            swing += math.pi
            q_new = turned(q0, plug() - swing)
            yield from pilot.move(grip + up * lift, grip, q_new, GAP_OPEN, T_LIFT)
            yield from pilot.close(grip, q_new, GAP_OPEN)
            g_hold = pilot.grip_gap
            th_cmd, k0 = plug(), k
            continue
        rate = TURN_RATE * smooth(min(1.0, (k - k0) * dt / T_RAMP))
        th_cmd = min(th_cmd + rate * dt, plug() + TURN_LEAD)
        yield pilot.action(grip, turned(q0, th_cmd - swing), g_hold)
        pilot.give(flat, gain=GIVE_GAIN)

    # let go, rise and stay still (the task's door-can-be-opened probe runs once the hand is clear)
    q_end = turned(q0, plug() - swing)
    yield from let_go(q_end, g_hold, T_RELEASE)
    n = int(T_RETREAT / dt)
    for j in range(n):
        yield pilot.action(grip + up * RETREAT * smooth((j + 1) / n), q_end, GAP_OPEN)
    yield from pilot.hold(grip + up * RETREAT, q_end, GAP_OPEN, 6.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. u360")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_turn_key", *a.tokens])
    from scripts.contactbench.experts._common import make_env

    env = make_env(task)
    results = []
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
