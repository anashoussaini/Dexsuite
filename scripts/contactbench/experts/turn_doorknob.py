"""Scripted expert for ``cb_turn_doorknob`` (ContactBench's expert for task 28, on DexSuite's Franka + UMI).

  0  hover above the knob, the closing axis horizontal and turned YAW0 counter-clockwise of the gripper's home yaw;
  1  descend until the pads straddle the knob's widest section, with the fingertips CLEAR above the module housing;
  2  close fully: the finger drives squeeze with the task's 35 N cap.  Pad friction carries the turn, 2 mu N r
     against the return spring's tau0 + K theta (1.37 N.m on the 10 mm spring at the 80 deg lock's jamb-clear angle,
     the most any variant needs: 27 N of friction per pad on the 50 mm knob);
  3  turn the wrist clockwise about the MEASURED spindle, a bounded lead ahead of the MEASURED knob angle and never
     back, until the MEASURED knob passes the jamb-clear angle (the latch out of the strike).  The command stops at
     the knob's stop plus the MEASURED wind-up (the wrist's turn less the knob's: the pads' elastic lag), so the
     wrist never drives the knob into its stop, where the pads would slip and catch.  The turn is one stroke: a
     released knob springs back to rest, so a regrasp would start over.  The start yaw leaves the wrist room for the
     longest turn (80 deg plus the lead);
  4  lift the leaf on the hinge arc, a bounded lead ahead of the MEASURED door angle, with the knob held turned.

    python scripts/contactbench/experts/turn_doorknob.py [variant tokens...] [--seed N] [--episodes N]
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
    Episode, Pilot, axis_angle, mat_to_quat, np1, quat_mul, quat_to_mat, smooth)
from scripts.contactbench.experts._doors import leaf_top  # noqa: E402

DEG = math.pi / 180
HOVER = 0.08
CLEAR = 0.004                # m, fingertips above the doorknob module's housing
HOUSING_R = 0.06             # m, the housing's collision hulls under the fingers lie within this of the spindle
GAP_MARGIN = 0.012           # m, the open pads' gap beyond the knob's diameter
YAW0 = 45 * DEG              # start yaw of the closing axis, counter-clockwise of the home yaw (the turn is clockwise)
TURN_LEAD, TURN_RATE = 25 * DEG, 32 * DEG       # rad, rad/s (ContactBench's values)
CLEAR_MARGIN = 0.3 * DEG     # past the jamb-clear angle
T_RAMP = 1.0                 # s, the turn rate's ramp from rest
STOP_MARGIN = 0.1 * DEG      # the wrist command's cap short of the knob's stop (plus the wind-up)
OPEN_LEAD_M, OPEN_RATE, OPEN_TO = 0.006, 20 * DEG, 15 * DEG   # 6 mm lead on the hinge arc (ContactBench's)
T_HOVER, T_DESC = 1.5, 1.2


def policy(env, pilot: Pilot):
    dt = env.control_dt
    door = env.door.entity
    knob = door.get_link("knob")
    spindle, z_up = np1(knob.get_pos()), quat_to_mat(np1(knob.get_quat()))[:, 2]
    grip = np1(env.knob_point())
    d = env.knob_diameter()
    # grip the knob's widest section; raise the grasp point if the fingertips (tip_reach below it) would not clear
    # the housing
    lift = max(0.0, leaf_top(env, spindle, z_up, HOUSING_R) + CLEAR + pilot.tip_reach - float(grip @ z_up))
    grip = grip + z_up * lift
    R_home = quat_to_mat(pilot.origin_q)
    c_home = R_home @ pilot.closing_w
    c_home = c_home - z_up * float(c_home @ z_up)
    closing = axis_angle(z_up, YAW0) @ (c_home / np.linalg.norm(c_home))
    q0 = pilot.quat_for(-z_up, closing)
    gap_open = min(pilot.max_gap, d + GAP_MARGIN)
    start = pilot.grasp_now()
    above = grip + z_up * HOVER

    yield from pilot.move(start, above, q0, gap_open, T_HOVER)
    yield from pilot.move(above, grip, q0, gap_open, T_DESC)
    yield from pilot.close(grip, q0, gap_open)
    g_hold = pilot.grip_gap

    info = env.door_v.entry["info"]
    R_door = quat_to_mat(np1(door.get_quat()))
    hinge_axis = R_door @ np.asarray(info["hinge_axis"], float)
    hinge_pt = np1(door.get_pos()) + R_door @ np.asarray(info["hinge_point"], float)
    clear = env.kp["jamb_clear_deg"] * DEG + CLEAR_MARGIN

    def grip_pose(th, ph):
        """The grasp point and wrist orientation with the knob turned th and the leaf open ph: turning towards
        unlocking is a rotation about the spindle by -th, opening one about the hinge by -ph."""
        Rs, Rh = axis_angle(z_up, -th), axis_angle(hinge_axis, -ph)
        p = hinge_pt + Rh @ (grip - hinge_pt)
        return p, quat_mul(mat_to_quat(Rh @ Rs), q0)

    goal = env.kp["stop_rad"] - STOP_MARGIN

    def wrist_turn() -> float:
        """The MEASURED wrist's turn about the spindle since the grasp (rad, clockwise positive)."""
        c = quat_to_mat(pilot._wrist()[1]) @ pilot.closing_w
        c = c - z_up * float(c @ z_up)
        return -math.atan2(float(np.cross(closing, c) @ z_up), float(closing @ c))

    def knob_cmd(th_cmd, rate=TURN_RATE):
        """Advance the commanded wrist turn while the MEASURED knob is short of the jamb-clear angle (also when a pad
        slip lets it back during the lift): never more than TURN_LEAD ahead of it, never past the stop plus the
        MEASURED wind-up, never back."""
        th = float(np1(env.knob_turn())[0])
        if th < clear:
            windup = max(0.0, wrist_turn() - th)
            th_cmd = max(th_cmd, min(th_cmd + rate * dt, th + TURN_LEAD, goal + windup))
        return th_cmd, th

    # turn until the latch is out of the strike (the rate ramped up from rest), yielding along the spindle and
    # sideways (the pads centre on the knob, the arm does not push the leaf)
    th_cmd = 0.0
    horiz = [axis_angle(z_up, a) @ closing for a in (0.0, math.pi / 2)]
    for k in range(int(8.0 / dt)):
        th_cmd, th = knob_cmd(th_cmd, TURN_RATE * smooth(k * dt / T_RAMP))
        if th >= clear:
            break
        p, q = grip_pose(th_cmd, 0.0)
        yield pilot.action(p, q, g_hold)
        pilot.give([z_up, *horiz])

    # lift the leaf on the hinge arc with a bounded lead over the MEASURED door angle, the knob held turned; yield
    # across the hinge arc (along the hinge axis and the radius from it)
    ph_cmd = 0.0
    rad = float(np.linalg.norm(np.cross(hinge_axis, grip - hinge_pt)))
    lead = OPEN_LEAD_M / max(rad, 1e-3)
    for _ in range(int(8.0 / dt)):
        th_cmd, _ = knob_cmd(th_cmd)
        ph = float(np1(env.door_angle())[0])
        ph_cmd = min(ph_cmd + OPEN_RATE * dt, ph + lead, OPEN_TO)
        p, q = grip_pose(th_cmd, ph_cmd)
        yield pilot.action(p, q, g_hold)
        pilot.give(pilot.arc_dirs(hinge_axis, hinge_pt, p))
    yield from pilot.hold(p, q, g_hold, 2.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. knob2d50 s10 u80")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_turn_doorknob", *a.tokens])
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
