"""Scripted expert for ``cb_turn_door_handle`` (ContactBench's expert for task 29, on DexSuite's Franka + UMI).

  0  hover above the lever bar, the closing axis across the bar;
  1  descend and pinch the bar GRIP_R (85 mm) from the spindle;
  2  sweep the lever on its own arc, the wrist yaw following, a bounded lead ahead of the MEASURED lever angle,
     until the MEASURED lever passes the jamb-clear angle (the latch out of the strike);
  3  press the lever onto its stop (the 80 deg pinions stop it 1 deg past the jamb-clear angle);
  4  lift the leaf on the hinge arc, a bounded lead ahead of the MEASURED door angle, the lever held on its stop (once
     the leaf carries load the pads let it back, by about 1 deg on the 10 mm spring, so while the MEASURED lever is off
     its stop the command winds up, to at most HOLD_PUSH past it): gently through the first EASE_TO, and not while the
     MEASURED latch is in the strike below GATE_TO (the check is at 1 deg).

    python scripts/contactbench/experts/turn_door_handle.py [variant tokens...] [--seed N] [--episodes N]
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

DEG = math.pi / 180
HOVER = 0.08
CLEAR = 0.004          # m, fingertips above the module housing
GAP_OPEN = 0.040
SWEEP_LEAD, SWEEP_RATE = 6 * DEG, 30 * DEG      # rad, rad/s (ContactBench's values)
STOP_PUSH = 3.0 * DEG        # how far past the lever's stop the command may go (the fingers give under the spring)
CLEAR_MARGIN = 0.5 * DEG     # past the jamb-clear angle
T_RAMP = 1.5                 # s, the sweep rate's ramp from rest
PRESS_N = 3.0                # N, the bar pressed towards the leaf's closed stop while the latch is in
GIVE_AXIAL = 2e-5            # m/N per step: the light leaf follows the arm along the spindle, so yield faster there
SQUEEZE_N = 12.0             # N per finger once the bar is pinched
OPEN_LEAD_M, OPEN_RATE, OPEN_TO = 0.006, 20 * DEG, 15 * DEG   # 6 mm lead on the hinge arc (ContactBench's)
SEAT_TOL, T_SEAT = 0.2 * DEG, 1.0           # the lever this close to its stop before the lift; at most this long
EASE_TO, EASE_RATE, EASE_LEAD_M = 2.0 * DEG, 4 * DEG, 0.004   # the lift's first 2 deg: 4 deg/s, 4 mm lead
HOLD_PUSH, HOLD_RATE = 6.0 * DEG, 10 * DEG  # the lift winds the lever command up to this far past the stop
GATE_TO = 1.25 * DEG         # below this the lift waits while the latch is in the strike
T_HOVER, T_DESC = 1.5, 1.2


def policy(env, pilot: Pilot):
    dt = env.control_dt
    door = env.door.entity
    knob = door.get_link("knob")
    R_knob = quat_to_mat(np1(knob.get_quat()))
    spindle, z_up = np1(knob.get_pos()), R_knob[:, 2]
    bar = np1(env.bar_point())
    # the UMI's fingers reach well past the pad centre: grip the bar with the lower part of the pads, the
    # fingertips CLEAR above the doorknob module's housing (the highest point of the leaf under the bar)
    housing_top = float(np1(door.get_link("leaf").get_AABB()).reshape(2, 3)[1] @ z_up)
    lift = max(0.0, housing_top + CLEAR + pilot.tip_reach - float(bar @ z_up))
    bar = bar + z_up * lift
    bar_dir = unit((bar - spindle) - z_up * float((bar - spindle) @ z_up))
    closing = unit(np.cross(bar_dir, z_up))
    q0 = pilot.quat_for(-z_up, closing)
    start = pilot.grasp_now()
    above = bar + z_up * HOVER

    yield from pilot.move(start, above, q0, GAP_OPEN, T_HOVER)
    yield from pilot.move(above, bar, q0, GAP_OPEN, T_DESC)
    # squeeze the bar with SQUEEZE_N per finger: enough to turn the lever (the pads push it with their normal force)
    # and to lift the leaf by friction, little enough that the pads slip before they force the leaf
    yield from pilot.close(bar, q0, GAP_OPEN, squeeze=SQUEEZE_N)
    g_hold = pilot.grip_gap

    info = env.door_v.entry["info"]
    R_door = quat_to_mat(np1(door.get_quat()))
    hinge_axis = R_door @ np.asarray(info["hinge_axis"], float)
    hinge_pt = np1(door.get_pos()) + R_door @ np.asarray(info["hinge_point"], float)
    stop = env.kp["stop_deg"] * DEG
    clear = env.kp["jamb_clear_deg"] * DEG + CLEAR_MARGIN

    def grip_pose(th, ph):
        """The pinch's grasp point and wrist orientation with the lever turned th and the leaf open ph: turning
        towards unlocking is a rotation about the spindle by -th, opening one about the hinge by -ph."""
        Rs, Rh = axis_angle(z_up, -th), axis_angle(hinge_axis, -ph)
        p = hinge_pt + Rh @ (spindle + Rs @ (bar - spindle) - hinge_pt)
        return p, quat_mul(mat_to_quat(Rh @ Rs), q0)

    def lever_cmd(th_cmd, rate=SWEEP_RATE):
        """Advance the commanded lever angle while the MEASURED lever is short of the jamb-clear angle, with a
        bounded lead; never more than STOP_PUSH past the stop."""
        th = float(np1(env.knob_turn())[0])
        if th < clear:
            th_cmd = min(th_cmd + rate * dt, th + SWEEP_LEAD)
        return min(th_cmd, stop + STOP_PUSH), th

    # sweep the lever until the latch is out of the strike (the rate ramped up from rest); yield along the bar,
    # and along the spindle press the leaf onto its closed stop with PRESS_N (the leaf rises with the arm
    # otherwise, and a leaf that moves before the latch is out has been forced)
    th_cmd = 0.0
    for k in range(int(8.0 / dt)):
        th_cmd, th = lever_cmd(th_cmd, SWEEP_RATE * smooth(k * dt / T_RAMP))
        if th >= clear:
            break
        p, q = grip_pose(th_cmd, 0.0)
        yield pilot.action(p, q, g_hold)
        pilot.give(pilot.arc_dirs(z_up, spindle, p), ref=[PRESS_N, 0.0], gain=[GIVE_AXIAL, 1e-5])

    # press the lever onto its stop, the command STOP_PUSH past it, as long as the MEASURED lever is short of it
    for _ in range(int(T_SEAT / dt)):
        th_cmd = min(th_cmd + SWEEP_RATE * dt, stop + STOP_PUSH)
        if float(np1(env.knob_turn())[0]) >= stop - SEAT_TOL:
            break
        p, q = grip_pose(th_cmd, 0.0)
        yield pilot.action(p, q, g_hold)
        pilot.give(pilot.arc_dirs(z_up, spindle, p), ref=[PRESS_N, 0.0], gain=[GIVE_AXIAL, 1e-5])

    # lift the leaf on the hinge arc with a bounded lead over the MEASURED door angle, the lever held on its stop:
    # gently at first, and below GATE_TO not while the MEASURED latch is in the strike; yield only across both
    # motions (the lever's arc and the hinge arc)
    ph_cmd = 0.0
    rad = float(np.linalg.norm(np.cross(hinge_axis, grip_pose(th_cmd, 0.0)[0] - hinge_pt)))
    lead, ease_lead = OPEN_LEAD_M / max(rad, 1e-3), EASE_LEAD_M / max(rad, 1e-3)
    for _ in range(int(8.0 / dt)):
        if float(np1(env.knob_turn())[0]) < stop - SEAT_TOL:    # the loaded pads let the lever back: wind it up
            th_cmd = min(th_cmd + HOLD_RATE * dt, stop + HOLD_PUSH)
        ph = float(np1(env.door_angle())[0])
        if ph >= EASE_TO:
            ph_cmd = min(ph_cmd + OPEN_RATE * dt, ph + lead, OPEN_TO)
        elif ph >= GATE_TO or bool(np1(env.bolt_clear())[0]):
            ph_cmd = min(ph_cmd + EASE_RATE * dt, ph + ease_lead)
        p, q = grip_pose(th_cmd, ph_cmd)
        yield pilot.action(p, q, g_hold)
        Rh = axis_angle(hinge_axis, -ph_cmd)
        t_lever = Rh @ axis_angle(z_up, -th_cmd) @ closing
        t_hinge = np.cross(hinge_axis, p - hinge_pt)
        pilot.give([np.cross(t_lever, t_hinge)])
    yield from pilot.hold(p, q, g_hold, 2.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. handle2 s10 u72")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_turn_door_handle", *a.tokens])
    results = []
    from scripts.contactbench.experts._common import make_env

    env = make_env(task)
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
