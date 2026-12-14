"""Scripted expert for ``cb_insert_key`` (Insert key into lock, website task 22; ContactBench has no expert for it).

Key 1 starts pinched between the pads.  Every target is the key's own pose, carried through the MEASURED key-in-hand
pose (the key may sit off-centre or tilted in the pinch, and may shift as it goes in):

  0  keep the fingers closed on the bow; carry the key above the keyway, the wrist turning on the way so that the
     blade arrives along the plug axis and turned like the keyway;
  1  align: servo the MEASURED tip onto the plug axis ENTRY above the plug face and the blade onto the axis (an
     integrator takes out the arm's tracking error), to ALIGN_TOL;
  2  insert: lower the key along the axis at INSERT_RATE, the command a bounded LEAD below the MEASURED depth (the
     arm pushes no harder than that lead's stiffness), yielding sideways (admittance) so the keyway's walls centre
     the blade, until the MEASURED key is SEATED on the keyway's floor;
  3  hold the key where it sits and let go, yielding along the plug axis to the MEASURED force on the hand (the arm
     comes to rest a millimetre or two past its last command; held there, it would slide the pads down the seated
     key's bow until the finger frames land on the lock's cone, and press them onto it as the pinch lets go), the
     hand rising RELEASE_RISE as the fingers open; then rise RETREAT and stay still.

    python scripts/contactbench/experts/insert_key.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import (  # noqa: E402
    Episode, Pilot, mat_to_quat, np1, quat_to_mat, smooth)
from scripts.contactbench.experts._doors import turn_toward  # noqa: E402

GAP_OPEN = 0.020             # m, the pads' gap after letting go (the bow is 2.5 mm thick)
ENTRY = 0.003                # m, the tip above the plug face while aligning
DEPTH = 0.0255               # m, the keyway's depth (the seat is the tip on its floor; lock_module.KEY_SEAT_MM)
ALIGN_TOL = 0.00008          # m, the tip's distance from the plug axis before going in
ALIGN_KI = 0.4               # integrator gain per control step on the measured key error
INSERT_RATE = 0.006          # m/s
LEAD = 0.0015                # m, the depth command's lead below the measured depth
SEATED = 0.0003              # m, the key this close to its seat
GIVE_GAIN = 2e-5             # m/N per step of sideways admittance while inserting
GIVE_AXIAL = 5e-5            # m/N per step of admittance along the plug axis while letting go
RELEASE_RISE = 0.002         # m, the hand's rise while the fingers open
ABOVE = DEPTH + ENTRY + 0.03  # m, the key's origin above its seat at the end of the carry
T_CARRY, T_WAIT, T_SETTLE, T_RELEASE = 2.5, 1.0, 0.4, 0.6
RETREAT, T_RETREAT = 0.10, 1.4


def policy(env, pilot: Pilot):
    dt = env.control_dt
    axis_p, up = (np1(x) for x in env.plug_axis())
    seat_p, seat_q = (np1(x) for x in env.seat_pose())
    R_seat = quat_to_mat(seat_q)
    g_hold = 0.0                 # the drives closed, as the task starts them

    def key_in_hand():
        """The MEASURED key pose in the wrist frame: (position of the key's origin from the grasp point, rotation)."""
        kp, kq = (np1(x) for x in env.key_pose())
        Rw = quat_to_mat(pilot._wrist()[1])
        return Rw.T @ (kp - pilot.grasp_now()), Rw.T @ quat_to_mat(kq)

    def hand_for(h):
        """The grasp point and wrist orientation that put the key's origin h above its seat along the plug axis,
        oriented as seated (key-in-hand measured now)."""
        p_k, R_k = key_in_hand()
        Rw = R_seat @ R_k.T
        return seat_p + up * h - Rw @ p_k, mat_to_quat(Rw)

    tip_local = np.asarray(env.key_tip_local)

    def tip_error():
        """The MEASURED tip's offset from the plug axis (m, perpendicular to it) and its height above the seat's."""
        kp, kq = (np1(x) for x in env.key_pose())
        tip = kp + quat_to_mat(kq) @ tip_local
        r = tip - axis_p
        return r - up * float(r @ up), float(np1(env.key_out())[0])

    # 0 carry the key above the keyway (smoothstep over T_CARRY, the wrist turned along; the arm lags, so wait)
    p0, q_start = pilot.grasp_now(), pilot.origin_q
    n = int(T_CARRY / dt)
    for k in range(n):
        p1, q1 = hand_for(ABOVE)
        s = smooth((k + 1) / n)
        yield pilot.action(p0 + (p1 - p0) * s, turn_toward(q_start, q1, s), g_hold)
    for _ in range(int(T_WAIT / dt)):
        p1, q1 = hand_for(ABOVE)
        yield pilot.action(p1, q1, g_hold)

    # 1 align the tip onto the axis at the entry height (an integrator on the measured error)
    trim = np.zeros(3)
    h = ABOVE
    for k in range(int(6.0 / dt)):
        h = max(DEPTH + ENTRY, h - 0.02 * dt)
        e_lat, out = tip_error()
        trim += ALIGN_KI * ((h - out) * up - e_lat)
        p1, q1 = hand_for(h)
        yield pilot.action(p1 + trim, q1, g_hold)
        if h <= DEPTH + ENTRY + 1e-6 and np.linalg.norm(e_lat) < ALIGN_TOL and abs(out - h) < 0.0005:
            break

    # 2 insert: the depth command a bounded lead below the measured depth, yielding sideways
    side = [v for v in np.eye(3) if abs(float(v @ up)) < 0.9]
    side = [v - up * float(v @ up) for v in side]
    h_cmd = h
    for k in range(int(12.0 / dt)):
        e_lat, out = tip_error()
        if out < SEATED:
            break
        h_cmd = max(h_cmd - INSERT_RATE * dt, out - LEAD)
        trim -= 0.5 * ALIGN_KI * e_lat
        p1, q1 = hand_for(h_cmd)
        yield pilot.action(p1 + trim, q1, g_hold)
        pilot.give(side, gain=GIVE_GAIN, limit=0.002)

    # 3 hold the key where it sits and let go, yielding along the axis (no push on the keyway's floor or the cone)
    p_end, q_end = hand_for(max(0.0, tip_error()[1]))
    p_end = p_end + trim
    for _ in range(int(T_SETTLE / dt)):
        yield pilot.action(p_end, q_end, g_hold)
        pilot.give([up], gain=GIVE_AXIAL)
    n = int(T_RELEASE / dt)
    for j in range(n):
        s = smooth((j + 1) / n)
        yield pilot.action(p_end + up * RELEASE_RISE * s, q_end, GAP_OPEN * s)
        pilot.give([up], gain=GIVE_AXIAL)
    n = int(T_RETREAT / dt)
    for j in range(n):
        yield pilot.action(p_end + up * RETREAT * smooth((j + 1) / n), q_end, GAP_OPEN)
    yield from pilot.hold(p_end + up * RETREAT, q_end, GAP_OPEN, 4.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="no variant tokens (the task has none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_insert_key", *a.tokens])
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
