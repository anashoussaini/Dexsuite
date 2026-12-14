"""Scripted expert for ``cb_pick_up_object_from_platform`` (ContactBench's task 6 expert, on DexSuite's Franka + UMI).

The card (1.2 mm), the ruler (2 mm) and key 1 (2.5 mm) are too thin to pinch on the sheet (the pads start 1.5 mm
above the fingertips), so, as ContactBench's expert does, the robot slides the object until it overhangs the
platform's edge and pinches the overhang:

  0  read the platform's and the object's MEASURED poses; the object goes over the sheet's open +y edge (the
     printed frame stands 6.3 mm proud along the -y edge), key 1 blade first;
  1  press the closed fingertips on it (PRESS_N, an admittance on the measured gripper force) behind its centre;
  2  drag it toward the edge until its MEASURED overhang reaches the one wanted (its centre of mass stays on the
     sheet); if the fingertips reach the edge first, lift, press again behind the centre and drag on (STROKES at
     most);
  3  lift off, open the fingers across the object's width and come down beyond the edge, the fingertips 2.5 mm
     under the sheet's top, the pads clear of the sheet's edge (the pads are 26 mm wide);
  4  close and squeeze (SQUEEZE_N), lift 50 mm and hold still.

ContactBench's expert pinches the overhang from the side (the closing axis vertical).  The UMI's body is 204 mm
long along its closing axis and the sheet is 54 mm above the table, so the fingers pinch across the overhang's
width from above instead.  The overhang is long enough to pinch the ruler 24 mm from its centre of mass: pinched
54 mm from it, it swung down out of the pads.  The nut (7 mm tall) and the Allen key (5 mm) are pinched where they
lie, across the nut's flats and across the key's long leg, the fingertips PINCH_TIP_OVER above the sheet.  The drag
relies on the base's no-slip pass: without it the card followed the fingertips at 0.37 of their speed (soft
friction creeps under a steady load); with it, at 0.99-1.00.

    python scripts/contactbench/experts/pick_up_object_from_platform.py [card|ruler|key1|nut|allenkey] [--seed N]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot, np1, quat_to_mat  # noqa: E402
from scripts.contactbench.experts._pick_place import lift_off, press_slide, run_cli, still  # noqa: E402

# per object, in its body frame: the end that goes over the edge (+1 / -1 along x, or 0 for either), the half
# length to that end, the line pinched (body y), the pinched width, the press point (body x, behind the centre),
# the overhang wanted and the drag speed (ContactBench: 17 mm/s for the card, 4.8 mm/s for the key)
SLIDE = {
    "card": dict(end=0, half=0.0425, line_y=0.0, width=0.055, press_x=-0.010, overhang=0.030, speed=0.012),
    "ruler": dict(end=0, half=0.0685, line_y=0.0, width=0.025, press_x=-0.025, overhang=0.060, speed=0.012),
    "key1": dict(end=1, half=0.02487, line_y=0.0, width=0.009, press_x=-0.015, overhang=0.025, speed=0.008),
}
# per object pinched where it lies: the point pinched (body x, y) and its width across the pinch
PINCH = {
    "nut": dict(at=(0.0, 0.0), width=0.0155),
    "allenkey": dict(at=(-0.005, -0.0128), width=0.006),
}
PRESS_N = 6.0                # N (ContactBench: 2-4 N; under 6 N Genesis's GJK drops the fingertip contact in
                             # one sample of three)
PRESS_APPROACH = 0.004       # m/s, the fingertips coming down onto the part
STROKES = 3                  # press-and-drag strokes at most (one is enough when the part follows)
ROOM_PAST = 0.003            # m, the pads may pass the sheet's edge by this much (over the part's overhang)
SQUEEZE_N = 4.0              # N per finger
OPEN_EXTRA = 0.010           # m, fingers open this much wider than the pinched width
PAD_HALF = 0.013             # m, half the pad's width (along the object's axis)
EDGE_CLEAR = 0.002           # m, pads beyond the sheet's edge
TIP_UNDER = 0.0025           # m, fingertips under the sheet's top for the overhang pinch
PINCH_TIP_OVER = 0.001       # m, fingertips over the sheet for a part pinched where it lies
LIFT = 0.050                 # m


def _flat(v):
    v = np.array([v[0], v[1], 0.0])
    return v / np.linalg.norm(v)


def _closing(v):
    """A horizontal closing axis along v, signed toward +x: the fingers are symmetric, and the wrist stays near its
    home turn (a closing axis along -x is a half turn of joint 7, past its limit)."""
    v = _flat(v)
    return v if v[0] >= 0 else -v


def policy(env, pilot: Pilot):
    from dexsuite.environments.single.contactbench.pick_place import PLATFORM_HALF

    tok = env.chosen["Object type"]
    centre, Rp = env.sheet_frame()
    centre, Rp = np1(centre).reshape(3), np1(Rp).reshape(3, 3)
    top_z = centre[2]
    obj = env.obj.entity
    pos, R = np1(obj.get_pos()).reshape(3), quat_to_mat(np1(obj.get_quat()).reshape(4))
    down = [0.0, 0.0, -1.0]
    if tok in PINCH:
        k = PINCH[tok]
        if tok == "nut":
            # the across-flats direction nearest the world x axis (the flats are 60 deg apart)
            cands = [R @ np.array([-math.sin(a), math.cos(a), 0.0]) for a in (0.0, math.pi / 3, 2 * math.pi / 3)]
            c = max(cands, key=lambda v: abs(v[0]))
        else:
            c = R[:, 1]                                                     # across the Allen key's long leg
        q = pilot.quat_for(down, _closing(c))
        at = pos + R @ np.array([k["at"][0], k["at"][1], 0.0])
        p = np.array([at[0], at[1], top_z + PINCH_TIP_OVER + pilot.tip_reach])
        g = k["width"] + OPEN_EXTRA
        start = pilot.grasp_now()
        yield from pilot.move(start, np.array([p[0], p[1], max(start[2], p[2] + 0.04)]), q, g, 1.5)
        yield from pilot.move(pilot.last_p, p, q, g, 0.8)
        yield from pilot.close(p, q, g, squeeze=SQUEEZE_N)
        up = yield from lift_off(pilot, p, q, pilot.grip_gap, LIFT, 1.5)
        yield from still(pilot, up, q, pilot.grip_gap, 4.0)
        return
    k = SLIDE[tok]
    ax = _flat(R[:, 0])
    sgn = k["end"] or (1.0 if float(ax @ Rp[:, 1]) > 0 else -1.0)          # card / ruler: the end facing +y
    out = sgn * ax                                                          # toward the edge
    side = 1.0 if float(out @ Rp[:, 1]) > 0 else -1.0
    n_e = _flat(side * Rp[:, 1])                                            # the edge's outward normal
    edge = centre + side * PLATFORM_HALF * Rp[:, 1]
    lat = _closing([-n_e[1], n_e[0], 0.0])

    def body(x, y):
        P, Q = np1(obj.get_pos()).reshape(3), quat_to_mat(np1(obj.get_quat()).reshape(4))
        return P + Q @ np.array([sgn * x, y, 0.0])

    def overhang():
        return float((body(k["half"], k["line_y"]) - edge) @ n_e)

    top = float(np1(obj.get_AABB()).reshape(2, 3)[1, 2])
    q = pilot.quat_for(down, lat)

    def done():
        return overhang() >= k["overhang"] - k["speed"] * 0.1

    def room():
        return float((edge - pilot.grasp_now()) @ n_e) - PAD_HALF + ROOM_PAST

    for _ in range(STROKES):
        press = body(k["press_x"], k["line_y"])
        press[2] = top
        p = yield from press_slide(pilot, press, q, n_e, k["speed"], PRESS_N, done, 14.0, room=room,
                                   approach=PRESS_APPROACH)
        p = yield from lift_off(pilot, p, q, 0.0, 0.020, 0.6)
        if done():
            break
    # the pinch: across the object's width, beyond the edge (allowing for the object's skew to the edge normal)
    P, Q = np1(obj.get_pos()).reshape(3), quat_to_mat(np1(obj.get_quat()).reshape(4))
    out = _flat(sgn * Q[:, 0])
    cos_t = float(out @ n_e)
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    g = k["width"] + OPEN_EXTRA
    s_gp = (PAD_HALF + EDGE_CLEAR + (g / 2 + 0.0045) * sin_t) / cos_t      # along the axis, beyond the edge
    s_edge = float((edge - body(0.0, k["line_y"])) @ n_e) / cos_t          # centre -> edge along the axis
    line = body(0.0, k["line_y"])
    gp = line + out * (s_edge + s_gp)
    gp[2] = top_z - TIP_UNDER + pilot.tip_reach
    qp = pilot.quat_for(down, _closing(np.cross([0.0, 0.0, 1.0], out)))
    above = gp + np.array([0.0, 0.0, 0.03])
    yield from pilot.move(p, above, qp, g, 1.2)
    yield from pilot.move(above, gp, qp, g, 0.8)
    yield from pilot.close(gp, qp, g, squeeze=SQUEEZE_N)
    up = yield from lift_off(pilot, gp, qp, pilot.grip_gap, LIFT, 1.5)
    yield from still(pilot, up, qp, pilot.grip_gap, 4.0)


if __name__ == "__main__":
    raise SystemExit(run_cli("pick_up_object_from_platform", policy, __doc__))
