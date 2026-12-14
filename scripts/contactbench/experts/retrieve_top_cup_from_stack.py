"""Scripted expert for ``cb_retrieve_top_cup_from_stack`` (ContactBench's task 4 expert, on DexSuite's Franka + UMI).

  0  over the centre of the MEASURED top cup's rim, the fingers open 4 mm past it, the closing axis along the carry;
  1  down until the fingertips are TIP_BELOW under its rim (above the rim of the cup below: the nest step is 6.85 mm);
  2  PINCH the rim from outside (both pads on the rim's outer edge) with SQUEEZE_N per finger;
  3  lift TRY_LIFT and check that the cup below stayed where it was (MEASURED); if it came up too, the two are wedged
     together: set them back, let go and pinch again with the closing axis turned by TURN (ATTEMPTS pinches at most);
  4  lift straight up until its base is LIFT_CLEAR above the rim of the cup below (at least 70 mm);
  5  carry it PLACE_DXY (turned with the closing axis) to a free spot, along the closing axis (the cup hangs from two
     points on that axis and does not swing about it when moved along it);
  6  lower at LOWER_SPEED (5 mm/s for the last 4 mm) until its MEASURED base is within 0.5 mm of the table;
  7  open the fingers, rise 70 mm and hold still.

ContactBench's expert opens its fingers inside the cup.  The UMI's fingers are wedges whose outer faces are 25 deg off
the approach axis: opened against the rim they push it down along the fingers with 0.47 of the grip, and the cup
slides off (measured: 8 N per finger, the cup slid 5.6 mm in 0.5 s and dropped at 73 mm up).  The pads pinch it from
outside instead, where the weight takes 2.5 % of the friction available.

Step 3 is there because nested cups can lock: the wall leans 12.6 deg and the cups' friction is 0.5, so a cup
pressed into the one below stays there (tan 12.6 deg = 0.22 < 0.5).  In one run the closing pads pressed the top
cup into the middle one (the middle cup's support fell from 0.30 to 0.04 N while they closed), the lift brought the
middle cup up too, and lowering the pair onto the table pressed it there with 359 N.  The pinch is centred on the
rim within 0.15 mm (``cup_pinch``), and the trial lift catches a wedge however it formed.

    python scripts/contactbench/experts/retrieve_top_cup_from_stack.py [n2|n3|n5] [--seed N] [--episodes N]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot, np1  # noqa: E402
from scripts.contactbench.experts._pick_place import cup_pinch, lower_onto, move_gap, run_cli, still  # noqa: E402

TIP_BELOW = 0.0035           # m, fingertips under the rim top while pinching
SQUEEZE_N = 3.0              # N per finger
LIFT_CLEAR = 0.020           # m, carried cup's base above the rim below (ContactBench)
PLACE_DXY = (0.0, -0.150)    # m, set-down spot from the stack (ContactBench: 131 mm; the check needs > 80 mm)
LOWER_SPEED = 0.025          # m/s (ContactBench)
RISE = 0.070                 # m (ContactBench)
TRY_LIFT = 0.002             # m, the first lift, after which the cup below must still be where it was
CAME_ALONG = 0.0005          # m, the cup below risen this much with the pinched one: the two are wedged together
ATTEMPTS = 3                 # pinches at most
TURN = math.radians(40)      # the closing axis (and the carry) turned between pinches: other facets of the rim


def carry_offset(attempt: int) -> np.ndarray:
    """PLACE_DXY turned by TURN per attempt (the closing axis is along it)."""
    a = attempt * TURN
    c, s = math.cos(a), math.sin(a)
    return np.array([PLACE_DXY[0] * c - PLACE_DXY[1] * s, PLACE_DXY[0] * s + PLACE_DXY[1] * c, 0.0])


def policy(env, pilot: Pilot):
    from dexsuite.environments.single.contactbench.pick_place import CUP_H, TABLE_Z

    top = len(env.cups) - 1
    ez = np.array([0.0, 0.0, 1.0])
    for attempt in range(ATTEMPTS):
        d = carry_offset(attempt)
        q = pilot.quat_for([0.0, 0.0, -1.0], d)
        yield from cup_pinch(env, pilot, top, q, TIP_BELOW, SQUEEZE_N)
        g = pilot.grip_gap
        p = pilot.last_p.copy()
        z_below = float(np1(env.cup_base(top - 1))[2])
        yield from pilot.move(p, p + TRY_LIFT * ez, q, g, 0.4)
        if float(np1(env.cup_base(top - 1))[2]) - z_below < CAME_ALONG or attempt == ATTEMPTS - 1:
            break
        yield from pilot.move(p + TRY_LIFT * ez, p, q, g, 0.4)       # set the pair back on the stack
        yield from move_gap(pilot, p, q, g, pilot.max_gap, 0.4)
        yield from pilot.move(p, p + 0.03 * ez, q, pilot.max_gap, 0.5)
    p = pilot.last_p.copy()
    base = np1(env.cup_base(top))
    below_rim = np1(env.cup_base(top - 1))[2] + CUP_H
    up = p + ez * max(below_rim + LIFT_CLEAR - base[2], 0.070 - TRY_LIFT)
    yield from pilot.move(p, up, q, g, 1.4)
    dest = up + d
    yield from pilot.move(up, dest, q, g, 1.6)
    p = yield from lower_onto(pilot, dest, q, g, lambda: np1(env.cup_base(top))[2] - TABLE_Z, LOWER_SPEED)
    g_open = pilot.max_gap
    yield from move_gap(pilot, p, q, g, g_open, 0.6)
    yield from pilot.move(p, p + ez * RISE, q, g_open, 0.9)
    yield from still(pilot, p + ez * RISE, q, g_open, 3.0)


if __name__ == "__main__":
    raise SystemExit(run_cli("retrieve_top_cup_from_stack", policy, __doc__))
