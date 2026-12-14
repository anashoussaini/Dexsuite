"""Scripted expert for ``cb_in_hand_grasp_transition`` (ContactBench task 12, on DexSuite's Franka + UMI).

ContactBench has no simulation of this task and so no expert; this one uses the parallel jaw's techniques the paper
names (Sec. III-A): pushing the held tool against a fixture, with the pads slipping, and letting it slip under its
own weight.  The tool starts in a palmar pinch, pinched at the middle of its handle across the fingers, 60-90 deg
off the approach; turning it along the fingers puts the handle between the pads (a parallel extension).  The moves
are in ``_in_hand.py``.

  allen, screwdriver   slot pivot: hang the tool straight down with its far end (the Allen key's long leg, the
                       screwdriver's 5 mm shaft) 10 mm deep in the 6 mm groove along a fence, turn the hand and tool
                       together until the end bears on both walls, then turn the hand about the pinch while the walls
                       hold the end.  A single push (a fence's face, or the table) leaves the pads' long contact with
                       a leg or a handle free to pivot about its far end, which carried the Allen key's leg 25-31 mm
                       sideways out of the pads (4 of 4 seeds, on a face) and the screwdriver 9.5 mm, until it lost a
                       pad (1 of 3 seeds, on the table).
  wrench               slot pivot with its jaw, 16 mm across, astride a plain fence's 10 mm top, the tines 13 mm
                       down (WRENCH).  The jaw turns up to 31 deg further with the hand before it jams, and the hand
                       follows the pinch meanwhile (up to 40 mm), then stops following once the wrench stops
                       turning, so that the follow's own pull does not turn it on past the jam.  Pushed on the
                       table or a face, the wrench ended 16-19 mm across the pads with their torsional friction
                       on, its handle's centreline outside their outline.
Then squeeze HOLD_N, lift LIFT, turn upright, let the tool slide out under its own weight until its end is past what
the goal asks (only the Allen key needs that: 14.7 of its 15 mm on one seed of three) and hold still for the
stability check.

    python scripts/contactbench/experts/in_hand_grasp_transition.py [allen|screwdriver|wrench] [--seed N]
        [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts import _in_hand as X  # noqa: E402
from scripts.contactbench.experts._common import Episode  # noqa: E402

HOLD_N = 3.0          # N per pad once the tool is along the fingers
LIFT = 0.03           # m: the hand's rise before it turns upright
# the wrench's jaw astride a fence's top (its fences have no groove): the tines 13 mm down, the load up to 30 deg,
# the turn up to 60 deg past upright (the jaw turns with the hand until it jams, 37-41 deg from vertical, and one
# that climbs the fence ends the wrench up to 55 deg) and the hand following the pinch, up to 40 mm, until the
# wrench, past 8 deg, turns less than a sixth of the hand's turn (1 deg in 0.5 s)
WRENCH = {"below": 0.013, "jam_max": 30 * X.DEG, "over": 60 * X.DEG, "follow": 0.2, "cap": 0.04, "stop_rate": 1 / 6,
          "stop_after": 8 * X.DEG}


def policy(env, pilot):
    ih = X.InHand(env, pilot)
    yield from X.slot_pivot(ih, **({} if env.held().groove else WRENCH))
    yield from X.lift(ih, HOLD_N, up=LIFT)
    yield from X.upright(ih, HOLD_N)
    yield from X.draw_out(ih, f_hold=HOLD_N)
    while True:
        yield from ih.hold(1.0, HOLD_N)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens: allen, screwdriver or wrench")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_in_hand_grasp_transition", *a.tokens])
    env = X.make_in_hand_env(task)
    results = []
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
