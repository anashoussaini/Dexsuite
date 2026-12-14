"""Scripted expert for ``cb_in_hand_repose`` (ContactBench task 11, on DexSuite's Franka + UMI).

ContactBench has no simulation of this task and so no expert; this one uses the parallel jaw's techniques the paper
names (Sec. III-A): pushing the held object against a fixture and controlled slip.  The object starts pinched
across the fingers, 60-90 deg off the approach; the moves are in ``_in_hand.py``.

  fence pivot (all three): yaw the hand so the object's far end points at the face of the fence on its side, lean
  the object to 8 deg off straight down, set its end against the face, turn the hand back to upright about the
  pinch while the face holds the end, then carry the pinch round the end until the object hangs straight down.
  The pads' torsional grip on the key's bow and the stick's body (about 25 mm times the pad force) is too much for
  a push on the table to overcome within the arm's tilt (see the env's docstring).  Gravity cannot turn the screw:
  1.59 g with its centre of mass 5.4 mm from the pinch, its moment there is at most 0.09 mN m, which the pads'
  torsional friction (5 mm times each pad's force) holds above 8.4 mN per pad, and its weight needs about 9 mN
  per pad.  The screw (SCREW) starts 22.5-25 mm deep and its shank reaches only 4-7 mm past the pads' outline, so
  its tip goes on the face 2.5 mm under the top, with 0.4 N per pad and 0.3 N on the face, and the face presses
  harder while the screw turns with the hand (``press_with_hand``).  Through the turn the pinch slips in steps, and
  each step tilted the screw's head 1-2.5 deg further out of the pads' plane, to 4-9 deg; on 3 of 123 starts the
  tilted head then left both pads, on a fourth it slipped 5 mm.  So the hand steers (``steer``): every step it moves
  along the closing axis against the tilt while the face holds the tip, which turns the screw back into the plane.
  Other tips: 1.5 mm under the top rode up onto the fence's top; 3 mm passed those four starts and dropped others;
  4.5 and 5.5 mm slid down the face; at 7 mm the fence caught the fingers as the hand drew back.
Then squeeze HOLD_N, lift LIFT, turn upright and hold still for the stability check.  Before the hold, the screw
slides out under its own weight (``draw_out``, a controlled slip) if the shank's middle is not yet past the
fingertips.

    python scripts/contactbench/experts/in_hand_repose.py [key1|usb|screw] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts import _in_hand as X  # noqa: E402
from scripts.contactbench.experts._common import Episode  # noqa: E402

HOLD_N = 3.0          # N per pad once the object is along the fingers
LIFT = 0.03           # m: the hand's rise off the fence before it turns upright
# the screw's fence pivot: its tip 2.5 mm under the top, the face pressing harder while the screw turns with the
# hand, and the hand steering the screw's axis back into the pads' plane
SCREW = {"below": 0.0025, "f_pivot": 0.4, "n_ref": 0.3, "press_with_hand": True, "steer": 0.05}


def policy(env, pilot):
    ih = X.InHand(env, pilot)
    screw = env.value("Object type") == "screw"
    yield from X.fence_pivot(ih, **(SCREW if screw else {}))
    yield from X.lift(ih, HOLD_N, up=LIFT)
    yield from X.upright(ih, HOLD_N)
    if screw:   # a controlled slip only if the shank is not yet half past the fingertips
        yield from X.draw_out(ih, margin=0.0, f_hold=HOLD_N)
    while True:
        yield from ih.hold(1.0, HOLD_N)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens: key1, usb or screw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_in_hand_repose", *a.tokens])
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
