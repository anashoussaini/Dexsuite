"""Scripted expert for ``cb_plug_in_usb`` (ContactBench's expert for task 26, on DexSuite's Franka + UMI).

  0  carry the stick over the slot and servo its MEASURED pose onto the approach pose (the plug's tip 2 mm above the
     mouth, centred in it, the wrist turned so the stick's own axes match the seat's);
  1  push the plug into the mouth on the pinch until the jaws resist (the plug on their lead-ins);
  2  let go with the plug in the mouth, close the fingers above the stick and press its back home with admittance
     on the measured wrist force, the hand moving sideways so that the stick stays square (``_plugs``);
  3  hold the seated stick with 10 N, bleed the press to REST_N and hold it until the stick is still, then make
     ContactBench's push test: press PUSH_TEST_N for PUSH_TEST_S; lift off 6 cm and stand still.

Pushed home on the pinch instead, the stick turned in the pinch (up to 10 deg on the 0.6 mm spring, where it crept
into the hand faster than the regrips won it back), the hand's sideways servo then loaded the mouth with up to 20 N,
and a stick 1 deg off stopped 0.26 mm out on one edge of its shoulder.

    python scripts/contactbench/experts/plug_in_usb.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402
from scripts.contactbench.experts._plugs import MM, PlugExpert  # noqa: E402

HOVER = 0.030           # m above the approach pose
ALIGN_TOL = 0.05 * MM   # the plug has 0.175 mm of play per side in the mouth
ENTER_SPEED = 3.0 * MM  # m/s, ContactBench's speed through the mouth
STALL_N = 2.0           # N along the axis: the plug is on the jaws' lead-ins
LEAD = 1.2 * MM         # m the hand may lead the stick on the way in before it counts as resisted
SEATED = 0.15 * MM      # m from the seat (ContactBench's seat detection)
#: N, the press's cap per spring: under the 40 N wrist limit, except on the 0.6 mm spring, whose jaws' entry takes
#: more (ContactBench's own probe peaks at 43.6 N, the kit's, a rail at 5 mm/s, at 46.3 N over 10 ms; sliding,
#: 2 mu ke indent = 31.7 N).  The kit's probe: 13.9 and 28.6 N on the 0.2 and 0.4 mm springs.
PRESS_MAX_N = {"f0p2": 38.0, "f0p4": 38.0, "f0p6": 60.0}
SEAT_N = 10.0           # N held on the seated stick at first
REST_N = 4.0            # N, ContactBench's seat hold bled to: the env notes where the stick rests under it
BLEED_RATE = 40.0       # N/s down to it (from up to 60 N on the 0.6 mm spring)
REST_S = 4.0            # s at most, the bleed included: the hold ends once the stick is still (a stick 4 still
                        # settled 1.2 s into a 1.5 s hold, and the env asks it at rest for 0.5 s)
PUSH_TEST_N = 9.0       # N, ContactBench's push test: 8 N of slot reaction (the env asks 6 N for 0.5 s)
PUSH_TEST_S = 1.2       # s, the press reference rising from REST_N at the helper's 10 N/s, then held


def policy(env, pilot: Pilot):
    x = PlugExpert(env, pilot)
    travel = env.travel
    yield from x.carry(travel + HOVER, 3.0)
    yield from x.align(travel + HOVER, tol=0.1 * MM)
    yield from x.descend(travel + HOVER, travel, 1.2)
    yield from x.align(travel, tol=ALIGN_TOL)
    # the tip reaches the mouth 2 mm in (ContactBench freezes its align 0.5 mm further), the jaws about 5 mm in
    yield from x.enter(travel, ENTER_SPEED, guided_at=travel - 2.5 * MM, stall_n=STALL_N, slip=LEAD,
                       until=travel - 7.0 * MM)
    yield from x.unload()
    yield from x.let_go()
    yield from x.regrip_above()
    # over the mouth's axis, the fingers closing across the mouth as the pads did
    yield from x.press_home((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), x.height(), SEATED,
                            PRESS_MAX_N[env.value("Insertion force")], seat_n=SEAT_N)
    yield from x.hold_force(REST_N, REST_S, rate=BLEED_RATE, still=True)
    yield from x.hold_force(PUSH_TEST_N, PUSH_TEST_S)
    yield from x.retreat()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. f0p4 stick3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_plug_in_usb", *a.tokens])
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
