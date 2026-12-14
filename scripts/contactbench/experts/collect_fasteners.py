"""Scripted expert for ``cb_collect_fasteners`` (website task 08) on DexSuite's Franka + UMI.

For each fastener not yet in the bin, nearest first:

  0  plan a pinch on its measured pose (a nut across two of its flats, a screw or bolt across its shank or head,
     from above), checked for clearance with the gripper's own collision surface, and execute it: a guarded descent,
     a slow close to a light squeeze, the hold checked on both pads;
  1  lift it and carry it over the bin, its footprint centred over the next of SLOTS, its lowest point
     RELEASE_ABOVE over the rim (a part longer than the opening is wide, the long bolt, turned on the way to lie
     along the bin's length: ``too_long_across``); the way down stops at POCKET_GUARD_N with the hand held where it
     is measured (a long bolt stands out of the bin, and the hand bringing the next one came down on it: llong n4,
     seed 1, 52 N without the guard), and the part is let go there;
  2  let go, leave upwards, and check on its measured pose that it came to rest in the bin (else it is picked
     again on the next round).

Then rest clear of everything: the robot stops and touches nothing.

    python scripts/contactbench/experts/collect_fasteners.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, POCKET_GUARD_N, Picker, lying_candidates, lying_preference, nearest, pick, put_in_bin)
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402

ROUNDS = 3                   # passes over the parts not yet in the bin
RELEASE_ABOVE = 0.008        # m, the part's lowest point over the rim when it is let go
# where the parts are let go, bin frame (m): spread over the opening so they do not land on each other
SLOTS = ((0.0, 0.0), (-0.012, 0.008), (0.012, -0.008), (-0.012, -0.008), (0.012, 0.008), (0.0, 0.010),
         (0.0, -0.010), (-0.006, 0.0))


def too_long_across(it, b) -> bool:
    """Whether a part is longer than bin ``b``'s opening is wide, and so is turned to lie along the bin's length: the
    long bolt, 42.95 mm against the fastener bin's 38.71 mm (the next longest, ``l9``, is 29.45 mm).  Let go as it
    was picked (llong n8, seeds 0-2 and 100-119, the deep floors and the kit's), 29 of the 34 long bolts let go at
    72 deg or more to the bin's length into a bin with nothing standing out of it came to rest on its long walls'
    tops, the head 15.6 mm over the rim.  Every part after one is let go 8 mm over it (``put_in_bin``), up to 40 mm
    over the rim, and those landing on it slid along the walls' tops or rolled over them: 14 parts ended outside
    the bin, each after a bolt let go at 63-86 deg had come to rest at the rim or leaning out of it, and 6 of the 46
    episodes failed.  Turned, the 23 seeds on the deep floors all succeeded, all 161 let-gos in the bin."""
    return float(it.hi[0] - it.lo[0]) > 2.0 * float(min(b.geom.inner_rim))


def policy(env, pilot: Pilot):
    pk = Picker(env, pilot, hold_on_hit=True)
    b = env.bins[0]
    k = 0
    for _ in range(ROUNDS):
        todo = [it for it in env.active() if not env.in_bin(it, b)]
        if not todo:
            break
        for it in nearest(pk, todo):
            if env.in_bin(it, b):
                continue
            pin = yield from pick(pk, it, lying_candidates, prefer=lying_preference(env, it))
            if pin is None:
                continue
            yield from put_in_bin(pk, it, b, SLOTS[k % len(SLOTS)], along=too_long_across(it, b),
                                  above=RELEASE_ABOVE, guard=POCKET_GUARD_N)
            k += 1
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. mixed n4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_collect_fasteners", *a.tokens])
    from scripts.contactbench.experts._common import make_env

    env = make_env(task, arm=ARM)
    results = []
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r), flush=True)
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
