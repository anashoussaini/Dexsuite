"""Scripted expert for ``cb_collect_utensils`` (website task 07) on DexSuite's Franka + UMI.

For each utensil not yet in the bin, nearest first:

  0  plan a pinch across it from above on its measured pose (the pads centred at a place along it, near its
     centre of mass where the section fits), checked for clearance with the gripper's own collision surface, and
     execute it: a guarded descent, a slow close to a light squeeze, the hold checked on both pads;
  1  lift it, turn it about the vertical to lie along the bin and carry it over the bin, its footprint centred
     over the next of SLOTS, its lowest point RELEASE_ABOVE over the rim;
  2  let go, leave upwards, and check on its measured pose that it came to rest in the bin (else it is picked
     again on the next round).

Then rest clear of everything: the robot stops and touches nothing.

    python scripts/contactbench/experts/collect_utensils.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._bins import (  # noqa: E402
    ARM, Picker, lying_candidates, lying_preference, nearest, pick, put_in_bin)
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402

ROUNDS = 3                   # passes over the parts not yet in the bin
RELEASE_ABOVE = 0.008        # m, the utensil's lowest point over the rim when it is let go
# where the utensils are let go, bin frame (m): alternately to either side of the bin's centre line
SLOTS = ((0.0, -0.010), (0.0, 0.010), (0.01, 0.0), (-0.01, 0.0), (0.0, -0.010), (0.0, 0.010))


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
            yield from put_in_bin(pk, it, b, SLOTS[k % len(SLOTS)], along=True, above=RELEASE_ABOVE)
            k += 1
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. spoon n3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_collect_utensils", *a.tokens])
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
