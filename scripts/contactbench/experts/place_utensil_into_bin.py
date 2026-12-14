"""Scripted expert for ``cb_place_utensil_into_bin`` (website task 10) on DexSuite's Franka + UMI.

The episode starts with the utensil pinched between the pads at the arm's home pose; the expert keeps the start's
squeeze (HOLD_N per finger).

  0  vertical bin: search the bin's opening for a pocket, on the measured poses of the stored utensils: the held
     utensil, upright, its lowest point INSERT_DEPTH under the rim, turned about the vertical in 45 deg steps,
     with the most clearance between it (and the gripper) and the stored utensils and the bin's walls;
     horizontal bin: turn the utensil to lie along the bin, its footprint centred over the opening;
  1  carry it there over everything, lower it into the pocket (guarded; over the stored chopsticks for the
     horizontal bin), let go and leave upwards;
  2  check on its measured pose that it came to rest in the bin, and rest clear of everything: the robot stops and
     touches nothing.

    python scripts/contactbench/experts/place_utensil_into_bin.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._bins import ARM, Picker, insert_upright, put_in_bin  # noqa: E402
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402

HOLD_N = 4.0                 # N per finger: the start's squeeze (cb_place_utensil_into_bin.HOLD_N)
INSERT_DEPTH = 0.03          # m, the held utensil's lowest point under the rim of the vertical bin when let go
RELEASE_ABOVE = 0.008        # m, its lowest point over the rim of the horizontal bin when let go


def policy(env, pilot: Pilot):
    pk = Picker(env, pilot, hold_on_hit=True)
    it, b = env.held_item, env.bins[0]
    pk.gap = pilot.squeeze_gap(HOLD_N, pilot.gap_now())
    if env.arrangement == "horizontal":
        yield from put_in_bin(pk, it, b, (0.0, 0.0), along=True, above=RELEASE_ABOVE)
    else:
        yield from insert_upright(pk, it, b, depth=INSERT_DEPTH)
    yield from pk.rest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. spoon horizontal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_place_utensil_into_bin", *a.tokens])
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
