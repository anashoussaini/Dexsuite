"""Scripted expert for ``cb_put_bottle_cap_onto_bottle`` (ContactBench's in-hand expert for task 19, on DexSuite's
Franka + UMI): centre the cap on the bottle's axis, lower it onto the thread start with a light press, screw it on
in wrist strokes (grip, turn, open, turn back, regrip) until it is seated and tightened (5 N of preload), open,
rise 70 mm and keep still for the holding probe (see ``_threads``).

    python scripts/contactbench/experts/put_bottle_cap_onto_bottle.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._threads import PRELOAD, run, screw_on  # noqa: E402


def policy(env, pilot: Pilot):
    yield from screw_on(env, pilot, lambda h: h.seated and h.preload >= PRELOAD)


if __name__ == "__main__":
    raise SystemExit(run("cb_put_bottle_cap_onto_bottle", policy, __doc__))
