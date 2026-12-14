"""Scripted expert for ``cb_thread_nut_onto_screw`` (ContactBench's expert for task 20, screw_nut_onto_screw.py, on
DexSuite's Franka + UMI): the nut starts pinched on the bolt's first thread; turn it on in wrist strokes (grip two
flats, turn, open, turn back to the nearest pair of flats, regrip) until the whole nut is NUT_MARGIN below the bolt's
full-thread end, open, rise 70 mm and keep still (see ``_threads``).

    python scripts/contactbench/experts/thread_nut_onto_screw.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexsuite.environments.single.contactbench.threads import NUT_FULL_RISE  # noqa: E402
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._threads import run, screw_on  # noqa: E402

NUT_MARGIN = 0.0015      # m, a little over half a turn of the bolt's 2.33 mm lead past the full-thread end


def policy(env, pilot: Pilot):
    yield from screw_on(env, pilot, lambda h: h.st("lift") <= NUT_FULL_RISE - NUT_MARGIN)


if __name__ == "__main__":
    raise SystemExit(run("cb_thread_nut_onto_screw", policy, __doc__))
