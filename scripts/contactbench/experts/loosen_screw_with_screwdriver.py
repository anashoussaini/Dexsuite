"""Scripted expert for ``cb_loosen_screw_with_screwdriver`` (ContactBench's in-hand screwdriver expert, task 16, on
DexSuite's Franka + UMI).

  0  carry the screwdriver, pinched in the hand from the start, over the screw head;
  1  turn the hand clockwise to the stroke's start (joint 7 high enough for the whole back-off in one stroke),
     centre the tip over the head, lower it into the socket with a light press;
  2  turn the screw counter-clockwise at 40 deg/s (the preload breaks at about 22 mN m), the tip held on the screw
     axis and the screwdriver kept from leaning in the hand, until the screw is 198 deg off its seat;
  3  unwind, lift the tip out, retreat and keep still while the task runs its holding test.

    python scripts/contactbench/experts/loosen_screw_with_screwdriver.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._tools import drive_screw, run  # noqa: E402

TASK = "cb_loosen_screw_with_screwdriver"


def policy(env, pilot: Pilot):
    yield from drive_screw(env, pilot, tighten=False)


def main(argv=None) -> int:
    return run(TASK, policy, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
