"""Scripted expert for ``cb_tighten_screw_with_screwdriver`` (ContactBench's in-hand screwdriver expert, task 15,
on DexSuite's Franka + UMI).

  0  carry the screwdriver, pinched in the hand from the start, over the screw head;
  1  turn the hand to the stroke's start (joint 7 far enough back for the turn left), centre the tip over the head,
     lower it into the socket with a light press;
  2  turn the screw clockwise at 40 deg/s, the tip held on the screw axis and the screwdriver kept from leaning in
     the hand; when joint 7 nears its limit, unwind 4 deg, lift out, turn back by a multiple of 90 deg and go back
     in;
  3  creep the last 25 deg onto the seat, torque the screw up to 30 mN m and hold it 0.5 s;
  4  unwind, lift the tip out, retreat and keep still while the task runs its holding test.

    python scripts/contactbench/experts/tighten_screw_with_screwdriver.py [l6p5|l7p5] [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._tools import drive_screw, run  # noqa: E402

TASK = "cb_tighten_screw_with_screwdriver"


def policy(env, pilot: Pilot):
    yield from drive_screw(env, pilot, tighten=True)


def main(argv=None) -> int:
    return run(TASK, policy, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
