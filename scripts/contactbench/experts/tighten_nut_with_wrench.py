"""Scripted expert for ``cb_tighten_nut_with_wrench`` (ContactBench's wrench expert, task 17, on DexSuite's Franka
+ UMI, the wrench in the hand).

  0  carry the wrench, pinched across its shank from the start, above the nut and the bolt's end, the hand turned to
     the first stroke's start;
  1  square the jaw's faces to the measured flats and centre its throat on the nut's axis above them, lower the jaw
     onto the nut (back up and again if it lands on the nut's top);
  2  stroke: turn the hand clockwise about the bolt's axis (75 deg/s, slowed while the arm lags: about 37 deg/s;
     25 deg/s within 30 deg of the seat), the jaw following the nut down; at joint 7's limit square the faces off
     the flats, lift the jaw clear of the nut and the bolt's end, turn back by a multiple of 60 deg, put it back on;
  3  on the seat, torque the nut up to 34 mN m and hold it 0.4 s;
  4  square the faces off the flats, lift the jaw clear, retreat and keep still while the task runs its holding test.

    python scripts/contactbench/experts/tighten_nut_with_wrench.py [l7|l8|l9|llong] [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._tools import drive_nut, run  # noqa: E402

TASK = "cb_tighten_nut_with_wrench"


def policy(env, pilot: Pilot):
    yield from drive_nut(env, pilot, tighten=True)


def main(argv=None) -> int:
    return run(TASK, policy, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
