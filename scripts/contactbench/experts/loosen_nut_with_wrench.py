"""Scripted expert for ``cb_loosen_nut_with_wrench`` (ContactBench's wrench expert, task 18, on DexSuite's Franka
+ UMI, the wrench in the hand).

  0  carry the wrench, pinched across its shank from the start, above the seated nut and the bolt's end, the hand
     turned to the stroke's start (joint 7 far enough the other way for the whole back-off);
  1  square the jaw's faces to the measured flats and centre its throat on the nut's axis above them, lower the jaw
     onto the nut, its fingertips 0.7 mm above the block's top;
  2  turn the hand counter-clockwise about the bolt's axis: break the preload, back the nut off 120 deg (a second
     stroke if joint 7 runs out of room first);
  3  square the faces off the flats, lift the jaw clear, retreat and keep still while the task runs its holding test.

    python scripts/contactbench/experts/loosen_nut_with_wrench.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot  # noqa: E402
from scripts.contactbench.experts._tools import drive_nut, run  # noqa: E402

TASK = "cb_loosen_nut_with_wrench"


def policy(env, pilot: Pilot):
    yield from drive_nut(env, pilot, tighten=False)


def main(argv=None) -> int:
    return run(TASK, policy, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
