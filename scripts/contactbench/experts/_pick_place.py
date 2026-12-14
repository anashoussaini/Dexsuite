"""Shared moves of the pick-and-place experts (ContactBench tasks 01, 04, 05, 06, 09, 25 and C02).

Everything here drives the task through :class:`Pilot` (grasp-point targets, the gap between the pads) and closes
the loop on measured state: part poses, the finger encoders, and the contact force on each finger (what the
gripper's motor current reads).  The UMI's ALOHA fingers are wedges: 2.2 mm thick behind the pad at the fingertip
and 40 mm at the root, their outer faces 25 deg off the approach axis.  An inside grasp (the fingers opened against
the inside of a part) would bear on those outer faces, which push the part down along the fingers with 0.47 of the
grip (tan 25 deg), so the parts are pinched between the pads instead.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot, make_env, np1, smooth  # noqa: E402


def slerp(q0, q1, u: float) -> np.ndarray:
    """The wrist orientation a fraction u of the way from q0 to q1 (wxyz quaternions, the short way)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1.0 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


def turn_move(pilot: Pilot, p0, p1, q1, gap: float, seconds: float):
    """Move the grasp target from p0 to p1 while turning the wrist from its last command to q1 (both smoothstep),
    then wait until the arm arrives (``Pilot.reach``).  ``Pilot.move`` commands the new orientation at once: a 70 deg
    turn of a folded arm commanded in one step swung the hand 200 mm off its path and into the table (870 N)."""
    n = max(1, int(seconds / pilot.env.control_dt))
    p0, p1, q0 = np.asarray(p0, float), np.asarray(p1, float), pilot.last_q.copy()
    for k in range(n):
        u = smooth((k + 1) / n)
        yield pilot.action(p0 + (p1 - p0) * u, slerp(q0, q1, u), gap)
    yield from pilot.reach(p1, q1, gap)


def cup_pinch(env, pilot: Pilot, k: int, q, tip_below: float = 0.0035, squeeze: float = 3.0,
              clearance: float = 0.004, centre_tol: float = 0.00015):
    """Pinch kit cup k across its rim from outside (the closing axis is ``q``'s): over the centre of its MEASURED
    rim with the fingers open `clearance` past the rim on each side, down until the fingertips are `tip_below` under
    the rim top (above the rim of a cup it is nested in: the nest step is 6.85 mm), then close and squeeze with
    `squeeze` N per finger.  The vertical pads meet the cone at its widest point, the rim's outer edge.

    The pads are centred on the rim within `centre_tol` before they close.  The pad that meets the rim first pushes
    the cup sideways until the other one arrives, with the finger drive's stiffness times twice the offset (5000 N/m:
    4 N at 0.4 mm), and a nested cup pushed into the one below wedges there.  The rim's centre is not the base's: a
    cup tilted 0.4 deg in its nest has its rim 0.45 mm off its base.  ``pilot.grip_gap`` holds the gap command."""
    from dexsuite.environments.single.contactbench.pick_place import CUP_H, CUP_RIM_R

    base = np1(env.cup_base(k)).reshape(3)
    _, R = env.part_pose(env.cups[k])
    rim = base + CUP_H * np1(R).reshape(3, 3)[:, 2]
    p = np.array([rim[0], rim[1], rim[2] - tip_below + pilot.tip_reach])
    g_open = min(pilot.max_gap, 2.0 * (CUP_RIM_R + clearance))
    start = pilot.grasp_now()
    above = p + np.array([0.0, 0.0, 0.05])
    hover = np.array([above[0], above[1], max(above[2], start[2])])
    yield from turn_move(pilot, start, hover, q, g_open, 1.5)
    yield from pilot.move(hover, above, q, g_open, 0.5)
    yield from pilot.move(above, p, q, g_open, 0.8)
    yield from pilot.reach(p, q, g_open, tol=centre_tol)
    yield from pilot.close(p, q, g_open, squeeze=squeeze)


def move_gap(pilot: Pilot, p, q, g0: float, g1: float, seconds: float):
    """Change the gap command from g0 to g1 (smoothstep) at a fixed grasp target."""
    n = max(1, int(seconds / pilot.env.control_dt))
    for k in range(n):
        yield pilot.action(p, q, g0 + (g1 - g0) * smooth((k + 1) / n))
    pilot.grip_gap = g1


def lower_onto(pilot: Pilot, p, q, gap: float, height, fast: float = 0.025, slow: float = 0.005,
               slow_from: float = 0.004, stop: float = 0.0005):
    """Lower the grasp target from `p` until ``height()`` (the carried part's MEASURED height above where it is to
    rest, m) is under `stop`: at `fast` m/s, then at `slow` m/s for the last `slow_from` (the part touches down
    without a knock).  Returns the last target."""
    dt = pilot.env.control_dt
    p = np.asarray(p, float).copy()
    h = float(height())
    for _ in range(int((h / fast + slow_from / slow) / dt) + int(2.0 / dt)):
        h = float(height())
        if h < stop:
            break
        p = p - np.array([0.0, 0.0, (fast if h > slow_from else slow) * dt])
        yield pilot.action(p, q, gap)
    return p


def still(pilot: Pilot, p, q, gap: float, seconds: float):
    """Hold the last target with the arm at rest (the episode ends as soon as the task's checks pass)."""
    yield from pilot.hold(p, q, gap, seconds)


def press_slide(pilot: Pilot, tip_at, q, direction, speed: float, press_n: float, done, timeout: float,
                gain: float = 6e-6, room=None, approach: float = 0.004):
    """Press the closed fingertips onto a flat part at ``tip_at`` (a point on its top face) with `press_n` N, coming
    down at `approach` m/s from 6 mm above it, then drag it along the horizontal `direction` at `speed` m/s until
    ``done()`` (a check on its MEASURED pose), until ``room()`` (the fingertips' MEASURED room left before an edge,
    m) is used up, or for `timeout` s.  The press is an admittance on the measured gripper force along z
    (``Pilot.give``); the part follows because the fingertips grip it harder (the pad model's mu 1.4) than the sheet
    holds it (mu 0.4-0.5).  Returns the last grasp target."""
    env = pilot.env
    dt = env.control_dt
    ez = np.array([0.0, 0.0, 1.0])
    d = np.asarray(direction, float) * np.array([1.0, 1.0, 0.0])
    d = d / np.linalg.norm(d)
    p = np.asarray(tip_at, float) + ez * pilot.tip_reach
    start = pilot.grasp_now()
    above = p + 0.03 * ez
    hover = np.array([above[0], above[1], max(above[2], start[2])])
    yield from pilot.move(start, hover, q, 0.0, 1.5)
    yield from pilot.move(hover, above, q, 0.0, 0.5)
    p = p + 0.006 * ez
    yield from pilot.move(above, p, q, 0.0, 0.8)
    yield from pilot.hold(p, q, 0.0, 0.3)
    for _ in range(int((0.012 / approach) / dt)):     # down onto the part until the press reaches 80 %
        p = p - ez * approach * dt
        yield pilot.action(p, q, 0.0)
        if float(pilot.give([ez], ref=[press_n], gain=gain) @ ez) > 0.8 * press_n:
            break
    for _ in range(int(timeout / dt)):
        if done() or (room is not None and room() <= 0.0):
            break
        p = p + d * speed * dt
        yield pilot.action(p, q, 0.0)
        pilot.give([ez], ref=[press_n], gain=gain)
    for _ in range(int(0.3 / dt)):                    # unload before lifting off
        yield pilot.action(p, q, 0.0)
        pilot.give([ez], ref=[0.3], gain=gain)
    return p


def lift_off(pilot: Pilot, p, q, gap: float, height: float, seconds: float):
    """Rise `height` m straight up from the target `p` (dropping any admittance offset) and return the new target."""
    p = np.asarray(p, float) + pilot.bias
    pilot.bias = np.zeros(3)
    up = p + np.array([0.0, 0.0, height])
    yield from pilot.move(p, up, q, gap, seconds)
    return up


def run_cli(task: str, policy, doc: str, argv=None) -> int:
    """The experts' command line: variant tokens, --seed, --episodes, --out (writes one verdict per episode)."""
    import argparse

    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    name = "-".join([f"cb_{task}", *a.tokens])
    env = make_env(name)
    results = []
    for e in range(a.episodes):
        r = Episode(name, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0
