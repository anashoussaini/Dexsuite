"""Scripted expert for ``cb_plug_in_ethernet`` (ContactBench's expert for task 25, on DexSuite's Franka + UMI).

  0  carry the plug over port 5 and servo its MEASURED pose onto the approach pose (the nose 3 mm above the mouth,
     centred in the port, the wrist turned so the plug's own axes match the seat's);
  1  push the nose into the port on the pinch until the port's lips meet the latch tab (9 mm before the seat);
  2  back off until the plug rests in the port unloaded, let go, rise until the fingertips clear its tail and close
     the fingers into one blade;
  3  press the tail home with the closed fingertips, with admittance on the measured wrist force, the hand moving
     sideways so that the plug's measured axis stays on the port's, until the tab has sprung back behind the lips and
     the nose is on the back wall (``_plugs``, press_home);
  4  take the plug in the pinch again where the start grasp held it (regrip_pinch) and lean it LEAN_RAD in the port
     with the hand's sideways moves (lean_step), then make ContactBench's light pull through the pads (pull), still
     leaning it: the latch takes the pull on its catch, 0.85 mm out, and the pull ends once the wrist has pulled
     PULL_MIN_N or more for PULL_HELD_S.  A pull that the pads did not carry (the plug crept out of them first) is
     made again from a new pinch (pinch_again), up to PULL_TRIES pulls;
  5  push it back onto the back wall on the pinch, open the pads, lift off 6 cm and stand still.

    python scripts/contactbench/experts/plug_in_ethernet.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402
from scripts.contactbench.experts._plugs import (  # noqa: E402
    BACK_SPEED, HOLD_RATE, MM, OPEN_EXTRA, PUSH_GAIN, SEAT_SPEED, TOP_GAIN, TOP_STEP, PlugExpert)

HOVER = 0.030           # m above the approach pose
ALIGN_TOL = 0.05 * MM   # the nose has 0.5 mm of play per side and slides on the insert's floor
ENTER_SPEED = 3.0 * MM  # m/s, ContactBench's speed with the nose in the mouth
STALL_N = 2.0           # N along the axis: the lips on the tab (the body slides in against 0.7 N)
LEAD = 1.2 * MM         # m the hand may lead the plug on the way in before it counts as resisted
SEATED = 0.2 * MM       # m from the seat (ContactBench's seat detection)
TAIL_Z = 0.75 * MM      # the tail's centre above the plug's origin (kit z)
LEVER = 0.033           # m from the nose to the tail the fingertips press (the plug is 33 mm long)
PRESS_MAX_N = 38.0      # N, under the 40 N wrist limit
REGRIP_UP = 3.0 * MM    # m the closed fingertips rise off the tail before they open around it
SETTLE_S = 1.0          # s the new pinch is held without force, leaning the plug, before the pull
LEAN_RAD = 0.012        # rad (0.7 deg) the pinched plug leans in the port, its back toward the shell's middle (kit
                        # -x): without the lean it crept out of the pads under the pull in 16 of 63 runs (plugs.md,
                        # "Physics findings")
PINCH_LEVER = 0.0205    # m from the nose to the middle of the pads' strip on the plug's rear block
PULL_N = 8.0            # N, the pull's force reference (ContactBench caps its pull at 10 N; the check asks 6 N)
PULL_MIN_N = 6.5        # N the wrist pulls for the pull to count (the latch takes it less the plug's 0.15 N weight)
PULL_HELD_S = 0.8       # s at PULL_MIN_N or more that end the pull (the check asks 0.5 s)
PULL_S = 2.0            # s at most a pull lasts: the force reference falls at the helper's 10 N/s
RISE_GUARD = 1.2 * MM   # m: with the plug this far out of its seat the reference stays at PULL_MIN_N + 0.5 N and the
                        # hand backs off no further (the check asks a rise under 1.5 mm; the latch's play is 0.85 mm):
                        # backing off to keep the reference, it drew a plug whose latch gave from 1.2 to 1.42 mm
CREPT = 2.0 * MM        # m the plug may creep out of the pads before the pull ends (the pads hold 4 to 5 mm of its
                        # rear block)
PULL_TRIES = 3          # pulls, each from a new pinch, before the expert pushes the plug back and lets go anyway
RESEAT_S = 4.0          # s at most to push it back onto the back wall


def regrip_pinch(x: PlugExpert):
    """Take the seated plug in the pinch again where the start grasp held it (the fingertips 2 mm above the shell's
    face): rise off its tail, open past its width, come down around its rear block and close on it with the squeeze
    that carries the pull."""
    env, pilot, u = x.env, x.pilot, x.up()
    _, grasp_rel, _ = env.grasp_frame()
    p, R = x.plug_pose()
    grasp = p + R @ env.seat_R.T @ grasp_rel
    up = x.hold + u * REGRIP_UP
    yield from pilot.move(x.hold, up, x.q, x.gap, 0.4)
    x.hold = up
    yield from x.open_to(x.width + OPEN_EXTRA, 0.4)
    above = grasp + u * float((up - grasp) @ u)
    yield from pilot.move(up, above, x.q, x.gap, 0.4)
    yield from pilot.move(above, grasp, x.q, x.gap, 1.0)
    x.hold = grasp
    yield from x.open_to(x.squeeze_for(PULL_N), 0.4)


def lean_step(x: PlugExpert):
    """Move the hand sideways (at most TOP_STEP per control step) so that the plug's axis leans LEAN_RAD from the
    port's, its back toward kit -x (the plug pivots on its nose, PINCH_LEVER below the pads)."""
    _, R_s = x.socket()
    out = x.plug_pose()[1] @ x.env.seat_R.T @ -x.env.insert_local
    want = R_s @ np.array([-np.sin(LEAN_RAD), np.cos(LEAN_RAD), 0.0])
    step = TOP_GAIN * PINCH_LEVER * x.lateral(want - out)
    x.hold = x.hold + step * min(1.0, TOP_STEP / max(1e-12, float(np.linalg.norm(step))))


def settle(x: PlugExpert):
    """Hold the new pinch for SETTLE_S without force along the port's axis (admittance, as hold_force), leaning the
    plug (lean_step)."""
    u = x.up()
    f_ref = x.axial_force()
    for _ in range(int(SETTLE_S / x.dt)):
        f_ref += float(np.clip(-f_ref, -HOLD_RATE * x.dt, HOLD_RATE * x.dt))
        step = PUSH_GAIN * (f_ref - x.axial_force())
        x.hold = x.hold - u * float(np.clip(step, -BACK_SPEED * x.dt, SEAT_SPEED * x.dt))
        lean_step(x)
        yield x.pilot.action(x.hold, x.q, x.gap)


def pinch_again(x: PlugExpert):
    """After a pull the pads did not carry: ease the pull off, open the pads, move them back down the plug to where
    the start grasp held it and close them again."""
    env = x.env
    yield from x.hold_force(0.0, 0.8)
    yield from x.let_go()
    _, grasp_rel, _ = env.grasp_frame()
    p, R = x.plug_pose()
    grasp = p + R @ env.seat_R.T @ grasp_rel
    yield from x.pilot.move(x.hold, grasp, x.q, x.gap, 1.0)
    x.hold = grasp
    yield from x.open_to(x.squeeze_for(PULL_N), 0.4)


def pull(x: PlugExpert):
    """ContactBench's light pull through the pads, with admittance on the measured wrist force (as hold_force), the
    plug still leaning (lean_step): the force reference falls at HOLD_RATE to -PULL_N, and while the plug is
    RISE_GUARD or more out of its seat it stays at -(PULL_MIN_N + 0.5) and the hand only moves toward the port.
    Returns True once the wrist has pulled PULL_MIN_N or more for PULL_HELD_S in all, and False after PULL_S or once
    the plug has crept CREPT out of the pads."""
    u = x.up()
    f_ref = x.axial_force()
    s0 = x.in_hand()
    held = 0
    for _ in range(int(PULL_S / x.dt)):
        out = x.depth_left() >= RISE_GUARD
        goal = -min(PULL_N, PULL_MIN_N + 0.5) if out else -PULL_N
        f_ref += float(np.clip(goal - f_ref, -HOLD_RATE * x.dt, HOLD_RATE * x.dt))
        step = PUSH_GAIN * (f_ref - x.axial_force())
        x.hold = x.hold - u * float(np.clip(step, 0.0 if out else -BACK_SPEED * x.dt, SEAT_SPEED * x.dt))
        lean_step(x)
        yield x.pilot.action(x.hold, x.q, x.gap)
        held += -x.axial_force() >= PULL_MIN_N
        if held * x.dt >= PULL_HELD_S:
            return True
        if s0 - x.in_hand() > CREPT:
            return False
    return False


def policy(env, pilot: Pilot):
    x = PlugExpert(env, pilot)
    travel = env.travel
    yield from x.carry(travel + HOVER, 3.0)
    yield from x.align(travel + HOVER, tol=0.1 * MM)
    yield from x.descend(travel + HOVER, travel, 1.2)
    yield from x.align(travel, tol=ALIGN_TOL)
    # the nose reaches the mouth 3 mm in (the align servo stops 0.5 mm further), the lips meet the tab 9.9 mm before
    # the seat
    yield from x.enter(travel, ENTER_SPEED, guided_at=travel - 3.5 * MM, stall_n=STALL_N, slip=LEAD,
                       until=9.0 * MM)
    yield from x.unload()
    yield from x.let_go()
    yield from x.regrip_above()
    yield from x.press_home((env.seat_p[0], 0.0, env.seat_p[2] + TAIL_Z), (1.0, 0.0, 0.0), LEVER, SEATED, PRESS_MAX_N)
    yield from regrip_pinch(x)
    for k in range(PULL_TRIES):
        if k:
            yield from pinch_again(x)
        yield from settle(x)
        if (yield from pull(x)):
            break
    yield from x.push(SEATED, PRESS_MAX_N, seconds=RESEAT_S, turn=False, give=False)
    yield from x.release()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "cb_plug_in_ethernet"
    results = []
    from scripts.contactbench.experts._common import make_env

    env = make_env(task)
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
