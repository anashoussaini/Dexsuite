"""Scripted expert for ``cb_plug_in_charger`` (ContactBench's expert for task 22, on DexSuite's Franka + UMI).

  0  carry the block over the outlet and servo its MEASURED pose onto the approach pose (the prong tips 4 mm above
     the face plate, the blades centred in their slots, the wrist turned so the block's own axes match the seat's);
  1  push the prongs into the slots on the pinch until the outlet's pads resist (the blades on the pads' entry);
  2  blocks 1 and 5: unload, open a little and take the pinch 3.5 mm further up the block (GRIP);
  3  push the block home on the pinch with admittance on the measured wrist force, the squeeze following the force,
     and regrip whenever the block creeps into the hand (``_plugs``);
  4  open the pads with the seated block still pressed, lift off 6 cm and stand still while the evaluator pushes it.
  Blocks 2 and 4, and block 3 on the stiffer springs (PRESS_TOP), after 1: blocks 3 and 4, and block 2 on the two
  stiffest springs, go through the pads' entry on the pinch, the hand moving sideways to keep them square and
  regripping if the push stops short past the pads' chamfer (THROUGH; block 3 on the 1 mm spring with its push
  capped and slower, the arm yielding sideways through it and after it: ENTRY_CAP); the hand lets go, closes its
  fingers above the block and presses its back home over the blades' axis (up to 60 N), still keeping it square
  (righting it first if it tipped over), and lifts off.

    python scripts/contactbench/experts/plug_in_charger.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot  # noqa: E402
from scripts.contactbench.experts._plugs import (BACK_SPEED, LAT_GAIN, MM, PUSH_GAIN, PUSH_START_N,  # noqa: E402
                                                 TOP_GAIN, TOP_STEP, PlugExpert)

HOVER = 0.030           # m above the approach pose
ALIGN_TOL = 0.05 * MM   # the blades have 0.25 mm of play per side in their slots
ENTER_SPEED = 3.0 * MM  # m/s
STALL_N = 2.0           # N along the axis: the blades are on the pads' entry
LEAD = 1.2 * MM         # m the hand may lead the block on the way in before it counts as resisted
SEATED = 0.15 * MM      # m from the seat (the prong base on the face plate)
PRESS_MAX_N = 38.0      # N, under the 40 N wrist limit (the pinch)
PRESS_TOP_MAX_N = 60.0  # N, pressing a block's back: the 1 mm spring's pads hold the blades with 2 mu ke indent =
                        # 36 N (docs/contactbench.md, ContactBench's model of the printed outlet) plus their damping
#: the springs on which each block is pressed home on its back: block 2 on all (it turns in the pinch under the
#: stiffer springs' entry force, its centre of mass 1.5 mm off its blades' axis); block 4 on all (pushed home on the
#: pinch on the 0.4 mm spring, it crept onto the fingertips and, in 1 seed of 3, tipped 4 deg at the seat under 50 N);
#: block 3 on all but the 0.4 mm spring (there it goes home on the pinch: those pads clamp it too lightly, 11 N, to hold
#: it upright in an open hand)
PRESS_TOP = {2: ("f0p4", "f0p7", "f0p85", "f1"), 3: ("f0p7", "f0p85", "f1"), 4: ("f0p4", "f0p7", "f0p85", "f1")}
#: the springs on which blocks first go through the pads' entry on the pinch, held square, and are let go THROUGH_M
#: before the seat, their blades clamped by the pads: with the blades on the entry they tip over in an open hand
#: (block 3's centre of mass is 2.7 mm off its blades' axis, and the face plate's 2 mm slots leave the blades 0.5 mm
#: of play along their width: 26 deg; block 2: 10 deg), and on the 1 mm spring the entry pushes an unloaded block 3
#: back out and over (it fell out of the outlet).  Block 2, let go at the entry of the two stiffest springs and
#: pressed upright again, wedged there 1 to 1.5 deg off and took 39 to 52 N.
THROUGH = {2: ("f0p85", "f1"), 3: ("f0p7", "f0p85", "f1"), 4: ("f0p4", "f0p7", "f0p85", "f1")}
THROUGH_M = 10.0 * MM   # m (the entry: 13.2 to 11 mm before the seat)
THROUGH_SLIP = 8.0 * MM  # m the block may creep into the hand on the way through (it is let go before the seat, the
                         # fingertips then 6 mm or more above the face plate): block 3 on the 1 mm spring crept 3 mm
                         # over the entry's first 1.3 mm
THROUGH_RAMP = 100.0    # N/s, the push reference's rise through the entry: the pinched block creeps into the hand
                        # about 1.2 mm/s at 30 N, so the force gets there fast
PAST_CHAMFER = 10.9 * MM  # m: a push through that stalled this close to the seat, past the pads' chamfer (it ends
                          # 11 mm before the seat), regrips and pushes again; on the chamfer it lets go (a regrip
                          # there loses the block to the spring)
THROUGH_REGRIPS = 3     # regrips before a push through gives up
#: the blocks whose push through yields sideways (Pilot.give, the hand still squaring the block): held rigidly
#: sideways, block 2 turned up to 10 deg in the pinch through the two stiffest springs' entry, stalled 10.4 to
#: 10.9 mm before the seat through three regrips and, let go on the pads' chamfer, took 53 N to press home (the 1 mm
#: spring, seed 0); yielding, it went through in 6 runs of 6 on the 0.85 and 1 mm springs, at 20 to 31 N
THROUGH_GIVE = (2,)
#: m before the seat a push through that yields sideways goes: through the 1 mm spring's entry block 2 leans up to
#: 8 deg in the pinch, one blade up to 0.9 mm behind its middle (they are 13.3 mm apart).  Let go at THROUGH_M, it
#: was pushed back onto the pads' chamfer as the hand unloaded in 3 runs of 10 (seeds 100-109: the lagging blade
#: 10.76 to 10.87 mm from the seat; at 10.66 mm or less the pads drew it in) and tipped over in the open hand:
#: pressed home from there it took 51 N, or it lay 15 deg off, beside the fingertips (not inserted in 60 s)
THROUGH_GIVE_M = 9.0 * MM
PRESS_S = 30.0          # s the press may take (righting a block that tipped over takes up to 10 s)
# per block pushed on the pinch: (m the pads move up the block at the pads' entry, m it may creep into the hand
# before a regrip, whether the arm yields sideways and the wrist turns while it pushes).  The fingertips start 4 mm
# above the lowest face they may touch.  Blocks 1 and 5 creep about 4 mm into the hand through the stiff springs'
# entry, so the pads move 3.5 mm up them first and let them creep 5 mm (the fingertips end 2.5 mm above the face
# plate).  Block 3 stays where it is pinched (it tips over in an open hand).
GRIP = {1: (3.5 * MM, 5.0 * MM, True), 3: (0.0, 3.0 * MM, True), 5: (3.5 * MM, 5.0 * MM, True)}
#: (block, spring): the creep before a regrip where GRIP's is too much.  On the 1 mm spring block 5 crept 4.5 mm by the
#: seat (2.8 mm through the entry, 1.7 mm along the pads), and the fingertips reached the face plate 0.35 mm before
#: the seat and pressed it with up to 48 N while the push rose to its cap (seed 0: 38.5 N at the wrist, 1 N on the
#: block)
GRIP_CREEP = {(5, "f1"): 4.0 * MM}
#: (block, spring): the push through the pads' entry holds the measured wrist force (its magnitude, what the 40 N limit
#: reads; N) at most here and waits there for the pads to give, its hand target advancing at most ENTRY_SPEED, the arm
#: yielding sideways and the hand keeping the plug square (push_capped); the hand then yields sideways for RELAX_S
#: before it unloads and lets go (relax).  On the 1 mm spring block 3, held rigidly sideways and pushed at 1.6 mm/s,
#: needs 35.7 to 37.2 N at the wrist over 200 ms to cross the pads' crest (seeds 0-2 and 105), and each step in which
#: a pad loses a blade and finds it again adds 3 to 4 N to the 10 ms mean (seed 105, conditioned: 40.8 N).  Capped
#: and slower, it leans up to 5.7 deg in the slots' play, the narrow pad holds it back with 6 to 14 N (rigid: 15.5 to
#: 17.7 N; the pads' forces on the block every 50 ms) in 12 runs of 13, and the entry takes 22 to 30 N over 200 ms
#: (seeds 0-2 and 100-109).  The give's offset (at most 6 mm) runs out on the way and the square servo loads the block
#: sideways: the wrist reads 12 to 25 N across as the push ends.  Let go so, the block leaned up to 7.5 deg as the hand
#: rose and was drawn back to 10.67 mm from the seat (seed 106; the pads' chamfer ends 10.9 mm out), and the let-go
#: set 3 runs' peaks (30.8 to 36.1 N).  After relax the wrist reads 9 to 13 N across as the hand unloads, the block
#: stays 8.9 mm or less from the seat and leans at most 3.8 deg until the press (seeds 0, 100, 103 and 106-108)
ENTRY_CAP = {(3, "f1"): 36.0}
ENTRY_SPEED = 1.0 * MM  # m/s
ENTRY_S = 30.0          # s a capped push may take
RELAX_S = 1.5           # s the hand yields sideways after a capped push


def push_capped(x: PlugExpert, f_cap: float, until: float, slip: float, lever: float, ramp: float,
                seconds: float = ENTRY_S):
    """Push the pinched plug toward its seat from ``x.hold`` with admittance on the magnitude of the measured wrist
    force (the median of the last 3 control steps), its reference rising at ``ramp`` to ``f_cap`` and held there,
    the hand target advancing at most ENTRY_SPEED.  The arm yields sideways (``Pilot.give``, zero force wanted), the
    hand moves sideways by the plug's measured tilt times ``lever`` (its grasp point's distance from the nose) so
    that it stays square, and the squeeze follows the force.  Returns "through" (the plug ``until`` or less out of
    its seat), "slipped" (it crept ``slip`` into the hand) or "timeout"."""
    pilot, env, u = x.pilot, x.env, x.up()
    sides = [d for d in x.socket()[1].T if abs(float(d @ u)) < 0.5]
    f_ref, seen = PUSH_START_N, []
    s0 = x.in_hand()
    for _ in range(int(seconds / x.dt)):
        pilot.give(sides, gain=LAT_GAIN)
        f = pilot.hand_force()
        seen = (seen + [float(np.linalg.norm(f))])[-3:]
        f_ref = min(f_cap, f_ref + ramp * x.dt)
        step = PUSH_GAIN * (f_ref - float(np.median(seen)))
        x.hold = x.hold - u * float(np.clip(step, -BACK_SPEED * x.dt, ENTRY_SPEED * x.dt))
        x.gap = x.squeeze_for(max(float(f @ u), f_ref))
        e = -lever * x.lateral(x.plug_pose()[1] @ env.seat_R.T @ -env.insert_local)
        side = TOP_GAIN * e
        x.hold = x.hold + side * min(1.0, TOP_STEP / max(1e-12, float(np.linalg.norm(side))))
        yield pilot.action(x.hold, x.q, x.gap)
        if x.depth_left() <= until:
            return "through"
        if x.in_hand() - s0 > slip:
            return "slipped"
    return "timeout"


def relax(x: PlugExpert, seconds: float = RELAX_S):
    """Move the hand target sideways with the wrist's reading across the socket's axis (LAT_GAIN m/N per control
    step, zero force wanted), the hand's pose otherwise kept."""
    for _ in range(int(seconds / x.dt)):
        x.hold = x.hold + LAT_GAIN * x.lateral(x.pilot.hand_force())
        yield x.pilot.action(x.hold, x.q, x.gap)


def policy(env, pilot: Pilot):
    x = PlugExpert(env, pilot)
    travel = env.travel
    yield from x.carry(travel + HOVER, 3.0)
    yield from x.align(travel + HOVER, tol=0.1 * MM)
    yield from x.descend(travel + HOVER, travel, 1.2)
    yield from x.align(travel, tol=ALIGN_TOL)
    # the prongs reach the face plate 4 mm in, the pads' entry about 7 mm in
    yield from x.enter(travel, ENTER_SPEED, guided_at=travel - 5.0 * MM, stall_n=STALL_N, slip=LEAD,
                       until=travel - 9.0 * MM)
    spring = env.value("Insertion force")
    if spring in PRESS_TOP.get(env.block_n, ()):
        if spring in THROUGH.get(env.block_n, ()):
            lever = float(pilot.grasp_now() @ x.up()) - (x.top() - x.height())
            s_ref = x.in_hand()
            give = env.block_n in THROUGH_GIVE
            cap = ENTRY_CAP.get((env.block_n, spring))
            for _ in range(THROUGH_REGRIPS + 1):
                if cap is not None:
                    r = yield from push_capped(x, cap, THROUGH_M, THROUGH_SLIP, lever, THROUGH_RAMP)
                else:
                    r = yield from x.push(SEATED, PRESS_MAX_N, THROUGH_SLIP,
                                          until=THROUGH_GIVE_M if give else THROUGH_M, ramp=THROUGH_RAMP, turn=False,
                                          give=give, square=lever)
                if r == "through" or x.depth_left() > PAST_CHAMFER:
                    break
                yield from x.regrip(s_ref)
            if cap is not None:
                yield from relax(x)
        # let go with the blades in their slots, close the fingers above the block and press its back home over the
        # blades' axis, the hand moving sideways so that the block stays square
        yield from x.unload()
        yield from x.let_go()
        yield from x.regrip_above()
        yield from x.press_home((env.slot_x, 0.0, 0.0), (0.0, 1.0, 0.0), x.height(), SEATED, PRESS_TOP_MAX_N,
                                seconds=PRESS_S)
        yield from x.retreat()
        return
    lift, creep, steer = GRIP[env.block_n]
    creep = GRIP_CREEP.get((env.block_n, spring), creep)
    if lift > 0.0:
        yield from x.raise_grip(lift)
    yield from x.insert(SEATED, PRESS_MAX_N, creep, turn=steer, give=steer)
    # the seated block stays pressed while the pads open: backing off first let the light block 4 tip 3.5 deg
    yield from x.release(unload=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. f0p85 block3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_plug_in_charger", *a.tokens])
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
