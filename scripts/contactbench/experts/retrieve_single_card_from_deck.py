"""Scripted expert for ``cb_retrieve_single_card_from_deck`` (ContactBench's task 5 expert, on DexSuite's Franka +
UMI).  The hand is tilted to the deck's MEASURED lean: the fingers point down the card plane, the closing axis
along the card's normal, the gap wide open so that the far finger is in free air beyond the holder.

  0  the near pad 4 mm off the front card's face and 35 mm up the card plane, then down to the press height (the
     fingertips 20 mm under the card's top edge);
  1  advance along the card's normal until the near pad presses with PRESS_N, then hold that force (an admittance
     on the measured gripper force);
  2  slide the pad up the card plane at SLIDE_SPEED: the front card rides up with it (the pad grips it harder,
     mu 1.4, than the card behind holds it, mu 0.35) until its top is PROUD above the pack and the fingertips
     TIPS_OVER above the pack's tops (a card that slides SLIPPED back down the pad ends the try);
  3  sweep the far finger in over the pack and pinch the card's top edge (the grasp point moves with the closing
     so the near pad stays on the card), squeeze SQUEEZE_N, and draw it TRIAL_OUT up the card plane.  If the card
     did not stand proud, or has not come along (its MEASURED height), open, back out up the card plane and start
     again from 0 (ATTEMPTS in all);
  4  draw it the rest of LIFT_OUT, carry it to PLACE_DXY, lower it until its lowest corner is 3 mm above the table
     and open: it tips over flat (a card hanging from its edge cannot be laid flat by a parallel pinch);
  5  rise 80 mm and hold still.

Once the pad's lower edge passes the top of the card behind, nothing backs the press: the card tips back over that
edge until its foot (5 mm off the slot's front wall after a 20 mm rise) meets the wall, lean 18 -> 26 deg in
0.15 s, and the far finger has 1.4 s of sweep to reach it.  On one start in 15 (n4, seed 104) the card slid down
the pad and fell back into the slot first (the press had decayed from 3.3 to 0.5 N as it leaned away); the next
try on the same card succeeds.  Shortening that time made the first try worse on n4: the far finger parked 4 mm
behind the deck (a 0.25 s sweep) with a 3x stiffer press that follows the card, 0 of 2; also pressing 10 mm under
the top edge, 1 of 4 (the card still tipped 5 deg); also turning the hand to the tipped card's MEASURED lean before
the pinch, 0 of 4.  ContactBench's sweep caught the card on the first try on 23 of 24 starts.

The press is set by the cards behind.  The pressed card drags the next one up with the cards' mu (0.35) times the
press, and that card stays put only because its weight adds to the friction holding it.  ContactBench presses 4.5 N
on 15 g cards with mu 0.25: a card's 0.147 N against 0.25 x 4.5 = 1.13 N of drag, 13 %.  The kit's cards weigh 6.9 g
(0.068 N), so the same 13 % needs 0.068 / (0.13 x 0.35) = 1.5 N.  At 4.5 N the weight is 4 % of the drag, and the
three cards behind rode up 3.4, 7.2 and 14.4 mm with the front one (at 1 N: 0.3, 0.5 and 1.0 mm).  The forces are
real friction, not the no-slip pass: card on card, 4.8-6.8 N under a 5.2-5.8 N press with the pass and 4.5-6.5 N
without, tangential at most 0.35 of normal in both.

    python scripts/contactbench/experts/retrieve_single_card_from_deck.py [n2|n4|n6] [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot, np1, quat_to_mat  # noqa: E402
from scripts.contactbench.experts._pick_place import lower_onto, move_gap, run_cli, still  # noqa: E402

GAP_WIDE = 0.076             # m (ContactBench: 38 mm per finger)
APPROACH_OFF = 0.004         # m, near pad off the face before the press (ContactBench)
APPROACH_UP = 0.035          # m, up the card plane before descending (ContactBench)
TIP_BELOW_TOP = 0.020        # m, fingertips under the card's top at the press (ContactBench)
PRESS_N = 1.5                # N (ContactBench: 4.5 N on cards twice as heavy; see above)
SLIDE_SPEED = 0.008          # m/s (ContactBench)
SLIDE_MAX = 0.040            # m of pad travel at most
PROUD = 0.013                # m (ContactBench)
TIPS_OVER = 0.003            # m (ContactBench)
SWEEP_SPEED = 0.05           # m/s of gap
SLIPPED = 0.010              # m: the card this far down from its highest has fallen off the pad
ATTEMPTS = 3
SQUEEZE_N = 3.0              # N per finger
LIFT_OUT = 0.115             # m up the card plane (ContactBench)
TRIAL_OUT = 0.015            # m of it first, checking that the card comes along
PLACE_DXY = (-0.13, -0.10)   # m from the holder (world), on open table
SET_DOWN = 0.003             # m, lowest corner over the table when the fingers open (ContactBench)
RISE = 0.080                 # m (ContactBench)


def card_frame(env, i):
    """Centre, up-the-plane axis h, outward face normal n (toward the robot) and slot axis of card i."""
    from dexsuite.environments.single.contactbench.pick_place import CARD_H

    p = np1(env.cards[i].entity.get_pos()).reshape(3)
    R = quat_to_mat(np1(env.cards[i].entity.get_quat()).reshape(4))
    h, n = R[:, 1], -R[:, 2]
    if h[2] < 0:
        h = -h
    if n[0] > 0:                       # the face toward the robot (-x)
        n = -n
    return p, h, n, R[:, 0], p + CARD_H / 2 * h


def pinch_card(env, pilot: Pilot, front: int, nxt: list):
    """Steps 0-3 once on the front card, up to the pinch.  Returns the grasp target, the wrist quaternion, the gap
    command, the card plane's up axis h and normal n, and whether the card stood proud for the pinch (MEASURED)."""
    from dexsuite.environments.single.contactbench.pick_place import CARD_T

    dt = env.control_dt
    _, h, n, _, top = card_frame(env, front)
    c = -n
    q = pilot.quat_for(-h, c)

    def pack_top():
        return max(float(card_frame(env, i)[4] @ h) for i in nxt) if nxt else float(top @ h) - 0.03

    def tips():
        return float((pilot.grasp_now() - pilot.tip_reach * h) @ h)

    def proud():
        return float(card_frame(env, front)[4] @ h) - pack_top() >= PROUD and tips() - pack_top() >= TIPS_OVER

    def card_z():
        return float(card_frame(env, front)[0][2])

    g = GAP_WIDE
    gp = top + (pilot.tip_reach - TIP_BELOW_TOP) * h + CARD_T / 2 * n + (g / 2) * c
    start = pilot.grasp_now()
    app = gp + APPROACH_OFF * n + APPROACH_UP * h
    hover = app + np.array([0.0, 0.0, max(0.0, start[2] - app[2])])
    yield from pilot.move(start, hover, q, g, 1.6)
    yield from pilot.move(hover, app, q, g, 0.8)
    yield from pilot.move(app, gp + APPROACH_OFF * n, q, g, 0.9)
    # press: advance along -n until the near pad holds PRESS_N
    target = gp + APPROACH_OFF * n
    for _ in range(int(1.5 / dt)):
        target = target - n * 0.010 * dt
        yield pilot.action(target, q, g)
        if float(pilot.hand_force() @ n) > PRESS_N:
            break
    for _ in range(int(0.6 / dt)):
        yield pilot.action(target, q, g)
        pilot.give([n], ref=[PRESS_N], gain=3e-5)
    # slide up the card plane, unless the card slides back down the pad
    travel = 0.0
    z_hi = card_z()
    while travel < SLIDE_MAX and z_hi - card_z() < SLIPPED and not proud():
        travel += SLIDE_SPEED * dt
        target = target + h * SLIDE_SPEED * dt
        yield pilot.action(target, q, g)
        pilot.give([n], ref=[PRESS_N], gain=3e-5)
        z_hi = max(z_hi, card_z())
    gp = target
    swept = proud()
    if swept:
        # sweep the far finger in over the pack: the near pad stays where it is
        near = target - (g / 2) * c
        while g > CARD_T + 0.0005 and min(pilot.pad_forces()) <= 0.5:
            g = max(CARD_T, g - SWEEP_SPEED * dt)
            yield pilot.action(near + (g / 2) * c, q, g)
            pilot.give([n], ref=[PRESS_N], gain=3e-5)
        held = pilot.gap_now()
        g = pilot.squeeze_gap(SQUEEZE_N, held)
        gp = near + (held / 2) * c
        yield from pilot.hold(gp, q, g, 0.4)
    gp = gp + pilot.bias
    pilot.bias = np.zeros(3)
    return gp, q, g, h, n, swept


def policy(env, pilot: Pilot):
    from dexsuite.environments.single.contactbench.pick_place import CARD_H, CARD_T, TABLE_Z

    n_cards = len(env.cards)
    ph, Rh = (np1(t) for t in env.holder_frame())
    ph, Rh = ph.reshape(3), Rh.reshape(3, 3)
    # the front card: the one farthest toward the robot along the holder's -y (the deck's front)
    front = max(range(n_cards), key=lambda i: float((np1(env.cards[i].entity.get_pos()).reshape(3) - ph)
                                                      @ Rh[:, 1]))
    nxt = [i for i in range(n_cards) if i != front]
    for attempt in range(ATTEMPTS):
        gp, q, g, h, n, held = yield from pinch_card(env, pilot, front, nxt)
        if held:
            # draw it TRIAL_OUT up the card plane: it has come along, or start again
            z0 = float(card_frame(env, front)[0][2])
            yield from pilot.move(gp, gp + TRIAL_OUT * h, q, g, 0.5)
            gp = gp + TRIAL_OUT * h
            held = float(card_frame(env, front)[0][2]) - z0 > 0.5 * TRIAL_OUT * h[2]
        if held or attempt == ATTEMPTS - 1:
            break
        # not held: open (both fingers move off the deck), off the card's face, up the card plane, start again
        yield from move_gap(pilot, gp, q, g, GAP_WIDE, 0.6)
        off = gp + APPROACH_OFF * n
        yield from pilot.move(gp, off, q, GAP_WIDE, 0.4)
        yield from pilot.move(off, off + (APPROACH_UP + 0.010) * h, q, GAP_WIDE, 0.8)
    # out of the slot along the card plane, then over to the table
    out = gp + (LIFT_OUT - TRIAL_OUT) * h
    yield from pilot.move(gp, out, q, g, 2.4)
    dest = np.array([ph[0] + PLACE_DXY[0], ph[1] + PLACE_DXY[1], out[2]])
    yield from pilot.move(out, dest, q, g, 1.6)

    def corner_height():
        pc, hc, nc, xc, _ = card_frame(env, front)
        corners = [pc + sx * 0.0425 * xc + sy * CARD_H / 2 * hc + sz * CARD_T / 2 * nc
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        return min(float(k[2]) for k in corners) - TABLE_Z - SET_DOWN

    p_low = yield from lower_onto(pilot, dest, q, g, corner_height)
    yield from move_gap(pilot, p_low, q, g, 0.060, 0.5)
    up = p_low + np.array([0.0, 0.0, RISE])
    yield from pilot.move(p_low, up, q, 0.060, 1.2)
    yield from still(pilot, up, q, 0.060, 3.0)


if __name__ == "__main__":
    raise SystemExit(run_cli("retrieve_single_card_from_deck", policy, __doc__))
