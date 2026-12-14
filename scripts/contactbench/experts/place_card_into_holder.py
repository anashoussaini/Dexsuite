"""Scripted expert for ``cb_place_card_into_holder`` (ContactBench's expert for task 23, on DexSuite's Franka + UMI).

  0  measure the deck's front card: the new card is to stand on the slot's floor UPRIGHT more upright than that card,
     its bottom-back edge LAND_GAP in front of that card's face, in the middle of the slot's length (of the card's
     two upright orientations, the one nearer the grip); carry the card HOVER_UP above that pose;
  1  lower it straight down at 20 then 10 mm/s, the MEASURED card servoed onto the vertical line through its pose on
     the floor (the front card measured again at each step), until it is on the floor (or it stops);
  2  let go there, the pads opened off the deck (the hand moves toward the slot's open side as they open, so that the
     deck-side pad backs off the card by DECK_SIDE_OPEN only): the card leans back onto the deck-side pad;
  3  let the card settle, retreat 40 mm up the deck's plane and 50 mm up (once the pads are off its top edge the card
     tips back onto the front card's top edge) and stand still.

ContactBench slides the card down the front card's face, 0.5 mm off it, and lets go 2 mm above that card's top edge,
where the card still has 7 mm to fall: as the pads opened it swung toward hanging straight below them, its bottom
hit the front card's face, and it landed sliding outward (it then stood up to 1.05 mm off the front card's face, or
with three cards caught on the slot's front wall and pitched off the deck).  Here it is set on the floor first.

    python scripts/contactbench/experts/place_card_into_holder.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Episode, Pilot, np1, smooth  # noqa: E402
from scripts.contactbench.experts._plugs import SQUEEZE_N, grip_for, pose  # noqa: E402

CARD_T, CARD_H = 0.0012, 0.055   # m, the kit card's thickness and height
UPRIGHT = np.radians(9.0)  # the card held this much more upright than the deck on its way onto the floor: the
                           # deck-side finger is a wedge (2.2 mm behind its pad at the tip, 0.6 mm more per mm up)
                           # whose tip is then 4 to 8 mm below the front card's top edge; at 6 deg it met that edge
                           # (0.1 to 0.5 N, 7 of 8 runs), at 9 deg it clears it by 3 mm
LAND_GAP = 0.0003          # m between the card's bottom-back edge and the front card's face at the floor: the card tips
                           # back onto the front card's top edge, leans the deck on by up to 0.5 deg and rests within
                           # 0.1 mm of its face (the limit is 0.6 mm; three cards leave 1.9 mm of floor in front)
HOVER_UP = 0.060           # m above the card's pose on the floor where the descent starts (ContactBench's slide starts
                           # 60 mm up the deck's plane)
LIFT = 0.030               # m above that on the way there
FLOOR_GAP = 0.0005         # m, the card's lowest point above the slot's floor at which the hand lets go (ContactBench)
SLIDE_FAST, SLIDE_SLOW = 0.020, 0.010    # m/s down (ContactBench's slide)
SLOW_FOR = 0.015           # m of the descent's end at SLIDE_SLOW
STUCK_M = 0.0002           # m the card goes down over 4 control steps below which it has stopped
SERVO_GAIN = 0.2           # per control step, the sideways servo onto the line
OPEN = 0.003               # m of gap past the card when letting go (ContactBench: 1.5 mm a side)
DECK_SIDE_OPEN = 0.0003    # m of it on the deck's side: the hand moves off the deck by the rest of OPEN / 2 as the pads
                           # open, the deck-side finger kept clear of the front card's top edge (opened about the
                           # hand's centre above the deck, its frame met the rear card's top edge, 0.15 N, 2 of 9 runs)
OPEN_S = 0.3               # s the pads take to open
SETTLE_S = 0.5             # s
RETREAT_PLANE, RETREAT_UP = 0.040, 0.050   # m (ContactBench)
Z = np.array([0.0, 0.0, 1.0])


def floor_pose(env, R_c):
    """From the measured front card: (h, n, R_t, p_t), the directions up its plane and off its face toward the slot's
    open side, and the new card's axes and centre standing on the slot's floor UPRIGHT more upright than the front
    card, its bottom-back edge LAND_GAP in front of the front card's face at the floor, in the middle of the slot's
    length."""
    p_f, R_f = pose(env.deck[-1].entity)
    p_h, R_h = pose(env.holder.entity)
    h = R_f[:, 1] * np.sign(R_f[2, 1])                   # up the front card's plane
    n = R_f[:, 2] * np.sign(R_f[:, 2] @ R_h[:, 1])       # off its face, toward the open side of the slot
    h_t = h * np.cos(UPRIGHT) + n * np.sin(UPRIGHT)
    n_t = n * np.cos(UPRIGHT) - h * np.sin(UPRIGHT)
    turns = [np.stack([x, h_t, np.cross(x, h_t)], axis=1) for x in (R_f[:, 0], -R_f[:, 0])]
    R_t = max(turns, key=lambda R: float(np.trace(R_c.T @ R)))     # the smaller turn from the card as held
    floor = float((p_f - h * (CARD_H / 2) - n * (CARD_T / 2))[2])  # the front card's lowest edge, on the floor
    face = p_f + n * (CARD_T / 2) - h * (CARD_H / 2)                # its face's bottom edge, run down to the floor
    face = face - h * (float(face[2]) - floor) / float(h[2])
    out = n - Z * float(n @ Z)
    p_t = face + out * (LAND_GAP / np.linalg.norm(out)) + h_t * (CARD_H / 2) + n_t * (CARD_T / 2)
    return h, n, R_t, p_t - R_h[:, 0] * float((p_t - p_h) @ R_h[:, 0])   # in the slot's middle along its length


def policy(env, pilot: Pilot):
    card = env.card.entity
    dt = env.control_dt
    width = pilot.gap_now()
    gap = pilot.squeeze_gap(SQUEEZE_N, width)
    h, n, R_t, p_t = floor_pose(env, pose(card)[1])
    # 0: above the card's pose on the floor, then down to HOVER_UP over it (the deck has settled by then: measure it
    # again)
    g, q = grip_for(pilot, card, p_t + Z * HOVER_UP, R_t)
    above = g + Z * LIFT
    yield from pilot.move(pilot.grasp_now(), above, q, gap, 3.0)
    h, n, R_t, p_t = floor_pose(env, pose(card)[1])
    g, q = grip_for(pilot, card, p_t + Z * (HOVER_UP + LIFT), R_t)
    yield from pilot.move(above, g - Z * LIFT, q, gap, 1.0)
    # 1: straight down onto the floor, the card servoed onto the vertical line through its pose there
    corr = np.zeros(3)
    s, hist = HOVER_UP, []
    for _ in range(int(10.0 / dt)):
        s = max(0.0, s - (SLIDE_SLOW if s < SLOW_FOR else SLIDE_FAST) * dt)
        h, n, R_t, p_t = floor_pose(env, pose(card)[1])
        p_c, _ = pose(card)
        e = p_t + Z * s - p_c
        corr += SERVO_GAIN * (e - Z * float(e @ Z))
        g, q = grip_for(pilot, card, p_t + Z * s, R_t)
        yield pilot.action(g + corr, q, gap)
        hist.append(float(p_c[2]))
        stopped = len(hist) > 10 and hist[-5] - hist[-1] < STUCK_M
        if float(np1(env.floor_gap(env.card))[0]) <= FLOOR_GAP or stopped:
            break
    hold = pilot.last_p.copy()
    # 2: let go, the pads opened off the deck
    off = n * (OPEN / 2 - DECK_SIDE_OPEN)
    n_open = max(1, int(OPEN_S / dt))
    for k in range(n_open):
        f = smooth((k + 1) / n_open)
        yield pilot.action(hold + off * f, q, gap + (width + OPEN - gap) * f)
    hold = hold + off
    gap = width + OPEN
    yield from pilot.hold(hold, q, gap, SETTLE_S)
    # 3: away (the card tips back onto the front card's top edge as the pads leave its top edge)
    end = hold + h * RETREAT_PLANE
    top = end + Z * RETREAT_UP
    yield from pilot.move(hold, end, q, gap, 1.2)
    yield from pilot.move(end, top, q, gap, 1.2)
    yield from pilot.hold(top, q, gap, 3.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens, e.g. n2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_place_card_into_holder", *a.tokens])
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
