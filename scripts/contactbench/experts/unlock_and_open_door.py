"""Scripted expert for ``cb_unlock_and_open_door`` (Unlock and open door, website task C03; ContactBench has no
simulation of it).  It does not succeed: key 1 never reaches the lock.  Where each seed stops, and why, is in
docs/contactbench_tasks/doors.md (C03).

The stages (``_unlock_stages``), in one episode from reset:

  front half: key 1 out of the keychain
    ring64    the ring pinched by its rim from above, lifted off its hook along the hook's bar and over its tip;
    lay64     the keychain carried over the table and laid down with the chain dragged out behind it, key 1 found;
    k1_hold   key 1 checked free before every pinch (its blade and its face, at stations along it, against the other
              parts' points), recovered when it is not (key 1 or the part covering it moved, or the pile swept
              apart), pinched, its grip tested, and lifted only until the chain hanging from it clears what lies
              under it;
  back half: key 1 to the lock
    lay26     key 1 laid again (face up, its tip towards the robot, the chain trailing), from a rise that lifts the
              hanging chain clear of what lies under the way;
    relay30   while key 1 is not free (on its edge, or its blade blocked): the chain picked up by the fob, carried
              over a free spot and laid again by a drag, up to four times;
    dbow26    key 1 dragged by its blade clear of the chain, then pinched by its bow from above;
    pitch26   lifted, turned about the vertical and pitched tip down: the keyway's orientation;
    lean23    carried over the lock, its tip into the keyway, let go and leant home;
    push25    turned by a push on its bow, the fingers closed, until the deadbolt clears the jamb;
    unwind18  the wrist unwound on a joint path to over the knob;
    knob      the doorknob opened (the ``turn_doorknob`` expert).

Every stage is guarded.  In both halves a stage stops before a command that would put the hand into the table or
the door, and stops when the wrist's or an arm link's 10 ms force passes 30 N (the hand then rises 30 mm) or the
grasp point falls 20 mm behind its command (the hand then holds where it is).  The front half's commands are paced
(at most 0.08 m/s and 25 deg/s between commands).  The back half's joint paths run at most 0.6 rad/s (the hand
0.08 m/s, 25 deg/s); each of its actions is checked on the arm controller's own IK before it is sent (the arm's links
30 mm clear of the door and 10 mm over the table); and lay26, pitch26 and lean23 also stop when key 1 slips in the
hand.  A stage that fails ends the episode, except lay26: a key 1 it leaves on its edge or blocked goes on to relay30.

    python scripts/contactbench/experts/unlock_and_open_door.py [--seed N] [--episodes N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts import _unlock_stages as S  # noqa: E402
from scripts.contactbench.experts._common import Episode, make_env  # noqa: E402

ARM = {"posture_cost": [0.1] * 6 + [0.0]}    # the arm controller's posture pull (joint 7 left free to turn the key)

# the front half's settings (see the stages' docstrings)
FRONT = {"drag_flip": True, "end_xy": [0.40, -0.34], "carry_z": 0.25, "drag_len": 0.04, "drag_dz": 0.02,
         "grip_min": 0.004, "q7_hard": True, "squeeze": 2.0, "h_hang": 0.13, "n_rec": 4, "hold_tries": 2,
         "n_rec_retry": 2, "st_a": [0.016, 0.014, 0.012, 0.010], "st_b": [0.026, 0.024, 0.022, 0.020, 0.018],
         "pathguard": True}
# the back half's
BACK = {"drag_flip": True, "end_xy": [0.4, -0.34], "carry_z": 0.25, "drag_len": 0.04, "drag_dz": 0.02,
        "grip_min": 0.004, "pick_stations": [0.02, 0.018, 0.016, 0.014, 0.012, 0.01], "q7_hard": True,
        "stations": [-0.014, -0.013, -0.012, -0.011, -0.01, -0.009, -0.008, -0.007, -0.006], "x_pref": -0.012,
        "pivot_n": 2.0, "squeeze": 2.0, "grip_n": 5.0, "lead_angles": [0, 30, -30, 45, -45], "lay_back": 0.03,
        "pitch_lifts": [0.07, 0.15], "fd_site": [0.36, -0.34], "side_in": 0.01, "lean_d": 0.03,
        "lean_dir": [0, 1, 0], "pu_lead_rel": True, "pu_lead": 30, "relay_site": [0.4, -0.32], "relay_max": 4,
        "relay_lead": 0.0, "relay_mode": "drag", "relay_tip_dir": [-1.0, 0.0],
        "drag_stations": [0.016, 0.013, 0.01, 0.007, 0.004, 0.019, 0.022, 0.025], "d_mirror": False,
        "bow_tilt": 3.0, "bow_insert_clear": 0.034, "bow_plan_stations": 4, "relay_pick_stations": "hull",
        "relay_station_step": 0.002,
        "relay_pick_phis": [0.0] + [s * a for a in range(5, 95, 5) for s in (1.0, -1.0)][:-1],
        "relay_tip_step": 0.0005, "relay_tip_steps": 31, "relay_pick_margin": 0.0025}
FRONT_STAGES = ("ring64", "lay64", "k1_hold")
BACK_STAGES = ("lay26", "relay30", "dbow26", "pitch26", "lean23", "push25", "unwind18", "knob")
BACK_HELD = ("lay26", "pitch26", "lean23")      # stages that hold key 1 throughout (the guard watches its grip)
GO_ON = ("lay26",)                              # a stage whose failure leaves the next stage to recover
BACK_PACE = (0.6, 0.08, 25.0)                   # the back half's joint paths: rad/s, the hand's m/s and deg/s


def policy(env, pilot):
    probe = S.install_probe(env)
    extra = {}
    for name in FRONT_STAGES + BACK_STAGES:
        stage = getattr(S, name)
        if name in FRONT_STAGES:
            S.pace_joint_paths(None, None, None)
            gen = S.guard61(env, pilot, stage(env, pilot, extra, FRONT), held=False, prm=FRONT)
        else:
            S.pace_joint_paths(*BACK_PACE)
            gen = S.guard(env, pilot, stage(env, pilot, extra, BACK), BACK)
            gen = S.ikguard(env, pilot, gen, name, BACK)
            gen = S.guard15(env, pilot, gen, held=name in BACK_HELD, prm=BACK)
        while True:
            try:
                action = next(gen)
            except StopIteration as e:
                res, why = e.value
                break
            probe.restart()
            yield action
        if (why or (isinstance(res, dict) and "fail" in res)) and name not in GO_ON:
            return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="no variant tokens (the task has none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    task = "-".join(["cb_unlock_and_open_door", *a.tokens])
    env = make_env(task, arm=ARM)
    results = []
    for e in range(a.episodes):
        r = Episode(task, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
