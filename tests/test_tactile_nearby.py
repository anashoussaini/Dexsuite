"""RigidPadTactile's proximity prefilter: the one-call version picks the same geoms as the original per-geom loop."""

from __future__ import annotations

import time

import pytest


@pytest.mark.slow
def test_nearby_external_geoms_match_reference():
    """Along a real episode (the cup-stacking expert, three cups on the table), at every fifth control step, each
    pad's nearby geoms from :meth:`_nearby_external_geom_indices` equal the reference loop's, in the same order."""
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    from scripts.contactbench.experts import stack_cups as X
    from scripts.contactbench.experts._common import Pilot, make_env

    env = make_env("cb_stack_cups-n3")
    env.reset(seed=0)
    tac = env.robot.tactile
    gen = X.policy(env, Pilot(env))
    checked = near_any = 0
    t_new = t_ref = 0.0
    for step in range(160):
        try:
            action = next(gen)
        except StopIteration:
            break
        env.step(action)
        if step % 5:
            continue
        for pad in tac._pads:
            t0 = time.perf_counter()
            new = tac._nearby_external_geom_indices(pad, env_index=0)
            t1 = time.perf_counter()
            ref = tac._nearby_external_geom_indices_reference(pad, env_index=0)
            t2 = time.perf_counter()
            t_new, t_ref = t_new + t1 - t0, t_ref + t2 - t1
            assert new == ref, f"step {step}, pad {pad.name}: {new} != {ref}"
            checked += 1
            near_any += bool(new)
    assert checked >= 40 and near_any > 0
    assert t_new < t_ref
