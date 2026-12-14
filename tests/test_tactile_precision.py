"""RigidPadTactile in a float64 simulation: it reads, its outputs are float32 and finite, and the pads register the
contact they register in float32 (Genesis's precision is fixed per process, so the float64 run is a subprocess)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_EPISODE = r"""
import json, sys
import numpy as np
import torch
import dexsuite as ds
from dexsuite.utils.globals import set_device

set_device("cpu")
precision = sys.argv[1]
if precision == "64":
    so = ds.options.SimOptions
    ds.options.SimOptions = lambda **kw: so(**kw, precision="64")
from scripts.contactbench.experts import stack_cups as X
from scripts.contactbench.experts._common import Pilot, make_env

env = make_env("cb_stack_cups-n3")
env.reset(seed=0)
tac = env.robot.tactile
gen = X.policy(env, Pilot(env))
out = {"sim_dtype": str(env.robot.hand_ent.get_pos().dtype), "dtypes": [], "finite": True, "contact_steps": 0,
       "grid_sums": []}
for step in range(160):
    try:
        action = next(gen)
    except StopIteration:
        break
    env.step(action)
    if step % 10:
        continue
    obs = tac.read()
    summary = tac.read_summary()
    tensors = [obs["tactile_points"], obs["tactile_points_raw"]]
    for pad in tac.link_names:
        tensors += [v for v in obs[pad].values()] + [v for v in summary[pad].values()]
    out["dtypes"] += sorted({str(t.dtype) for t in tensors if t.is_floating_point()})
    out["finite"] &= all(bool(torch.isfinite(t.float()).all()) for t in tensors)
    raw = float(obs["tactile_points_raw"][..., 3].sum())
    out["contact_steps"] += int(raw > 0.0)
    out["grid_sums"].append(raw)
print("RESULT " + json.dumps(out))
"""


def _run(precision: str) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3")
    p = subprocess.run([sys.executable, "-c", _EPISODE, precision], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=3600)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, p.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT "):])


@pytest.mark.slow
def test_tactile_reads_in_float64():
    """The cup-stacking expert's first 160 control steps, read every 10th step, in float32 and in float64: float64
    runs (it used to fail on mixed float32/float64 tensors, then on Genesis's SDF resolution being one cell larger
    than the cached grid it loads), every output is float32 and finite, and both precisions see the cup on the same
    reads with total forces within 15 %."""
    r32, r64 = _run("32"), _run("64")
    assert r32["sim_dtype"] == "torch.float32" and r64["sim_dtype"] == "torch.float64"
    for r in (r32, r64):
        assert set(r["dtypes"]) == {"torch.float32"} and r["finite"]
    assert r64["contact_steps"] == r32["contact_steps"] > 0
    for a, b in zip(r32["grid_sums"], r64["grid_sums"]):
        assert (a > 0) == (b > 0)
        if a > 0:
            assert abs(b / a - 1) < 0.15
