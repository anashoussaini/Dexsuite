"""A simulation that blows up ends its own episode as a failure (ContactBenchEnv's guard, ``_base.py`` module
docstring, Success): Genesis flags an env with non-finite constraint forces and raises at a later step, ending every
env of the batch; the guard puts the flagged env back to its initial state and ends its episode, and the other envs
run on, step for step as if nothing happened.  The blow-up is made by setting the door's joint velocities to NaN.
Each case runs in its own process (one scene build each)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = "cb_turn_door_handle-handle1-s10-u60"

_CASE = r"""
import hashlib, json, sys
import numpy as np
import torch
from dexsuite.utils.globals import set_device

set_device("cpu")
from scripts.contactbench.experts._common import make_env

n_envs, inject = int(sys.argv[2]), int(sys.argv[3])
env = make_env(sys.argv[1], n_envs=n_envs)
env.reset(seed=0)
door = env.door.entity
# hold the wrist where the reset put it (the action is the wrist pose relative to that origin), fingers closed
hold = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.float32)
action = hold if n_envs == 1 else hold.repeat(n_envs, 1)
out = {"hash0": [], "unstable": [], "terminated": [], "success": [], "finite": []}


def finite(obs):
    flat = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif torch.is_tensor(o) and o.is_floating_point():
            flat.append(bool(torch.isfinite(o).all()))
    walk(obs)
    return all(flat)


for k in range(12):
    if inject and k == 5:
        v = door.get_dofs_velocity()
        if n_envs == 1:
            door.set_dofs_velocity(torch.full_like(v, float("nan")))
        else:
            # env 1 only
            door.set_dofs_velocity(torch.full_like(v[1:2], float("nan")), envs_idx=[1])
    obs, _, term, trunc, info = env.step(action)
    q = torch.cat([env.robot.arm_ent.get_dofs_position().reshape(max(1, n_envs), -1)[0],
                   door.get_dofs_position().reshape(max(1, n_envs), -1)[0]]).double().numpy()
    out["hash0"].append(hashlib.md5(q.tobytes()).hexdigest())
    out.setdefault("q0", []).append(q.tolist())
    out["unstable"].append([bool(x) for x in info["sim_unstable"].reshape(-1)])
    out["terminated"].append([bool(x) for x in torch.as_tensor(term).reshape(-1)])
    out["success"].append([bool(x) for x in torch.as_tensor(info["success"]).reshape(-1)])
    out["finite"].append(finite(obs))
print("RESULT " + json.dumps(out))
"""


def _start(n_envs: int, inject: int) -> subprocess.Popen:
    env = dict(os.environ, OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3")
    return subprocess.Popen([sys.executable, "-c", _CASE, TASK, str(n_envs), str(inject)], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(p: subprocess.Popen) -> dict:
    out, err = p.communicate(timeout=3600)
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, err[-3000:]
    return json.loads(lines[-1][len("RESULT "):])


@pytest.mark.slow
def test_blowup_ends_only_its_own_episode():
    """One env: the blow-up ends the episode as a failure, without an exception, and the next episode runs.  Two
    envs: only env 1 (the blown-up one) is flagged and reset, and env 0 runs on as in a run without the blow-up:
    bit for bit up to that step, and to rounding from it (its joints were 2e-10 rad off at that step and 4e-5 rad
    at most in the steps after, the solver sharing a batch with a non-finite env for one step)."""
    procs = {"single": _start(1, 1), "clean": _start(2, 0), "blown": _start(2, 1)}
    r = {k: _result(p) for k, p in procs.items()}

    one = r["single"]
    assert one["unstable"][5] == [True] and one["terminated"][5] == [True] and one["success"][5] == [False]
    assert not any(u[0] for i, u in enumerate(one["unstable"]) if i != 5)
    assert all(one["finite"])

    clean, blown = r["clean"], r["blown"]
    assert not any(any(u) for u in clean["unstable"])
    assert blown["unstable"][5] == [False, True] and blown["terminated"][5] == [False, True]
    assert not any(any(u) for i, u in enumerate(blown["unstable"]) if i != 5)
    assert all(blown["finite"])
    assert blown["hash0"][:5] == clean["hash0"][:5]          # env 0, bit for bit before the blow-up
    dq = np.abs(np.asarray(blown["q0"]) - np.asarray(clean["q0"])).max()
    assert dq < 1e-3, dq
