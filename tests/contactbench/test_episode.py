"""The scripted experts' episode runner (``scripts/contactbench/experts/_common.py``, :class:`Episode`): a verdict's
``steps`` is the number of actions the task took, whether the episode ends by success, at the horizon, or because
the expert's policy has ended (given up)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.contactbench.experts import _common


class _Task:
    """Just enough of a task for ``Episode.run``: it counts its steps and succeeds at step ``succeed_at``."""

    task_name = "fake"
    control_dt = 0.05

    def __init__(self, horizon: int, succeed_at: int | None = None):
        self.horizon, self.succeed_at, self.n = horizon, succeed_at, 0

    def reset(self, seed=None):
        self.n = 0
        return {}, {}

    def step(self, action):
        self.n += 1
        no = np.array([False])
        success = np.array([self.succeed_at is not None and self.n >= self.succeed_at])
        return {}, 0.0, no, no, {"success": success}


def _policy(k: int):
    def policy(env, pilot):
        for _ in range(k):
            yield np.zeros(1)

    return policy


@pytest.fixture(autouse=True)
def _no_pilot(monkeypatch):
    monkeypatch.setattr(_common, "Pilot", lambda env: None)  # the fake task has no robot to calibrate on


@pytest.mark.parametrize("k", [0, 1, 7])
def test_steps_are_the_actions_taken_when_the_policy_ends(k):
    task = _Task(horizon=20)
    r = _common.Episode("fake").run(_policy(k), env=task)
    assert (r["steps"], task.n, r["success"]) == (k, k, False)
    assert r["sim_time_s"] == pytest.approx(k * task.control_dt)


def test_steps_at_the_horizon_and_at_success():
    task = _Task(horizon=20)
    assert _common.Episode("fake").run(_policy(50), env=task)["steps"] == 20 == task.n
    task = _Task(horizon=20, succeed_at=5)
    r = _common.Episode("fake").run(_policy(50), env=task)
    assert (r["steps"], task.n, r["success"]) == (5, 5, True)
