"""ContactBench in-hand tasks: names, success checks, and the scripted experts.

``cb_in_hand_repose`` (website 11, paper 11) and ``cb_in_hand_grasp_transition`` (12 / 12).  ContactBench gives
these tasks no simulation and no numbers; the desired poses and grasp types are defined in
``dexsuite/environments/single/contactbench/in_hand.py`` and checked here from the object's pose relative to the
pads: the reference axis within THETA_TOL of the approach, at most PLANE_TOL out of the pads' plane, the leading end
past the fingertips; for the grasp transition, the handle between the pads over at least 30 mm; held by the pads
alone and still for STABLE_S.

Run: ``python -m pytest tests/contactbench/test_tasks_in_hand.py`` (CPU backend; building a scene is marked slow).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench import in_hand as IH  # noqa: E402
from dexsuite.environments.single.contactbench.in_hand import InHandGraspTransition, InHandRepose  # noqa: E402

DEG = math.pi / 180
TASKS = [InHandRepose, InHandGraspTransition]
VARIANTS = InHandRepose.variant_names() + InHandGraspTransition.variant_names()


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for cls in TASKS:
        assert f"cb_{cls.TASK}" in ENV_REG


def test_spec_fields():
    assert (InHandRepose.NAME, InHandRepose.WEB_ID, InHandRepose.PAPER_ID) == ("In-hand repose", "11", "11")
    assert (InHandGraspTransition.NAME, InHandGraspTransition.WEB_ID, InHandGraspTransition.PAPER_ID) == (
        "In-hand grasp transition", "12", "12")
    for cls in TASKS:
        assert cls.SKILLS == ("In-hand Repositioning",)
        assert cls.SUCCESS_CRITERION.startswith("The target object pose converges and stabilizes")
        assert cls.SUCCESS_CRITERION.endswith("throughout the execution without being dropped.")


@pytest.mark.parametrize("cls, names", [
    (InHandRepose, ["cb_in_hand_repose-key1", "cb_in_hand_repose-usb", "cb_in_hand_repose-screw"]),
    (InHandGraspTransition, ["cb_in_hand_grasp_transition-allen", "cb_in_hand_grasp_transition-screwdriver",
                             "cb_in_hand_grasp_transition-wrench"]),
])
def test_variant_names(cls, names):
    assert cls.variant_names() == names


@pytest.mark.parametrize("cls, variant, canonical", [
    (InHandRepose, "", "cb_in_hand_repose-key1"),
    (InHandRepose, "usb", "cb_in_hand_repose-usb"),
    (InHandRepose, "SCREW", "cb_in_hand_repose-screw"),
    (InHandGraspTransition, "", "cb_in_hand_grasp_transition-allen"),
    (InHandGraspTransition, "screwdriver", "cb_in_hand_grasp_transition-screwdriver"),
    (InHandGraspTransition, "wrench", "cb_in_hand_grasp_transition-wrench"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    assert canonical_name(cls.TASK, cls.AXES, cls.resolve_variant(variant)) == canonical


@pytest.mark.parametrize("cls, bad", [
    (InHandRepose, "key2"), (InHandRepose, "allen"), (InHandRepose, "usb-screw"), (InHandRepose, "s5"),
    (InHandGraspTransition, "key1"), (InHandGraspTransition, "hammer"), (InHandGraspTransition, "allen-wrench"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("name", ["cb_in_hand_repose-key2", "cb_in_hand_grasp_transition-key1"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make(name, robot=None, cameras=None, sim=None)


def test_inside_clips_a_segment_to_a_band():
    import torch

    s0, d = torch.tensor([-0.05, 0.0, 0.02, 0.05]), torch.tensor([0.1, 0.0, 0.0, -0.01])
    lo, hi = IH._inside(s0, d, 0.0333)
    assert torch.allclose(lo, torch.tensor([0.167, -1e9, -1e9, 1.67]), rtol=1e-2)
    assert torch.allclose(hi, torch.tensor([0.833, 1e9, 1e9, 8.33]), rtol=1e-2)
    lo, hi = IH._inside(torch.tensor([0.05]), torch.tensor([0.0]), 0.0333)
    assert bool(lo > hi)                              # a segment along the band, outside it: empty


@pytest.mark.parametrize("token", list(IH.OBJECTS))
def test_every_object_is_in_the_kit(token):
    h = IH.OBJECTS[token]
    v = cb.variant(h.asset, h.variant) if h.variant else cb.variant(h.asset)
    assert v.file().exists()


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(name):
    if name not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._in_hand import make_in_hand_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[name] = make_in_hand_env(name)
    return _ENVS[name]


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


def _idle(env, seconds, newtons=3.0, gap=None):
    """Hold the hand where it is for ``seconds``, the fingers squeezing ``newtons`` per pad (or at ``gap``); the info
    of the last step, or of the step that ended the episode (the env then resets for the next)."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    g = env.hand_geom
    pilot.pad_t, pilot.q_c = g["pad_t"], g["q_c"]
    p, q = pilot.grasp_now(), pilot.origin_q
    cmd = pilot.squeeze_gap(newtons, env.held().gap) if gap is None else gap
    info = {}
    for _ in range(max(1, int(round(seconds / env.control_dt)))):
        _, _, term, trunc, info = env.step(pilot.action(p, q, cmd))
        if bool(np1(term)[0]) or bool(np1(trunc)[0]):
            break
    return info


def _goal_depth(env):
    """A grip depth that puts the object's root point 2 mm past what the goal asks for, at theta = 0."""
    h, g = env.held(), env.hand_geom
    import numpy as np

    along = float(np.dot(np.asarray(h.root) - np.asarray(h.grip), np.asarray(h.axis)))
    return g["tip_reach"] + h.clear + 0.002 - along


@pytest.mark.slow
@pytest.mark.parametrize("name", VARIANTS)
def test_start_state(name):
    """Pinched across the pads (not welded): both pads press, the axis 60-90 deg off the approach, not at the goal,
    off the table; the hand starts in the 0.15 m square."""
    from scripts.contactbench.experts._common import Pilot

    env = _env(name)
    starts = set()
    for seed in (0, 1):
        env.reset(seed=seed)
        info = _idle(env, 0.5, newtons=env.held().squeeze)
        ih = {k: float(np1(v)[0]) for k, v in env.in_hand().items()}
        assert min(Pilot(env).pad_forces()) > 0.5
        assert env.obj.entity.n_dofs == 6                                   # a free body: only the pads hold it
        assert 55 * DEG < abs(ih["theta"]) < 95 * DEG
        assert ih["plane"] < 1 * DEG
        assert not any(bool(v[0]) for k, v in info["criteria"].items() if k != "held_throughout")
        assert bool(info["criteria"]["held_throughout"][0])
        assert float(np1(env.object_on_world())[0]) == 0.0
        o = np1(env.pad_frame()[0])
        assert abs(o[0] - IH.START_XY[0]) <= IH.START_XY_BAND + 0.002 and abs(o[1]) <= IH.START_XY_BAND + 0.002
        starts.add(round(ih["theta"], 3))
    assert len(starts) == 2


@pytest.mark.slow
@pytest.mark.parametrize("name", VARIANTS)
def test_goal_check(name):
    """The goal from the object's pose in the hand (state set): at the goal it passes; turned 15 deg, tilted 15 deg
    out of the pads' plane, or 6 mm short of the fingertips it fails; for the grasp transition, with the handle
    between the pads over 5 mm less than the required length, or beside the pads, it fails."""
    env = _env(name)
    env.reset(seed=0)
    d = _goal_depth(env)
    h = env.held()

    def goal(**kw):
        env.place_in_hand(**kw)
        return bool(env.goal(env.in_hand())[0])

    assert goal(theta=0.0, depth=d)
    assert not goal(theta=15 * DEG, depth=d)
    assert not goal(theta=0.0, depth=d, tilt=15 * DEG)
    assert not goal(theta=0.0, depth=d - 0.008)
    if h.handle:
        # so far out that the handle spans the pads over 5 mm less than the grasp type asks for
        import numpy as np

        back = min(float(np.dot(np.asarray(e) - np.asarray(h.grip), np.asarray(h.axis))) for e in h.handle)
        out = env.hand_geom["pad_half_a"] - h.overlap + 0.005 - back
        assert not goal(theta=0.0, depth=out)
        assert bool(np1(env.in_hand()["overlap"])[0] < h.overlap)
        # along the fingers, but its centreline 3 mm outside the pads' outline (an L-key held by its short leg)
        assert not goal(theta=0.0, depth=d, across=env.hand_geom["pad_half_b"] + 0.003)
        assert float(np1(env.in_hand()["overlap"])[0]) == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("name", [VARIANTS[0], VARIANTS[3]])
def test_stable_needs_a_second_held_by_the_pads_alone(name):
    """At the goal (state set) and held still: not yet stable after 0.5 s, stable (and a success) after 1.1 s; the
    same pose with the object pressed on the table never becomes stable."""
    env = _env(name)
    env.reset(seed=0)
    env.place_in_hand(theta=0.0, depth=_goal_depth(env))
    info = _idle(env, 0.5)
    assert bool(info["criteria"]["held_throughout"][0]) and not bool(info["criteria"]["stable_in_hand"][0])
    info = _idle(env, 0.6)
    assert all(bool(v[0]) for v in info["criteria"].values()), info["criteria"]
    assert bool(np1(info["success"])[0])
    # the same pose, its leading end pressed on the table.  The hand goes down with the object 15 deg off the goal
    # (still in the pads at the goal it would be stable on the way down), then the object is set at the goal 5 mm
    # above the table, pressed 1 mm into it and held there.
    from scripts.contactbench.experts._common import Pilot
    import numpy as np

    def tip_z():
        R = IH._quat_to_mat(np1(env.obj.entity.get_quat()))
        return float((np1(env.obj.entity.get_pos()) + R @ np.asarray(env.held().tip))[2])

    env.reset(seed=0)
    pilot = Pilot(env)
    g = env.hand_geom
    pilot.pad_t, pilot.q_c = g["pad_t"], g["q_c"]
    q, cmd = pilot.origin_q, pilot.squeeze_gap(3.0, env.held().gap)
    env.place_in_hand(theta=0.0, depth=_goal_depth(env))
    drop = tip_z() - IH.TABLE_Z - 0.005
    env.place_in_hand(theta=15 * DEG, depth=_goal_depth(env))
    p0 = pilot.grasp_now()
    for act in pilot.move(p0, p0 - np.array([0.0, 0.0, drop]), q, cmd, 4.0):
        env.step(act)
    env.place_in_hand(theta=0.0, depth=_goal_depth(env))
    p0 = pilot.grasp_now()
    p1 = p0 - np.array([0.0, 0.0, tip_z() - IH.TABLE_Z + 0.001])
    for act in pilot.move(p0, p1, q, cmd, 0.5):
        env.step(act)
    for _ in range(int(round(1.5 / env.control_dt))):
        _, _, term, _, info = env.step(pilot.action(p1, q, cmd))
        assert not bool(np1(term)[0])
    assert float(np1(env.object_on_world())[0]) > 0.0
    assert not bool(info["criteria"]["stable_in_hand"][0])


@pytest.mark.slow
@pytest.mark.parametrize("name", [VARIANTS[0], VARIANTS[3]])
def test_drop_fails(name):
    """Open the fingers: the object falls, ``held_throughout`` fails and stays failed."""
    env = _env(name)
    env.reset(seed=0)
    info = _idle(env, 1.0, gap=0.04)
    assert not bool(info["criteria"]["held_throughout"][0])
    env.place_in_hand(theta=0.0, depth=_goal_depth(env))
    info = _idle(env, 1.5)
    assert not bool(info["criteria"]["held_throughout"][0]) and not bool(np1(info["success"])[0])


@pytest.mark.slow
@pytest.mark.parametrize("name", VARIANTS)
def test_expert_succeeds(name):
    import importlib

    from scripts.contactbench.experts._common import Episode

    env = _env(name)
    task = name.split("-")[0][3:]
    X = importlib.import_module(f"scripts.contactbench.experts.{task}")
    r = Episode(name, seed=0).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
