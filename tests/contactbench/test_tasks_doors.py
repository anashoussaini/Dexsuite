"""ContactBench door tasks: names, success checks, and the scripted experts.

``cb_turn_door_handle`` (website 30, paper 29), ``cb_turn_doorknob`` (29 / 28), ``cb_turn_key`` (28 / 27),
``cb_insert_key`` (22 / 21) and ``cb_unlock_and_open_door`` (C03 / C2.3).  Reference values: ContactBench's
simulation checks (``force_bench.appendix_tasks.turn_door_handle_open_door_flat``, ``turn_doorknob_open_door_flat``,
``turn_key_unlock_door_flat``): a 1.5 N.m opening torque at the hinge (the lock probe) moves a locked leaf less than
0.6 deg (1 deg on the key task); the leaf must stay within 1 deg of shut until the bolt is out of the strike, then
open at least 5 deg; the deadbolt is clear at 24.49 mm; the jamb-clear angles come from the kit's doorknob module
(manifest).

Run: ``python -m pytest tests/contactbench/test_tasks_doors.py`` (CPU backend; building a scene is marked slow).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench.doors import (  # noqa: E402
    InsertKey, TurnDoorHandle, TurnDoorknob, TurnKey, UnlockAndOpenDoor)

DEG = math.pi / 180
TASKS = [TurnDoorHandle, TurnDoorknob, TurnKey, InsertKey, UnlockAndOpenDoor]


def test_c03_runs_at_1_ms_and_checks_the_keychain():
    """C03's keychain is the kit's CAD keyring: its scene takes two physics substeps (1 ms) and checks that no part's
    linking number with the ring changes (``pick_place._ClosedRing``); the other door tasks have no keyring."""
    from dexsuite.environments.single.contactbench._base import KEYRING_SUBSTEPS
    from dexsuite.environments.single.contactbench.pick_place import _ClosedRing

    assert UnlockAndOpenDoor.SUBSTEPS == KEYRING_SUBSTEPS and issubclass(UnlockAndOpenDoor, _ClosedRing)
    assert all(c.SUBSTEPS == 1 and not issubclass(c, _ClosedRing) for c in TASKS if c is not UnlockAndOpenDoor)


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for cls in TASKS:
        assert f"cb_{cls.TASK}" in ENV_REG


@pytest.mark.parametrize("cls, count, first", [
    (TurnDoorHandle, 2 * 3 * 5, "cb_turn_door_handle-handle1-s5-u40"),     # handles x springs x unlock angles
    (TurnDoorknob, 6 * 3 * 5, "cb_turn_doorknob-knob1d50-s5-u40"),         # knobs x springs x unlock angles
    (TurnKey, 4, "cb_turn_key-u90"),                                       # rotations to unlock
    (InsertKey, 1, "cb_insert_key"),                                       # no variations
    (UnlockAndOpenDoor, 1, "cb_unlock_and_open_door"),                     # no variations
])
def test_variant_names(cls, count, first):
    names = cls.variant_names()
    assert len(names) == count
    assert names[0] == first
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("cls, variant, canonical", [
    (TurnDoorHandle, "", "cb_turn_door_handle-handle1-s5-u60"),
    (TurnDoorHandle, "s10-handle2", "cb_turn_door_handle-handle2-s10-u60"),
    (TurnDoorHandle, "u72-s7p5", "cb_turn_door_handle-handle1-s7p5-u72"),
    (TurnDoorknob, "", "cb_turn_doorknob-knob1d55-s5-u60"),
    (TurnDoorknob, "u80-knob2d50-s10", "cb_turn_doorknob-knob2d50-s10-u80"),
    (TurnKey, "", "cb_turn_key-u90"),
    (TurnKey, "u360", "cb_turn_key-u360"),
    (InsertKey, "", "cb_insert_key"),
    (UnlockAndOpenDoor, "", "cb_unlock_and_open_door"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (TurnDoorHandle, "s12"), (TurnDoorHandle, "handle3"), (TurnDoorHandle, "s5-s10"), (TurnDoorHandle, "knob1d55"),
    (TurnDoorknob, "knob3d55"), (TurnDoorknob, "knob1d45"), (TurnDoorknob, "handle1"),
    (TurnKey, "u45"), (TurnKey, "u90-u180"), (TurnKey, "s5"),
    (InsertKey, "u90"),
    (UnlockAndOpenDoor, "u90"), (UnlockAndOpenDoor, "knob1d55"), (UnlockAndOpenDoor, "key1"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("name", ["cb_turn_door_handle-s12", "cb_turn_doorknob-knob1d45", "cb_turn_key-u45",
                                  "cb_insert_key-u90", "cb_unlock_and_open_door-s10"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make(name, robot=None, cameras=None, sim=None)


def test_every_variant_has_a_door():
    have = set(cb.door_configurations())
    for name in TurnDoorHandle.variant_names() + TurnDoorknob.variant_names():
        grip, s, u = name.split("-")[1:]
        assert f"{s}-{u}-{grip}-u90" in have
    for name in TurnKey.variant_names() + InsertKey.variant_names() + UnlockAndOpenDoor.variant_names():
        lock = name.split("-")[1] if "-" in name else "u90"
        assert f"s5-u60-knob1d55-{lock}" in have


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(task, arm=None):
    """The task's env, built once (per ``arm``: the arm controller's settings an expert changes, as ``make_env``
    takes them); the env built before it is closed first (one scene at a time)."""
    key = task if arm is None else (task, repr(arm))
    if key not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._common import make_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[key] = make_env(task, arm=arm)
    return _ENVS[key]


@pytest.fixture(scope="module", autouse=True)
def _close_envs():
    yield
    for e in _ENVS.values():
        e.close()
    _ENVS.clear()


@pytest.fixture
def handle_env():
    return _env("cb_turn_door_handle")


@pytest.fixture
def knob_env():
    return _env("cb_turn_doorknob")


@pytest.fixture
def key_env():
    return _env("cb_turn_key")


@pytest.fixture
def insert_env():
    return _env("cb_insert_key")


@pytest.fixture
def unlock_env():
    return _env("cb_unlock_and_open_door")


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


def _step_idle(env, n=2, gap=0.04):
    """``n`` control steps with the arm held where it is and the fingers at ``gap`` (0: closed)."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q = pilot.grasp_now(), pilot.origin_q
    info = {}
    for _ in range(n):
        _, _, _, _, info = env.step(pilot.action(p, q, gap))
    return info


def _past_lock_probe(env, gap=0.04):
    """Idle until the start's lock probe has been read (0.55 s)."""
    return _step_idle(env, int(0.6 / env.control_dt) + 1, gap)


def _hinge_torque(env, tau, steps):
    """Open the leaf with ``tau`` N.m at the hinge for ``steps`` control steps (the arm idle); the leaf's peak angle."""
    import torch

    hinge = env.door.entity.get_joint(env.door_v.joints["hinge"])
    dof = hinge.dofs_idx_local[0]
    peak = 0.0
    for _ in range(steps):
        env.door.entity.control_dofs_force(torch.tensor([-tau]), [dof])
        _step_idle(env, 1)
        peak = max(peak, float(env.door_angle()[0]))
    return peak


def _expert(env, module, task):
    import importlib

    from scripts.contactbench.experts._common import Episode

    X = importlib.import_module(f"scripts.contactbench.experts.{module}")
    r = Episode(task, seed=0).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
    return r


# ── turn the door handle ──
@pytest.mark.slow
def test_handle_start_state(handle_env):
    env = handle_env
    env.reset(seed=3)
    info = _past_lock_probe(env)
    c = info["criteria"]
    assert bool(c["locked_at_start"][0]) and not bool(c["door_opened_5deg"][0])
    assert float(env.door_angle()[0]) < 0.1 * DEG and float(env.knob_turn()[0]) < 0.1 * DEG
    assert info["task_name"] == "cb_turn_door_handle-handle1-s5-u60"


@pytest.mark.slow
def test_latched_leaf_does_not_open(handle_env):
    """With the lever at rest the latch holds the leaf: the lock probe's 1.5 N.m moves it < 1 deg."""
    env = handle_env
    env.reset(seed=0)
    assert _hinge_torque(env, 1.5, 10) < 1.0 * DEG


@pytest.mark.slow
def test_opened_while_latched_fails(handle_env):
    """Forcing the leaf open with the latch still in the strike (state set directly) is not a success."""
    env = handle_env
    env.reset(seed=0)
    _past_lock_probe(env)
    env.set_joint_q(env.door, "hinge", -8 * DEG)
    info = _step_idle(env, 1)
    c = info["criteria"]
    assert not bool(c["unlocked_by_handle_then_opened"][0])
    assert not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_unlocked_then_opened_passes(handle_env):
    """The lever past the jamb-clear angle, then the leaf open 8 deg (state set directly): every check passes."""
    env = handle_env
    env.reset(seed=0)
    _past_lock_probe(env)
    th = 0.5 * (env.kp["jamb_clear_deg"] + env.kp["stop_deg"]) * DEG
    env.set_joint_q(env.door, "knob", -th)
    env.set_joint_q(env.door, "latch", env.kp["pitch_radius_mm"] * 1e-3 * th)
    env.set_joint_q(env.door, "hinge", -10 * DEG)
    info = _step_idle(env, 1)
    assert all(bool(v[0]) for v in info["criteria"].values()), info["criteria"]


@pytest.mark.slow
def test_handle_expert_succeeds(handle_env):
    _expert(handle_env, "turn_door_handle", "cb_turn_door_handle")


# ── turn the doorknob ──
@pytest.mark.slow
def test_knob_start_state(knob_env):
    env = knob_env
    env.reset(seed=1)
    c = _past_lock_probe(env)["criteria"]
    assert bool(c["locked_at_start"][0]) and not bool(c["door_opened_5deg"][0])
    assert float(env.knob_turn()[0]) < 0.1 * DEG
    assert float(env.deadbolt_retraction()[0]) > env.lp["jamb_clear_mm"] * 1e-3    # the lock is parked open


@pytest.mark.slow
def test_knob_opened_while_latched_fails(knob_env):
    env = knob_env
    env.reset(seed=0)
    _past_lock_probe(env)
    env.set_joint_q(env.door, "hinge", -8 * DEG)
    c = _step_idle(env, 1)["criteria"]
    assert not bool(c["unlocked_by_knob_then_opened"][0])


@pytest.mark.slow
def test_knob_unlocked_then_opened_passes(knob_env):
    """The knob past the jamb-clear angle, then the leaf open 10 deg (state set directly): every check passes."""
    env = knob_env
    env.reset(seed=0)
    _past_lock_probe(env)
    th = 0.5 * (env.kp["jamb_clear_deg"] + env.kp["stop_deg"]) * DEG
    env.set_joint_q(env.door, "knob", -th)
    env.set_joint_q(env.door, "latch", env.kp["pitch_radius_mm"] * 1e-3 * th)
    env.set_joint_q(env.door, "hinge", -10 * DEG)
    info = _step_idle(env, 1)
    assert all(bool(v[0]) for v in info["criteria"].values()), info["criteria"]


@pytest.mark.slow
def test_knob_expert_succeeds(knob_env):
    _expert(knob_env, "turn_doorknob", "cb_turn_doorknob")


# ── turn the key ──
@pytest.mark.slow
def test_key_start_state(key_env):
    """Key 1 sits in its seat, free, and the deadbolt holds the leaf against the lock probe."""
    env = key_env
    env.reset(seed=2)
    c = _past_lock_probe(env)["criteria"]
    assert bool(c["start_locked_key_inserted"][0])
    assert not bool(c["key_fully_turned"][0]) and not bool(c["released_and_clear"][0])
    assert not bool(c["door_can_be_opened"][0])
    assert float(env.robot_contact(env.key)[0]) == 0.0
    assert float(env.knob_turn()[0]) > env.kp["jamb_clear_deg"] * DEG          # the latch is parked open


@pytest.mark.slow
def test_thrown_deadbolt_holds_and_drawn_deadbolt_frees_the_leaf(key_env):
    """The leaf under 1.5 N.m: held by the thrown deadbolt; with the deadbolt drawn past the jamb (state set
    directly), it opens past 5 deg, and ``key_fully_turned`` passes; forcing it open thrown does not."""
    env = key_env
    env.reset(seed=0)
    _past_lock_probe(env)
    assert _hinge_torque(env, 1.5, 10) < 1.0 * DEG
    assert not bool(env.deadbolt_clear()[0])
    env.set_joint_q(env.door, "plug", -env.lp["stop_rad"])
    env.set_joint_q(env.door, "deadbolt", env.lp["travel_per_rad_mm"] * 1e-3 * env.lp["stop_rad"])
    c = _step_idle(env, 1)["criteria"]
    assert bool(c["key_fully_turned"][0])
    assert _hinge_torque(env, 1.5, 24) > 5.0 * DEG


@pytest.mark.slow
def test_key_forced_open_is_not_a_success(key_env):
    env = key_env
    env.reset(seed=0)
    _past_lock_probe(env)
    env.set_joint_q(env.door, "hinge", -8 * DEG)
    info = _step_idle(env, 1)
    assert not bool(info["criteria"]["key_fully_turned"][0]) and not bool(info["criteria"]["door_can_be_opened"][0])
    assert not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_turn_key_expert_succeeds(key_env):
    _expert(key_env, "turn_key", "cb_turn_key")


# ── insert the key ──
@pytest.mark.slow
def test_insert_start_state(insert_env):
    """Key 1 starts pinched between the pads above the door, out of the lock."""
    env = insert_env
    env.reset(seed=0)
    c = _step_idle(env, 4, gap=0.0)["criteria"]
    assert not bool(c["key_inserted"][0]) and not bool(c["released_and_clear"][0])
    from scripts.contactbench.experts._common import Pilot

    assert min(Pilot(env).pad_forces()) > 2.0                                # pinched, not welded
    assert float(env.key_out()[0]) > 0.2
    gp = Pilot(env).grasp_now()
    assert float(((env.key_pose()[0][0].numpy() - gp) ** 2).sum()) ** 0.5 < 0.05


@pytest.mark.slow
def test_key_inserted_check(insert_env):
    """``key_inserted`` from the key's pose (set directly): seated passes; 1.5 mm proud, 3 mm off the axis or tilted
    10 deg fails."""
    import torch

    from dexsuite.environments.single.contactbench.doors import _quat_mul

    env = insert_env
    env.reset(seed=0)
    _step_idle(env, 1, gap=0.04)
    sp, sq = env.seat_pose()
    _, up = env.plug_axis()
    side = torch.linalg.cross(up, torch.tensor([[1.0, 0.0, 0.0]]))
    side = side / side.norm(dim=-1, keepdim=True)
    tilt = torch.tensor([[math.cos(5 * DEG), *(math.sin(5 * DEG) * side[0]).tolist()]])

    def inserted(p, q):
        env._set_key_pose(p, q)
        return bool(env.key_inserted()[0])

    assert inserted(sp, sq)
    assert not inserted(sp + 0.0015 * up, sq)
    assert not inserted(sp + 0.003 * side, sq)
    assert not inserted(sp, _quat_mul(tilt, sq))


@pytest.mark.slow
def test_insert_key_expert_succeeds(insert_env):
    _expert(insert_env, "insert_key", "cb_insert_key")


# ── unlock and open the door ──
@pytest.mark.slow
def test_unlock_start_state(unlock_env):
    """The keychain rests on its hook, every key on the ring and hanging still (the settle leaves the parts swinging
    at up to 0.016 m/s over seeds 0-9); both bolts hold the leaf against the lock probe; key 1 is out of the lock."""
    env = unlock_env
    env.reset(seed=1)
    assert bool(env.ring_on_hook()[0]) and bool(env.keys_on_ring()[0])
    for part in env.keychain.values():
        assert float(part.entity.get_vel().norm()) < 0.02                      # m/s: at rest on the hook
        assert float(part.entity.get_pos()[2]) > 0.08                          # hanging, not on the table
    c = _past_lock_probe(env)["criteria"]
    assert bool(c["locked_at_start"][0])
    assert not any(bool(c[k][0]) for k in ("keys_off_board", "unlocked_by_key_1", "door_opened_5deg"))
    assert float(env.deadbolt_retraction()[0]) < 0.001 and float(env.knob_turn()[0]) < 1.0 * DEG
    assert float(env.key_out()[0]) > 0.05
    assert all(float(env.robot_contact(p)[0]) == 0.0 for p in [env.ring, *env.keychain.values()])


@pytest.mark.slow
def test_unlock_threaded_start_is_clear(unlock_env):
    """The threaded start (before the settle) is free of overlaps in the kit's collision hulls: the keys THREAD_GAP
    apart, the band clear of every key's hole, the ring and the keys clear of the board; and every key is on the
    ring, the ring on its hook."""
    import numpy as np

    from dexsuite.environments.single.contactbench import doors as D
    from scripts.contactbench.experts._common import quat_to_mat

    env = unlock_env
    env.reset(seed=0)
    hulls = {"ring": D._Hulls(env.ring.entity), "board": D._Hulls(env.board.entity), **env._hulls}
    parts = {"ring": env.ring, "board": env.board, **env.keychain}
    bp, bR = np1(env.board.entity.get_pos()), quat_to_mat(np1(env.board.entity.get_quat()))
    rng = np.random.default_rng(7)
    for _ in range(4):
        order = [str(t) for t in rng.permutation(list(env.keychain))]
        sides = [float(s) for s in rng.choice((-1.0, 1.0), size=4)]
        env._thread(bp, bR, float(rng.choice(D.HOOK_YS)), rng.uniform(*D.RING_X_BAND), rng.uniform(-3.1, 3.1),
                    order, sides)
        pose = {k: (np1(p.entity.get_pos()), quat_to_mat(np1(p.entity.get_quat()))) for k, p in parts.items()}
        for i, a in enumerate(parts):
            for b in list(parts)[i + 1:]:
                margin = D.THREAD_GAP - 1e-4 if "ring" not in (a, b) else 2e-5   # the band fills each hole's width
                assert D._apart(hulls[a], *pose[a], hulls[b], *pose[b], margin), (a, b, order, sides)
        assert bool(env.ring_on_hook()[0]) and bool(env.keys_on_ring()[0])


@pytest.mark.slow
def test_unlock_checks(unlock_env):
    """The checks from states set directly: the keychain off the board; the deadbolt drawn with key 1 seated (and
    not without it); the leaf forced open while latched fails ``unlocked_then_opened``."""
    import numpy as np

    from scripts.contactbench.experts._common import quat_to_mat

    env = unlock_env
    env.reset(seed=0)
    _past_lock_probe(env)
    bp, bR = np1(env.board.entity.get_pos()), quat_to_mat(np1(env.board.entity.get_quat()))
    away = bp + np.array([0.0, 0.0, 0.25])                    # the same keychain, threaded 0.25 m above the board
    order, sides = list(env.keychain), [1.0, -1.0, 1.0, -1.0]
    env._thread(away, bR, 0.0, 0.014, 0.3, order, sides)
    env.keychain_rebase()                                     # set directly: the keys' sides are this threading's
    c = _step_idle(env, 1)["criteria"]
    assert bool(c["keys_off_board"][0]) and not bool(c["unlocked_by_key_1"][0])
    env.set_joint_q(env.door, "plug", -env.lp["stop_rad"])
    env.set_joint_q(env.door, "deadbolt", env.lp["travel_per_rad_mm"] * 1e-3 * env.lp["stop_rad"])
    c = _step_idle(env, 1)["criteria"]
    assert not bool(c["unlocked_by_key_1"][0])                # key 1 is not in the lock
    sp, sq = env.seat_pose()
    env._set_key_pose(sp, sq)
    env.keychain_rebase()                                     # key 1 put in the lock directly, off the ring
    c = _step_idle(env, 1)["criteria"]
    assert bool(c["unlocked_by_key_1"][0])
    env.set_joint_q(env.door, "hinge", -8 * DEG)              # the latch still thrown
    info = _step_idle(env, 1)
    assert not bool(info["criteria"]["unlocked_then_opened"][0]) and not bool(np1(info["success"])[0])


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="the expert does not get key 1 held: on seed 0 its front half ends with key 1 "
                   "not held after four recoveries (docs/contactbench_tasks/doors.md, C03)")
def test_unlock_expert_succeeds():
    from scripts.contactbench.experts.unlock_and_open_door import ARM

    _expert(_env("cb_unlock_and_open_door", arm=ARM), "unlock_and_open_door", "cb_unlock_and_open_door")
