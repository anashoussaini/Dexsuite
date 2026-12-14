"""ContactBench thread tasks: names, the thread start's capture model, success checks, and the scripted experts.

``cb_put_bottle_cap_onto_bottle`` (website 19, paper 19), ``cb_install_light_bulb`` (32 / 31),
``cb_thread_nut_onto_screw`` (21 / 20) and ``cb_turn_dial_to_target_position`` (31 / 30).  Reference values: the
capture model (threads.py): the free part switches onto the installed joint when it is coaxial (within the pair's
radial clearance, 0.31 mm, and 0.75 deg), turned the engaging way (0.05 rad/s), its height within 0.30 mm of the
helix at its yaw, and sits on the thread start; the switch moves it less than 0.5 mm and 1 deg, and it comes off
again turned back 5 deg past the capture.  ContactBench's checks (force_bench appendix tasks
``put_bottle_cap_onto_bottle``, ``install_light_bulb``, ``screw_nut_onto_screw``, ``turn_dial_to_target``): a 10 mN.m
holding probe moves a tightened part less than 1 deg; the kit's dials: the push-down dial's gate holds the unpressed
knob within 0.95 deg, the standard dial's brake slips at 1.04 N.m, the snap dial's detents every 60 deg.  Bulb 3 at
80 mm (79.03 mm across; the UMI opens 79.4 mm) is pinched with the hand tilted 15 deg; no pinch of the UMI fits it at
90 mm, so that variant starts on the socket's thread and its expert screws it in by contact (the open fingertips pressed
on the bulb's top while the wrist turns), its checks having turned_by_contact in place of the grasp's two.

Run: ``python -m pytest tests/contactbench/test_tasks_threads.py`` (CPU backend; building a scene is marked slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench.threads import (  # noqa: E402
    MIN_TURNS_FRAC, NUT_FULL_RISE, PRELOAD_MIN, RELEASE_HYST, STATIONARY, InstallLightBulb, PutBottleCapOntoBottle,
    ThreadNutOntoScrew, TurnDialToTargetPosition, mat_q, qmat)

DEG = math.pi / 180
TASKS = [PutBottleCapOntoBottle, InstallLightBulb, ThreadNutOntoScrew, TurnDialToTargetPosition]
DIAL = "cb_turn_dial_to_target_position"


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for cls in TASKS:
        assert f"cb_{cls.TASK}" in ENV_REG


@pytest.mark.parametrize("cls, count, first", [
    (PutBottleCapOntoBottle, 3 * 5, "cb_put_bottle_cap_onto_bottle-bottle1-t2"),     # bottles x turns
    (InstallLightBulb, (3 + 3 + 3) * 5, "cb_install_light_bulb-bulb1-d55-t2"),       # bulb diameters x turns
    (ThreadNutOntoScrew, 1, "cb_thread_nut_onto_screw"),                              # no variations
    (TurnDialToTargetPosition, (4 + 4 + 3) * 2, f"{DIAL}-push-flat-to45"),            # dial targets x knobs
])
def test_variant_names(cls, count, first):
    names = cls.variant_names()
    assert len(names) == count
    assert names[0] == first
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("cls, variant, canonical", [
    (PutBottleCapOntoBottle, "", "cb_put_bottle_cap_onto_bottle-bottle1-t2"),
    (PutBottleCapOntoBottle, "t3p5-bottle2", "cb_put_bottle_cap_onto_bottle-bottle2-t3p5"),
    (InstallLightBulb, "", "cb_install_light_bulb-bulb1-d55-t2"),
    (InstallLightBulb, "bulb2", "cb_install_light_bulb-bulb2-d50-t2"),       # each bulb's default diameter
    (InstallLightBulb, "d45", "cb_install_light_bulb-bulb2-d45-t2"),         # the diameter picks its bulb
    (InstallLightBulb, "d70-t4", "cb_install_light_bulb-bulb3-d70-t4"),
    (InstallLightBulb, "t3-d80", "cb_install_light_bulb-bulb3-d80-t3"),
    (InstallLightBulb, "d90", "cb_install_light_bulb-bulb3-d90-t2"),
    (ThreadNutOntoScrew, "", "cb_thread_nut_onto_screw"),
    (TurnDialToTargetPosition, "", f"{DIAL}-push-flat-to90"),
    (TurnDialToTargetPosition, "snap", f"{DIAL}-snap-flat-to120"),           # each dial's default target
    (TurnDialToTargetPosition, "to60", f"{DIAL}-snap-flat-to60"),            # the target picks its dial
    (TurnDialToTargetPosition, "round-to180", f"{DIAL}-push-round-to180"),
    (TurnDialToTargetPosition, "standard", f"{DIAL}-standard-flat-to90"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (PutBottleCapOntoBottle, "t5"), (PutBottleCapOntoBottle, "bottle4"), (PutBottleCapOntoBottle, "t2-t3"),
    (PutBottleCapOntoBottle, "d55"),
    (InstallLightBulb, "d75"), (InstallLightBulb, "bulb4"), (InstallLightBulb, "bottle1"),
    (ThreadNutOntoScrew, "t2"), (ThreadNutOntoScrew, "bulb1"),
    (TurnDialToTargetPosition, "to30"), (TurnDialToTargetPosition, "flat-round"), (TurnDialToTargetPosition, "t2"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("cls, variant", [
    (InstallLightBulb, "bulb1-d45"), (InstallLightBulb, "bulb2-d60"),     # not one of the bulb's diameters
    (InstallLightBulb, "bulb3-d55"), (InstallLightBulb, "bulb1-d90"),
    (TurnDialToTargetPosition, "snap-to90"), (TurnDialToTargetPosition, "push-to60"),
    (TurnDialToTargetPosition, "standard-to120"),
])
def test_unbuildable_combinations_rejected(cls, variant):
    assert not cls.valid_combination(cls.resolve_variant(variant))
    assert f"cb_{cls.TASK}-{variant}" not in cls.variant_names()
    with pytest.raises(ValueError, match="the kit has no variant"):     # the env's first check, before any scene
        cls(robot=None, cameras=None, sim=None, variant=variant)


@pytest.mark.parametrize("name", ["cb_put_bottle_cap_onto_bottle-t5", "cb_install_light_bulb-d75",
                                  "cb_thread_nut_onto_screw-t2", f"{DIAL}-to30"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make(name, robot=None, cameras=None, sim=None)


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(task, arm=None):
    """The task's env, built once; the env built before it is closed first (one scene at a time)."""
    if task not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._common import make_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[task] = make_env(task, arm=arm)
    return _ENVS[task]


@pytest.fixture(scope="module", autouse=True)
def _close_envs():
    yield
    for e in _ENVS.values():
        e.close()
    _ENVS.clear()


@pytest.fixture
def cap_env():
    return _env("cb_put_bottle_cap_onto_bottle")


@pytest.fixture
def bulb_env():
    return _env("cb_install_light_bulb")


@pytest.fixture
def nut_env():
    return _env("cb_thread_nut_onto_screw")


@pytest.fixture
def dial_env():
    from scripts.contactbench.experts.turn_dial_to_target_position import ARM

    return _env(DIAL, arm=ARM)


@pytest.fixture
def standard_dial_env():
    return _env(f"{DIAL}-standard-flat-to90")


@pytest.fixture
def snap_dial_env():
    return _env(f"{DIAL}-snap-flat-to120")


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


def _crit(env, key) -> bool:
    return bool(np1(env._criteria()[key])[0])


def _hold(env, n):
    """``n`` control steps with the held part squeezed where it is (the thread expert's step, no turn)."""
    from scripts.contactbench.experts._common import Pilot
    from scripts.contactbench.experts._threads import Screwing

    s = Screwing(env, Pilot(env), lambda h: False)
    info = {}
    for _ in range(n):
        g = s.step()
        _, _, _, _, info = env.step(next(g))
        for _ in g:
            pass
    return info


def _away(env, seconds, rise=0.06, each=None):
    """Open the pads 6 mm a side, rise ``rise`` over 1.2 s and keep still: ``seconds`` in all; ``each()`` before every
    control step.  Returns the last step's info."""
    from scripts.contactbench.experts._common import Pilot, smooth

    pilot = Pilot(env)
    p, q, g = pilot.grasp_now(), pilot.origin_q, pilot.gap_now() + 0.012
    n_rise, info = int(1.2 / env.control_dt), {}
    for k in range(int(seconds / env.control_dt)):
        if each is not None:
            each()
        target = p + np.array([0.0, 0.0, rise * smooth(min(1.0, (k + 1) / n_rise))])
        _, _, _, _, info = env.step(pilot.action(target, q, g))
    return info


def _expert(env, module, task):
    """The expert's episode (seed 0): it succeeds with every check passed and the peak wrist force (10 ms average)
    under 40 N.  Returns the verdict and, for the thread tasks, the most captures and the largest capture jump seen
    during the episode (the env resets itself on the step that succeeds)."""
    import importlib

    from scripts.contactbench.experts._common import Episode

    X = importlib.import_module(f"scripts.contactbench.experts.{module}")
    seen = {"captures": 0, "jump_mm": 0.0, "jump_deg": 0.0}

    def watch(env, obs, info, k):
        S = getattr(env, "start", None)
        if S is not None and hasattr(S, "captures"):
            for key in seen:
                seen[key] = max(seen[key], float(np.max(getattr(S, key))))

    r = Episode(task, seed=0).run(X.policy, env=env, on_step=watch)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
    return r, seen


# ── the thread start's capture model (the cap's scene; no physics step) ──
def _place(S, dz=0.0, shift=0.0, tilt=0.0, omega=-0.3):
    """The free part on the installed joint's pose 1 mm above the disengage height, ``dz`` higher than the helix at
    its yaw, ``shift`` off the axis (world x), ``tilt`` about world x, turning at ``omega`` (rad/s, negative: the
    engaging way); read and returned with the capture conditions."""
    idx = np.arange(S.B)
    q0 = (S.z_dis + 1.0e-3) / S.L
    p, quat = S.installed_pose(np.full(S.B, S.L * q0 + dz), np.full(S.B, q0))
    p = p + np.array([shift, 0.0, 0.0])
    if tilt:
        c, s = math.cos(tilt), math.sin(tilt)
        quat = mat_q(np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]) @ qmat(quat))
    S.set_pose(S.free.entity, p, quat, idx)
    v = np.zeros((S.B, 6))
    v[:, 3:] = omega * S.axis_d
    S.free.entity.set_dofs_velocity(S._t(v), list(range(6)), envs_idx=S._ei(idx))
    S.read()
    return S.capture_conditions()


@pytest.mark.slow
def test_capture_conditions(cap_env, monkeypatch):
    """The switch's decision from the measured pose, speed and support: aligned it captures; misaligned in any one
    way, off the axis and the helix by more than the jump bound together, or not sitting on the thread start, it does
    not."""
    env = cap_env
    env.reset(seed=0)
    S = env.start
    sit = [S.weight]
    monkeypatch.setattr(S, "sit_force", lambda: np.full(S.B, sit[0]))
    for dz in (0.1e-3, -0.25e-3, -0.4e-3):                            # the helix just below it; 0.25, 0.4 mm above
        ok = _place(S, dz=dz)
        assert ok["coaxial"].all() and ok["turning"].all() and ok["helix"].all() and ok["all"].all(), dz
    for kw, cond in ((dict(shift=S.r_tol + 0.2e-3), "coaxial"),       # off the axis
                     (dict(tilt=1.0 * DEG), "coaxial"),                # tilted
                     (dict(omega=0.0), "turning"),                     # not turning
                     (dict(omega=0.3), "turning")):                    # turned the loosening way
        c = _place(S, dz=0.1e-3, **kw)
        assert not c[cond].any() and not c["all"].any(), kw
    for dz in (0.5e-3, -0.5e-3):                                      # the helix 0.5 mm below it; 0.5 mm above it
        c = _place(S, dz=dz)
        assert not c["helix"].any() and not c["all"].any(), dz
    c = _place(S, dz=-0.44e-3, shift=0.25e-3)                         # each within its bound, together a 0.51 mm jump
    assert c["coaxial"].all() and not c["helix"].any() and not c["all"].any()
    sit[0] = 0.2 * S.weight                                           # hanging in the pinch
    assert not _place(S, dz=0.1e-3)["all"].any()


@pytest.mark.slow
def test_capture_window_edge(cap_env, monkeypatch):
    """The window's open edge: with the helix 0.45 mm above the part (less 1 um for the float32 pose) the switch
    fires, 0.55 mm above it it does not (on the hull pieces a part runs up to 0.46 mm below the CAD helix)."""
    env = cap_env
    env.reset(seed=0)
    S = env.start
    monkeypatch.setattr(S, "sit_force", lambda: np.full(S.B, S.weight))
    c = _place(S, dz=-0.449e-3)
    assert c["all"].all() and np.allclose(c["e"], -0.45e-3, atol=2e-6), c["e"]
    c = _place(S, dz=-0.55e-3)
    assert not c["helix"].any() and not c["all"].any(), c["e"]


@pytest.mark.slow
def test_capture_switch_and_release(cap_env):
    env = cap_env
    env.reset(seed=0)
    S, idx = env.start, np.arange(env._B)
    c = _place(S, dz=0.1e-3)
    p0 = S.st["free_pos"].copy()
    S.engage(c["coaxial"] & c["turning"] & c["helix"], c["q_star"])
    S.read()
    assert S.engaged.all() and (S.captures == 1).all()
    assert (S.jump_mm < 0.5).all() and (S.jump_deg < 1.0).all(), (S.jump_mm, S.jump_deg)
    assert (np.linalg.norm(S.st["part_pos"] - p0, axis=-1) < 0.5e-3).all()
    # turned back less than the hysteresis it stays on the thread; past it, it comes off
    S.set_q(S.q_capture + 3.0 * DEG, idx)
    S.post_step()
    assert S.engaged.all()
    S.set_q(S.q_capture + RELEASE_HYST + 1.0 * DEG, idx)
    S.post_step()
    assert not S.engaged.any() and (S.releases == 1).all()


# ── put the bottle cap onto the bottle ──
@pytest.mark.slow
def test_cap_start_state(cap_env):
    env = cap_env
    env.reset(seed=0)
    S = env.start
    info = _hold(env, int(0.6 / env.control_dt))
    assert not S.engaged.any()
    assert float(S.st["lift"][0]) > S.z_dis                       # above the thread start
    assert np1(env.pad_forces()[0]).min() > 1.0                 # pinched
    c = {k: bool(v[0]) for k, v in info["criteria"].items()}
    assert c.pop("held_in_hand_at_start"), info["criteria"]
    assert not any(c.values()), c


@pytest.mark.slow
def test_threaded_check(cap_env):
    env = cap_env
    env.reset(seed=0)
    S, idx = env.start, np.arange(env._B)
    c = _place(S, dz=0.1e-3)
    S.engage(c["coaxial"] & c["turning"] & c["helix"], c["q_star"])
    revs = float(env.pair_v.thread["label_revs"])
    for turns, want in ((MIN_TURNS_FRAC * revs + 0.05, True), (MIN_TURNS_FRAC * revs - 0.2, False)):
        S.set_q(S.q_capture - 2 * math.pi * turns, idx)
        S.read()
        assert _crit(env, "cap_threaded_on") == want, turns


@pytest.mark.slow
def test_tightened_cap_holds_the_probe_and_a_loose_one_fails(cap_env):
    import torch

    env = cap_env
    for q_start, tau, want in ((0.3, -0.05, True), (2.0 * math.pi, 0.0, False)):
        env.reset(seed=0)
        S, idx = env.start, np.arange(env._B)
        c = _place(S, dz=0.1e-3)
        S.engage(c["coaxial"] & c["turning"] & c["helix"], c["q_star"])
        _hold(env, 2)                                      # the pads touch it (the release is measured from there)
        S.set_q(np.full(env._B, q_start), idx)             # q_start rad above the seat
        jq, n = S.jq, [0]

        def torque():
            n[0] += 1
            if n[0] <= int(1.0 / env.control_dt):          # the tightening torque for 1 s, then none
                S.pair.entity.control_dofs_force(torch.tensor([tau]), [jq])
            elif n[0] == int(1.0 / env.control_dt) + 1:
                S.pair.entity.control_dofs_force(torch.tensor([0.0]), [jq])

        _away(env, 6.0, each=torque)
        assert bool(env.seated()[0] and env.preload()[0] >= PRELOAD_MIN) == want
        assert _crit(env, "seated_and_tightened") == want
        assert _crit(env, "stationary_under_small_torque") == want
        assert _crit(env, "released_and_clear")


@pytest.mark.slow
def test_cap_expert_succeeds(cap_env):
    _, seen = _expert(cap_env, "put_bottle_cap_onto_bottle", "cb_put_bottle_cap_onto_bottle")
    assert seen["captures"] >= 1 and seen["jump_mm"] < 0.5 and seen["jump_deg"] < 1.0, seen


# ── install the light bulb ──
@pytest.mark.slow
def test_bulb_start_state(bulb_env):
    env = bulb_env
    env.reset(seed=0)
    S = env.start
    info = _hold(env, int(0.6 / env.control_dt))
    assert not S.engaged.any()
    assert np1(env.pad_forces()[0]).min() > 1.0
    assert bool(info["criteria"]["held_in_hand_at_start"][0])
    assert not bool(info["criteria"]["bulb_threaded_in"][0])


@pytest.mark.slow
def test_bulb_expert_succeeds(bulb_env):
    _, seen = _expert(bulb_env, "install_light_bulb", "cb_install_light_bulb")
    assert seen["captures"] >= 1 and seen["jump_mm"] < 0.5 and seen["jump_deg"] < 1.0, seen


B3_80, B3_90 = "cb_install_light_bulb-bulb3-d80-t2", "cb_install_light_bulb-bulb3-d90-t2"


@pytest.mark.slow
def test_bulb3_80mm_starts_pinched_tilted():
    """Bulb 3 at 80 mm starts pinched with the hand tilted 15 deg (threads.BULB_LEAN): both pads hold it."""
    from dexsuite.environments.single.contactbench.threads import to_np

    env = _env(B3_80)
    env.reset(seed=0)
    info = _hold(env, int(0.6 / env.control_dt))
    assert np1(env.pad_forces()[0]).min() > 1.0
    assert bool(info["criteria"]["held_in_hand_at_start"][0])
    assert not env.start.engaged.any()
    R = qmat(to_np(env.robot.arm_ctrl._link.get_quat()).reshape(-1, 4)[0])
    tilt = math.acos(-float((R @ env._approach_w)[2]))
    assert abs(tilt - 15.0 * DEG) < 1.0 * DEG, tilt / DEG


@pytest.mark.slow
def test_bulb3_80mm_expert_succeeds():
    _, seen = _expert(_env(B3_80), "install_light_bulb", B3_80)
    assert seen["captures"] >= 1 and seen["jump_mm"] < 0.5 and seen["jump_deg"] < 1.0, seen


def _b3_90():
    """Bulb 3 at 90 mm with its expert's arm settings (install_light_bulb.NO_PINCH_ARM); the tests below share the
    scene."""
    from scripts.contactbench.experts.install_light_bulb import NO_PINCH_ARM

    return _env(B3_90, arm=NO_PINCH_ARM)


@pytest.mark.slow
def test_bulb3_90mm_starts_on_its_thread():
    """No pinch of the UMI fits bulb 3 at 90 mm (threads.BULB_NO_PINCH): it starts on the socket's thread, upright,
    the open hand above it touching nothing.  The start is its capture (bulb_threaded_in counts one), and its checks
    have turned_by_contact in place of held_in_hand_at_start and real_finger_grasp; it sits still."""
    from scripts.contactbench.experts._common import Pilot

    env = _b3_90()
    env.reset(seed=0)
    pilot = Pilot(env)
    p, q, g = pilot.grasp_now(), pilot.origin_q, pilot.gap_now()
    for _ in range(int(0.6 / env.control_dt)):
        _, _, _, _, info = env.step(pilot.action(p, q, g))
    assert env.start.engaged.all()
    assert int(env.start.captures[0]) == 1
    assert float(np.asarray(env.start.st["tilt"]).reshape(-1)[0]) < 1.0 * DEG
    assert float(np1(env.pad_forces()[1])[0]) < 0.05
    c = info["criteria"]
    assert "held_in_hand_at_start" not in c and "real_finger_grasp" not in c, sorted(c)
    assert not bool(c["turned_by_contact"][0]) and not bool(c["bulb_threaded_in"][0])
    assert float(env._free_turn[0]) < 0.01 * DEG and float(env._push_turn[0]) == 0.0


@pytest.mark.slow
def test_bulb3_90mm_expert_succeeds():
    """The expert (install_light_bulb.NoPinch) presses the open fingertips on the bulb's top and turns the wrist, in
    strokes: every check passes, turned_by_contact included, under 40 N."""
    r, _ = _expert(_b3_90(), "install_light_bulb", B3_90)
    assert r["criteria"]["turned_by_contact"], r


@pytest.mark.slow
def test_bulb3_90mm_turned_without_contact_fails():
    """turned_by_contact is not passed by a bulb turned with nothing touching it: a tightening torque on the installed
    hinge (a test hook, at most 2 rad/s), the open hand held 30 mm above, screws the bulb on past what
    bulb_threaded_in asks for; that check passes and turned_by_contact fails."""
    import torch

    from scripts.contactbench.experts._common import Pilot

    env = _b3_90()
    env.reset(seed=0)
    pilot, S = Pilot(env), env.start

    class Twist:
        def pre_step(self):
            fast = -float(np.asarray(S.st["pair_qd"]).reshape(-1)[0]) > 2.0 if S.st else False
            env.pair.entity.control_dofs_force(torch.tensor([0.0 if fast else -0.012], dtype=torch.float32), [S.jq])

        def post_step(self):
            pass

    hook = Twist()
    env._hooks.append(hook)
    try:
        p, q, g = pilot.grasp_now() + np.array([0.0, 0.0, 0.03]), pilot.origin_q, pilot.gap_now()
        for _ in range(int(4.0 / env.control_dt)):
            _, _, _, _, info = env.step(pilot.action(p, q, g))
            if bool(info["criteria"]["bulb_threaded_in"][0]):
                break
    finally:
        env._hooks.remove(hook)
    c = info["criteria"]
    assert bool(c["bulb_threaded_in"][0]), {k: bool(v[0]) for k, v in c.items()}
    assert not bool(c["turned_by_contact"][0])
    assert float(env._free_turn[0]) > STATIONARY and float(env._push_turn[0]) == 0.0


# ── thread the nut onto the screw ──
@pytest.mark.slow
def test_nut_start_state(nut_env):
    env = nut_env
    env.reset(seed=0)
    S = env.start
    info = _hold(env, int(0.8 / env.control_dt))
    assert S.engaged.all()                                         # it starts on the bolt's first thread
    assert not env.fully_engaged().any()
    assert bool(info["criteria"]["held_in_hand_at_start"][0])
    assert not bool(info["criteria"]["threads_fully_engaged"][0])


@pytest.mark.slow
def test_nut_full_engagement_check(nut_env):
    env = nut_env
    env.reset(seed=0)
    S, idx = env.start, np.arange(env._B)
    for rise, want in ((NUT_FULL_RISE - 0.2e-3, True), (NUT_FULL_RISE + 0.5e-3, False)):
        S.set_q(np.full(env._B, rise / S.L), idx)
        S.read()
        assert bool(env.fully_engaged()[0]) == want
        assert _crit(env, "threads_fully_engaged") == want


def test_nut_slide_as_built():
    """The nut's runtime pair runs its slide as built: the kit's armature top-up (100 g, for a rigid tool's drive) is
    taken off, the seat limits restored from its conditioning (0.9999, 4 ms) and the slide damped (SLIDE_DAMPING); the
    bottles' and the socket's slides carry none, so their copies are the kit's."""
    import xml.etree.ElementTree as ET

    from dexsuite.environments.single.contactbench.threads import (
        MM, SLIDE_DAMPING, START_BAND, as_built_slide, pair_copies)

    v = cb.installed("toy_assembly_block", None, "bolt-llong-nut")
    assert v.entry["conditioning"]["slide_armature"] > 0.09
    limits = as_built_slide(v.entry)
    assert limits == ("0.9999 0.9999 0.001 0.5 2", "0.004 1")
    files = pair_copies(str(v.file()), float(v.thread["disengage_rise_mm"]) * MM + START_BAND, limits)
    slide = next(j for j in ET.parse(files["installed"]).getroot().iter("joint") if j.get("type") == "slide")
    got = slide.get("armature"), slide.get("damping"), slide.get("solimplimit"), slide.get("solreflimit")
    assert got == ("0", f"{SLIDE_DAMPING:g}", *limits)
    assert as_built_slide(cb.installed("bottle_1", "t2").entry) is None
    assert as_built_slide(cb.installed("lightbulb_slot", "t4", "lightbulb_3-d80").entry) is None


@pytest.mark.slow
def test_nut_capture_switch(nut_env):
    """The nut's pair (its slide as built): taken off the thread, the nut is caught again by the switch within the jump
    bound, and turned back past the hysteresis it comes off again."""
    env = nut_env
    env.reset(seed=0)
    S, idx = env.start, np.arange(env._B)
    S.read()
    S.release(S.engaged.copy())
    S.read()
    assert not S.engaged.any()
    c = _place(S, dz=0.1e-3)
    S.engage(c["coaxial"] & c["turning"] & c["helix"], c["q_star"])
    S.read()
    assert S.engaged.all() and (S.captures == 1).all()
    assert (S.jump_mm < 0.5).all() and (S.jump_deg < 1.0).all(), (S.jump_mm, S.jump_deg)
    S.set_q(S.q_capture + RELEASE_HYST + 1.0 * DEG, idx)
    S.post_step()
    assert not S.engaged.any() and (S.releases == 2).all()


@pytest.mark.slow
def test_nut_expert_succeeds(nut_env):
    _expert(nut_env, "thread_nut_onto_screw", "cb_thread_nut_onto_screw")


# ── turn the dial to the target position ──
def _knob_torque(env, tau, seconds, press_force=0.0, press_first=0.0):
    """The knob turned with ``tau`` N.m for ``seconds`` (and pressed with ``press_force`` N, the push-down dial, from
    ``press_first`` s before the turn), the open hand where it starts; the knob's largest angle (rad)."""
    import torch

    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q, g = pilot.grasp_now(), pilot.origin_q, pilot.gap_now()
    dofs, f = [env._jk], [tau]
    if env._jp is not None:
        dofs, f = dofs + [env._jp], f + [-press_force]
    peak, n_first = 0.0, int(press_first / env.control_dt)
    for k in range(n_first + int(seconds / env.control_dt)):
        env.dial.entity.control_dofs_force(torch.tensor([0.0 if k < n_first else tau] + f[1:]), dofs)
        env.step(pilot.action(p, q, g))
        peak = max(peak, abs(float(env.knob_angle()[0])))
    env.dial.entity.control_dofs_force(torch.zeros(len(dofs)), dofs)
    return peak


def _set_knob(env, angle):
    import torch

    env.dial.entity.set_dofs_position(torch.tensor([float(angle)]), [env._jk], zero_velocity=True)


def _press_knob(env, angle, press):
    """The push-down dial's knob set to ``angle`` (rad) and ``press`` (m) down, its spring plates with it."""
    import torch

    ent = env.dial.entity
    plates = [j.dofs_idx_local[0] for j in ent.joints if "plate" in j.name]
    ent.set_dofs_position(torch.tensor([float(angle), -press] + [-press] * len(plates)), [env._jk, env._jp] + plates,
                          zero_velocity=True)


@pytest.mark.slow
def test_dial_start_state(dial_env):
    env = dial_env
    env.reset(seed=0)
    info = _away(env, 0.1, rise=0.0)
    assert abs(float(env.knob_angle()[0])) < 0.5 * DEG
    assert float(env.knob_press()[0]) < 0.2e-3
    assert np1(env.pad_forces()[0]).max() < 0.05                # the open hand around the grip
    assert not any(bool(v[0]) for v in info["criteria"].values()), info["criteria"]


@pytest.mark.slow
def test_push_dial_gate_holds_the_unpressed_knob(dial_env):
    env = dial_env
    env.reset(seed=0)
    assert _knob_torque(env, 0.5, 1.0) < 1.5 * DEG                # the kit: 0.95 deg of play
    assert float(env.knob_press()[0]) < 0.2e-3
    env.reset(seed=0)
    # pressed past the gate it turns: the plates' springs (2 x 3940 N/m) push back 23.6-27.6 N over 3.0-3.5 mm, so
    # 26 N holds the knob between the gate (3.0 mm) and the post stop (3.5 mm; pressed onto it, it binds)
    assert _knob_torque(env, 0.5, 0.5, press_force=26.0, press_first=0.3) > 5.0 * DEG
    assert float(env.knob_press()[0]) > 3.0e-3


@pytest.mark.slow
def test_push_dial_holds_the_knob_down_off_zero(dial_env):
    """Let go pressed past the gate, the knob rests on the cover's tooth and peg at half a turn (the rebuilt flange
    bridge; the kit's five pieces let it rise to 2.0 mm there) and pops back up at 0 deg."""
    env = dial_env
    for seed in (0, 1, 2):
        for angle, held in ((180.0, True), (0.5, False)):
            env.reset(seed=seed)
            _press_knob(env, angle * DEG, 3.2e-3)
            low = [1.0]
            _away(env, 3.0, each=lambda: low.append(float(env.knob_press()[0])))
            low = min(low[5:])                                     # after the springs have lifted it
            assert (low >= 2.5e-3) == held, (seed, angle, low)


def _dial_files(kind, knob):
    """A dial's file as given (the flat knob's rebuilt, flat_knob_file) and as the env builds it (dial_file), parsed."""
    import xml.etree.ElementTree as ET

    from dexsuite.environments.single.contactbench.threads import dial_file, flat_knob_file

    v = cb.variant(kind, knob)
    src = flat_knob_file(str(v.file())) if knob == "flat" else str(v.file())
    return ET.parse(src).getroot(), ET.parse(dial_file(src)).getroot()


def test_dial_file_leaves_the_other_dials_as_given():
    """The standard and snap dials' files as the env builds them (dial_file): every element and attribute as given,
    in order, but for the compiler's directories (made absolute) and the fixture roots round the bodies."""
    dirs = ("meshdir", "texturedir")

    def as_given(root):
        return [(e.tag, {k: v for k, v in e.attrib.items() if e.tag != "compiler" or k not in dirs})
                for e in root.iter() if not (e.tag == "body" and e.get("name", "").startswith("fixture_root_"))]

    for kind in ("dial", "dial_snap_to_position"):
        for knob in ("round", "flat"):
            src, built = _dial_files(kind, knob)
            assert as_given(built) == as_given(src), (kind, knob)


def test_push_dial_rebuilt_pieces():
    """The push-down dial's rim, notch floor and tooth as the env rebuilds them (dial_file, _rebuild_push).  Each new
    piece carries the attributes (but name and mesh) its pieces in the file share; the rim's and the notch floor's
    hulls (their inner chords) stay off the spring plates' bumps.  Let go within 0.75 deg of 45, 90 or 135 deg (the
    expert's 0.5 deg trim and at most 0.15 deg more as the hand lets go, measured), no seam between two of the
    knob's flange pieces lies under a gate piece; at 180 deg only the bridge's does, 2.5 deg or more inside the
    piece's edges.  At rest with a seam under a gate piece, the knob turned when a contact dropout lifted it into the
    gate: 0.25-0.9 deg with the seam 0.25-0.5 deg inside the piece's edge, 0.9-2.5 deg with it 1.8-2.1 deg inside,
    not at all with it 2.7 deg or more inside (measured, lifts of up to 1 mm)."""
    from pathlib import Path

    import trimesh

    from dexsuite.environments.single.contactbench.threads import MM

    rebuilt = {"knob": ("flange_rim_0", "flange_rim_1", "flange_notch"), "gate": ("gate_tooth_",)}
    for knob in ("round", "flat"):
        src, built = _dial_files("dial_push_down_to_turn", knob)
        meshdir = Path(built.find("compiler").get("meshdir"))
        files = {m.get("name"): m.get("file") for m in built.find("asset").iter("mesh")}

        def geoms(root, body, prefixes):
            b = next(b for b in root.iter("body") if b.get("name") == body)
            return [g for g in b.findall("geom") if (g.get("name") or "").startswith(prefixes)]

        def verts(g):
            return np.asarray(trimesh.load(meshdir / files[g.get("mesh")], force="mesh").vertices)

        def others(g):
            return tuple(sorted((k, v) for k, v in g.attrib.items() if k not in ("name", "mesh")))

        for body, prefixes in rebuilt.items():
            for prefix in prefixes:
                given = {others(g) for g in geoms(src, body, prefix)}
                assert len(given) == 1 and {others(g) for g in geoms(built, body, prefix)} == given, (knob, prefix)

        def clearance(V):
            """The least distance (m) from the axis to the hull of ``V`` seen from above: the least over segments
            between two of its points (each within the hull; the hull's nearest edge one of them)."""
            P = V[:, :2]
            D = P[None] - P[:, None]
            t = np.clip(-(P[:, None] * D).sum(-1) / np.maximum((D * D).sum(-1), 1e-30), 0.0, 1.0)
            return float(np.linalg.norm(P[:, None] + t[..., None] * D, axis=-1).min())

        bumps = max(np.hypot(*verts(g)[:, :2].T).max() for name in ("plate_mx", "plate_px")
                    for g in geoms(built, name, f"{name}_bump"))
        for g in geoms(built, "knob", rebuilt["knob"]):
            assert clearance(verts(g)) > bumps, (knob, g.get("name"), clearance(verts(g)), bumps)

        def pieces(body, prefixes):
            """(first and last angle (deg), inner and outer radius (mm)) of ``body``'s geoms named ``prefixes``*."""
            out = []
            for g in geoms(built, body, prefixes):
                V = verts(g)
                mid = math.atan2(V[:, 1].mean(), V[:, 0].mean())
                a = np.remainder(np.arctan2(V[:, 1], V[:, 0]) - mid + math.pi, 2 * math.pi) - math.pi + mid
                r = np.hypot(V[:, 0], V[:, 1]) / MM
                out.append((math.degrees(a.min()), math.degrees(a.max()), r.min(), r.max()))
            return out

        flange = pieces("knob", ("flange_rim", "flange_bridge", "flange_notch"))
        gate = pieces("gate", ("gate_",))
        # a seam: where one flange piece ends and the next begins, over the radii both cover
        seams = [(p[1], max(p[2], q[2]), min(p[3], q[3])) for p in flange for q in flange
                 if abs((p[1] - q[0] + 180.0) % 360.0 - 180.0) < 0.1 and min(p[3], q[3]) > max(p[2], q[2])]
        assert len(seams) == 17, (knob, seams)    # the rim's 12 cuts, the bridge's seam, the rim's ends on both
        for target in (45.0, 90.0, 135.0, 180.0):
            for off in np.linspace(-0.75, 0.75, 31):
                for s, r0, r1 in seams:
                    for g0, g1, gr0, gr1 in gate:
                        w = (s + target + off - g0) % 360.0         # from the gate piece's first edge
                        if min(r1, gr1) > max(r0, gr0) and 0.0 < w < g1 - g0:
                            assert target == 180.0 and min(w, g1 - g0 - w) >= 2.5, (knob, target, off, s, w)


@pytest.mark.slow
def test_standard_dial_brake_and_target_check(standard_dial_env):
    env = standard_dial_env
    env.reset(seed=0)
    assert _knob_torque(env, 0.5, 1.0) < 1.5 * DEG                # the kit's brake slips at 1.04 N.m
    env.reset(seed=0)
    _away(env, 1.5)                                                # the hand clear of the knob
    for angle, want in ((95.0, True), (100.0, False)):           # within half a 15 deg tick of 90 deg
        _set_knob(env, angle * DEG)
        _away(env, 0.1, rise=0.0)
        assert bool(env.at_target()[0]) == want, angle


@pytest.mark.slow
def test_snap_dial_detent_check(snap_dial_env):
    env = snap_dial_env
    env.reset(seed=0)
    _away(env, 1.5)
    for angle, want in ((120.0, True), (60.0, False)):           # the target detent; another detent
        _set_knob(env, angle * DEG)
        _away(env, 0.5, rise=0.0)
        assert bool(env.at_target()[0]) == want, angle


@pytest.mark.slow
def test_dial_expert_succeeds(dial_env):
    _expert(dial_env, "turn_dial_to_target_position", DIAL)        # dial_env: built with the expert's ARM
