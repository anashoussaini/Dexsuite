"""ContactBench pick-and-place tasks: names, success checks, and the scripted experts.

``cb_retrieve_top_cup_from_stack`` (website 04, paper 4), ``cb_stack_cups`` (25 / 24),
``cb_pick_up_object_from_platform`` (06 / 6), ``cb_retrieve_single_card_from_deck`` (05 / 5),
``cb_hang_object`` (09 / 9), ``cb_grasp_target_key_from_keychain`` (01 / 1) and ``cb_add_keys_to_keyring``
(C02 / C2.2).  Reference values: ContactBench's simulation checks (``force_bench.appendix_tasks``:
``retrieve_top_cup_from_stack``, ``stack_cups``, ``pick_up_object_on_platform``, ``retrieve_card_from_deck``,
``hang_wrench`` / ``hang_ruler`` / ``hang_keychain``); 01 and C02 are not in ContactBench's simulation, their checks
follow the success criterion in the same style.

Run: ``python -m pytest tests/contactbench/test_tasks_pick_place.py`` (CPU backend; building a scene is marked slow).
C02 runs Genesis at float64 (``AddKeysToKeyring.PRECISION``), fixed per process, so each C02 scene test runs in its
own pytest process (``_own_process``).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench import pick_place as pp  # noqa: E402
from dexsuite.environments.single.contactbench.pick_place import (  # noqa: E402
    PickUpObjectFromPlatform, RetrieveSingleCardFromDeck, RetrieveTopCupFromStack, StackCups)

DEG = math.pi / 180


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls", [RetrieveTopCupFromStack, StackCups, PickUpObjectFromPlatform,
                                 RetrieveSingleCardFromDeck])
def test_registered(cls):
    from dexsuite.core.registry import ENV_REG

    assert f"cb_{cls.TASK}" in ENV_REG


@pytest.mark.parametrize("cls, names", [
    (RetrieveTopCupFromStack, ["n2", "n3", "n5"]),
    (StackCups, ["n2", "n3", "n5"]),
    (PickUpObjectFromPlatform, ["card", "ruler", "key1", "nut", "allenkey"]),
    (RetrieveSingleCardFromDeck, ["n2", "n4", "n6"]),
])
def test_variant_names(cls, names):
    assert cls.variant_names() == [f"cb_{cls.TASK}-{t}" for t in names]


@pytest.mark.parametrize("cls, variant, canonical", [
    (RetrieveTopCupFromStack, "", "cb_retrieve_top_cup_from_stack-n3"),
    (RetrieveTopCupFromStack, "n5", "cb_retrieve_top_cup_from_stack-n5"),
    (StackCups, "", "cb_stack_cups-n3"),
    (StackCups, "n2", "cb_stack_cups-n2"),
    (PickUpObjectFromPlatform, "", "cb_pick_up_object_from_platform-card"),
    (PickUpObjectFromPlatform, "allenkey", "cb_pick_up_object_from_platform-allenkey"),
    (RetrieveSingleCardFromDeck, "", "cb_retrieve_single_card_from_deck-n4"),
    (RetrieveSingleCardFromDeck, "n6", "cb_retrieve_single_card_from_deck-n6"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (RetrieveTopCupFromStack, "n4"), (RetrieveTopCupFromStack, "n2-n3"), (RetrieveTopCupFromStack, "card"),
    (StackCups, "n8"), (StackCups, "cup"),
    (PickUpObjectFromPlatform, "key2"), (PickUpObjectFromPlatform, "card-ruler"), (PickUpObjectFromPlatform, "n4"),
    (RetrieveSingleCardFromDeck, "n3"), (RetrieveSingleCardFromDeck, "n8"), (RetrieveSingleCardFromDeck, "card"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("name", ["cb_retrieve_top_cup_from_stack-n4", "cb_stack_cups-n8",
                                  "cb_pick_up_object_from_platform-key2", "cb_retrieve_single_card_from_deck-n3"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make(name, robot=None, cameras=None, sim=None)


def test_deck_fits_the_slot():
    """The closed-form deck: every count stands in the 14.2 mm slot, its front foot DECK_FOOT off the wall."""
    for n in (2, 4, 6):
        th, yr, zr, pitch = pp.deck_pose(n)
        c, s = math.cos(th), math.sin(th)
        foot = yr + (n - 1) * pitch + pp.CARD_H / 2 * s + pp.CARD_T / 2 * c
        assert 3 * DEG < th < 25 * DEG
        assert foot <= pp.HOLDER_SLOT - pp.DECK_FOOT + 1e-9


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(task):
    """The task's env, built once; the env built before it is closed first (one scene at a time)."""
    if task not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._common import make_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[task] = make_env(task)
    return _ENVS[task]


@pytest.fixture(scope="module", autouse=True)
def _close_envs():
    yield
    for e in _ENVS.values():
        e.close()
    _ENVS.clear()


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


def _expert(env, module, task, seed=0):
    import importlib

    from scripts.contactbench.experts._common import Episode

    X = importlib.import_module(f"scripts.contactbench.experts.{module}")
    r = Episode(task, seed=seed).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
    return r


# ── cups (04, 25), the platform (06) and the deck (05) ───────────────────────────────────────────────────────────
@pytest.fixture
def top_cup_env():
    return _env("cb_retrieve_top_cup_from_stack")


@pytest.fixture
def stack_env():
    return _env("cb_stack_cups")


@pytest.fixture
def platform_env():
    return _env("cb_pick_up_object_from_platform")


@pytest.fixture
def deck_env():
    return _env("cb_retrieve_single_card_from_deck")


def _crit(info):
    return {k: bool(v[0]) for k, v in info["criteria"].items()}


def _place_cup(env, k, xy, base_z):
    env.place_free(env.cups[k], xy, 0.0, env.cup_z_at(base_z))


@pytest.mark.slow
def test_top_cup_start_state(top_cup_env):
    """Three cups nested on their axes (2 mm), each 6.85 mm above the one below (1.5 mm), upright."""
    env = top_cup_env
    env.reset(seed=3)
    c = _crit(_step_idle(env, 2))
    for k in range(1, len(env.cups)):
        assert bool(env.nested_on(k, k - 1)[0])
    assert c["stack_remains_neat"] and not c["top_cup_on_table"] and not c["real_grasp"]


@pytest.mark.slow
def test_top_cup_set_on_table_without_a_grasp_fails(top_cup_env):
    """The top cup put on the table 150 mm away (state set directly): on the table and the stack neat, but it was
    never carried by the fingers, so ``real_grasp`` fails and so does the episode."""
    env = top_cup_env
    env.reset(seed=0)
    b0 = np1(env.cup_base(0)).reshape(3)
    _place_cup(env, len(env.cups) - 1, (b0[0], b0[1] - 0.15), pp.TABLE_Z + 0.0001)
    info = _step_idle(env, int(1.2 / env.control_dt))
    c = _crit(info)
    assert c["top_cup_on_table"] and c["stack_remains_neat"] and c["released_and_clear"]
    assert not c["real_grasp"] and not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_top_cup_knocked_stack_fails(top_cup_env):
    """The bottom cup pushed 10 mm off its start (state set directly): the stack is not neat."""
    env = top_cup_env
    env.reset(seed=0)
    b0 = np1(env.cup_base(0)).reshape(3)
    for k in range(len(env.cups)):
        _place_cup(env, k, (b0[0] + 0.010, b0[1]), b0[2] + k * pp.NEST_STEP)
    assert not _crit(_step_idle(env, 4))["stack_remains_neat"]


@pytest.mark.slow
def test_top_cup_expert_succeeds(top_cup_env):
    _expert(top_cup_env, "retrieve_top_cup_from_stack", "cb_retrieve_top_cup_from_stack")


@pytest.mark.slow
def test_stack_start_state(stack_env):
    """The cups stand apart (75 mm between centres), upright, none nested."""
    env = stack_env
    env.reset(seed=2)
    c = _crit(_step_idle(env, 2))
    xy = [np1(env.cup_base(k)).reshape(3)[:2] for k in range(len(env.cups))]
    assert min(math.dist(a, b) for i, a in enumerate(xy) for b in xy[i + 1:]) >= env.MIN_SEP - 1e-6
    assert int(env.n_stacked()[0]) == 1 and not c["cups_stacked"]


@pytest.mark.slow
def test_stack_nested_by_state_counts_but_needs_grasps(stack_env):
    """All cups nested on the first (state set directly): ``cups_stacked`` and ``stack_not_knocked`` pass, but the
    cups were never carried, so ``real_grasp`` fails; tilting the top cup 10 deg breaks the stack."""
    env = stack_env
    env.reset(seed=0)
    b0 = np1(env.cup_base(0)).reshape(3)
    for k in range(1, len(env.cups)):
        _place_cup(env, k, b0[:2], b0[2] + k * pp.NEST_STEP)
    c = _crit(_step_idle(env, 4))
    assert c["cups_stacked"] and c["stack_not_knocked"] and not c["real_grasp"]
    top = env.cups[-1]
    env.place_free(top, b0[:2], 0.0, env.cup_z_at(b0[2] + 0.02), quat=(math.cos(5 * DEG), math.sin(5 * DEG), 0, 0))
    env._F = env._contact_matrix()
    assert int(env.n_stacked()[0]) < len(env.cups)


@pytest.mark.slow
def test_stack_expert_succeeds(stack_env):
    _expert(stack_env, "stack_cups", "cb_stack_cups")


@pytest.mark.slow
def test_platform_start_state(platform_env):
    """The card lies on the sheet more than 50 mm in from its edges, not lifted, not held."""
    env = platform_env
    env.reset(seed=1)
    c = _crit(_step_idle(env, 2))
    assert c["starts_mid_platform"] and not c["lifted_off_platform"] and not c["stably_grasped"]
    assert float(env.contact(env.obj, env.platform)[0]) > 0.0


@pytest.mark.slow
def test_platform_lifted_without_fingers_fails(platform_env):
    """The card put 60 mm above the sheet (state set directly) and read one control step later, while it falls:
    lifted off the platform, but no finger holds it, so ``stably_grasped`` fails."""
    env = platform_env
    env.reset(seed=0)
    p = np1(env.obj.entity.get_pos()).reshape(3)
    env.place_free(env.obj, p[:2], 0.0, p[2] + 0.06)
    c = _crit(_step_idle(env, 1))
    assert c["lifted_off_platform"] and not c["stably_grasped"]


@pytest.mark.slow
@pytest.mark.parametrize("obj", ["card", "ruler", "key1", "nut", "allenkey"])
def test_platform_expert_succeeds(obj):
    _expert(_env(f"cb_pick_up_object_from_platform-{obj}"), "pick_up_object_from_platform",
            f"cb_pick_up_object_from_platform-{obj}")


@pytest.mark.slow
def test_deck_start_state(deck_env):
    """The deck stands in the slot at its closed-form lean and stays there (under 1 mm and 3 deg in 1 s)."""
    env = deck_env
    env.reset(seed=4)
    c = _crit(_step_idle(env, int(1.0 / env.control_dt)))
    assert c["deck_remains_neat"] and not c["single_card_on_table"]
    assert all(bool(env.in_slot(i)[0]) for i in range(len(env.cards)))


@pytest.mark.slow
def test_deck_card_on_table_and_knocked_deck(deck_env):
    """The front card laid flat on the table outside the holder (state set directly) passes
    ``single_card_on_table``; a second card laid beside it fails it; a deck card pushed 10 mm along the slot fails
    ``deck_remains_neat``."""
    env = deck_env
    env.reset(seed=0)
    ph = np1(env.holder.entity.get_pos()).reshape(3)
    front = len(env.cards) - 1
    env.place_free(env.cards[front], (ph[0] - 0.13, ph[1] - 0.10), 0.0, pp.TABLE_Z + pp.CARD_T / 2 + 0.0001)
    c = _crit(_step_idle(env, 4))
    assert c["single_card_on_table"] and c["deck_remains_neat"]
    env.place_free(env.cards[0], (ph[0] - 0.13, ph[1] + 0.10), 0.0, pp.TABLE_Z + pp.CARD_T / 2 + 0.0001)
    c = _crit(_step_idle(env, 2))
    assert not c["single_card_on_table"]
    env.reset(seed=0)
    p, _ = env.part_pose(env.cards[1])
    q = env.cards[1].entity.get_quat().reshape(-1, 4)[0]
    _, Rh = env.holder_frame()
    shift = np1(Rh).reshape(3, 3)[:, 0] * 0.010
    env.place_free(env.cards[1], np1(p).reshape(3)[:2] + shift[:2], 0.0, float(np1(p).reshape(3)[2]),
                   quat=np1(q).tolist())
    assert not _crit(_step_idle(env, 2))["deck_remains_neat"]


@pytest.mark.slow
@pytest.mark.parametrize("n", ["n2", "n4", "n6"])
def test_deck_expert_succeeds(n):
    _expert(_env(f"cb_retrieve_single_card_from_deck-{n}"), "retrieve_single_card_from_deck",
            f"cb_retrieve_single_card_from_deck-{n}")


# ── keys on the keyring (01, C02) ───────────────────────────────────────────────────────────────────────────────
KEY_VARIANTS = ["key1-n2", "key1-n4", "key2-n2", "key2-n4", "key3-n4", "fob-n4"]
REST_LOAD = 3.0              # a baked keychain set down at rest: its contacts carry at most this many times its weight


def test_keychain_registered():
    from dexsuite.core.registry import ENV_REG

    assert f"cb_{pp.GraspTargetKeyFromKeychain.TASK}" in ENV_REG
    assert f"cb_{pp.AddKeysToKeyring.TASK}" in ENV_REG


def test_keychain_variant_names():
    assert pp.GraspTargetKeyFromKeychain.variant_names() == [
        f"cb_grasp_target_key_from_keychain-{v}" for v in KEY_VARIANTS]
    assert pp.AddKeysToKeyring.variant_names() == ["cb_add_keys_to_keyring"]


@pytest.mark.parametrize("cls, variant, canonical", [
    (pp.GraspTargetKeyFromKeychain, "", "cb_grasp_target_key_from_keychain-key1-n4"),
    (pp.GraspTargetKeyFromKeychain, "fob", "cb_grasp_target_key_from_keychain-fob-n4"),
    (pp.GraspTargetKeyFromKeychain, "n2", "cb_grasp_target_key_from_keychain-key1-n2"),
    (pp.GraspTargetKeyFromKeychain, "key2-n2", "cb_grasp_target_key_from_keychain-key2-n2"),
    (pp.AddKeysToKeyring, "", "cb_add_keys_to_keyring"),
])
def test_keychain_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert cls.valid_combination(chosen)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (pp.GraspTargetKeyFromKeychain, "key4"), (pp.GraspTargetKeyFromKeychain, "n3"),
    (pp.GraspTargetKeyFromKeychain, "key1-key2"), (pp.GraspTargetKeyFromKeychain, "card"),
    (pp.AddKeysToKeyring, "n4"), (pp.AddKeysToKeyring, "key1"),
])
def test_keychain_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


def test_keyring_scenes_run_at_1_ms_and_check_the_keychain():
    """The scenes with the kit's keyring take two physics substeps (1 ms) and check that the keychain stays whole:
    on its CAD ring no key can come on or off.  C02's split ring takes keys on, so it does not check, and its wire
    holds keys at 2 ms (_base, "Physics")."""
    from dexsuite.environments.single.contactbench._base import KEYRING_SUBSTEPS, ContactBenchEnv

    assert KEYRING_SUBSTEPS == 2 and ContactBenchEnv.SUBSTEPS == 1 and pp.StackCups.SUBSTEPS == 1
    assert pp.GraspTargetKeyFromKeychain.SUBSTEPS == KEYRING_SUBSTEPS and pp.AddKeysToKeyring.SUBSTEPS == 1
    assert pp.HangObject.SUBSTEPS == 1           # its keychain variant sets KEYRING_SUBSTEPS when it is built
    assert issubclass(pp.GraspTargetKeyFromKeychain, pp._ClosedRing) and issubclass(pp.HangObject, pp._ClosedRing)
    assert not issubclass(pp.AddKeysToKeyring, pp._ClosedRing)


@pytest.mark.parametrize("variant", ["key3-n2", "fob-n2"])
def test_keychain_rejects_keys_not_on_the_ring(variant):
    """A count takes the keys in the order key 1, key 2, key 3, fob: n2 has no key 3 and no fob."""
    cls = pp.GraspTargetKeyFromKeychain
    assert not cls.valid_combination(cls.resolve_variant(variant))
    assert f"cb_{cls.TASK}-{variant}" not in cls.variant_names()


def test_linking_number():
    """A key hanging on the band is linked (+-1) wherever it hangs; lifted 50 mm off it, 0."""
    import numpy as np
    import torch

    rp = torch.tensor([[0.5, 0.0, 0.05]], dtype=torch.float64)
    c, s = math.cos(0.4), math.sin(0.4)
    Rr = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    for asset in pp.KEY_HOLE:
        for phi in np.linspace(0.0, 2 * math.pi, 9)[:-1]:
            kp, kR = pp.key_hanging_pose(rp[0].numpy(), Rr, asset, phi, swing=0.3)
            on = pp.linking_number(rp, torch.tensor(Rr)[None], torch.tensor(kp)[None], torch.tensor(kR)[None], asset)
            off = pp.linking_number(rp, torch.tensor(Rr)[None], torch.tensor(kp + [0.0, 0.0, 0.05])[None],
                                    torch.tensor(kR)[None], asset)
            assert abs(int(on)) == 1 and int(off) == 0, (asset, phi)


def _own_process(test):
    """A C02 scene test, run in a fresh pytest process with Genesis started at float64 first (the expert's
    ``start_genesis``): C02 runs at AddKeysToKeyring.PRECISION, fixed per process, and every other task here at
    float32.  An xfail there is an xfail here."""
    import functools

    @functools.wraps(test)
    def run():
        import os
        import subprocess
        import sys
        from pathlib import Path

        if os.environ.get("DEXSUITE_C02_OWN_PROCESS") == "1":
            from dexsuite.utils.globals import set_device
            from scripts.contactbench.experts.add_keys_to_keyring import start_genesis

            set_device("cpu")
            start_genesis()
            return test()
        here = Path(__file__).resolve()
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "slow", "-rfEsxX",
                            f"{here}::{test.__name__}"], cwd=here.parents[2], capture_output=True, text=True,
                           env={**os.environ, "DEXSUITE_C02_OWN_PROCESS": "1"}, timeout=5400)
        assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-3000:]
        xfail = [ln for ln in r.stdout.splitlines() if ln.startswith("XFAIL")]
        if xfail:
            pytest.xfail(xfail[0].split(" - ", 1)[-1])

    return run


def test_split_ring_coils():
    """C02's split ring (``AddKeysToKeyring.split_ring``): the bottom coil and the crossover as the ring's body on
    a free joint, the top coil on a slide along the ring's axis at COIL_K (the docstring's Castigliano value), no
    preload, COIL_DAMP.  The coils' pieces lie inside the kit's band radially; the bottom coil and the crossover
    within one wire thickness of the coils' meeting face, with nothing of them in the pocket; the top coil from its
    root round to its free end, level on the bottom coil up to the bend and then rising as a half cosine to OPEN_GAP
    at the free end (``top_rise``), its underside bevelled BEVEL[1] more over the last BEVEL[0]."""
    import re
    import xml.etree.ElementTree as ET

    import numpy as np

    K = pp.AddKeysToKeyring
    v = K.split_ring()
    root = ET.parse(v.file()).getroot()
    body = root.find("worldbody").find("body")
    assert body.find("freejoint") is not None and body.find("joint") is None
    top = body.find("body")
    j = top.find("joint")
    assert top.get("name") == "keyring_top" and j.get("type") == "slide" and j.get("axis") == "0 0 1"
    assert [float(s) for s in j.get("range").split()] == [0.0, K.COIL_RANGE]
    assert float(j.get("stiffness")) == K.COIL_K and float(j.get("damping")) == K.COIL_DAMP
    assert j.get("springref") in (None, "0")                       # no preload: the spring's rest is the coils' contact
    # Castigliano: a clamped arc under an end load normal to its plane
    E, G, b, h, R = 200e9, 80e9, 0.0025, K.COIL_T, pp.RING_R
    EI = E * b * h ** 3 / 12
    GJ = G * b * h ** 3 * (1 / 3 - 0.21 * (h / b) * (1 - (h / b) ** 4 / 12))
    phi = math.radians(K.END_A_DEG - K.ROOT_DEG)
    i1 = phi / 2 - math.sin(2 * phi) / 4
    i2 = 3 * phi / 2 - 2 * math.sin(phi) + math.sin(2 * phi) / 4
    assert abs(K.COIL_K * R ** 3 * (i1 / EI + i2 / GJ) - 1.0) < 0.02
    pieces = K.coil_pieces()
    n_geoms = {name: len([g for g in el.findall("geom") if g.get("contype") != "0"]) for name, el in
               (("bottom", body), ("top", top))}
    assert n_geoms == {k: len(v) for k, v in pieces.items()}
    for name, pts_list in pieces.items():
        P = np.concatenate(pts_list)
        r = np.hypot(P[:, 0], P[:, 1])
        assert r.min() >= K.COIL_RI - 1e-6 and r.max() <= K.COIL_RO + 1e-6
    B = np.concatenate(pieces["bottom"])
    assert B[:, 2].min() >= -K.COIL_T - 1e-9 and B[:, 2].max() <= K.COIL_T + 1e-9
    a = np.degrees(np.arctan2(B[:, 1], B[:, 0])) % 360.0
    assert not np.any((a > K.ROOT_DEG + 0.01) & (a < K.END_B_DEG - 0.01))     # the pocket: the top coil only
    T = np.concatenate(pieces["top"])                       # a piece's corners: underside, top, underside, ...
    a = np.degrees(np.arctan2(T[:, 1], T[:, 0])) % 360.0
    assert abs(a.min() - K.ROOT_DEG) < 0.01 and abs(a.max() - K.END_A_DEG) < 0.01
    rise = np.array([K.top_rise(x) for x in a])
    bevel = math.degrees(K.BEVEL[0] / pp.RING_R)
    under = rise + K.BEVEL[1] * np.clip(1.0 - (K.END_A_DEG - a) / bevel, 0.0, None)
    assert np.abs(T[0::2, 2] - under[0::2]).max() < 2e-5           # a piece's hull is linear between its ends
    assert np.abs(T[1::2, 2] - rise[1::2] - K.COIL_T).max() < 2e-5
    level = a < K.END_A_DEG - K.OPEN_DEG - 1e-6
    assert np.all(rise[level] == 0.0) and np.abs(T[0::2][level[0::2], 2]).max() < 1e-12
    assert abs(T[0::2, 2].max() - (K.OPEN_GAP + K.BEVEL[1])) < 1e-9
    assert abs(T[:, 2].max() - (K.OPEN_GAP + K.COIL_T)) < 1e-9
    assert abs(K.top_rise(K.END_A_DEG - K.OPEN_DEG / 2) - K.OPEN_GAP / 2) < 1e-12
    assert re.search(r'name="keyring_top_lift"', open(v.file()).read())


@pytest.mark.slow
@_own_process
def test_split_ring_spring():
    """The top coil in the sim, the ring in its holder: lift against a force on its slide (less the coil's weight
    along it, none with the ring's axis level) at COIL_K within 3 % and no preload; let go from 4 mm at the 2 ms
    step it closes onto the bottom coil in 14 ms (at 0.31 m/s), sinks at most 0.15 mm into it and comes off it at
    most 0.1 mm after, the contact's give (-0.117 and +0.075 mm at either precision), and rests on it by 120 ms; a
    2.5 mm plate (key 1 lying flat) between the coils holds it at 2.435 mm, the plate's thickness less the give of
    the two sides' contacts under the 3.1 N clamp (0.033 and 0.036 mm on the most loaded ones, each 34.5 N/mm in the
    solve), with the plate clamped by k x lift."""
    import numpy as np
    import torch

    from scripts.contactbench.experts._common import Pilot

    K = pp.AddKeysToKeyring
    env = _env("cb_add_keys_to_keyring")
    env.reset(seed=0)
    f = lambda t: float(np1(t).reshape(-1)[0])
    ent = env.ring.entity
    dof = ent.get_joint("keyring_top_lift").dofs_idx_local
    pilot = Pilot(env)
    p, q = pilot.grasp_now(), pilot.origin_q

    def hold(n):
        for _ in range(n):
            env.step(pilot.action(p, q, 0.04))

    for i, (t, k) in enumerate(env.keys.items()):            # the keys off to one side, clear of the ring
        env.place_free(k, (0.30 + 0.06 * i, -0.30), 0.0, pp.TABLE_Z + pp.KEY_HALF_T[pp.KEY_ASSETS[t]])
    hold(4)
    assert abs(f(env.lift())) < 2e-5
    rp, rR = _ring_pose(env)
    w = K.COIL_MASS * 9.81 * float(rR[2, 2])               # the top coil's weight along its slide (axis level: 0)
    for F in (0.2, 2.0, 6.0):
        ent.control_dofs_force(torch.tensor([F]), dof)
        hold(6)
        assert abs((F - w) / f(env.lift()) / K.COIL_K - 1.0) < 0.03, (F, f(env.lift()))
    ent.control_dofs_force(torch.tensor([0.0]), dof)
    hold(4)
    env.set_joint_q(env.ring, "keyring_top_lift", 0.004)
    lifts = []
    for _ in range(60):
        env.scene.step()
        lifts.append(f(env.lift()))
    assert min(lifts) > -1.5e-4 and max(lifts[20:]) < 1e-4 and abs(lifts[-1]) < 2e-5, np.round(np.array(lifts) * 1e3, 3)
    # a 2.5 mm plate (key 1 lying flat) between the coils, 90 deg into the passage
    env.set_joint_q(env.ring, "keyring_top_lift", 0.0045)
    rp, rR = (np1(x).reshape(-1) for x in env.part_pose(env.ring))
    rR = rR[:9].reshape(3, 3)
    phi = math.radians(K.END_A_DEG - 90.0)
    t = np.array([-math.sin(phi), math.cos(phi), 0.0])
    rh = np.array([math.cos(phi), math.sin(phi), 0.0])
    Rk = np.stack([t, -rh, np.cross(t, -rh)], axis=1)
    x0, x1, _, _ = pp.KEY_HOLE["key_1"]
    c = pp.RING_R * rh + np.array([0.0, 0.0, pp.KEY_HALF_T["key_1"] + 1e-4])
    kp = rp[:3] + rR @ (c - Rk @ np.array([0.5 * (x0 + x1) - 0.004, 0.0, 0.0]))
    env.place_free(env.keys["key1"], kp[:2], 0.0, float(kp[2]), quat=pp.R_to_quat(rR @ Rk))
    hold(20)
    assert abs(f(env.lift()) - 0.002435) < 5e-6, f(env.lift())          # 2.4349 mm measured at float64
    assert abs(f(env.contact(env.ring, env.keys["key1"])) - 2.0 * K.COIL_K * f(env.lift())) < 1.0


def _weight(env) -> float:
    import numpy as np

    return 9.81 * sum(float(np.asarray(p.entity.get_mass()).reshape(-1)[0]) for p in env.task_parts())


@pytest.mark.slow
@pytest.mark.parametrize("variant", KEY_VARIANTS)
def test_grasp_target_key(variant):
    """The start (the keychain at rest, every key linked, its parts pressing on each other and the table with no
    more than their weights, no check passing) and the expert from it."""
    import numpy as np

    env = _env(f"cb_grasp_target_key_from_keychain-{variant}")
    env.reset(seed=0)
    parts = env.task_parts()
    p0 = [np1(env.part_pose(p)[0]).reshape(-1, 3)[0].copy() for p in parts]
    _step_idle(env, n=10)
    assert all(np.linalg.norm(np1(env.part_pose(p)[0]).reshape(-1, 3)[0] - q) < 0.001 for p, q in zip(parts, p0))
    for t in env.keys:
        assert abs(int(np1(env.links(t))[0])) == 1, t
    w = _weight(env)
    table = sum(float(np1(env.contact(p, env.G_WORLD))[0]) for p in parts)
    inner = sum(float(np1(env.contact(a, b))[0]) for i, a in enumerate(parts) for b in parts[i + 1:])
    assert 0.5 * w < table < REST_LOAD * w and inner < REST_LOAD * w, (table, inner, w)
    crit = env._criteria()
    assert not any(bool(crit[k][0]) for k in ("target_stably_grasped", "only_target_in_hand", "target_lifted"))
    assert bool(crit["keys_still_on_ring"][0])
    _expert(env, "grasp_target_key_from_keychain", env.task_name)


@pytest.mark.slow
def test_grasp_target_key_checks():
    """Each 01 check fails on its own: a key off the ring, another part touching the fingers, the target lying."""
    env = _env("cb_grasp_target_key_from_keychain-fob-n4")
    env.reset(seed=1)
    _step_idle(env, n=4)
    assert bool(env._criteria()["keys_still_on_ring"][0])
    other = env.keys["key2"]
    env.place_free(other, (0.30, -0.25), 0.0, pp.TABLE_Z + pp.KEY_HALF_T["key_2"])
    assert int(np1(env.links("key2"))[0]) == 0 and not bool(env._criteria()["keys_still_on_ring"][0])
    env._steps[:] = int(3.0 / env.SIM_DT)          # 3 s in, nothing touched yet: only the target would be in hand
    assert bool(env._criteria()["only_target_in_hand"][0])
    env._F[:, env.G_LEFT, env.group(other)] = 0.2   # a sample with key 2 on the left finger
    env._sample()
    assert not bool(env._criteria()["only_target_in_hand"][0])
    assert not bool(env._criteria()["target_lifted"][0]) and not bool(env._criteria()["target_stably_grasped"][0])


@pytest.mark.slow
def test_keychain_broken_ends_the_episode():
    """A key off the CAD ring (here put there, as the simulation can pass one through the band) ends the episode as a
    failure at the next step: ``keychain_intact`` fails and ``info["keychain_broken"]`` says why; the next episode
    starts whole.  The scene runs at 1 ms."""
    env = _env("cb_grasp_target_key_from_keychain-key1-n2")
    assert env.substeps == 2
    env.reset(seed=1)
    info = _step_idle(env, n=2)
    assert not bool(info["keychain_broken"][0]) and bool(info["criteria"]["keychain_intact"][0])
    env.place_free(env.keys["key2"], (0.30, -0.25), 0.0, pp.TABLE_Z + pp.KEY_HALF_T["key_2"])
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    _, _, terminated, _, info = env.step(pilot.action(pilot.grasp_now(), pilot.origin_q, 0.04))
    assert bool(terminated[0]) and bool(info["keychain_broken"][0])
    assert not bool(info["criteria"]["keychain_intact"][0])
    assert bool(env.keychain_intact()[0])         # the auto-reset's new episode
    assert (env._ring_links().abs() == 1).all()


def _env_arm(task, module):
    """``_env`` with the arm controller config of expert ``module`` (its ``ARM`` posture costs), as the expert's
    command line builds it."""
    import importlib

    key = f"{task} {module}"
    if key not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._common import make_env

        arm = importlib.import_module(f"scripts.contactbench.experts.{module}").ARM
        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[key] = make_env(task, arm=arm)
    return _ENVS[key]


def _ring_pose(env):
    return np1(env.part_pose(env.ring)[0]).reshape(-1, 3)[0], np1(env.part_pose(env.ring)[1]).reshape(-1, 3, 3)[0]


def _pose_np(env, part):
    return np1(env.part_pose(part)[0]).reshape(-1, 3)[0], np1(env.part_pose(part)[1]).reshape(-1, 3, 3)[0]


def _hold_arm(env, seconds):
    """Control steps for ``seconds`` with the arm held at its start, the fingers open; the last info."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q = pilot.grasp_now(), pilot.origin_q
    info = {}
    for _ in range(int(seconds / env.control_dt)):
        _, _, _, _, info = env.step(pilot.action(p, q, 0.04))
    return info


def _turn_deg(R0, R1) -> float:
    import numpy as np

    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R0.T @ R1)) - 1.0) / 2.0))))


@pytest.mark.slow
@_own_process
def test_add_keys_start():
    """C02's start (seeds 0-2): the ring seated in its holder (its centre HOLD_H over HOLD_XY, its axis tilted
    HOLD_TILT up and within HOLD_FACE_DEG of HOLD_FACE, ring angle HOLD_LOW lowest, the top coil on the bottom one,
    every jaw pressing it, held open CLIP_PRE by the coil), the four keys flat on the platform's sheet, each in its
    own lane along the open edge (LANE_GAP apart, LANE_EDGE inside the open stretch), its blade toward the edge
    within KEY_YAW and its tip TIP_IN in from it; none on the ring.  Over 1 s with the arm still nothing is launched
    (the docstring's count: risen 1 mm, moved 2 mm or turned 5 deg) and the ring stays seated: its eight jaws (an
    outer and an inner one on each arc of CLIP_ARCS) press it with 0.9 of their seated 0.5 N per deg of arc at least
    (114-118 N of 120 N over seeds 0-109), each held open by the coil within 0.2 mm of CLIP_PRE."""
    import numpy as np

    K = pp.AddKeysToKeyring
    env = _env("cb_add_keys_to_keyring")
    faces = []
    for seed in (0, 1, 2):
        env.reset(seed=seed)
        rp, rR = _ring_pose(env)
        assert np.allclose(rp[:2], K.HOLD_XY, atol=1e-4) and abs(rp[2] - (pp.TABLE_Z + K.HOLD_H)) < 1e-4
        n, t, a = rR[:, 2], math.radians(K.HOLD_TILT), math.radians(K.HOLD_LOW)
        assert abs(n[2] - math.sin(t)) < 1e-4                                # tilted HOLD_TILT up (seated: 0.01 deg)
        faces.append(math.degrees(math.atan2(-n[1], -n[0])))
        assert abs(faces[-1] - K.HOLD_FACE) <= K.HOLD_FACE_DEG + 1e-6
        assert abs(float(rR[2] @ [math.cos(a), math.sin(a), 0.0]) + math.cos(t)) < 1e-4    # HOLD_LOW lowest
        assert abs(float(np1(env.lift()).reshape(-1)[0])) < 2e-5                # the coils closed
        sp, sR = (np1(v).reshape(-1) for v in env.sheet_frame())
        sp, sR = sp[:3], sR[:9].reshape(3, 3)
        lanes, p0 = [], {}
        for t, k in env.keys.items():
            a = pp.KEY_ASSETS[t]
            pos, R = _pose_np(env, k)
            assert abs(abs(R[2, 2]) - 1.0) < 1e-4, t                       # flat, face up or face down
            d, x = sR.T @ (pos - sp), sR.T @ R[:, 0]                       # the sheet's frame (+y: the edge's normal)
            yaw = math.atan2(-x[0], x[1])
            assert abs(yaw) <= K.KEY_YAW + 1e-6, (t, yaw)
            half_l, half_w = K.KEY_EXTENT[a]
            tip_in = pp.PLATFORM_HALF - (d[1] + half_l * math.cos(yaw))
            assert K.TIP_IN[0] - 1e-6 <= tip_in <= K.TIP_IN[1] + 1e-6, (t, tip_in)
            assert abs(d[2] - pp.KEY_HALF_T[a] - 1e-4) < 1e-4, (t, d[2])     # on the sheet (settled: 0.04 mm in)
            w = half_w * math.cos(yaw) + half_l * abs(math.sin(yaw))
            lanes.append((d[0] - w, d[0] + w))
        lanes.sort()
        edge = K.PLAT_OPEN_HALF - K.LANE_EDGE
        assert lanes[0][0] >= -edge - 1e-6 and lanes[-1][1] <= edge + 1e-6, lanes
        assert all(b[0] - a[1] >= K.LANE_GAP - 1e-6 for a, b in zip(lanes, lanes[1:])), lanes
        p0 = {nm: _pose_np(env, p) for nm, p in [("ring", env.ring), *env.keys.items()]}
        info = _hold_arm(env, 1.0)
        for nm, p in [("ring", env.ring), *env.keys.items()]:
            pos, R = _pose_np(env, p)
            assert pos[2] - p0[nm][0][2] < 1e-3 and np.linalg.norm(pos - p0[nm][0]) < 2e-3, (seed, nm)
            assert _turn_deg(p0[nm][1], R) < 5.0, (seed, nm)
        jaws = K.jaw_list()
        assert len(jaws) == 2 * len(K.CLIP_ARCS)
        seated = sum((a1 - a0) / K.CLIP_REF for _, a0, a1, _ in jaws) * K.CLIP_K * K.CLIP_PRE
        hold = float(np1(env.contact(env.ring, env.holder)).reshape(-1)[0])
        assert hold > 0.9 * seated, (seed, hold, seated)                     # every jaw presses the coil
        for k in range(len(jaws)):
            q = float(np1(env.joint_q(env.holder, f"keyring_holder_clip{k}")).reshape(-1)[0])
            assert abs(q + K.CLIP_PRE) < 2e-4, (seed, k, q)                  # seated: the coil holds it open
        assert int(np1(env.n_on())[0]) == 0
        assert all(int(np1(lk)[0]) == 0 for t in env.keys for lk in env.links(t))
        c = _crit(info)
        assert not c["all_keys_on_ring"] and not c["ring_out_of_holder"] and not c["chain_resting_on_table"], c
        assert int(np1(env._stage)[0]) == 0
    assert len(set(round(f, 3) for f in faces)) == 3                     # the heading is drawn per episode


@pytest.mark.slow
@_own_process
def test_add_keys_rest():
    """C02's keys at rest on the sheet (seeds 0-2): with the arm held at its start for 2 s, no key rises more than
    0.1 mm at any control step, moves more than 0.5 mm or turns more than 1 deg (docstring, "Conditioning": with
    Genesis's no-slip pass on, at 5 to 40 iterations, keys lying on the sheet hopped up to 17 mm and turned over)."""
    import numpy as np
    from scripts.contactbench.experts._common import Pilot

    env = _env("cb_add_keys_to_keyring")
    for seed in (0, 1, 2):
        env.reset(seed=seed)
        pilot = Pilot(env)
        p, q = pilot.grasp_now(), pilot.origin_q
        p0 = {t: _pose_np(env, k) for t, k in env.keys.items()}
        rise = dict.fromkeys(env.keys, 0.0)
        for _ in range(int(2.0 / env.control_dt)):
            env.step(pilot.action(p, q, 0.04))
            for t, k in env.keys.items():
                rise[t] = max(rise[t], float(_pose_np(env, k)[0][2] - p0[t][0][2]))
        for t, k in env.keys.items():
            pos, R = _pose_np(env, k)
            assert rise[t] < 1e-4, (seed, t, rise[t])
            assert np.linalg.norm(pos - p0[t][0]) < 5e-4 and _turn_deg(p0[t][1], R) < 1.0, (seed, t)


@pytest.mark.slow
@_own_process
def test_add_keys_observations():
    """C02 at float64 (AddKeysToKeyring.PRECISION) behind every task's interface: after a reset and a step every
    observation leaf has its space's dtype."""
    import genesis as gs
    import numpy as np
    import torch

    from scripts.contactbench.experts._common import Pilot

    env = _env("cb_add_keys_to_keyring")
    assert gs.np_float is np.float64
    obs, _ = env.reset(seed=0)
    pilot = Pilot(env)
    after = env.step(pilot.action(pilot.grasp_now(), pilot.origin_q, pilot.gap_now()))[0]

    def leaves(tree, space, path=""):
        if isinstance(tree, dict):
            for k, v in tree.items():
                yield from leaves(v, space[k], f"{path}/{k}")
        else:
            yield path, tree, space

    for o in (obs, after):
        rows = list(leaves(o, env.observation_space))
        assert len(rows) > 20
        for path, v, space in rows:
            dt = np.dtype(str(v.dtype).removeprefix("torch.")) if torch.is_tensor(v) else np.asarray(v).dtype
            assert dt == space.dtype, (path, dt, space.dtype)


@pytest.mark.slow
@_own_process
def test_add_keys_checks():
    """C02's checks on states built by hand, the arm still at its start.  Keys 1 and 2 hung on the window's one
    strand (``key_hanging_pose``): after 2 s each links both loops and is on the ring, key 3 and the fob on the sheet
    are not; two stages are reached and all_keys_on_ring and ring_out_of_holder fail.  Key 1 with its bridge between
    the coils 120 deg into the passage, the plate across the wire and the top coil lifted onto the bridge: it links
    the top coil's loop only, so it is not on the ring.  The ring and the keys laid apart on the table: out of the
    holder and resting after STILL_S, but no key on the ring."""
    import numpy as np

    K = pp.AddKeysToKeyring
    env = _env("cb_add_keys_to_keyring")
    f = lambda t: float(np1(t).reshape(-1)[0])
    yes = lambda t: bool(np1(t).reshape(-1)[0])
    env.reset(seed=0)
    rp, rR = _ring_pose(env)
    for t, deg, swing in (("key1", 48.0, 0.25), ("key2", 30.0, -0.25)):
        kp, kR = pp.key_hanging_pose(rp, rR, pp.KEY_ASSETS[t], math.radians(deg), swing)
        env.place_free(env.keys[t], kp[:2], 0.0, float(kp[2]), quat=pp.R_to_quat(kR))
    c = _crit(_hold_arm(env, 2.0))
    for t in ("key1", "key2"):
        assert all(abs(int(f(lk))) == 1 for lk in env.links(t)) and yes(env.on_ring(t)), t
    assert not yes(env.on_ring("key3")) and not yes(env.on_ring("fob"))
    assert int(f(env.n_on())) == 2 and int(np1(env._stage)[0]) == 2
    assert not c["all_keys_on_ring"] and not c["ring_out_of_holder"] and not c["chain_resting_on_table"], c
    assert c["released_and_clear"] and c["robot_stopped"], c

    env.reset(seed=0)
    rp, rR = _ring_pose(env)
    a = pp.KEY_ASSETS["key1"]
    phi = math.radians(K.END_A_DEG - 120.0)
    t_ = rR @ np.array([-math.sin(phi), math.cos(phi), 0.0])
    kx = rR[:, 2]                                          # bow to blade along the ring's axis, toward the top coil
    kR = np.stack([kx, np.cross(t_, kx), t_], axis=1)      # its normal along the wire
    bow = rp + rR @ np.array([pp.RING_R * math.cos(phi), pp.RING_R * math.sin(phi), 1e-4])
    kp = bow - kR @ np.array([pp.KEY_HOLE[a][0] - K.KEY_BRIDGE[a], 0.0, 0.0])
    env.set_joint_q(env.ring, "keyring_top_lift", K.KEY_BRIDGE[a] + 4e-4)
    env.place_free(env.keys["key1"], kp[:2], 0.0, float(kp[2]), quat=pp.R_to_quat(kR))
    _hold_arm(env, 1.0)
    lb, lt = env.links("key1")
    assert int(f(lb)) == 0 and abs(int(f(lt))) == 1 and not yes(env.on_ring("key1")), (f(lb), f(lt))
    assert abs(f(env.depth("key1")) - 120.0) < 10.0, f(env.depth("key1"))
    assert f(env.contact(env.ring, env.keys["key1"])) > 1.0                   # the coils hold it

    env.reset(seed=0)
    env.place_free(env.ring, (0.40, -0.25), 0.0, pp.TABLE_Z + K.COIL_T + 1e-4)
    for i, (t, k) in enumerate(env.keys.items()):
        env.place_free(k, (0.30 + 0.06 * i, -0.38), 0.0, pp.TABLE_Z + pp.KEY_HALF_T[pp.KEY_ASSETS[t]] + 1e-4)
    c = _crit(_hold_arm(env, 1.0 + pp.STILL_S))
    assert c["ring_out_of_holder"] and c["chain_resting_on_table"] and not c["all_keys_on_ring"], c
    assert int(f(env.n_on())) == 0 and int(np1(env._stage)[0]) == 0


@pytest.mark.slow
@_own_process
def test_add_keys_expert():
    """The C02 expert (seed 100): it slides key 1 off the sheet, takes it and pushes it round the passage until the
    ring's tilt in its holder stops it (the ring guard), under the wrist-force limit (both peaks).  The episode then
    fails, as expected: the key's drag on the top coil tilts the ring in its holder until its seat lets go, the
    expert's measured limit (key 1 threads on 2 of the 13 dev seeds; AddKeysToKeyring)."""
    import importlib

    from scripts.contactbench.experts._common import Episode

    env = _env_arm("cb_add_keys_to_keyring", "add_keys_to_keyring")
    X = importlib.import_module("scripts.contactbench.experts.add_keys_to_keyring")
    r = Episode("cb_add_keys_to_keyring", seed=100).run(X.policy, env=env)
    assert r["peak_wrist_force_N"] < 40.0 and r["peak_wrist_force_raw_N"] < 40.0, r
    if not r["success"]:
        pytest.xfail("the push round the passage tilts the ring in its holder until its seat lets go, the expert's "
                     "measured limit (key 1 threads on 2 of the 13 dev seeds; see AddKeysToKeyring)")


# ── hang object (09) ─────────────────────────────────────────────────────────────────────────────────────────────
import numpy as np  # noqa: E402

from dexsuite.environments.single.contactbench.pick_place import HangObject  # noqa: E402

HANG_TOKENS = ["keychain", "wrench", "ruler"]


def test_hang_registered():
    from dexsuite.core.registry import ENV_REG

    assert f"cb_{HangObject.TASK}" in ENV_REG


def test_hang_variant_names():
    assert HangObject.variant_names() == [f"cb_hang_object-{t}" for t in HANG_TOKENS]


@pytest.mark.parametrize("variant, canonical", [("", "cb_hang_object-wrench"), ("ruler", "cb_hang_object-ruler"),
                                                ("keychain", "cb_hang_object-keychain")])
def test_hang_variant_resolves(variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    assert canonical_name(HangObject.TASK, HangObject.AXES, HangObject.resolve_variant(variant)) == canonical


@pytest.mark.parametrize("bad", ["key1", "wrench-ruler", "n3", "hook"])
def test_hang_bad_variant(bad):
    with pytest.raises(ValueError):
        HangObject.resolve_variant(bad)


def test_hang_make_rejects_bad_variant_before_building():
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make("cb_hang_object-spoon", robot=None, cameras=None, sim=None)


def test_hook_centre_line():
    """The hook's centre-line: the cap's centre at u = 0, the stub meets the 7 mm bend, the bar at its height."""
    assert math.dist(pp.hook_xz(0.0), pp.HOOK_CAP_C) < 1e-9
    x, z = pp.hook_xz(pp.HOOK_STUB_LEN)
    assert abs(math.dist((x, z), pp.HOOK_BEND_C) - pp.HOOK_R_CL) < 1e-6
    x, z = pp.hook_xz(pp.hook_u_of_bar_x(0.010))
    assert abs(x - 0.010) < 1e-9 and abs(z - pp.HOOK_BAR_Z) < 1e-9


def _board(env, x, z, dy=0.0, k=1):
    pb, Rb = (np1(t) for t in env.board_frame())
    Rb = Rb.reshape(3, 3)
    return pb.reshape(3) + Rb @ np.array([x, pp.HOOK_YS[k] + dy, z]), Rb


def _hang_plate_by_state(env, x, dy=0.0):
    """The plate hung vertically by its hole on hook 1's bar at x (its hole's top edge on the bar's fillets)."""
    P = env.plate
    drop = pp.HOOK_BAR_Z - (pp.HOOK_BAR_Z + pp.HOOK_HALF - pp.HOOK_FILLET
                            - math.sqrt((P["r_free"] - pp.HOOK_FILLET) ** 2 - (pp.HOOK_HALF - pp.HOOK_FILLET) ** 2))
    H, Rb = _board(env, x, pp.HOOK_BAR_Z - drop + 0.0002, dy)
    xa = np.array([0.0, 0.0, -1.0]) * (1.0 if P["hole"][0] < P["com_x"] else -1.0)
    R = np.column_stack([xa, np.cross(Rb[:, 0], xa), Rb[:, 0]])
    p = H - R @ np.array(P["hole"])
    env.place_free(env.obj, p[:2], 0.0, float(p[2]), quat=pp.R_to_quat(R))


def _hang_keychain_by_state(env, x):
    """The keyring hung on hook 1's bar at x (its inside resting on the bar), both keys at its bottom."""
    p, Rb = _board(env, x, pp.HOOK_BAR_Z + pp.HOOK_HALF - (pp.RING_R - pp.RING_HALF) + 0.0002)
    a, c = np.array([0.0, 0.0, -1.0]), Rb[:, 0]
    R = np.column_stack([-np.cross(a, c), -a, c])
    env.place_free(env.obj, p[:2], 0.0, float(p[2]), quat=pp.R_to_quat(R))
    d = (pp.KEY_HALF_T["key_1"] + env.KEY_GAP / 2) / pp.RING_R
    for key, phi in zip(env.keys, (-math.pi / 2 - d, -math.pi / 2 + d)):
        kp, kR = pp.key_hanging_pose(p, R, "key_1", phi)
        env.place_free(key, kp[:2], 0.0, float(kp[2]), quat=pp.R_to_quat(kR))


def _idle_until_success(env, seconds):
    """Idle with the fingers open until the episode succeeds (it then ends and resets), at most `seconds`."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q = pilot.grasp_now(), pilot.origin_q
    info = {}
    for _ in range(int(seconds / env.control_dt)):
        _, _, _, _, info = env.step(pilot.action(p, q, 0.04))
        if bool(np1(info["success"])[0]):
            break
    return info


@pytest.mark.slow
@pytest.mark.parametrize("tok", HANG_TOKENS)
def test_hang_start_state(tok):
    """The object pinched between the pads (both loaded) at the home pose, in the air, off the board; the keys on
    the ring; neither the hang nor the release passes."""
    from scripts.contactbench.experts._common import Pilot

    env = _env(f"cb_hang_object-{tok}")
    env.reset(seed=1)
    info = _step_idle(env, 10, gap=Pilot(env).gap_now())
    fl, fr = env.finger_forces(env.obj)
    assert float(fl[0]) > 0.2 and float(fr[0]) > 0.2
    assert float(np1(env.lowest())[0]) > 0.2 and float(np1(env.board_support())[0]) == 0.0
    c = _crit(info)
    assert not c["keychain_on_hook" if tok == "keychain" else "hung_on_hook"] and not c["released_and_clear"]
    assert not bool(np1(info["success"])[0])
    if tok == "keychain":
        assert c["keys_still_linked"]


@pytest.mark.slow
@pytest.mark.parametrize("tok", ["wrench", "ruler"])
def test_hang_plate_checks_by_state(tok):
    """The plate hung on the bar (state set directly), the hand open and away: every check passes after the 1 s
    window.  The same plate put 15 mm to the side of the bar (the bar not through its hole) falls: hung_on_hook
    fails."""
    env = _env(f"cb_hang_object-{tok}")
    env.reset(seed=0)
    _hang_plate_by_state(env, 0.012)
    info = _idle_until_success(env, 2.0)
    assert all(_crit(info).values()) and bool(np1(info["success"])[0]), _crit(info)
    env.reset(seed=0)
    _hang_plate_by_state(env, 0.012, dy=0.015)
    info = _idle_until_success(env, 2.0)
    assert not _crit(info)["hung_on_hook"] and not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_keychain_checks_by_state():
    """The keyring hung on the bar with both keys (state set directly): every check passes.  The same with one key
    put on the table instead: that key is off the ring, so keys_still_linked and keychain_intact fail, and the next
    step ends the episode as a failure (the simulation can pass a key through the band; ``_ClosedRing``)."""
    env = _env("cb_hang_object-keychain")
    assert env.substeps == 2
    env.reset(seed=0)
    _hang_keychain_by_state(env, 0.012)
    info = _idle_until_success(env, 2.0)
    assert all(_crit(info).values()) and bool(np1(info["success"])[0]), _crit(info)
    env.reset(seed=0)
    _hang_keychain_by_state(env, 0.012)
    p = np1(env.keys[0].entity.get_pos()).reshape(3)
    env.place_free(env.keys[0], (p[0] - 0.15, p[1]), 0.0, pp.TABLE_Z + 0.003)
    info = _idle_until_success(env, env.control_dt)
    assert not _crit(info)["keys_still_linked"] and not _crit(info)["keychain_intact"]
    assert bool(np1(info["keychain_broken"])[0]) and not bool(np1(info["success"])[0])


@pytest.mark.slow
@pytest.mark.parametrize("tok", HANG_TOKENS)
def test_hang_expert_succeeds(tok):
    _expert(_env(f"cb_hang_object-{tok}"), "hang_object", f"cb_hang_object-{tok}")
