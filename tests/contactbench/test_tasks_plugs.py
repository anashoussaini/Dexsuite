"""ContactBench tasks that start with the part held in hand: names, success checks, and the scripted experts.

``cb_plug_in_charger`` (website 23, paper 22), ``cb_plug_in_usb`` (27 / 26), ``cb_plug_in_ethernet`` (26 / 25) and
``cb_place_card_into_holder`` (24 / 23).  Reference values: ContactBench's simulation checks
(``force_bench.appendix_tasks.plug_in_charger_blocks``, ``plug_in_usb``, ``plug_in_ethernet``,
``place_card_into_holder``): seated within 0.5 mm (the Ethernet plug: within 0.3 mm, and the latch's 1.2 mm of play
after the release); an 8 N push moves a seated plug less than 0.3 mm; a 10 N pull withdraws a latched Ethernet plug
less than 1.5 mm (here the USB push and the Ethernet pull are the robot's: the task module's docstring); a placed
card's bottom corners within 0.3 mm of the slot, its lowest point within 0.5 mm of the floor, its lean within 3 deg
and its face within 0.6 mm of the front card's; the existing cards moved less than 3 mm and turned less than 3 deg.

Run: ``python -m pytest tests/contactbench/test_tasks_plugs.py`` (CPU backend; building a scene is marked slow).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench.plugs import (  # noqa: E402
    PlaceCardIntoHolder, PlugInCharger, PlugInEthernet, PlugInUsb)

DEG = math.pi / 180
MM = 1e-3
TASKS = [PlugInCharger, PlugInUsb, PlugInEthernet, PlaceCardIntoHolder]


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for cls in TASKS:
        assert f"cb_{cls.TASK}" in ENV_REG
        assert cls.NAME and cls.WEB_ID and cls.PAPER_ID and cls.SKILLS and cls.SUCCESS_CRITERION


@pytest.mark.parametrize("cls, count, first", [
    (PlugInCharger, 4 * 5, "cb_plug_in_charger-f0p4-block1"),      # outlet springs x charging blocks
    (PlugInUsb, 3 * 4, "cb_plug_in_usb-f0p2-stick1"),              # slot springs x sticks
    (PlugInEthernet, 1, "cb_plug_in_ethernet"),                     # no variations
    (PlaceCardIntoHolder, 3, "cb_place_card_into_holder-n1"),      # cards already in the holder
])
def test_variant_names(cls, count, first):
    names = cls.variant_names()
    assert len(names) == count
    assert names[0] == first
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("cls, variant, canonical", [
    (PlugInCharger, "", "cb_plug_in_charger-f0p4-block1"),
    (PlugInCharger, "block5-f1", "cb_plug_in_charger-f1-block5"),
    (PlugInCharger, "f0p85-block3", "cb_plug_in_charger-f0p85-block3"),
    (PlugInUsb, "", "cb_plug_in_usb-f0p2-stick1"),
    (PlugInUsb, "stick4-f0p6", "cb_plug_in_usb-f0p6-stick4"),
    (PlugInEthernet, "", "cb_plug_in_ethernet"),
    (PlaceCardIntoHolder, "", "cb_place_card_into_holder-n3"),
    (PlaceCardIntoHolder, "n1", "cb_place_card_into_holder-n1"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (PlugInCharger, "f0p5"), (PlugInCharger, "block6"), (PlugInCharger, "f0p4-f0p7"), (PlugInCharger, "stick1"),
    (PlugInCharger, "f0p2"),
    (PlugInUsb, "f0p85"), (PlugInUsb, "stick5"), (PlugInUsb, "block1"), (PlugInUsb, "f0p2-f0p4"),
    (PlugInEthernet, "f0p4"), (PlugInEthernet, "n1"),
    (PlaceCardIntoHolder, "n0"), (PlaceCardIntoHolder, "n4"), (PlaceCardIntoHolder, "n1-n2"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("name", ["cb_plug_in_charger-block6", "cb_plug_in_usb-f0p85", "cb_plug_in_ethernet-f0p4",
                                  "cb_place_card_into_holder-n4"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make(name, robot=None, cameras=None, sim=None)


def test_every_variant_has_its_kit_parts():
    for f in PlugInCharger.AXES[0].values:
        info = cb.variant("outlet", f).entry["info"]
        for n in range(1, 6):
            assert f"charging_block_{n}" in info["seats"]
            cb.variant(f"charging_block_{n}")
    for f in PlugInUsb.AXES[0].values:
        info = cb.variant("usb_slot", f).entry["info"]
        for n in range(1, 5):
            assert f"usb_stick_{n}" in info["seats"]
            cb.variant(f"usb_stick_{n}")
    assert "5" in cb.variant("ethernet_plug_and_slot").entry["info"]["seat_plug_pos"]
    cb.variant("card_holder"), cb.variant("card")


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


@pytest.fixture
def charger_env():
    return _env("cb_plug_in_charger")


@pytest.fixture
def usb_env():
    return _env("cb_plug_in_usb")


@pytest.fixture
def ethernet_env():
    return _env("cb_plug_in_ethernet")


@pytest.fixture
def card_env():
    return _env("cb_place_card_into_holder")


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


def _step_idle(env, n=2, gap=0.0, away=0.0):
    """Up to ``n`` control steps with the arm held where it is (raised ``away`` m) and the fingers at ``gap``; stops
    at success (the env then starts a new episode)."""
    import numpy as np

    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q = pilot.grasp_now() + np.array([0.0, 0.0, away]), pilot.origin_q
    info = {}
    for _ in range(n):
        _, _, _, _, info = env.step(pilot.action(p, q, gap))
        if bool(np1(info["success"])[0]):
            break
    return info


def _set_pose(part, p, R):
    """Put a free part at (p, R) (world), at rest."""
    import numpy as np
    import torch

    from scripts.contactbench.experts._common import mat_to_quat

    part.entity.set_pos(torch.tensor(np.asarray(p, float), dtype=torch.float32).reshape(1, 3))
    part.entity.set_quat(torch.tensor(mat_to_quat(np.asarray(R, float)), dtype=torch.float32).reshape(1, 4))
    part.entity.zero_all_dofs_velocity()


def _seat(env, proud=0.0, side=0.0, tilt=0.0):
    """The plug's pose ``proud`` m out of its seat, ``side`` m off the seat's axis, tilted ``tilt`` rad (world)."""
    import numpy as np

    from scripts.contactbench.experts._common import quat_to_mat

    p_s, q_s = (np1(t)[0] if np1(t).ndim > 1 else np1(t) for t in env.socket_pose())
    R_s = quat_to_mat(q_s)
    ax = R_s @ env.insert_local
    perp = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
    perp /= np.linalg.norm(perp)
    p = p_s + R_s @ env.seat_p - proud * ax + side * perp
    K = np.array([[0, -perp[2], perp[1]], [perp[2], 0, -perp[0]], [-perp[1], perp[0], 0]])
    Rt = np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K
    return p, Rt @ R_s @ env.seat_R


def _criteria(info):
    return {k: bool(np1(v)[0]) for k, v in info["criteria"].items()}


def _expert(env, module, task):
    import importlib

    from scripts.contactbench.experts._common import Episode

    X = importlib.import_module(f"scripts.contactbench.experts.{module}")
    r = Episode(task, seed=0).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
    return r


def _held_at_start(env, *undone):
    """The part starts pinched between the pads (by contact, not a weld), near the grasp point, and the checks
    ``undone`` fail (the "stays" and "remain" checks hold from the start)."""
    from scripts.contactbench.experts._common import Pilot

    c = _criteria(_step_idle(env, 4))
    assert not any(c[k] for k in undone), c
    pilot = Pilot(env)
    assert min(pilot.pad_forces()) > 1.0
    assert float(((np1(env.held.entity.get_pos()) - pilot.grasp_now()) ** 2).sum()) ** 0.5 < 0.08


# ── plug in charger ──
@pytest.mark.slow
def test_charger_start_state(charger_env):
    charger_env.reset(seed=3)
    _held_at_start(charger_env, "fully_inserted", "no_motion_when_pushed", "released_and_clear")
    assert float(charger_env.depth_left()[0]) > charger_env.travel


@pytest.mark.slow
def test_charger_fully_inserted_check(charger_env):
    """``fully_inserted`` from the block's pose (set directly): seated passes; 1 mm proud, 2 mm off the axis or
    tilted 5 deg fails."""
    env = charger_env
    env.reset(seed=0)

    def inserted(**kw):
        _set_pose(env.held, *_seat(env, **kw))
        return bool(env.fully_inserted()[0])

    assert inserted()
    assert not inserted(proud=1.0 * MM)
    assert not inserted(side=2.0 * MM)
    assert not inserted(tilt=5.0 * DEG)


@pytest.mark.slow
def test_charger_push_test(charger_env):
    """A seated block left alone passes every check once the push test has run; a block 3 mm proud passes neither
    seat check, and the evaluator does not push it.  (Left 3 mm proud for more than about 2 s, a block slides into
    the outlet's sprung pads on its own: Genesis's no-slip pass; see the module docstring.)"""
    env = charger_env
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env))
    c = _criteria(_step_idle(env, int(4.0 / env.control_dt), gap=0.06, away=0.05))
    assert all(c.values()), c
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env, proud=3.0 * MM))
    c = _criteria(_step_idle(env, int(1.5 / env.control_dt), gap=0.06, away=0.05))
    assert not c["fully_inserted"] and not c["no_motion_when_pushed"], c


@pytest.mark.slow
def test_charger_expert_succeeds(charger_env):
    _expert(charger_env, "plug_in_charger", "cb_plug_in_charger")


# ── plug in USB ──
@pytest.mark.slow
def test_usb_start_state(usb_env):
    usb_env.reset(seed=1)
    _held_at_start(usb_env, "fully_inserted", "no_motion_when_pushed", "released_and_clear")


@pytest.mark.slow
def test_usb_checks(usb_env):
    """Seated and left alone (state set directly): inserted, seated and clear, but the push test is the robot's and
    was not made; 1 mm proud: not inserted."""
    env = usb_env
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env))
    c = _criteria(_step_idle(env, int(2.0 / env.control_dt), gap=0.03, away=0.05))
    assert c["fully_inserted"] and c["stays_seated_after_release"] and c["released_and_clear"], c
    assert not c["no_motion_when_pushed"], c
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env, proud=1.0 * MM))
    c = _criteria(_step_idle(env, int(2.0 / env.control_dt), gap=0.03, away=0.05))
    assert not c["fully_inserted"] and not c["no_motion_when_pushed"], c


@pytest.mark.slow
def test_usb_expert_succeeds(usb_env):
    _expert(usb_env, "plug_in_usb", "cb_plug_in_usb")


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2])
def test_usb_push_test_on_a_stick_held_off_its_stop(seed):
    """Stick 2 seated in the 0.4 mm slot but hanging 0.02 mm above its stop on the jaws' friction (as the expert's
    pressed sticks do; state set directly): the robot comes over it with its fingers closed, presses it, holds it
    lightly and makes the push test as the expert does, lifts off, and every check passes.  An evaluator's 8 N push
    on the stick alone sank these seeds 1.5 and 1.3 mm through the stop at the kit's contact damping, the step both
    jaw contacts dropped out (``plugs.USB_JAW_DAMPRATIO``), and the expert's f0p6 stick 2 seed 0 2.1 mm with it."""
    import scripts.contactbench.experts.plug_in_usb as X
    from scripts.contactbench.experts._common import Pilot
    from scripts.contactbench.experts._plugs import PlugExpert

    env = _env("cb_plug_in_usb-f0p4-stick2")
    env.reset(seed=seed)
    _set_pose(env.held, *_seat(env, proud=0.02 * MM))
    pilot = Pilot(env)
    x = PlugExpert(env, pilot)

    def moves():
        yield from x.let_go()
        yield from x.regrip_above()
        yield from x.press_home((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), x.height(), X.SEATED, X.PRESS_MAX_N["f0p4"],
                                seat_n=X.SEAT_N)
        yield from x.hold_force(X.REST_N, X.REST_S, rate=X.BLEED_RATE, still=True)
        yield from x.hold_force(X.PUSH_TEST_N, X.PUSH_TEST_S)
        yield from x.retreat()

    info = {}
    for action in moves():
        _, _, _, _, info = env.step(action)
        if bool(np1(info["success"])[0]):
            break
    c = _criteria(info)
    assert all(c.values()), c


# ── plug in Ethernet ──
@pytest.mark.slow
def test_ethernet_start_state(ethernet_env):
    ethernet_env.reset(seed=2)
    _held_at_start(ethernet_env, "fully_inserted", "latch_engaged", "light_pull_held", "released_and_clear")
    assert float(ethernet_env.tab()[0]) < 1.0 * DEG


@pytest.mark.slow
def test_ethernet_latch_checks(ethernet_env):
    """A plug put in its seat whose tab was never pressed past the lips is not latched; with the tab pressed and let
    back (state set directly) it is latched and every seat check passes, but the light pull is the robot's and was
    not made."""
    env = ethernet_env
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env))
    c = _criteria(_step_idle(env, 2, gap=0.03, away=0.05))
    assert not c["latch_engaged"], c
    env.reset(seed=0)
    _set_pose(env.held, *_seat(env))
    env.set_joint_q(env.held, "tab", 15.0 * DEG)
    _step_idle(env, 1, gap=0.03, away=0.05)
    env.set_joint_q(env.held, "tab", 5.0 * DEG)
    c = _criteria(_step_idle(env, int(2.0 / env.control_dt), gap=0.03, away=0.05))
    assert not c["light_pull_held"], c
    assert all(v for k, v in c.items() if k != "light_pull_held"), c


@pytest.mark.slow
def test_ethernet_light_pull_is_judged_from_the_seat(ethernet_env):
    """ContactBench's light pull (``appendix_tasks/plug_in_ethernet.py``, lines 520-522 and 552) asks no rest first
    and measures the rise from the seat: the test's origin is the seat, and once the plug has been home it is in place
    for the pull on its catch (0.85 mm out) but not 1.6 mm out."""
    import torch

    env = ethernet_env
    env.reset(seed=0)
    assert not bool(env.test_in_place()[0])
    _set_pose(env.held, *_seat(env))
    _step_idle(env, 1, gap=0.03, away=0.05)
    assert torch.allclose(env.test_origin(), env.seat_pos())
    for proud, in_place in ((0.85 * MM, True), (1.6 * MM, False)):
        _set_pose(env.held, *_seat(env, proud=proud))
        assert bool(env.test_in_place()[0]) == in_place, proud


@pytest.mark.slow
def test_ethernet_expert_succeeds(ethernet_env):
    _expert(ethernet_env, "plug_in_ethernet", "cb_plug_in_ethernet")


# ── place card into holder ──
@pytest.mark.slow
def test_card_start_state(card_env):
    """The new card starts pinched near its top edge; the deck stands in the slot and stays there."""
    env = card_env
    env.reset(seed=0)
    _held_at_start(env, "card_in_holder", "released_and_clear")
    info = _step_idle(env, int(1.5 / env.control_dt))
    assert bool(np1(env.existing_cards_remain())[0])
    assert not _criteria(info)["card_in_holder"]


def _card_on_deck(env, lean=0.0, out=0.0):
    """The new card's pose leaning on the front card (its bottom on the floor), turned ``lean`` rad further from the
    deck about its bottom edge and ``out`` m further out from it (world)."""
    import numpy as np

    from dexsuite.environments.single.contactbench import plugs
    from scripts.contactbench.experts._common import quat_to_mat

    p_f, q_f = (np1(t)[0] if np1(t).ndim > 1 else np1(t) for t in env.part_pose(env.deck[-1]))
    R_f = quat_to_mat(q_f)
    _, q_h = (np1(t)[0] if np1(t).ndim > 1 else np1(t) for t in env.part_pose(env.holder))
    R_h = quat_to_mat(q_h)
    h = R_f[:, 1] * np.sign(R_f[2, 1])
    n = R_f[:, 2] * np.sign(R_f[:, 2] @ R_h[:, 1])
    x = R_f[:, 0]
    bottom = p_f - h * plugs.CARD_H / 2 + n * (plugs.CARD_T + 0.05 * MM + out)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    sgn = 1.0 if float(np.cross(x, h) @ n) > 0 else -1.0
    Rl = np.eye(3) + math.sin(sgn * lean) * K + (1 - math.cos(sgn * lean)) * K @ K
    R = Rl @ R_f
    return bottom + R @ np.array([0.0, plugs.CARD_H / 2, 0.0]) * np.sign(R[2, 1]), R


@pytest.mark.slow
def test_card_checks(card_env):
    """The card leaning on the front card (state set directly), the hand away: every check passes; the card turned
    6 deg off the deck's lean fails ``card_in_holder``; a deck card pushed 5 mm fails ``existing_cards_remain``."""
    import numpy as np

    env = card_env
    env.reset(seed=0)
    _step_idle(env, int(1.0 / env.control_dt))          # the deck settles
    _set_pose(env.held, *_card_on_deck(env))
    c = _criteria(_step_idle(env, int(1.5 / env.control_dt), gap=0.03, away=0.06))
    assert all(c.values()), c
    env.reset(seed=0)
    _step_idle(env, int(1.0 / env.control_dt))
    p, R = _card_on_deck(env, lean=6.0 * DEG)
    _set_pose(env.held, p, R)
    assert not bool(np1(env.card_in_holder())[0])
    env.reset(seed=0)
    p0, q0 = (np1(t)[0] if np1(t).ndim > 1 else np1(t) for t in env.part_pose(env.deck[0]))
    from scripts.contactbench.experts._common import quat_to_mat

    _set_pose(env.deck[0], p0 + np.array([0.0, 0.0, 0.005]), quat_to_mat(q0))
    assert not bool(np1(env.existing_cards_remain())[0])


@pytest.mark.slow
def test_card_expert_succeeds(card_env):
    _expert(card_env, "place_card_into_holder", "cb_place_card_into_holder")
