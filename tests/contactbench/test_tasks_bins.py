"""ContactBench bin tasks: names, start states, success checks, and the scripted experts.

``cb_retrieve_single_utensil_from_bin`` (website 02, paper 2), ``cb_retrieve_single_fastener_from_bin`` (03 / 3),
``cb_collect_utensils`` (07 / 7), ``cb_collect_fasteners`` (08 / 8), ``cb_place_utensil_into_bin`` (10 / 10),
``cb_sort_utensils`` (C04 / C2.4) and ``cb_sort_fasteners`` (C05 / C2.5).  Reference values: ContactBench's
simulation of task 2 (``force_bench.appendix_tasks.retrieve_utensil_from_bin``): a part is in a bin when its lowest
point is inside the bin's inner footprint (its draft, +1 mm) and at most 10 mm above the rim; on the table when its
lowest point is less than 2 mm above it, it is slower than 5 mm/s and it is clear of the bin's outer footprint grown
by 2 mm; the arrangements' counts are 12 (horizontal), 14 (vertical) and 20 (mixed, 6 knives, 5 forks, 4 spoons,
5 chopsticks).

Run: ``python -m pytest tests/contactbench/test_tasks_bins.py`` (CPU backend; building a scene is marked slow).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench import bins as B  # noqa: E402
from dexsuite.environments.single.contactbench.bins import (  # noqa: E402
    CollectFasteners, CollectUtensils, PlaceUtensilIntoBin, RetrieveSingleFastenerFromBin,
    RetrieveSingleUtensilFromBin, SortFasteners, SortUtensils)

TASKS = [RetrieveSingleUtensilFromBin, RetrieveSingleFastenerFromBin, CollectUtensils, CollectFasteners,
         PlaceUtensilIntoBin, SortUtensils, SortFasteners]


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for cls in TASKS:
        assert f"cb_{cls.TASK}" in ENV_REG


def test_spec_fields():
    ids = {cls.WEB_ID for cls in TASKS}
    assert ids == {"02", "03", "07", "08", "10", "C04", "C05"}
    for cls in TASKS:
        assert cls.NAME and cls.SUCCESS_CRITERION and cls.SKILLS and cls.PAPER_ID
        for a in cls.AXES:                          # every token is in the class docstring
            for tok in a.values:
                assert f"``{tok}``" in cls.__doc__, (cls.__name__, tok)


@pytest.mark.parametrize("cls, count, first", [
    (RetrieveSingleUtensilFromBin, 2 * 4 + 2 * 4 + 3 * 4,            # counts per arrangement x targets
     "cb_retrieve_single_utensil_from_bin-horizontal-chopstick-n12"),
    (RetrieveSingleFastenerFromBin, 7 * 2, "cb_retrieve_single_fastener_from_bin-l6p5-n9"),
    (CollectUtensils, 5 * 2, "cb_collect_utensils-mixed-n3"),
    (CollectFasteners, 8 * 2, "cb_collect_fasteners-nut-n4"),
    (PlaceUtensilIntoBin, 4 * 3, "cb_place_utensil_into_bin-fork-mixed"),
    (SortUtensils, 1, "cb_sort_utensils"),
    (SortFasteners, 1, "cb_sort_fasteners"),
])
def test_variant_names(cls, count, first):
    names = cls.variant_names()
    assert len(names) == count
    assert names[0] == first
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("cls, variant, canonical", [
    (RetrieveSingleUtensilFromBin, "", "cb_retrieve_single_utensil_from_bin-horizontal-chopstick-n12"),
    (RetrieveSingleUtensilFromBin, "vertical", "cb_retrieve_single_utensil_from_bin-vertical-chopstick-n14"),
    (RetrieveSingleUtensilFromBin, "mixed", "cb_retrieve_single_utensil_from_bin-mixed-spoon-n20"),
    (RetrieveSingleUtensilFromBin, "n12-fork-mixed", "cb_retrieve_single_utensil_from_bin-mixed-fork-n12"),
    (RetrieveSingleUtensilFromBin, "knife", "cb_retrieve_single_utensil_from_bin-horizontal-knife-n12"),
    (RetrieveSingleFastenerFromBin, "", "cb_retrieve_single_fastener_from_bin-l6p5-n12"),
    (RetrieveSingleFastenerFromBin, "n9-nut", "cb_retrieve_single_fastener_from_bin-nut-n9"),
    (CollectUtensils, "", "cb_collect_utensils-mixed-n6"),
    (CollectUtensils, "n3-spoon", "cb_collect_utensils-spoon-n3"),
    (CollectFasteners, "", "cb_collect_fasteners-nut-n8"),
    (CollectFasteners, "mixed-n4", "cb_collect_fasteners-mixed-n4"),
    (PlaceUtensilIntoBin, "", "cb_place_utensil_into_bin-fork-mixed"),
    (PlaceUtensilIntoBin, "horizontal-spoon", "cb_place_utensil_into_bin-spoon-horizontal"),
    (SortUtensils, "", "cb_sort_utensils"),
    (SortFasteners, "", "cb_sort_fasteners"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert cls.valid_combination(chosen)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [
    (RetrieveSingleUtensilFromBin, "cup"), (RetrieveSingleUtensilFromBin, "n10"),
    (RetrieveSingleUtensilFromBin, "fork-spoon"), (RetrieveSingleUtensilFromBin, "nut"),
    (RetrieveSingleFastenerFromBin, "spoon"), (RetrieveSingleFastenerFromBin, "n6"),
    (RetrieveSingleFastenerFromBin, "nut-l7"),
    (CollectUtensils, "n8"), (CollectUtensils, "nut"),
    (CollectFasteners, "n6"), (CollectFasteners, "fork"),
    (PlaceUtensilIntoBin, "n12"), (PlaceUtensilIntoBin, "fork-knife"),
    (SortUtensils, "mixed"), (SortFasteners, "nut"),
])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


@pytest.mark.parametrize("variant", ["horizontal-n20", "vertical-n20-fork"])
def test_rejected_combination(variant):
    chosen = RetrieveSingleUtensilFromBin.resolve_variant(variant)
    assert not RetrieveSingleUtensilFromBin.valid_combination(chosen)


@pytest.mark.parametrize("name", ["cb_retrieve_single_utensil_from_bin-cup", "cb_collect_fasteners-n6",
                                  "cb_sort_utensils-mixed", "cb_retrieve_single_utensil_from_bin-horizontal-n20"])
def test_make_rejects_bad_variant_before_building(name):
    import dexsuite as ds

    with pytest.raises(ValueError):
        ds.make(name, robot=None, cameras=None, sim=None)


@pytest.mark.parametrize("arr, n, target, want", [
    ("horizontal", 12, "chopstick", {"chopstick": 12, "fork": 0, "knife": 0, "spoon": 0}),
    ("vertical", 14, "spoon", {"chopstick": 13, "fork": 0, "knife": 0, "spoon": 1}),
    ("mixed", 20, "spoon", {"knife": 6, "fork": 5, "spoon": 4, "chopstick": 5}),     # the video's mix
    ("mixed", 12, "spoon", {"knife": 4, "fork": 3, "spoon": 2, "chopstick": 3}),
])
def test_composition(arr, n, target, want):
    cnt = B.utensil_counts(arr, n, target)
    assert sum(cnt.values()) == n
    assert {k: cnt[k] for k in want} == want


@pytest.mark.parametrize("asset, inner, rim", [
    ("fastener_bin", (0.0261, 0.0186), 0.046),
    ("utensil_bin_horizontal", (0.1064, 0.0252), 0.0415),
    ("utensil_bin_vertical", (0.0186, 0.0286), 0.092),
])
def test_bin_geometry(asset, inner, rim):
    """The bins' inner footprints and rims as measured on the kit's CAD."""
    g = B.bin_geom(asset)
    assert g.rim == pytest.approx(rim, abs=0.001)
    assert g.inner_floor == pytest.approx(inner, abs=0.001)
    assert all(o > i for o, i in zip(g.outer, g.inner_rim, strict=True))


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(task):
    """The task's env, built once; the env built before it is closed first (one scene at a time)."""
    if task not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._bins import ARM
        from scripts.contactbench.experts._common import make_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[task] = make_env(task, arm=ARM)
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


def _step_idle(env, n=2, gap=None, squeeze=None):
    """``n`` control steps with the arm held where it is and the fingers at ``gap`` (default: as they are, or
    squeezing what they hold with ``squeeze`` N per finger), returning the last step's info.  A step that ends the
    episode (success or failure) is the last: its info has the episode's final checks, and the env resets in it."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    p, q = pilot.grasp_now(), pilot.origin_q
    g = pilot.gap_now() if gap is None else gap
    if squeeze is not None:
        g = pilot.squeeze_gap(squeeze, pilot.gap_now())
    info = {}
    for _ in range(n):
        _, _, term, trunc, info = env.step(pilot.action(p, q, g))
        if bool(np1(term)[0]) or bool(np1(trunc)[0]):
            break
    return info


def _crit(info) -> dict:
    return {k: bool(np1(v)[0]) for k, v in info["criteria"].items()}


def _drop_into(env, b, items, R=None):
    """Lower parts into bin ``b`` one above the other over its centre and let them settle (a test's shortcut)."""
    o, Rb = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    for k, it in enumerate(items):
        Rl = Rb @ (B.flat_rotation(it.kind, False) if it.kind in B.UTENSILS else np.eye(3)) if R is None else R
        env._place_world(it, Rl, o[:2], rim + 0.01 + 0.03 * k)
        env._run(0.3)
    env._run(0.6)


def _to_table(env, it, xy):
    env._place_world(it, B.lying_rotation(it.kind, np.random.default_rng(0)), xy, B.TABLE_Z + 0.001)
    env._run(0.6)


def _start_checks(env, seed=0):
    env.reset(seed=seed)
    rep = env.fill_report
    assert not rep.get("left_out"), rep                  # every part made it into the scene
    info = _step_idle(env, 4)
    assert not bool(np1(info["success"])[0])
    return info


@pytest.mark.slow
def test_retrieve_utensil_start_and_checks():
    env = _env("cb_retrieve_single_utensil_from_bin-mixed-fork-n12")
    info = _start_checks(env)
    b = env.bins[0]
    assert all(env.in_bin(it, b) for it in env.active())
    c = _crit(info)
    assert not c["single_target_on_table"] and c["others_in_bin"] and c["robot_released"]
    t = env.targets()[0]
    _to_table(env, t, (0.36, 0.25))                       # a copy of the target on the table: success
    info = _step_idle(env, 30)
    c = _crit(info)
    assert c["single_target_on_table"] and c["others_in_bin"], c
    assert bool(np1(info["success"])[0])
    _to_table(env, env.targets()[0], (0.36, 0.25))        # the success reset the env: a target on the table again
    other = next(it for it in env.active() if not env.is_target(it))
    _to_table(env, other, (0.36, -0.25))                  # another utensil out too: both checks fail
    c = _crit(_step_idle(env, 4))
    assert not c["single_target_on_table"] and not c["others_in_bin"], c


@pytest.mark.slow
def test_retrieve_fastener_start_and_checks():
    env = _env("cb_retrieve_single_fastener_from_bin-nut-n9")
    _start_checks(env)
    t = env.targets()[0]
    _to_table(env, t, (0.36, 0.25))
    info = _step_idle(env, 30)
    c = _crit(info)
    assert c["single_target_on_table"] and c["others_in_bin"], c
    _to_table(env, env.targets()[0], (0.36, 0.25))        # the success reset the env: a target on the table again
    non = next(it for it in env.active() if not env.is_target(it))
    _to_table(env, non, (0.36, -0.25))                    # a non-target out instead of the second: fails
    c = _crit(_step_idle(env, 4))
    assert not c["single_target_on_table"] and not c["others_in_bin"], c


# seed-0 fills whose highest part is held in a contact under the wedge limit, which the fill's check leaves: the pull
# of test_fill_leaves_nothing_wedged does not free it (docs/contactbench_tasks/bins.md, Start states)
HELD_UNDER_LIMIT = {
    "cb_retrieve_single_utensil_from_bin-mixed":
        "the highest part is a knife standing between a fork's tines, pressed with 1.0 N: under the wedge limit, "
        "the fill's weight (1.26 N)",
}


@pytest.mark.slow
@pytest.mark.parametrize("task", ["cb_retrieve_single_fastener_from_bin", "cb_retrieve_single_utensil_from_bin-mixed"])
def test_fill_leaves_nothing_wedged(task):
    """The fill leaves no part wedged under the base's no-slip pass: none reported, none in a contact over the wedge
    limit 1 s later, and the highest part pulled straight up at 5 cm/s for 0.4 s moves at least 6 mm (seed 0: a bolt
    of the fastener bin 11.7 mm).  With the kit's floors the mixed bin's highest part, a chopstick leaning on others,
    moved 8.6 mm, and the knife that a dropped fill wedged between a fork's tines with 78 N moved 1.3 mm.  With the
    deep floors its highest part is a knife held under the limit (HELD_UNDER_LIMIT): the pull moves it 0.3 mm, an
    expected failure of the pull alone."""
    import torch

    env = _env(task)
    assert type(env).NOSLIP_ITERATIONS == B.BinTask.NOSLIP_ITERATIONS > 0
    env.reset(seed=0)
    assert env.fill_report["wedged"] == []
    env._run(1.0)
    env._view_key = None
    assert env._wedged(env.active()) == []
    it = max(env.active(), key=lambda o: float(env.item_pose(o)[0][2]))
    p0 = env.item_pose(it)[0].copy()
    for _ in range(200):
        it.entity.set_dofs_velocity(torch.tensor([0.0, 0.0, 0.05, 0.0, 0.0, 0.0], dtype=torch.float32))
        env.scene.step()
    env._view_key = None
    moved = float(np.linalg.norm(env.item_pose(it)[0] - p0))
    if task in HELD_UNDER_LIMIT and moved <= 0.006:
        pytest.xfail(f"{HELD_UNDER_LIMIT[task]}; the pull moved it {moved * 1e3:.2f} mm")
    assert moved > 0.006, moved


@pytest.mark.slow
def test_on_table_needs_rest_and_clearance():
    env = _env("cb_retrieve_single_fastener_from_bin-nut-n9")
    env.reset(seed=1)
    t = env.targets()[0]
    o, Rb = env.bin_pose(env.bins[0])
    near = o + Rb @ np.array([env.bins[0].geom.outer[0] + 0.004, 0.0, 0.0])   # touching the bin's footprint
    _to_table(env, t, near[:2])
    _step_idle(env, 10)
    assert not env.on_table(t)


@pytest.mark.slow
@pytest.mark.parametrize("task", ["cb_collect_utensils-mixed-n3", "cb_collect_fasteners-mixed-n4"])
def test_collect_start_and_checks(task):
    env = _env(task)
    info = _start_checks(env)
    assert not _crit(info)["all_in_bin"]
    b = env.bins[0]
    assert not any(env.in_bin(it, b) for it in env.active())
    assert all(env.on_table(it) for it in env.active())   # at rest on the table, clear of the bin
    _drop_into(env, b, env.active())
    info = _step_idle(env, 20)
    assert _crit(info)["all_in_bin"], [env.lowest(it) for it in env.active()]
    assert bool(np1(info["success"])[0])


@pytest.mark.slow
@pytest.mark.parametrize("task", ["cb_place_utensil_into_bin-fork-mixed", "cb_place_utensil_into_bin-spoon-vertical",
                                  "cb_place_utensil_into_bin-spoon-horizontal",
                                  "cb_place_utensil_into_bin-fork-horizontal"])
def test_place_start_is_held_and_checks(task):
    env = _env(task)
    env.reset(seed=0)
    it, b = env.held_item, env.bins[0]
    info = _step_idle(env, 20, squeeze=B.PlaceUtensilIntoBin.HOLD_N)   # the start's squeeze holds the utensil
    assert env.held(it), env.pad_force(it)
    assert not _crit(info)["target_in_bin"] and not _crit(info)["robot_released"]
    assert all(env.in_bin(o, b) for o in env.active() if o is not it)
    _step_idle(env, 10, gap=0.06)                         # let go: it falls on the table, not in the bin
    assert not env.in_bin(it, b)
    if env.arrangement != "horizontal":
        # the let-go leaves the utensil toppling on the table, and lowered over the full vertical bin in that pose it
        # falls over the side: the drop below is valid for the horizontal bin only.  target_in_bin in the vertical
        # bin (the mixed and vertical arrangements) is checked by
        # test_expert[cb_place_utensil_into_bin-place_utensil_into_bin] (fork-mixed, seed 0)
        return
    _drop_into(env, b, [it], R=np.asarray(env.item_pose(it)[1]))
    info = _step_idle(env, 20, gap=0.06)
    c = _crit(info)
    assert c["target_in_bin"], env.lowest(it)


@pytest.mark.slow
def test_sort_fasteners_checks():
    env = _env("cb_sort_fasteners")
    info = _start_checks(env)
    c = _crit(info)
    assert not c["all_sorted"] and not c["each_type_in_one_bin"]
    b0, b1 = env.sorting_bins()
    screws = [it for it in env.active() if it.token == "l6p5"]
    nuts = [it for it in env.active() if it.token == "nut"]
    _drop_into(env, b0, screws)
    _drop_into(env, b1, nuts[:-1])
    _drop_into(env, b0, nuts[-1:])                        # one nut in the screws' bin
    c = _crit(_step_idle(env, 10))
    assert c["all_sorted"] and not c["one_type_per_bin"] and not c["each_type_in_one_bin"], c
    env._park(nuts[-1])
    _drop_into(env, b1, nuts[-1:])
    info = _step_idle(env, 20)
    c = _crit(info)
    assert c["all_sorted"] and c["one_type_per_bin"] and c["each_type_in_one_bin"], c


@pytest.mark.slow
def test_sort_utensils_start():
    env = _env("cb_sort_utensils")
    info = _start_checks(env)
    pile, *sort = env.bins
    assert all(env.in_bin(it, pile) for it in env.active())
    c = _crit(info)
    assert not c["all_sorted"] and c["one_type_per_bin"]


# ── the experts (slow) ──────────────────────────────────────────────────────────────────────────────────────────────
def _expert(task, module, seed=0):
    import importlib

    from scripts.contactbench.experts._common import Episode

    env = _env(task)
    X = importlib.import_module(f"scripts.contactbench.experts.{module}")
    r = Episode(task, seed=seed).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit
    return r


def _known(reason: str):
    """An expert that fails this start (seed 0) in the verdicts of docs/contactbench_tasks/bins.md."""
    return pytest.mark.xfail(reason=reason, strict=False)


@pytest.mark.slow
@pytest.mark.parametrize("task, module", [
    pytest.param("cb_retrieve_single_utensil_from_bin", "retrieve_single_utensil_from_bin",
                 marks=_known("horizontal-chopstick-n12: 2 of 3 seeds; few pinches reach the horizontal bin's floor")),
    ("cb_retrieve_single_utensil_from_bin-mixed", "retrieve_single_utensil_from_bin"),
    pytest.param("cb_retrieve_single_fastener_from_bin", "retrieve_single_fastener_from_bin",
                 marks=_known("l6p5-n12: 2 of 3 seeds, seed 0 a B start; 03's open problems in the bins notes")),
    ("cb_collect_utensils", "collect_utensils"),
    ("cb_collect_fasteners", "collect_fasteners"),
    ("cb_place_utensil_into_bin", "place_utensil_into_bin"),
    ("cb_sort_utensils", "sort_utensils"),
    ("cb_sort_fasteners", "sort_fasteners"),
])
def test_expert(task, module):
    _expert(task, module)
