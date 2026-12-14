"""Threaded pairs (ContactBench kit: bottle caps, light bulbs, nut on bolt, screw in the toy block) installed on a
helical joint in Genesis 0.4.3 (``scripts/assets/contactbench/mechanisms/thread.py``).

Reference values:
* ContactBench's thread analysis (``force_bench.appendix_tasks._kit_thread``): leads 4.665 / 3.75 / 3.13 / 2.68 /
  2.34 mm per turn for 2 / 2.5 / 3 / 3.5 / 4 revolutions, bottle-1's "3 revolutions" files at 3.73 mm (export error),
  0.30 mm radial clearance, 2.9 mm / 224 deg of axial play at 2 revolutions and 0.6 mm / 92 deg at 4;
* ContactBench's kit screw model (``_screwdriver_table`` ThreadModel): TAU_RUN0 1.5 mN.m, MU_RUN 1.5 mN.m/N,
  preload 0.7 x seating torque in [8, 40] mN.m, LOOSE_PRELOAD0 20 mN.m;
* the CAD (``_thread_geom.measure``): lead, turns from the seat to disengagement, the thread form behind the friction
  model.

Run: ``python -m pytest tests/contactbench/test_thread.py`` (CPU backend; the probes are marked slow).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

import json  # noqa: E402

from scripts.assets.contactbench.kit import load_kit  # noqa: E402
from scripts.assets.contactbench.mechanisms import _thread_geom as G  # noqa: E402
from scripts.assets.contactbench.mechanisms import thread as T  # noqa: E402


@pytest.fixture(scope="module")
def kit():
    return load_kit()


@pytest.fixture(scope="module")
def manifest():
    return json.loads((cb.ROOT / "manifest.json").read_text())


def _entry(manifest, skey, svar, key):
    return manifest["assets"][skey]["variants"][svar]["installed"][key]


def test_measure_reproduces_contactbench(kit):
    m2 = G.measure(kit, "cap", {"asset": "bottle-1", "t": "2 revolutions"})
    m4 = G.measure(kit, "cap", {"asset": "bottle-1", "t": "4 revolutions"})
    assert m2["hand"] == m4["hand"] == "right"
    assert m2["lead_mm"] == pytest.approx(4.665, rel=0.003)
    assert m4["lead_mm"] == pytest.approx(2.34, rel=0.01)
    assert m2["radial_clearance_mm"] == pytest.approx(0.30, abs=0.02)
    assert m2["gap_below_mm"] + m2["gap_above_mm"] == pytest.approx(2.9, abs=0.1)
    assert m2["take_up_deg"] == pytest.approx(224.0, abs=5.0)
    assert m4["take_up_deg"] == pytest.approx(92.0, abs=3.0)
    m3 = G.measure(kit, "cap", {"asset": "bottle-1", "t": "3 revolutions"})
    assert m3["lead_mm"] == pytest.approx(3.73, rel=0.005)          # the kit's export error, modelled as it is


def test_every_pair_installed(kit, manifest):
    for kind, choice in G.pairs():
        nm = T.names(kit, kind, choice)
        e = _entry(manifest, nm["static_asset"], nm["static_variant"], nm["key"])
        path = cb.ROOT / nm["static_asset"].replace("-", "_") / e["file"]
        assert path.exists(), path
        root = ET.parse(path).getroot()
        eq = root.find("equality/joint")
        assert eq.get("joint1") == e["joints"]["hinge"] and eq.get("joint2") == e["joints"]["slide"]
        slide = next(j for j in root.iter("joint") if j.get("name") == e["joints"]["slide"])
        assert float(slide.get("range").split()[1]) == pytest.approx(e["thread"]["disengage_rise_mm"] * 1e-3, rel=1e-5)
        if kind == "cap" and choice["asset"] == "bottle-1" and choice["t"].startswith("3 "):
            assert e["flags"], "bottle-1 t3 export error not flagged"


@pytest.fixture(scope="module")
def gs():
    from scripts.assets.contactbench import probes as P

    return P.init("cpu")


@pytest.mark.slow
@pytest.mark.parametrize("dt", [0.001, 0.002])
def test_travel_cap(gs, manifest, dt):
    from scripts.assets.contactbench import probes_thread as PT

    e, path = PT.manifest_entry("bottle-1", "t2", "installed")
    r = PT.probe_travel(gs, e, path, dt)
    assert r["finite"] and r["reached_top"]
    assert abs(r["lead_dev_pct"]) < 1.0
    assert abs(r["turns_dev_pct"]) < 2.0
    assert abs(r["settle_hook"]["drift_um"]) < 100.0 and abs(r["settle_nohook"]["drift_um"]) < 100.0


@pytest.mark.slow
def test_seat_cap(gs, manifest):
    from scripts.assets.contactbench import probes_thread as PT

    e, path = PT.manifest_entry("bottle-1", "t2", "installed")
    r = PT.probe_seat(gs, e, path, 0.002)
    assert r["finite"]
    assert r["seated_pos_err_mm"] < 0.1
    assert abs(r["probe_loosen_deg"]) < 0.5 and abs(r["probe_tighten_deg"]) < 0.5
    assert abs(r["breakaway_dev_pct"]) < 10.0                       # the hook's law, from its state
    assert abs(r["F_static_dev_pct"]) < 20.0                        # preload vs (T - TAU0) / (MU_T + MU_S + L)
    assert abs(r["run_up_dev_pct"]) < 5.0 and abs(r["run_up_press_dev_pct"]) < 5.0


@pytest.mark.slow
def test_screw_contactbench_model(gs, manifest):
    from scripts.assets.contactbench import probes_thread as PT

    e, path = PT.manifest_entry("toy-assembly-block", "", "installed-screw-l6p5")
    r = PT.probe_seat(gs, e, path, 0.002)
    assert abs(r["run_up_dev_pct"]) < 10.0 and abs(r["run_up_press_dev_pct"]) < 10.0
    assert abs(r["loose_start_dev_pct"]) < 10.0
    assert abs(r["breakaway_dev_pct"]) < 10.0
    assert abs(r["breakaway_vs_drive_pct"]) < 10.0                  # TAU_RUN0 + 0.7 x TAU_TIGHT
    assert abs(r["F_static_dev_pct"]) < 10.0
    assert abs(r["probe_loosen_deg"]) < 0.5 and abs(r["probe_tighten_deg"]) < 0.5   # PROBE_TAU holds


@pytest.mark.slow
def test_two_pairs_read_their_own_rows(gs, manifest):
    """Two installed pairs in one scene (as the assembly's two screws): each hook reads its own helix equality, and
    held still off its seat each thread carries its own part's weight.  Genesis 0.4.3 leaves every entity's
    equality_start at 0, so a row taken as equality_start + the index in the entity read the first pair's for both."""
    import numpy as np

    from scripts.assets.contactbench import probes as P
    from scripts.assets.contactbench import probes_thread as PT

    pairs = [PT.manifest_entry("bottle-1", "t2", "installed"),
             PT.manifest_entry("toy-assembly-block", "", "installed-screw-l6p5")]
    scene = P.make_scene(gs, 0.002, gravity=True)
    ents = [scene.add_entity(gs.morphs.MJCF(file=str(path), pos=(0.3 * i, 0.0, 0.0)))
            for i, (_, path) in enumerate(pairs)]
    scene.build()
    hooks = [cb.ThreadFriction(scene, ent, e) for ent, (e, _) in zip(ents, pairs)]
    eqs = list(scene.sim.rigid_solver.equalities)
    assert hooks[0].row != hooks[1].row
    for h, ent, (e, _) in zip(hooks, ents, pairs):
        assert eqs[h.row].entity is ent and eqs[h.row].name == e["joints"]["equality"]
        cb.set_turns(ent, e, 0.5 * e["thread"]["disengage_turns"])
    for _ in range(250):
        for h in hooks:
            h.pre_step()
        scene.step()
        for h in hooks:
            h.post_step()
    for h, (e, _) in zip(hooks, pairs):
        m = next(b["mass"] for b in e["bodies"].values() if not b["fixed"])
        assert np.isfinite(h.F_eq).all()
        assert abs(float(h.F_eq[0])) == pytest.approx(9.81 * m, rel=0.25)
