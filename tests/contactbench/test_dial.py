"""The ContactBench dials (``dial``, ``dial_snap_to_position``, ``dial_push_down_to_turn``; flat / round knob) in
Genesis 0.4.3.

Reference values:
* the mechanism laws in the manifest: pad springs 29 kN/m preloaded by the CAD interference (0.75 mm standard,
  0.25 mm snap) with the 2 mm outer stop; push springs 2 x 3.94 kN/m, plate stop 4.5 mm, knob stroke 3.5 mm;
* ContactBench's analytic snap torque (rounded-hexagon hub, mu 0.5) and the MEASURED numbers of ContactBench's own
  probes (``force_bench/kit/mechanisms/dial.py``, ``force-bench kit check``: the knob driven through its joints, no
  robot), copied in ``probes_dial.REFERENCE``.

Run: ``python -m pytest tests/contactbench/test_dial.py`` (CPU backend; the contact probes are marked slow).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists() or "dial" not in cb.assets():
    pytest.skip("ContactBench dials not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from scripts.assets.contactbench import probes_dial as pd  # noqa: E402
from scripts.assets.contactbench.mechanisms import dial  # noqa: E402

ASSETS = ("dial", "dial_snap_to_position", "dial_push_down_to_turn")
KNOBS = ("flat", "round")
REF = pd.REFERENCE


def test_variants_and_runtime_terms():
    for a in ASSETS:
        assert sorted(cb.variants(a)) == sorted(KNOBS)
        for name in KNOBS:
            v = cb.variant(a, name)
            assert v.kind == "mechanism" and v.file().exists()
            assert {"mu", "geometry", "knob", "knob_armature"} <= set(v.params["source"])
    std, snap, push = (cb.variant(a, "flat") for a in ASSETS)
    assert std.dof_forces == pytest.approx({f"pad_{k}": -21.75 for k in range(6)})        # 29 kN/m x 0.75 mm
    assert snap.dof_forces == pytest.approx({f"pad_{k}": -7.25 for k in range(6)}, abs=1e-3)
    assert std.entry["info"]["coulomb_brake_Nm"] == pytest.approx(6 * 0.5 * 21.75 * 0.016, rel=1e-3)
    assert push.dof_forces == {}
    assert set(push.joints) == {"knob", "press", "plate_mx", "plate_px"}
    info = push.entry["info"]
    assert (info["gate_engagement_mm"], info["press_stroke_mm"]) == (3.0, 3.5)
    assert info["gate_play_deg"] == pytest.approx(0.93, abs=0.05)


def test_snap_profile():
    """The rounded-hexagon hub (flats 15.50 mm, corners 16.43 mm) and its quasi-static torque law: forward torque
    0.49 N.m off the detent, 1.77 N.m at 23.3 deg; never negative (mu 0.5 holds the knob wherever it is let go)."""
    assert dial.snap_support(np.radians(30.0)) == pytest.approx(15.50, abs=0.005)
    assert dial.snap_support(0.0) == pytest.approx(16.428, abs=0.005)
    th = np.radians(np.linspace(0.01, 59.99, 6000))
    tau = dial.snap_torque(th)
    assert tau.max() == pytest.approx(1.771, abs=0.005)
    assert np.degrees(th[tau.argmax()]) == pytest.approx(23.25, abs=0.2)
    assert tau.min() > 0.1
    assert float(dial.snap_torque(np.radians(1.0))) == pytest.approx(0.60, abs=0.01)


@pytest.mark.parametrize("asset", ASSETS)
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_mechanism_law(asset, dt):
    """Contact-free laws (gravity off): spring rates and preloads within 1 %, stops within 1.5 % (the knob's
    stroke within 2 %: 12 N above the springs' force on its soft limit gives 0.01-0.04 mm)."""
    r = pd.law(asset, "flat", dt)
    assert r["finite"]
    if asset == "dial_push_down_to_turn":
        assert r["k_push_fit_N_per_m"] == pytest.approx([3940.0, 3940.0], rel=0.01)
        assert r["plate_stop_mm"] == pytest.approx([4.5, 4.5], rel=0.015)
        assert r["plate_return_mm"] == pytest.approx([0.0, 0.0], abs=0.05)
        assert r["knob_stroke_mm"] == pytest.approx(3.5, rel=0.02)
    else:
        assert r["k_pad_fit_N_per_m"] == pytest.approx(29000.0, rel=0.01)
        assert r["preload_fit_N"] == pytest.approx(r["preload_N"], rel=0.01)
        assert r["lift_off_force_N"] == pytest.approx(r["preload_N"], rel=0.015)
        assert r["outer_stop_mm_from_cad"] == pytest.approx(2.0, rel=0.015)


@pytest.mark.slow
@pytest.mark.parametrize("variant", KNOBS)
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_standard_brake(variant, dt):
    """Breakaway within 10 % of ContactBench's 1.04 N.m, the median turning torque within 12 % of the Coulomb brake
    (6 mu k q0 r = 1.044 N.m; ContactBench's own median, 0.72 / 0.95 N.m, is its stick-slip), the pads on the hub at
    the CAD preload, no drift after release."""
    r = pd.hub("dial", variant, dt)
    ref = REF["dial"]
    assert r["finite"] and r["pass"]
    assert r["breakaway_torque_Nm"] == pytest.approx(ref["breakaway_torque_Nm"][variant], rel=0.10)
    assert r["turning_torque_median_Nm"] == pytest.approx(r["coulomb_Nm"], rel=0.12)
    assert np.mean(r["pad_deflection_mm_at_rest"]) == pytest.approx(0.75, abs=0.01)
    assert np.mean(r["pad_contact_force_N_at_rest"]) == pytest.approx(21.75, rel=0.02)
    assert r["drift_after_release_deg"] < 0.2


@pytest.mark.slow
@pytest.mark.parametrize("variant", KNOBS)
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_snap_detents(variant, dt):
    """Six detents 60 deg apart (ContactBench 59.7 / 60.0), breakaway within 12 % of 0.58 N.m, the peak turning
    torque (20 ms mean) within 8 % of 1.65 N.m, pads 1.11 mm at the peaks (within 8 %; the CAD corner gives 1.18),
    and the knob let go 20 deg off a detent stays there (ContactBench: 21.5 deg)."""
    r = pd.hub("dial_snap_to_position", variant, dt)
    ref = REF["dial_snap_to_position"]
    assert r["finite"] and r["pass"]
    assert r["detent_spacing_deg"] == pytest.approx(60.0, abs=1.5)
    assert len(r["detents_deg"]) == 3 and r["detents_deg"][0] == pytest.approx(0.0, abs=1.5)
    assert r["breakaway_torque_Nm"] == pytest.approx(ref["breakaway_torque_Nm"], rel=0.12)
    assert r["peak_turning_torque_20ms_Nm"] == pytest.approx(ref["peak_turning_torque_Nm"][variant], rel=0.08)
    seated, peak = r["pad_deflection_mm_seated_peak"]
    assert peak == pytest.approx(ref["pad_deflection_mm_peak"], rel=0.08)
    assert seated == pytest.approx(ref["pad_deflection_mm_seated"], abs=0.07)
    assert r["released_20deg_off_detent_ends_at_deg"] == pytest.approx(
        ref["released_20deg_off_detent_ends_at_deg"], abs=1.5)


@pytest.mark.slow
@pytest.mark.parametrize("variant", KNOBS)
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_push_gate(variant, dt):
    """Unpressed the gate stops the knob at ContactBench's 0.95 deg; the press force follows ContactBench's curve
    (within 12 % from 1 mm on, 3 % at the stop); pressed it turns to 90 deg with about the Coulomb torque of the
    bumps; let go at 90 deg it stays down on the gate (3.0 mm) and keeps its angle; back at 0 deg it pops up."""
    r = pd.push(variant, dt)
    ref = REF["dial_push_down_to_turn"]
    assert r["finite"] and r["pass"]
    assert r["unpressed_try"]["rotation_deg"] == pytest.approx(ref["unpressed_rotation_deg"][variant], abs=0.15)
    for k in ("1.00mm", "2.00mm", "3.00mm"):
        want = ref["press_force_N"][k]
        assert r["press_force_N"][k] == pytest.approx(np.mean(want), rel=0.12), k
    assert r["press_force_N"]["3.45mm"] == pytest.approx(ref["press_force_N"]["3.45mm"][variant], rel=0.03)
    assert r["press_rate_fit_N_per_m"] == pytest.approx(2 * 3940.0, rel=0.02)
    assert r["pressed_turn_deg"] > 88.0
    assert r["pressed_turning_torque_Nm"][0] == pytest.approx(ref["coulomb_pressed_turn_Nm"], rel=0.15)
    assert r["released_at_90"]["press_mm"] == pytest.approx(ref["released_at_90_press_mm"], abs=0.05)
    assert r["released_at_90"]["angle_deg"] == pytest.approx(90.0, abs=1.0)
    assert r["returned_to_0"]["press_mm"] == pytest.approx(ref["returned_to_0_press_mm"], abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("asset", ASSETS)
def test_load_and_settle(asset):
    """check.py's mechanism check: on the floor under gravity with the dof forces applied, every joint stays at
    rest (0.5 mm / 0.5 deg) for 1 s, at dt 1 and 2 ms."""
    from scripts.assets.contactbench import check

    gs = pd.init("cpu")
    for name in KNOBS:
        for dt in (1e-3, 2e-3):
            r = check.check_one(gs, asset, name, None, dt)
            assert r["pass"], r
