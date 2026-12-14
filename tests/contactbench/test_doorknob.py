"""Doorknob module (ContactBench kit) in Genesis 0.4.3: the spring law and the paper's lever push (Fig. 7).

Reference values:
* ContactBench's doorknob-module parameters (K, tau0 fitted to the measured push force of printed 5 / 7.5 / 10 mm
  springs; pinion pitch radii and latch travel from the CAD), read from the generated manifest;
* ContactBench's own simulation of the push probe (``data/door_push_contactbench_*.csv``);
* the paper's measurement of the printed handles: 5.01 N (5 mm spring) to 9.54 N (10 mm spring) pressing force.

Run: ``python -m pytest tests/contactbench/test_doorknob.py`` (CPU backend; the push probes are marked slow).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from scripts.assets.contactbench import probes  # noqa: E402

DATA = Path(__file__).parent / "data"
PAPER_PRINTED_N = {"s5": 5.01, "s10": 9.54}        # paper Sec. IV-A / Fig. 5(c): printed handles, mean of 10 trials


def _smooth(x, w=9):
    from numpy.lib.stride_tricks import sliding_window_view

    p = np.pad(x, (w // 2, w // 2), mode="edge")
    return np.median(sliding_window_view(p, w), axis=1)


@pytest.mark.parametrize("variant", ["s5-u60-handle1", "s10-u80-knob1d55", "s7p5-u40-handle2"])
def test_spring_law(variant):
    """Torque on the spindle, ramped past the stop and back: K, tau0, stop and gear ratio of the variant."""
    r = probes.door_spindle(variant, dt=1e-3)
    assert r["finite"]
    assert r["K_fit"] == pytest.approx(r["K"], rel=0.01)
    assert r["tau0_fit"] == pytest.approx(r["tau0"], abs=0.005)
    assert r["stop_reached_deg"] == pytest.approx(r["stop_deg"], abs=0.3)
    assert r["held_on_rest_deg_max"] < 0.1                    # the preload holds the lever on its rest stop
    assert r["gear_m_per_rad"] == pytest.approx(r["pitch_radius_m"], rel=0.002)
    assert abs(r["final_deg"]) < 0.1


def test_variants_are_complete():
    names = cb.variants("doorknob_module")
    assert len(names) == 3 * 5 * 8
    v = cb.variant("doorknob_module", "u72")                  # partial slug: the other axes at their defaults
    assert v.name == "s5-u72-knob1d55" or v.name.startswith("s5-u72-")
    p = cb.variant("doorknob_module", "s10-u80-handle2").params
    assert (p["K_Nm_per_rad"], p["tau0_Nm"]) == (0.78, 0.31)
    assert math.degrees(p["stop_rad"]) == pytest.approx(78.64, abs=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("spring", ["s5", "s7p5", "s10"])
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_push_matches_contactbench(spring, dt):
    """The lever push of paper Fig. 7 against ContactBench's own simulation of it: mean deviation over 10-60 mm of
    push within 4 %, every point within 10 %, and the 60 mm force within 10 % of the paper's printed handles."""
    r = probes.door_push(f"{spring}-u60-handle1", dt=dt)
    assert r["finite"]
    a = r["curve"]
    ref = np.loadtxt(DATA / f"door_push_contactbench_{spring}.csv", delimiter=",")
    grid = np.arange(10.0, 60.01, 5.0)
    f = np.interp(grid, a[:, 1], _smooth(a[:, 3]))
    f_ref = np.interp(grid, ref[:, 0], ref[:, 1])
    rel = f / f_ref - 1.0
    assert abs(rel.mean()) < 0.04, rel
    assert np.abs(rel).max() < 0.10, rel
    assert r["gear_mm_per_rad"] == pytest.approx(15.0, rel=0.002)
    if spring in PAPER_PRINTED_N:
        assert f[-1] == pytest.approx(PAPER_PRINTED_N[spring], rel=0.10)
