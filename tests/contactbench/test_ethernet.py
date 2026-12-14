"""Ethernet plug and slot (ContactBench kit) in Genesis 0.4.3: geometry, the latch's hinge and ContactBench's probe.

Reference values, from ContactBench's ``force_bench.kit.mechanisms.ethernet`` (contactbench-sim f51f6aa):
* the docstring's CAD measurements and latch kinematics (``E.measure``, ``E.latch_kinematics`` re-derive them, the
  kinematics on the collision hulls the asset uses);
* its parameters: hinge stiffness 0.72 N.m/rad (an FEM estimate of the printed flexure), stop 19.8 deg, mu 0.4;
* its MEASURED probe (``probes_ethernet.REFERENCE``): 14.05 N peak insertion force, the snap 0.86 mm before the seat,
  10 N held at 0.93 mm of rise, 30 N at 0.97 mm, released when the tab is pressed, re-latched; a free plug in port 3
  settles 0.77 mm out, tab 3.5 deg.

Run: ``python -m pytest tests/contactbench/test_ethernet.py`` (CPU backend; the Genesis probes are marked slow).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from scripts.assets.contactbench import probes_ethernet as P  # noqa: E402
from scripts.assets.contactbench.mechanisms import ethernet as E  # noqa: E402

DTS = [1e-3, 2e-3]


@pytest.fixture(scope="module")
def v():
    try:
        return cb.variant(P.ASSET)
    except KeyError:
        pytest.skip("ethernet-plug-and-slot not built")


def _geoms(path):
    root = ET.parse(path).getroot()
    return root, {g.get("name"): g for g in root.iter("geom") if g.get("group") == "3"}


# ── the generated files ──────────────────────────────────────────────────────────────────────────────────────────
def test_manifest_entry(v):
    """Two roles (the static slot, the free plug with its hinged tab), self-describing."""
    e = v.entry
    assert set(e["files"]) == {"slot", "plug"}
    assert v.file("slot").exists() and v.file("plug").exists()
    assert v.joints == {"tab": "tab", "plug": "plug_free"}
    assert e["bodies"]["slot"]["fixed"] is True and e["bodies"]["plug"]["fixed"] is False
    assert e["bodies"]["plug"]["tab"]["joint"] == "tab"
    assert e["dof_forces"] == {}
    p = v.params
    assert p["tab_K_Nm_per_rad"] == 0.72
    assert p["tab_stop_deg"] == pytest.approx(19.82, abs=0.01)
    assert p["mu"] == 0.4 and p["plug_mass_kg"] == 0.015
    c = p["conditioning"]
    assert c["omega_rad_s"] * c["dt_max"] == pytest.approx(c["omega_dt_at_dt_max"], rel=1e-6)
    assert set(p["source"]) >= {"tab_K", "tab_stop", "tab_armature", "tab_damping", "plug_mass", "latch_solref"}
    info = e["info"]
    assert sorted(info["seat_plug_pos"]) == ["1", "2", "3", "4", "5"]
    assert info["seat_travel_m"] == pytest.approx(0.022)


def test_mjcf(v):
    """The hinge as ContactBench's, the plug / tab pair excluded through the masks, the latch geoms' solref."""
    slot, sg = _geoms(v.file("slot"))
    plug, pg = _geoms(v.file("plug"))
    for root in (slot, plug):
        assert root.find("contact") is None or root.find("contact/exclude") is None
    assert slot.find(".//joint") is None and slot.find(".//freejoint") is None
    assert plug.find(".//freejoint").get("name") == "plug_free"
    hinge = plug.find(".//body[@name='plug_tab']/joint")
    c = v.params["conditioning"]
    assert hinge.get("name") == "tab" and hinge.get("type") == "hinge" and hinge.get("axis") == "-1 0 0"
    assert float(hinge.get("stiffness")) == 0.72
    assert [float(x) for x in hinge.get("range").split()] == pytest.approx(list(E.TAB_LIMIT))
    assert float(hinge.get("armature")) == pytest.approx(c["armature"], rel=1e-4)
    assert float(hinge.get("damping")) == pytest.approx(c["damping"], rel=1e-4)
    tab = [n for n in pg if n.startswith("tab_")]
    body = [n for n in pg if n.startswith("plug_")]
    assert len(tab) == 3 and len(body) == 4

    def bits(g):
        return int(g.get("contype", "1")), int(g.get("conaffinity", "1"))
    for a in tab:
        for b in body:
            (ta, ca), (tb, cb_) = bits(pg[a]), bits(pg[b])
            assert ta & cb_ == 0 and tb & ca == 0, (a, b)
    for name, g in {**sg, **pg}.items():
        assert bits(g) != (0, 0), name            # Genesis would take a mask-less collision geom for a visual one
    latch = [n for n in sg if n.split("_", 1)[1] in E.LATCH_INSERT_PIECES] + tab
    assert len(latch) == 5 * 3 + 3
    for n in latch:
        assert ({**sg, **pg}[n].get("solref") == E.latch_solref()), n
    assert all(g.get("solref") is None for n, g in sg.items() if n not in latch)


def test_collision_meshes(v):
    """Every collision mesh is a convex hull under Genesis's 500-face decimation threshold."""
    meshes = sorted((v.file("plug").parent / "meshes" / "collision").rglob("*.obj"))
    assert len(meshes) == 7 + 5 + 9
    for f in meshes:
        m = trimesh.load(f, force="mesh")
        assert len(m.faces) <= 500, f
        assert m.volume / m.convex_hull.volume > 0.9999, f       # convex up to the OBJ's 0.01 um rounding


# ── geometry against ContactBench's docstring ────────────────────────────────────────────────────────────────────
def test_measure():
    m = E.measure()
    assert m["pockets_x_mm"] == [[-36.0, -24.0], [-21.0, -9.0], [-6.0, 6.0], [9.0, 21.0], [24.0, 36.0]]
    assert m["pocket_z_mm"] == [8.1, 26.0] and m["mouth_y_mm"] == 16.25
    ins = m["insert"]
    assert (ins["floor_z_mm"], ins["back_wall_y_mm"], ins["lip_bottom_z_mm"]) == (11.6, 1.25, 20.3)
    assert ins["roof_z_mm_at_y"]["3"] == 20.3 and ins["roof_z_mm_at_y"]["6.65"] == 20.3
    assert ins["roof_z_mm_at_y"]["16.2"] == pytest.approx(22.86, abs=0.02)
    assert ins["lip_x_mm"] == [-5.8, -3.5, 3.5, 5.8]
    assert ins["lip_inner_face_y_mm_at_z"]["20.4"] == pytest.approx(14.41, abs=0.005)
    assert ins["lip_inner_face_y_mm_at_z"]["22.2"] == pytest.approx(13.81, abs=0.005)
    pl = m["plug"]
    assert pl["width_x_mm"] == [-20.5, -9.5] and pl["nose_z_mm"] == [11.6, 18.6] and pl["rear_z_mm"] == [10.1, 18.6]
    assert (pl["nose_y_mm"], pl["tail_end_y_mm"]) == (23.25, 56.25)
    assert pl["rear_front_y_mm"] == pytest.approx(38.6, abs=0.01)
    tb = m["tab"]
    assert tb["slope_deg"] == pytest.approx(20.0, abs=0.01)
    assert tb["thickness_vertical_mm"] == pytest.approx(1.064, abs=0.001)
    assert tb["thickness_normal_mm"] == pytest.approx(1.0, abs=0.001)
    assert tb["wide_x_mm"] == [-20.5, -9.5] and tb["narrow_x_mm"] == [-18.0, -12.0]
    assert tb["shoulder_y_mm"] == pytest.approx(34.99, abs=0.01)
    assert tb["notch_y_mm"] == pytest.approx(26.17, abs=0.01)
    assert tb["pivot_yz_mm"] == pytest.approx([26.00, 19.07], abs=0.005)
    assert (m["clearance_x_per_side_mm"], m["clearance_above_nose_mm"]) == (0.5, 1.7)


def test_seat_travel():
    """The collision hulls seat the plug after ContactBench's 22.0 mm of travel from its CAD pose."""
    assert E.seat_travel() == pytest.approx(0.022, abs=1e-5)


def test_latch_kinematics():
    """The rigid tab against the slot's hulls: ContactBench's numbers from the exact CAD sections."""
    k = E.latch_kinematics()
    ref = P.REFERENCE_KINEMATICS
    for key, tol in (("first_contact_mm_from_seat", 0.06), ("max_deg", 0.1), ("snap_at_mm_from_seat", 0.06),
                     ("seat_deg", 0.05), ("stop_deg", 0.05), ("withdrawal_play_mm", 0.06), ("tab_deg_at_play", 0.1)):
        assert k[key] == pytest.approx(ref[key], abs=tol), key


# ── Genesis ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_tab_law(dt):
    """A hinge torque ramped to 0.32 N.m and back, without contact: the stiffness, the stop, the conditioning."""
    r = P.tab_law(dt=dt)
    assert r["finite"]
    assert r["K_fit"] == pytest.approx(E.KE_TAB, rel=0.02)
    assert r["angle_at_T_max_deg"] == pytest.approx(r["stop_deg"], abs=0.3)
    assert abs(r["rest_deg_after"]) < 0.1
    # the conditioned hinge rings at omega = 250 rad/s, 0.52 of critical (the explicit spring shifts both at 2 ms)
    assert r["omega_rad_s"] == pytest.approx(r["omega_expected"], rel=0.12)
    assert r["zeta"] == pytest.approx(r["zeta_expected"], rel=0.15)


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_settle(dt):
    """A free plug left seated in port 3 comes to rest on its catch (ContactBench: 0.77 mm out, tab 3.5 deg)."""
    r = P.settle(dt=dt)
    assert r["finite"] and r["at_rest"]
    assert r["backed_off_mm"] == pytest.approx(P.REFERENCE["seated_backed_off_mm"], abs=0.15)
    assert r["tab_deg"] == pytest.approx(P.REFERENCE["seated_tab_deg"], abs=0.75)
    assert abs(r["lateral_mm"]) < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_check(dt):
    """Load + settle of each role (the plug on a plane, a cube on the slot) and of the seated plug."""
    r = P.check(dt=dt)
    assert r["plug"]["pass"], r["plug"]
    assert r["slot"]["pass"], r["slot"]
    assert r["seated"]["pass"], r["seated"]


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_insert(dt):
    """ContactBench's probe sequence (frame-averaged force): seated, snapped, held at 10 N and 30 N, released when
    pressed, re-latched; the forces within the deviations the report explains (rigid kinematics: +13 % at the peak)."""
    r = P.insert(dt=dt)
    ref = P.REFERENCE
    assert r["pass"], r
    assert r["depth_seated_mm"] == pytest.approx(ref["depth_seated_mm"], abs=0.1)
    assert r["tab_max_deg"] == pytest.approx(ref["tab_max_deg"], abs=0.6)
    assert r["tab_seated_deg"] == pytest.approx(ref["tab_seated_deg"], abs=0.5)
    assert r["snap_mm_before_seat"] == pytest.approx(ref["snap_mm_before_seat"], abs=0.15)
    assert r["contact_at_depth_mm"] == pytest.approx(ref["contact_at_depth_mm"], abs=0.2)
    assert r["peak_N"] == pytest.approx(ref["peak_N"], rel=0.2)
    assert r["light_rise_mm"] == pytest.approx(ref["light_rise_mm"], abs=0.1)
    assert r["strong_held_N"] == pytest.approx(30.0, abs=0.5)
    assert r["strong_rise_mm"] == pytest.approx(ref["strong_rise_mm"], abs=0.15)
    assert r["press_tab_deg"] == pytest.approx(ref["press_tab_deg"], abs=0.3)
    assert r["released"] and r["relatched"]
    # the latch stroke: the frame-averaged force at depth, 6 to 13 mm (ContactBench 11.6 .. 7.8 N)
    f = r["force_at_depth_N"]
    rel = np.array([f[k] / ref["force_at_depth_N"][k] - 1.0 for k in ("6mm", "8mm", "10mm", "11mm", "12mm", "13mm")])
    assert abs(rel.mean()) < 0.10, rel
    assert np.abs(rel).max() < 0.25, rel
    assert r["instantaneous"]["zero_force_fraction_6_12mm"] < 0.1
    assert math.isfinite(r["min_N"]) and r["min_N"] < 0.0
