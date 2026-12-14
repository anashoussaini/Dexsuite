"""Insertion family (ContactBench kit) in Genesis 0.4.3: the outlet with charging blocks 1-5 (block 5 from the
website, ``kit.EXTRA``), the USB slot with USB sticks 1-4.

Reference values, from ContactBench's ``force_bench.kit.mechanisms.outlet`` / ``usb_slot`` (contactbench-sim
f51f6aa), its ``examples/force_response`` README and the paper (``probes_insertion.REFERENCE``):

* the pad model: protrusion = indent + 0.4 mm, ke 28000 / 41000 N/m fitted to measured insertion forces (0.4 / 0.85
  mm springs; 0.7 interpolated, 1 mm extrapolated), travel 3 mm, mu 0.4: sliding force 2 mu ke indent;
* the probe traces of the README figure: first contact 6.8 mm in, plateaus 9 / 21 / 28 / 36 N;
* the USB slot's jaws (66 N/mm, travel -0.2 / +1.2 mm) and its MEASURED probe (stick 1): sliding 10.4 / 20.6 /
  30.6 N, peaks 12.4 / 27.6 / 43.6 N, seated jaw opening 0.195 / 0.391 / 0.586 mm, an upside-down stick stopped
  1.5 mm in at the 15 N cap, the upright one seated 12 mm in.

Run: ``python -m pytest tests/contactbench/test_insertion.py`` (CPU backend; the Genesis probes are marked slow).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from scripts.assets.contactbench import probes_insertion as P  # noqa: E402
from scripts.assets.contactbench.mechanisms import outlet as O  # noqa: E402
from scripts.assets.contactbench.mechanisms import usb_slot as U  # noqa: E402

DTS = [1e-3, 2e-3]
BLOCKS = [f"charging_block_{k}" for k in (1, 2, 3, 4, 5)]
STICKS = [f"usb_stick_{k}" for k in (1, 2, 3, 4)]
BODY_BULGE = 0.5e-3         # the grips' CoACD fallback pieces (block 3: 0.49 mm), away from the prongs' base face


def _variant(asset, name=None):
    try:
        return cb.variant(asset, name)
    except KeyError:
        pytest.skip(f"{asset} not built")


def _bits(g):
    return int(g.get("contype", "1")), int(g.get("conaffinity", "1"))


def _collide(a, b):
    (ta, ca), (tb, cb_) = _bits(a), _bits(b)
    return bool(ta & cb_ or tb & ca)


def _collision_geoms(body):
    return [g for g in body.findall("geom") if g.get("group") == "3"]


# ── the generated files ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", P.OUTLET_VARIANTS)
def test_outlet_entry(name):
    """ContactBench's pad model per variant, the conditioning, the seats of the five blocks."""
    v = _variant("outlet", name)
    p = v.params
    ref = O.spring_params(p["indent_mm"])
    assert p["ke_N_per_m"] == ref["ke_N_per_m"] and p["protrusion_mm"] == pytest.approx(p["indent_mm"] + 0.4)
    assert {0.4: 28000.0, 0.85: 41000.0}.get(p["indent_mm"], p["ke_N_per_m"]) == p["ke_N_per_m"]
    assert p["plateau_N"] == pytest.approx(2 * 0.4 * p["ke_N_per_m"] * p["indent_mm"] * 1e-3, rel=1e-3)
    assert (p["mu"], p["pad_travel_mm"], p["pad_mass_kg"], p["kd_contactbench"]) == (0.4, 3.0, 0.01, 15.0)
    c = p["conditioning"]
    arm, kd = O.pad_conditioning(p["ke_N_per_m"])
    assert c["pad_armature_kg"] == pytest.approx(arm, rel=1e-5) and p["kd"] == pytest.approx(kd, rel=1e-4)
    assert c["omega_dt_at_2ms"] == pytest.approx(O.OMEGA_DT, abs=1e-3)
    assert c["damping_ratio"] == pytest.approx(O.PAD_ZETA, abs=1e-3)
    assert v.joints == {"pad_wide": "pad_wide", "pad_narrow": "pad_narrow"} and v.dof_forces == {}
    seats = v.entry["info"]["seats"]
    assert sorted(seats) == BLOCKS
    assert [seats[b]["travel_mm"] for b in BLOCKS] == pytest.approx([20.0, 22.5, 20.0, 20.0, 20.0], abs=1e-3)
    assert [seats[b]["yaw_deg"] for b in BLOCKS] == [0.0, 0.0, 180.0, 180.0, 0.0]
    for b in BLOCKS:
        s = seats[b]
        assert s["pos_approach"][2] - s["pos_seat"][2] == pytest.approx(s["travel_mm"] * 1e-3, abs=1e-6)


@pytest.mark.parametrize("name", P.USB_VARIANTS)
def test_usb_entry(name):
    v = _variant("usb_slot", name)
    p = v.params
    assert (p["ke_N_per_m"], p["mu"], p["jaw_mass_kg"], p["kd_contactbench"]) == (66000.0, 0.4, 0.03, 60.0)
    assert p["jaw_travel_mm"] == pytest.approx([-0.2, 1.2])
    assert p["sliding_N"] == pytest.approx(2 * 0.4 * 66000 * p["indent_mm"] * 1e-3, rel=1e-3)
    arm, kd = U.jaw_conditioning(p["ke_N_per_m"])
    c = p["conditioning"]
    assert c["jaw_armature_kg"] == pytest.approx(arm, rel=1e-5) and p["kd"] == pytest.approx(kd, rel=1e-4)
    assert c["omega_dt_at_2ms"] == pytest.approx(U.OMEGA_DT, abs=1e-3)
    assert c["damping_ratio"] == pytest.approx(c["damping_ratio_contactbench"], abs=2e-3)   # ContactBench's 0.67
    assert v.joints == {"jaw_right": "jaw_right", "jaw_left": "jaw_left"} and v.dof_forces == {}
    info = v.entry["info"]
    assert (info["top_z"], info["seat_tip_z"], info["key_top_z"]) == pytest.approx((0.022, 0.010, 0.0205))
    assert info["entry_round_mm"] == pytest.approx(0.5, abs=0.01)
    for j in ("jaw_right", "jaw_left"):
        assert info["jaws"][j]["face_x_mm"] == pytest.approx(6.0 - p["indent_mm"], abs=1e-3)
        assert info["jaws"][j]["hull_reduced_mm"] <= 0.02            # the 500-face hull within TOL_CONTACT
    assert sorted(info["seats"]) == STICKS
    for s in STICKS:
        seat = info["seats"][s]
        assert seat["approach"]["pos"][2] - seat["seat"]["pos"][2] == pytest.approx(0.014, abs=1e-6)


@pytest.mark.parametrize("asset,name,springs", [("outlet", n, ("pad_wide", "pad_narrow")) for n in P.OUTLET_VARIANTS]
                         + [("usb_slot", n, ("jaw_right", "jaw_left")) for n in P.USB_VARIANTS])
def test_mjcf(asset, name, springs):
    """Each spring a slide joint with ContactBench's rate and travel and explicit conditioning (no default armature);
    the springs excluded against the static body through the contact masks; a free plug collides with them."""
    v = _variant(asset, name)
    root = ET.parse(v.file()).getroot()
    assert root.find("contact") is None or root.find("contact/exclude") is None
    static = root.find("worldbody/body")
    assert static.find("joint") is None and static.find("freejoint") is None
    c = v.params["conditioning"]
    arm = c.get("pad_armature_kg", c.get("jaw_armature_kg"))
    lo, hi = (0.0, 3.0) if asset == "outlet" else (-0.2, 1.2)
    plug = ET.Element("geom")                                  # a free plug's geom: the default masks
    for name_ in springs:
        body = static.find(f"body[@name='{name_}']")
        j = body.find("joint")
        assert (j.get("name"), j.get("type")) == (name_, "slide")
        assert float(j.get("stiffness")) == pytest.approx(v.params["ke_N_per_m"], rel=1e-5)
        assert float(j.get("armature")) == pytest.approx(arm, rel=1e-5)
        assert float(j.get("damping")) == pytest.approx(v.params["kd"], rel=1e-5)
        assert [float(x) * 1e3 for x in j.get("range").split()] == pytest.approx([lo, hi])
        # MuJoCo's body_simple shortcut (inertial at the body origin) would triple the contact regularisation
        assert np.linalg.norm([float(x) for x in body.find("inertial").get("pos").split()]) > 1e-6
        for g in _collision_geoms(body):
            assert _collide(g, plug), g.get("name")
            for sg in _collision_geoms(static):
                assert not _collide(g, sg), (g.get("name"), sg.get("name"))
    meshes = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    for g in root.iter("geom"):
        if g.get("group") == "3":
            assert _bits(g) != (0, 0), g.get("name")       # Genesis would take a mask-less collision geom for a visual
            assert g.get("solimp") == "0.99 0.99 0.001 0.5 2" and float(g.get("friction").split()[0]) == 0.4
            if g.get("type") == "mesh":                    # Genesis decimates a collision mesh over 500 faces
                f = v.file().parent / "meshes" / meshes[g.get("mesh")]
                assert sum(1 for ln in f.read_text().splitlines() if ln.startswith("f ")) <= 500, f


@pytest.mark.parametrize("slug", BLOCKS + STICKS)
def test_plug_files(slug):
    """The free plugs collide as the custom convex shapes of parts/<slug>.py (no CoACD), under 500 faces each."""
    import trimesh

    v = _variant(slug)
    assert v.kind == "free" and v.entry["bodies"][slug]["fixed"] is False
    root = ET.parse(v.file()).getroot()
    body = root.find("worldbody/body")
    assert body.find("freejoint") is not None and body.find("joint") is None
    geoms = _collision_geoms(body)
    assert geoms and all(_bits(g) != (0, 0) for g in geoms)
    meshes = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    for g in geoms:
        if g.get("type") == "mesh":
            f = v.file().parent / "meshes" / meshes[g.get("mesh")]
            assert "_custom" in str(f), f
            m = trimesh.load(f, force="mesh")
            assert len(m.faces) <= 500, f
            assert m.volume / m.convex_hull.volume > 0.999, f


def test_block5_source():
    """Charging block 5 is not in the sim kit: the vendored STL is the website's file of ``kit.EXTRA`` (SHA-256), the
    manifest says where it comes from, its mass is the print estimate of the CAD, and it has block 1's sim settings
    and seat (the same blades)."""
    import hashlib

    import trimesh

    from scripts.assets.contactbench import kit as K

    v = _variant("charging_block_5")
    a = cb.manifest()["assets"]["charging-block-5"]
    ex = K.EXTRA["charging-block-5"]["parts"][0]
    f = K.EXTRA_DIR / ex["file"]
    src = a["source"]["files"][0]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == ex["sha256"] == src["sha256"]
    assert src["url"] == ex["url"] and src["url"].startswith(K.SITE) and src["file"].endswith("kit_extra/" + ex["file"])
    assert a["sim"] == cb.manifest()["assets"]["charging-block-1"]["sim"]
    mesh = trimesh.load(f, force="mesh", process=True)
    mesh.apply_scale(1e-3)
    assert v.entry["bodies"]["charging_block_5"]["mass"] == pytest.approx(K.print_mass(mesh), rel=1e-9)
    seats = _variant("outlet").entry["info"]["seats"]
    for k in ("yaw_deg", "quat_wxyz", "pos_approach", "pos_seat", "travel_mm", "stop", "blade_play_mm", "blade_slots"):
        assert seats["charging_block_5"][k] == seats["charging_block_1"][k], k


# ── geometry against the CAD ─────────────────────────────────────────────────────────────────────────────────────
def test_outlet_shell():
    """The shell's primitives as measured on the CAD (outlet.py docstring)."""
    info = _variant("outlet").entry["info"]
    assert (info["face_z"], info["plate_bottom_z"]) == pytest.approx((0.0225, 0.0205))
    assert info["slots"]["pad_wide"]["size_mm"] == pytest.approx([9.0, 2.5], abs=1e-3)
    assert info["slots"]["pad_narrow"]["size_mm"] == pytest.approx([6.9, 2.5], abs=1e-3)
    assert info["entry_round_mm"] == pytest.approx(0.5, abs=0.01)
    gh = info["ground_hole"]
    assert (gh["r"], gh["floor_z"]) == pytest.approx((0.0025, 0.004), abs=2e-6)
    # the slots' centres 13.3 mm apart (the blades 13.0): 0.4 mm from each blade of a centred block to its outer wall
    sep = info["slots"]["pad_narrow"]["center"][1] - info["slots"]["pad_wide"]["center"][1]
    assert sep == pytest.approx(0.0133, abs=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("slug", BLOCKS + STICKS)
def test_plug_shapes(slug):
    """The custom collision shapes cover the CAD part (every surface point within 0.25 mm of a piece, or inside one)
    and the contact pieces (prongs, plug shell) bulge less than 0.02 mm past it (the grip pieces, CoACD where a
    cross-section is not convex, up to 0.5 mm: block 3's, away from the prong face; the seats are checked by
    ``test_outlet_seat``); no piece over 500 faces (Genesis
    would decimate it), the reduction of the larger hulls within the piece's tolerance.  Distances in millimetres
    (``trimesh``'s closest-point query snaps to vertices on sub-millimetre triangles in metres)."""
    import trimesh

    from scripts.assets.contactbench import kit as K
    from scripts.assets.contactbench.mechanisms import _insertion_geom as G

    a = K.load_kit()[slug.replace("_", "-")]
    part = a.parts({})[0]
    fn = G.charger_shapes if slug.startswith("charging") else G.usb_shapes
    shapes = fn(part)
    mesh = part.mesh()
    pieces = [G.shape_mesh(s) for s in shapes]
    pts, _ = trimesh.sample.sample_surface(mesh, 3000, seed=0)
    pts = pts * 1e3
    d = np.full(len(pts), np.inf)
    for pc in pieces:
        pc = pc.copy()
        pc.apply_scale(1e3)
        inside = G.winding(pc, pts) > 0.5
        _, dd, _ = trimesh.proximity.closest_point(pc, pts)
        d = np.minimum(d, np.where(inside, 0.0, dd))
    assert np.mean(d <= G.TOL_BODY * 1e3) > 0.999
    for s, pc in zip(shapes, pieces):
        tol = G.TOL_BODY if "body" in s["name"] else G.TOL_CONTACT
        assert len(pc.faces) <= G.MAX_FACES, s["name"]
        assert s.get("reduced_mm", 0.0) <= tol * 1e3, s["name"]
        assert G.bulge(mesh, pc, n=1500) <= (BODY_BULGE if "body" in s["name"] else tol) + 5e-6, s["name"]


# ── Genesis ──────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_pad_law(dt):
    """A force ramped on the pads past their stop and back, no contact: ContactBench's rate, stop and rest; the
    conditioned pad's release follows its spring-mass-damper."""
    r = P.pad_law("f0p85", dt)
    assert r["finite"]
    for j in ("pad_wide", "pad_narrow"):
        assert r[j]["ke_fit"] == pytest.approx(r["ke"], rel=0.02)
        assert r[j]["q_max_mm"] == pytest.approx(3.0, rel=0.03)
        assert abs(r[j]["q_rest_end_mm"]) < 0.01
    assert r["release"]["rms_err_over_from"] < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_jaw_law(dt):
    r = P.jaw_law("f0p4", dt)
    assert r["finite"]
    for j in ("jaw_right", "jaw_left"):
        assert r[j]["ke_fit"] == pytest.approx(66000.0, rel=0.02)
        assert r[j]["q_max_mm"] == pytest.approx(1.2, rel=0.03)
        assert abs(r[j]["q_rest_end_mm"]) < 0.01
    assert r["release"]["rms_err_over_from"] < 0.06


@pytest.mark.slow
@pytest.mark.parametrize("block", [3, 5])
@pytest.mark.parametrize("variant", ["f0p4", "f0p85"])
@pytest.mark.parametrize("dt", DTS)
def test_outlet_insert(variant, dt, block):
    """ContactBench's outlet probe (block 3, and block 5, on a rail, 10 mm/s): first contact 6.8 mm in, the plateau
    within 10 % of 2 mu ke indent and of the README traces, the pads opened by the indent."""
    r = P.outlet_insert(variant, block, dt)
    ref = P.REFERENCE["outlet"][variant]
    assert r["finite"] and r["reached_stroke"]
    assert r["contact_depth_mm"] == pytest.approx(P.REFERENCE["outlet"]["contact_depth_fig_mm"], abs=0.3)
    assert r["plateau_N"] == pytest.approx(r["plateau_ref_N"], rel=0.10)
    assert r["plateau_N"] == pytest.approx(ref["plateau_fig_N"], rel=0.10)
    assert np.mean(r["pad_open_over_indent"]) == pytest.approx(1.0, abs=0.06)
    assert r["peak_10ms_N"] < 1.5 * ref["peak_fig_N"]


@pytest.mark.slow
@pytest.mark.parametrize("block", [1, 2, 3, 4, 5])
def test_outlet_seat(block):
    """Each block driven past its seat with an 80 N clamp stops on the CAD seat (prong base on the face, or block 2's
    ground pin on the hole's floor)."""
    r = P.outlet_insert("f0p85", block, 1e-3, seat=True)
    assert r["finite"] and r["seated"], r


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["f0p2", "f0p6"])
@pytest.mark.parametrize("dt", DTS)
def test_usb_insert(variant, dt):
    """ContactBench's USB probe sequence: the upside-down stick stops on the key (1.5 mm in at the 15 N cap), the
    upright one slides in and seats 12 mm in; sliding force within 10 % of ContactBench's MEASURED, the seated jaws
    opened by the indent."""
    r = P.usb_insert(variant, 1, dt)
    ref = P.REFERENCE["usb_slot"][variant]
    assert r["pass"], r
    assert r["upside_down"]["tip_depth_mm"] == pytest.approx(1.5, abs=0.15)
    assert r["tip_depth_end_mm"] == pytest.approx(12.0, abs=0.3)
    assert r["sliding_N"] == pytest.approx(ref["sliding_N"], rel=0.10)
    assert np.mean(r["jaw_open_seated_mm"]) == pytest.approx(ref["jaw_open_mm"], rel=0.05)
    assert r["peak_10ms_N"] < 1.6 * ref["peak_N"]


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_free_plugs_settle(dt):
    """Free plugs left in their seats (gravity): the pads / jaws close on them at their indent (no sink into a light
    free plug at its file mass)."""
    for block in (3, 5):
        r = P.outlet_hold("f0p85", block, dt)
        assert r["finite"] and np.mean(r["open_over_indent"]) == pytest.approx(1.0, abs=0.02), block
    r = P.usb_hold("f0p4", 1, dt, mass=0.015)
    assert r["finite"] and np.mean(r["open_over_indent"]) == pytest.approx(1.0, abs=0.02)


@pytest.mark.slow
@pytest.mark.parametrize("dt", DTS)
def test_check(dt):
    """Load + settle (scripts/assets/contactbench/check.py) of both mechanisms and the nine plugs."""
    import genesis as gs

    from scripts.assets.contactbench import check as C

    P.init("cpu")
    for asset in ("outlet", "usb_slot", *BLOCKS, *STICKS):
        r = C.check_one(gs, asset, cb.variant(asset).name, None, dt)
        assert r["pass"], r
