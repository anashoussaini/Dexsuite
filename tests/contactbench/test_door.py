"""Door family (ContactBench kit: lock module, door, keys) in Genesis 0.4.3.

Reference values:
* ContactBench's lock-module model (``force_bench.kit.mechanisms.lock_module``): rack travel per radian r (16 / 8 /
  5.333 / 4 mm from the CAD pinions), stop = 25.01 mm / r, jamb clear = 24.49 mm / r, the friction spring's 1.25 N
  (0.02 N.m at r = 16 mm: ContactBench's estimate), read from the generated manifest;
* ContactBench's door (``door``): print masses spread over the leaf's shapes (the weight moment against the hinge
  angle), hinge damping 0.15 N.m.s/rad, the bolts' engagement (latch 15.24 mm, deadbolt 24.49 mm), the door probe
  (1.5 N.m: locked < 0.6 deg, opens when both bolts are withdrawn, falls shut, relocks) and the key task's success
  (the leaf lifts >= 5 deg under the same torque once the key has turned the deadbolt past the jamb);
* the CAD: the bolts' free play (roof gap / lever arm), the keyway (key 1 seats 25.5 mm deep, keys 2 / 3 do not
  fit).

Run: ``python -m pytest tests/contactbench/test_door.py`` (CPU backend; the probes are marked slow).
"""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from scripts.assets.contactbench import probes_door as PD  # noqa: E402
from scripts.assets.contactbench.mechanisms import lock_module as LM  # noqa: E402

LOCKS = {"u90": (16.0, 89.56, 87.70), "u180": (8.0, 179.12, 175.40), "u270": (16.0 / 3.0, 268.68, 263.10),
         "u360": (4.0, 358.24, 350.80)}         # r [mm/rad], stop [deg], jamb clear [deg] (ContactBench's table)
DEFAULT_DOOR = "s5-u60-knob1d55-u90"


def _kit_or_skip():
    from scripts.assets.contactbench import kit as kitmod

    try:
        return kitmod.load_kit()
    except FileNotFoundError as e:
        pytest.skip(str(e))


# ── manifest / files ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("lock", list(LOCKS))
def test_lock_params(lock):
    r_mm, stop_deg, clear_deg = LOCKS[lock]
    v = cb.variant("lock_module", lock)
    p = v.params
    assert p["travel_per_rad_mm"] == pytest.approx(r_mm, abs=1e-4)
    assert p["stop_deg"] == pytest.approx(stop_deg, abs=0.01)
    assert p["jamb_clear_deg"] == pytest.approx(clear_deg, abs=0.01)
    assert p["friction_N"] == 1.25 and p["friction_torque_Nm"] == pytest.approx(1.25 * r_mm * 1e-3)
    root = ET.parse(v.file()).getroot()
    joints = {j.get("name"): j for j in root.iter("joint") if j.get("type")}
    lo, hi = (float(x) for x in joints["plug"].get("range").split())
    assert math.degrees(-lo) == pytest.approx(stop_deg, abs=0.01)
    assert hi == pytest.approx(0.33 / r_mm, rel=1e-4)                    # the deadbolt's extend slack
    assert float(joints["deadbolt"].get("frictionloss")) == 1.25
    eq = root.find("equality").find("joint")
    assert float(eq.get("polycoef").split()[1]) == pytest.approx(-r_mm * 1e-3, rel=1e-4)   # r to 4 decimals (CB)


def test_door_variants():
    names = PD.door_variants()
    assert len(names) == 3 * 5 * 8 + 3
    assert cb.variant("door").entry["variant"] == DEFAULT_DOOR
    assert PD.door_variant().name == DEFAULT_DOOR
    assert PD.door_variant("u270").name == "s5-u60-knob1d55-u270"            # partial slugs: defaults fill in
    assert PD.door_variant("s10-handle2").name == "s10-u60-handle2-u90"
    v = PD.door_variant("s7p5-u72-handle2")
    assert v.params["doorknob_module"]["pitch_radius_mm"] == 12.5 and v.dof_forces == {"knob": 0.25}
    assert v.entry["info"]["lock_module"]["stop_rad"] == pytest.approx(math.radians(89.56), abs=1e-4)
    for n in names:
        assert (cb.ROOT / "door" / f"{n}.xml").exists(), n
    with pytest.raises(KeyError):
        PD.door_variant("s10-u60-handle2-u180")                             # not a ContactBench task configuration


def _colliding_body_pairs(path):
    """Body pairs of one MJCF file whose collision geoms' contype / conaffinity let them touch (at least one of the
    two bodies moving)."""
    root = ET.parse(path).getroot()
    bodies = {}

    def walk(el):
        for b in el.findall("body"):
            geoms = [(int(g.get("contype", 1)), int(g.get("conaffinity", 1))) for g in b.findall("geom")]
            bodies[b.get("name")] = (b.find("joint") is not None, [g for g in geoms if g != (0, 0)])
            walk(b)

    walk(root.find("worldbody"))
    pairs = set()
    for (a, (ma, ga)), (b, (mb, gb)) in itertools.combinations(bodies.items(), 2):
        if (ma or mb) and any((x[0] & y[1]) or (y[0] & x[1]) for x in ga for y in gb):
            pairs.add(tuple(sorted((a, b))))
    return pairs, root


@pytest.mark.parametrize("name", [DEFAULT_DOOR, "s10-u80-handle1-u90", "s5-u60-knob1d55-u360"])
def test_door_contact_policy(name):
    """Inside the file only the bolts touch their pockets (ContactBench's filters, encoded as masks)."""
    pairs, root = _colliding_body_pairs(cb.ROOT / "door" / f"{name}.xml")
    assert pairs == {("latch", "strike_latch"), ("deadbolt", "strike_deadbolt")}
    assert root.find("contact") is None or root.find("contact").find("exclude") is None


def test_lock_contact_policy():
    pairs, _ = _colliding_body_pairs(cb.variant("lock_module", "u90").file())
    assert pairs == set()                                                 # the key is another entity


def test_keyway_pieces():
    pieces = LM.keyway_pieces()                                           # raises if a piece enters the keyway
    assert len(pieces) == len(LM.KEYWAY_WALLS)
    kit = _kit_or_skip()
    asset = kit["lock-module"]
    from scripts.assets.contactbench.build import all_choices

    for choice in all_choices(asset):
        plug = next(p for p in asset.parts(choice) if p.name.startswith("gear_"))
        assert LM.check_keyway(plug) < 0.01


def test_key_1_blade():
    """Key 1's blade pieces follow the CAD profile and keep the keyway's clearance when seated."""
    from scripts.assets.contactbench.parts import key_1

    kit = _kit_or_skip()
    r = key_1.check(kit["key-1"].parts()[0])
    assert r["profile_dev_mm"] < 0.05
    assert r["profile_cover_min"] > 0.999
    assert 0.2 < r["keyway_clearance_mm"] < 0.3
    assert r["seated_tip_z_mm"] == pytest.approx(LM.KEYWAY_FLOOR_Z_MM, abs=0.05)
    assert set(r["pieces"]) == set(key_1.BLADE_REGIONS)
    assert r["keyway_play_deg"] == pytest.approx([3.21, 3.32], abs=0.02)


def test_door_leaf_inertia():
    v = PD.door_variant()
    p = v.params
    assert p["leaf_mass_kg"] == pytest.approx(0.3589, abs=5e-4)          # panel + housings + springs (print masses)
    assert p["hinge_kd"] == 0.15 and p["hinge_open_limit_deg"] == 100.0


# ── probes (simulation) ──────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.slow
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
@pytest.mark.parametrize("lock", list(LOCKS))
def test_lock_law(lock, dt):
    """ContactBench's lock probe (plug turned at 60 deg/s past the stop and back): ratio, stop, jamb-clear angle and
    friction torque of the variant."""
    r = PD.lock_plug(lock, dt=dt)
    assert r["pass"], r["checks"]
    assert r["deadbolt_mm_per_rad"] == pytest.approx(r["travel_per_rad_mm"], rel=0.005)
    assert r["stop_deg"] == pytest.approx(r["stop_cad_deg"], rel=0.01)
    assert r["deadbolt_clears_jamb_at_deg"] == pytest.approx(r["jamb_clear_cad_deg"], rel=0.03)
    assert r["friction_torque_Nm"] == pytest.approx(r["expected_friction_torque_Nm"], rel=0.03)
    assert r["gear_slip_max_mm"] < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("name,dt", [(DEFAULT_DOOR, 1e-3), (DEFAULT_DOOR, 2e-3), ("s5-u60-knob1d55-u360", 2e-3),
                                     ("s10-u40-knob2d50-u90", 2e-3)])
def test_door_probe(name, dt):
    """ContactBench's door probe; the locked leaf moves by the bolts' CAD free play only."""
    r = PD.door(name, dt=dt)
    assert r["pass"], r["checks"]
    assert r["locked_both_bolts_deg"] == pytest.approx(r["free_play_latch_deg"], abs=0.05)
    assert r["locked_deadbolt_only_deg"] == pytest.approx(r["free_play_deadbolt_deg"], abs=0.05)
    assert r["relocked_deg"] == pytest.approx(r["free_play_latch_deg"], abs=0.05)
    assert r["opened_unlocked_deg"] >= 15.0


@pytest.mark.slow
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
def test_door_law(dt):
    """The hinge without bolt contact: the holding torque against the weight moment of the print masses (CAD centres
    of mass) at 5-50 deg, and the hinge damping from the two strokes."""
    r = PD.door_law(dt=dt)
    assert r["pass"], r["checks"]
    assert r["weight_moment_rel_err_max"] < 0.02
    assert r["hinge_damping_fit"] == pytest.approx(r["hinge_damping"], rel=0.05)


@pytest.mark.slow
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
@pytest.mark.parametrize("name,bolt", [(DEFAULT_DOOR, "latch"), ("s5-u40-knob1d55-u90", "latch"),
                                       (DEFAULT_DOOR, "deadbolt"), ("s5-u60-knob1d55-u360", "deadbolt")])
def test_door_unlatch(name, bolt, dt):
    """One bolt holds the pulled leaf and lets it go when the spindle has retracted it past the jamb."""
    r = PD.door_unlatch(name, dt=dt, bolt=bolt)
    assert r["pass"], r["checks"]
    assert r["held_deg"] == pytest.approx(r["free_play_deg"], abs=0.05)
    assert r["spindle_deg_at_free"] == pytest.approx(r["jamb_clear_deg"], rel=0.03)
    assert r["bolt_retracted_mm_at_free"] == pytest.approx(r["jamb_clear_mm"], abs=0.3)


@pytest.mark.slow
@pytest.mark.parametrize("key", ["key-1", "key-2", "key-3"])
def test_key_insert(key):
    r = PD.key_insert("u90", dt=2e-3, key=key)
    assert r["pass"], r["checks"]
    if key == "key-1":
        assert r["final_depth_mm"] == pytest.approx(LM.KEY_SEAT_MM, abs=0.1)
        assert r["drive_force_N_median_inserting"] == pytest.approx(r["carried_weight_N"], abs=0.01)   # free fit
        assert r["plug_deg_max"] < 0.5
    else:
        assert r["max_depth_mm"] < 1.0


@pytest.mark.slow
@pytest.mark.parametrize("dt", [1e-3, 2e-3])
@pytest.mark.parametrize("lock", ["u90", "u360"])
def test_key_turn(lock, dt):
    """Key 1 turns the plug through the keyway contact: the drive torque is the lock's friction torque."""
    r = PD.key_turn(lock, dt=dt)
    assert r["pass"], r["checks"]
    assert r["friction_torque_Nm"] == pytest.approx(r["expected_friction_torque_Nm"], rel=0.03)
    assert r["deadbolt_max_mm"] >= r["jamb_clear_mm"]
    assert r["lost_motion_deg"] == pytest.approx(r["keyway_play_cad_deg"], rel=0.03)     # the blade's CAD play


@pytest.mark.slow
@pytest.mark.parametrize("lock", ["u90", "u270"])
def test_door_key(lock):
    """ContactBench's key task and its success test (the leaf lifts >= 5 deg) with a free key 1 in the door."""
    r = PD.door_key(lock, dt=2e-3)
    assert r["pass"], r["checks"]
    assert r["locked_deg"] == pytest.approx(r["free_play_deadbolt_deg"], abs=0.05)
    assert r["turn_torque_Nm"] == pytest.approx(r["friction_torque_Nm"], rel=0.05)
    assert r["opened_deg"] >= 10.0


@pytest.mark.slow
@pytest.mark.parametrize("name", [DEFAULT_DOOR, "s10-u80-handle2-u90", "s5-u60-knob1d55-u360"])
def test_door_settles(name):
    r = PD.settle(name, dt=2e-3)
    assert r["pass"], r["joints"]
    assert r["vel_max"] < 1.0                                             # nothing flung
