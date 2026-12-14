"""Door (``door``): the frame, the leaf on its hinge, the doorknob module and the lock module, lying flat on the table.

A port of ``force_bench.kit.mechanisms.door`` (contactbench-sim) to MJCF; its docstring has the CAD measurements.
Door CAD frame (= the file's frame): the door lies flat, the frame's bottom at z = 0, z up; the leaf (228 x 224 x
14.5 mm, z 17.5..32) nests in the frame; its hinge pin is the x axis through (y 122.0, z 22.47) mm (CAD hole centres);
the strike jamb (``door_frame_1``, y -127..-97.5) holds both strike pockets, its face at y = -97.51.  Opening LIFTS the
strike edge: a negative rotation of ``hinge`` about +x.

Bodies and joints:

    frame             static root body: both frame rails (drawn; CoACD pieces collide with the world, a robot ...)
    strike_latch      static, on the frame: the latch pocket's walls (five boxes, mouth open toward the leaf)
    strike_deadbolt   static, on the frame: the deadbolt pocket's walls
    leaf              a second root body, hinge ``hinge`` about +x through the pin, limits [-100 deg, 0] (the closed
                      stop is the limit: the CAD has no ledge under the strike edge), damping 0.15 N.m.s/rad; the leaf
                      panel collides as CoACD pieces; it carries the housings of both modules
    knob, latch       the doorknob module (``doorknob_module.add_module``) at (38.85, -49.75, 2.5) mm; joints ``knob``,
                      ``latch``, equality ``gear`` (solimp 0.999 here, as the lock's: see the deviations); the latch
                      collides as the convex hull of its bolt (below)
    plug, deadbolt    the lock module (``lock_module.add_module``) at (-60.65, -49.75, 7.5) mm turned -90 deg about z
                      (plug +z, deadbolt toward -y); joints ``plug``, ``deadbolt``, equality ``lock_gear``

The frame and the leaf are separate root bodies so Genesis does not filter the bolts against the pocket walls as
pairs that touch in the rest pose (it does so inside one kinematic tree).

Strike pockets (CAD free volumes of ``door_frame_1``, mm; ContactBench's analytic walls, 6 mm thick):

    latch      x 27.86..49.84   y -114.0..-97.5   z 8.00..24.25 (roof +0.25, see deviations)   bolt 20.3 x 15.5
    deadbolt   x -76.64..-44.66 y -123.0..-97.5   z 12.76..24.74                                 bolt 29.4 x 9.7

Engagement at rest (bolt tip beyond the jamb face): latch 15.24 mm (of 15.44 mm of travel), deadbolt 24.49 mm (of
25.01 mm).  The latch's CoACD pieces bulge 0.43-0.50 mm, more than the 0.25 mm between its top face and the pocket
roof, so here the latch collides as the convex hull of its bolt (the latch part for y <= -40 mm, module CAD frame: a
convex slab, hull volume = material volume within 0.01 %); the deadbolt's bolt is a CAD hull in the lock module.

Contact policy (ContactBench's): the leaf and the housings are filtered against the frame and the pockets; the knob,
latch, plug and deadbolt against the leaf and the frame; the knob and plug against every pocket; the latch against
the deadbolt pocket and the deadbolt against the latch pocket; the doorknob's movers against the lock's and the other
way round.  What collides inside the file: latch / latch pocket and deadbolt / deadbolt pocket; the frame, leaf, knob
grip and key keyway collide with other entities (robot, table, key).

Masses: the kit's print estimates; the leaf carries the panel, both housings and both springs (ContactBench sums
their print masses and spreads them over the leaf's shapes at one density, as here: ``mjcf.inertial``).

Variants: the door has no variation axes of its own; its modules have (doorknob: 3 springs x 5 unlock angles x
8 grips = 120; lock: 4).  The files are the ContactBench door tasks' configurations (appendix tasks 27-29):

    every doorknob variant with the 90 deg lock     120   (tasks 28 / 29 run them with the lock parked)
    the default doorknob with each other lock         3   (task 27, the key task, parks the doorknob)

Name: ``<doorknob slug>-<lock slug>``, e.g. ``s5-u60-knob1d55-u90``, ``s5-u60-knob1d55-u270``.  The two ``u``
tokens never clash (doorknob 40..80 deg, lock 90..360 deg).  Default ``s5-u60-knob1d55-u90``: ContactBench's
``DEFAULT_MODULES``.  ``build`` writes all 123 files and returns the default's manifest entry with the table
``door_variants`` {slug: the entries that differ}; build.py registers one variant per catalog choice, so the
others are found through that table (see ``probes_door.door_variant``).

Runtime states (``info["park"]``): ContactBench's tasks run one module as scenery, parked retracted
(``hold_retracted``): the lock for the doorknob tasks (plug at its stop, 0.5 N.m/rad hold), the doorknob for the
key task (knob at its stop, the spring replaced by a 5 N.m/rad hold): set the dofs, then hold.
"""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ET

import numpy as np

from .. import collision, mjcf, naming
from . import _door_geom as G
from . import doorknob_module as DK
from . import lock_module as LM

MM = 1e-3
HINGE_YZ_MM = (122.0, 22.47)
JAMB_FACE_Y_MM = -97.51
KNOB_OFFSET_MM = (38.85, -49.75, 2.5)
LOCK_MODULE_T = G.T(np.array([-60.65, -49.75, 7.5]) * MM,
                    R=np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))      # -90 deg about z
POCKETS_MM = {   # name -> (lo, hi) free volume, door CAD frame
    "latch": (np.array([27.86, -114.0, 8.00]), np.array([49.84, -97.5, 24.00])),
    "deadbolt": (np.array([-76.64, -123.0, 12.76]), np.array([-44.66, -97.5, 24.74])),
}
LATCH_ROOF_RAISE_MM = 0.25
POCKET_WALL_MM = 6.0
POCKET_MU = 0.4
HINGE_KD = 0.15                 # N.m.s/rad: light viscous hinge (ContactBench)
HINGE_OPEN_LIMIT_DEG = 100.0
LATCH_CUT_Y_MM = -40.0          # the latch's bolt (module CAD frame): it leaves the housing at y = -47.25
FRAME_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)
LEAF_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)
KNOB_HOLD_KE = 5.0              # N.m/rad: ContactBench's doorknob hold_retracted (replaces the spring)
KNOB_GEAR_SOLIMP = LM.GEAR_SOLIMP   # conditioning of the doorknob's gear equality in the door (see DEVIATIONS)
DEFAULT_MODULES = {"doorknob-module": {"Doorknob geometry": "Doorknob 1, 55mm diameter", "Rotation force": "5mm spring",
                                       "Amount of rotation to unlock": "60°"},
                   "lock-module": {"Amount of rotation to unlock": "90°"}}
DEVIATIONS = [
    "strike pocket walls are analytic boxes on the frame CAD's pocket volumes; the bolts collide only with them "
    "(ContactBench)",
    "latch pocket roof 0.25 mm above the CAD's (the resting latch's top face is flush with the CAD roof) (ContactBench)",
    "the latch pocket's 30 deg entry ramp is not modelled (vertical lip in the jamb plane): the leaf is held until "
    "the latch has retracted past the jamb face, 15.24 mm (ContactBench)",
    "the hinge pin is the revolute joint and the closed stop its limit at 0; the leaf does not collide with the frame "
    "(ContactBench)",
    "the latch collides as the convex hull of its bolt (the doorknob module's CoACD pieces bulge 0.5 mm, more than "
    "the 0.25 mm roof gap) (DexSuite)",
    "the frame, leaf and module housings collide with other entities as CoACD pieces (bulge <= 3.8 mm on the strike "
    "rail, 1.8 mm on the leaf); ContactBench collides them as SDFs of the meshes (DexSuite)",
    "the doorknob's gear equality has solimp 0.999 (the doorknob module's own file: ContactBench's 0.99..0.999): "
    "Genesis clamps its time constant to 2 dt, and at 2 ms the latch slipped 0.33-0.43 mm on the gear under the "
    "strike's load, freeing the pulled leaf 2.9 % of the knob angle early; 0.999 brings the slip to <= 0.03 mm, as "
    "the lock's gear (DexSuite conditioning)",
]


def decomp(asset, part):
    if part.name in ("door_frame_1", "door_frame_2"):
        return FRAME_DECOMP
    if part.name == "door":
        return LEAF_DECOMP
    return None


def pocket_walls(name: str, wall: float = POCKET_WALL_MM):
    """[(centre, half extents)] in the door CAD frame (mm) of the walls around pocket ``name`` (mouth +y open)."""
    lo, hi = (np.array(v, dtype=float) for v in POCKETS_MM[name])
    if name == "latch":
        hi = hi + np.array([0.0, 0.0, LATCH_ROOF_RAISE_MM])
    c, e = 0.5 * (lo + hi), hi - lo
    w = wall / 2.0
    return [((c[0], c[1], hi[2] + w), (e[0] / 2 + wall, e[1] / 2, w)),            # roof (blocks a lifted leaf)
            ((c[0], c[1], lo[2] - w), (e[0] / 2 + wall, e[1] / 2, w)),            # floor
            ((c[0], lo[1] - w, c[2]), (e[0] / 2 + wall, w, e[2] / 2 + wall)),     # back wall
            ((lo[0] - w, c[1], c[2]), (w, e[1] / 2, e[2] / 2)),                   # side walls
            ((hi[0] + w, c[1], c[2]), (w, e[1] / 2, e[2] / 2))]


# ── variants ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _choice(asset, spec: dict) -> dict:
    return {k: v.label for k, v in asset.resolve(spec).items() if v is not None}


def _all_choices(asset) -> list[dict]:
    from ..build import all_choices

    return [{k: v for k, v in c.items() if v is not None} for c in all_choices(asset)]


def door_slug(kit, knob_choice: dict, lock_choice: dict) -> str:
    k = naming.variant_slug(kit["doorknob-module"].groups, _choice(kit["doorknob-module"], knob_choice))
    lk = naming.variant_slug(kit["lock-module"].groups, _choice(kit["lock-module"], lock_choice))
    return f"{k}-{lk}"


def door_variants(kit) -> list[tuple[str, dict, dict]]:
    """[(slug, doorknob choice, lock choice)]: every doorknob variant with the default lock, then the default
    doorknob with every other lock (the ContactBench door tasks' configurations)."""
    dk, lk = kit["doorknob-module"], kit["lock-module"]
    knob0 = _choice(dk, DEFAULT_MODULES["doorknob-module"])
    lock0 = _choice(lk, DEFAULT_MODULES["lock-module"])
    out = [(door_slug(kit, c, lock0), c, lock0) for c in _all_choices(dk)]
    out += [(door_slug(kit, knob0, c), knob0, c) for c in _all_choices(lk) if c != lock0]
    slugs = [s for s, _, _ in out]
    if len(set(slugs)) != len(slugs):
        raise ValueError("door: duplicate variant slugs")
    return out


# ── one door ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _body(model: mjcf.Model, name: str) -> ET.Element:
    return next(b for b in model.worldbody.iter("body") if b.get("name") == name)


def _engagement(tip_cad) -> float:
    """Depth [mm] of a bolt tip beyond the jamb face, along the door's -y."""
    return float(JAMB_FACE_Y_MM - np.asarray(tip_cad, float)[1] / MM)


def build_one(kit, asset, knob_choice: dict, lock_choice: dict, slug: str, model_dir, cache) -> dict:
    parts = {p.name: p for p in asset.parts()}
    dk, lk = kit["doorknob-module"], kit["lock-module"]
    model = mjcf.Model(f"contactbench_door_{slug}")

    # frame and strike pockets (static)
    frame = mjcf.body(model.worldbody, "frame")
    for name in ("door_frame_1", "door_frame_2"):
        p = parts[name]
        mjcf.visual_geom(frame, f"{name}_visual", cache.visual(model, p), p.rgb)
        for i, mesh_name in enumerate(cache.pieces(model, p, FRAME_DECOMP)):
            mjcf.collision_geom(frame, f"{name}_c{i:02d}", 0.5, mesh=mesh_name)
    for pocket in POCKETS_MM:
        sb = mjcf.body(frame, f"strike_{pocket}")
        for i, (c, half) in enumerate(pocket_walls(pocket)):
            mjcf.collision_geom(sb, f"strike_{pocket}_{i}", POCKET_MU, box=2.0 * np.asarray(half) * MM,
                                pos=np.asarray(c) * MM)

    # leaf on the hinge
    leaf = mjcf.body(model.worldbody, "leaf")
    ET.SubElement(leaf, "joint", name="hinge", type="hinge", pos=mjcf.fmt(np.array([0.0, *HINGE_YZ_MM]) * MM),
                  axis="1 0 0", range=mjcf.fmt([-np.radians(HINGE_OPEN_LIMIT_DEG), 0.0]), damping=f"{HINGE_KD:g}")
    door_p = parts["door"]
    mjcf.visual_geom(leaf, "door_visual", cache.visual(model, door_p), door_p.rgb)
    for i, mesh_name in enumerate(cache.pieces(model, door_p, LEAF_DECOMP)):
        mjcf.collision_geom(leaf, f"door_c{i:02d}", 0.5, mesh=mesh_name)

    # the modules on the leaf
    knob_info = DK.add_module(model, leaf, kit, dk, knob_choice, cache, offset=np.asarray(KNOB_OFFSET_MM) * MM,
                              parent_is_world=False)
    gear = [e for e in model.equality if e.get("joint1") == knob_info["joints"]["latch"]]
    if len(gear) != 1:
        raise ValueError(f"door: {len(gear)} doorknob gear equalities")
    gear[0].set("solimp", KNOB_GEAR_SOLIMP)
    lock_info = LM.add_module(model, leaf, kit, lk, lock_choice, cache, module_T=LOCK_MODULE_T, housing_body="leaf")

    # the latch collides as the hull of its bolt (its CoACD pieces bulge past the 0.25 mm roof gap)
    kparts = {p.name: p for p in dk.parts(knob_choice)}
    latch_p = next(p for n, p in kparts.items() if n.startswith("doorknob_module_latch"))
    latch = _body(model, knob_info["joints"]["latch"])
    G.remove_geoms(model, latch, lambda g: g.get("group") == mjcf.COLLISION_GROUP)
    latch_hull = G.slab_hull(latch_p.mesh(), 1, hi=LATCH_CUT_Y_MM * MM)
    G.mesh_geom(model, latch, cache, "latch_bolt", latch_hull, f"{latch_p.name}_bolt.obj", DK.LATCH_MU)
    cache.report[latch_p.name] = {"mode": "hull", "note": f"latch bolt, y <= {LATCH_CUT_Y_MM} mm (module CAD)"}

    # leaf inertial: panel + housings + springs at their print masses, one density (ContactBench's set_body_mass)
    knob_T = G.T(np.asarray(KNOB_OFFSET_MM) * MM)
    static = [(asset, door_p, np.eye(4))]
    static += [(dk, p, knob_T) for n, p in kparts.items()
               if n.startswith(("doorknob_module_bottom", "doorknob_module_top", "doorknob_module_spring"))]
    static += [(lk, p, LOCK_MODULE_T) for p in lk.parts(lock_choice)
               if p.name in ("lock_bottom", "lock_top", "lock_friction_spring")]
    leaf_mass = float(sum(kit.part_mass(a, p) for a, p, _ in static))
    inertia = mjcf.inertial(leaf, [G.transform(p.mesh(), Tm) for _, p, Tm in static], leaf_mass)

    # contact policy (ContactBench's filters)
    movers_k = [knob_info["joints"]["knob"], knob_info["joints"]["latch"]]
    movers_l = [lock_info["joints"]["plug"], lock_info["joints"]["deadbolt"]]
    strikes = ["strike_latch", "strike_deadbolt"]
    for b in ["frame", *strikes]:
        model.exclude("leaf", b)
    for m in movers_k + movers_l:
        model.exclude(m, "frame")
    for m in (knob_info["joints"]["knob"], lock_info["joints"]["plug"]):
        for s in strikes:
            model.exclude(m, s)
    model.exclude(knob_info["joints"]["latch"], "strike_deadbolt")
    model.exclude(lock_info["joints"]["deadbolt"], "strike_latch")
    for a, b in itertools.product(movers_k, movers_l):
        model.exclude(a, b)
    for a, b in itertools.combinations(["frame", *strikes], 2):
        model.exclude(a, b)
    model.write(model_dir / f"{slug}.xml")

    # manifest entry
    kp, lp = knob_info["params"], lock_info["params"]
    hinge_point = np.array([0.0, *HINGE_YZ_MM]) * MM
    com = np.asarray(inertia["com"])
    arm = float(np.hypot(com[1] - hinge_point[1], com[2] - hinge_point[2]))
    lat_tip = np.asarray(knob_info["info"]["latch_tip_rest"])
    bolt_tip = np.asarray(lock_info["info"]["deadbolt_tip_rest"])
    tms = [parts[n].mesh() for n in ("door", "door_frame_1", "door_frame_2")]
    lo = np.min([m.bounds[0] for m in tms], axis=0).tolist()
    hi = np.max([m.bounds[1] for m in tms], axis=0).tolist()
    stop_k, rp = kp["stop_rad"], knob_info["info"]["pitch_radius_m"]
    stop_l, r = lp["stop_rad"], lock_info["info"]["travel_per_rad_m"]
    J = {"hinge": "hinge", **knob_info["joints"], **lock_info["joints"]}
    return {
        "files": {"door": f"{slug}.xml"},
        "modules": {"doorknob-module": {"variant": slug.rsplit("-", 1)[0], "choice": knob_choice},
                    "lock-module": {"variant": slug.rsplit("-", 1)[1], "choice": lock_choice}},
        "bodies": {"frame": {"body": "frame", "fixed": True, "bounds": [lo, hi], "origin_cad": [0, 0, 0]},
                   "leaf": {"body": "leaf", "fixed": False},
                   **{role: {"body": name, "fixed": False} for role, name in knob_info["bodies"].items()},
                   **lock_info["bodies"],
                   "strike_latch": {"body": "strike_latch", "fixed": True},
                   "strike_deadbolt": {"body": "strike_deadbolt", "fixed": True}},
        "joints": J,
        "dof_forces": dict(knob_info["dof_forces"]),
        "params": {"doorknob_module": kp, "lock_module": lp, "hinge_kd": HINGE_KD,
                   "hinge_open_limit_deg": HINGE_OPEN_LIMIT_DEG, "leaf_mass_kg": leaf_mass,
                   "leaf_com_m": com.tolist(), "leaf_com_arm_m": arm,
                   "leaf_weight_moment_Nm": leaf_mass * 9.81 * abs(com[1] - hinge_point[1]),
                   "pocket_mu": POCKET_MU, "latch_roof_raise_mm": LATCH_ROOF_RAISE_MM,
                   "knob_gear_solimp": KNOB_GEAR_SOLIMP,
                   "source": {"hinge": "CAD: pin hole centres of leaf and frame (ContactBench)",
                              "hinge_kd": "ContactBench (light viscous hinge)",
                              "placement": "ContactBench: modules registered on the site's assembled view (< 0.1 mm)",
                              "pockets": "CAD: free volumes of door_frame_1 (ContactBench)",
                              "masses": "print estimates (kit sim.yaml print profile)",
                              "knob_gear_solimp": "conditioning (latch slip on the gear at dt 2 ms), see deviations"}},
        "info": {
            "hinge_point": hinge_point.tolist(), "hinge_axis": [1.0, 0.0, 0.0], "opening_sign": -1,
            "jamb_face_y_cad_mm": JAMB_FACE_Y_MM,
            "latch_engagement_mm": round(_engagement(lat_tip), 3),
            "deadbolt_engagement_mm": round(_engagement(bolt_tip), 3),
            "pockets_cad_mm": {k: [v[0].tolist(), v[1].tolist()] for k, v in POCKETS_MM.items()},
            "knob_module": {"offset": (np.asarray(KNOB_OFFSET_MM) * MM).tolist(), **knob_info["info"],
                            "grip_geoms": knob_info["grip_geoms"], "grip_part": knob_info["grip_part"],
                            "latch_part": latch_p.name, "latch_geoms": ["latch_bolt"]},
            "lock_module": {"pose": LOCK_MODULE_T.tolist(),
                            **{k: v for k, v in lock_info["info"].items() if k != "park"},
                            "keyway_geoms": lock_info["keyway_geoms"], "deadbolt_geoms": lock_info["deadbolt_geoms"],
                            "plug_part": lock_info["plug_part"], "deadbolt_part": lock_info["deadbolt_part"]},
            "key_seat": lock_info["info"]["key_seat"],
            "park": {
                "lock": {"positions": {J["plug"]: -stop_l, J["deadbolt"]: stop_l * r},
                         "hold": {"joint": J["plug"], "target": -stop_l, "kp": LM.HOLD_KE, "kv": LM.HOLD_KD},
                         "note": "doorknob tasks: the deadbolt withdrawn (ContactBench lock hold_retracted)"},
                "doorknob": {"positions": {J["knob"]: -stop_k, J["latch"]: stop_k * rp},
                             "hold": {"joint": J["knob"], "target": -stop_k, "kp": KNOB_HOLD_KE,
                                      "kv": DK.SPRING_KD, "stiffness": 0.0},
                             "no_dof_forces": [J["knob"]],
                             "note": "key task: the latch withdrawn; the hold replaces the spring and its preload "
                                     "(ContactBench doorknob hold_retracted)"}},
            "deviations": DEVIATIONS,
        },
    }


def _variant_part(entry: dict) -> dict:
    """The part of a door entry that differs between variants."""
    keep = {k: entry[k] for k in ("files", "modules", "dof_forces", "params")}
    info = entry["info"]
    keep["info"] = {k: info[k] for k in ("latch_engagement_mm", "deadbolt_engagement_mm", "park")}
    keep["info"]["knob_module"] = {k: info["knob_module"][k] for k in ("grip_geoms", "grip_part", "latch_part",
                                                                      "pitch_radius_m", "latch_tip_rest")}
    keep["info"]["lock_module"] = {k: info["lock_module"][k] for k in ("stop_rad", "travel_per_rad_m",
                                                                      "deadbolt_tip_rest", "deadbolt_geoms",
                                                                      "deadbolt_bolt_cad_mm", "plug_part",
                                                                      "deadbolt_part")}
    return keep


def build(kit, asset, choice: dict, slug: str, model_dir, cache) -> dict:
    """All door variants (``door_variants``); returns the default's entry with the table ``door_variants``."""
    G.reset_written()
    default = door_slug(kit, DEFAULT_MODULES["doorknob-module"], DEFAULT_MODULES["lock-module"])
    table, default_entry = {}, None
    for vslug, kc, lc in door_variants(kit):
        e = build_one(kit, asset, kc, lc, vslug, model_dir, cache)
        table[vslug] = _variant_part(e)
        if vslug == default:
            default_entry = e
    _prune_meshes(model_dir, list(table))
    default_entry["variant"] = default
    default_entry["door_variants"] = table
    return default_entry


def _prune_meshes(model_dir, slugs: list[str]) -> None:
    """Delete mesh files of the door's directory that no door file uses (the latch's CoACD pieces)."""
    used = set()
    for s in slugs:
        root = ET.parse(model_dir / f"{s}.xml").getroot()
        meshdir = model_dir / root.find("compiler").get("meshdir", "meshes")
        used |= {(meshdir / m.get("file")).resolve() for m in root.iter("mesh")}
    for f in (model_dir / "meshes").rglob("*"):
        if f.is_file() and f.resolve() not in used:
            f.unlink()
    for d in sorted((model_dir / "meshes").rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
