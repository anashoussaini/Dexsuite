"""Doorknob module (``doorknob-module``): housing, spiral return spring, pinion and latch, with a knob or a handle.

A port of ``force_bench.kit.mechanisms.doorknob_module`` (contactbench-sim) to MJCF; read its docstring for the CAD
measurements.  Module frame = the kit's CAD frame: the spindle is +z through the origin, the latch bolt points -y,
the housing's bottom is at z = 0.  Bodies and joints:

    housing   static (the file's root body has no joint): bottom + top shells collide (CoACD), the printed
              spiral spring is drawn only
    knob      hinge ``knob`` about +z through the origin: grip + pinion drawn, the fingers touch invisible convex
              hulls of the grip's graspable portion (ContactBench's GRIPS filters); limits [-stop, 0]; turning
              CLOCKWISE seen from above (negative) retracts the latch
    latch     slide ``latch`` along +y (retract), resting LATCH_REST from its CAD pose; it collides (the door's
              strike pocket), excluded against the housing and the knob as in ContactBench
    equality  ``latch = -r_p * knob`` (MJCF ``<joint polycoef>``): the printed spur pair, bilateral

The return spring is tau = -(tau0 + K * theta) toward the rest stop, theta the opening angle: ``stiffness=K`` on the
hinge, and the preload tau0 as a constant joint force that the environment applies (manifest ``dof_forces``; Genesis
0.4.3 ignores MJCF ``springref``, and a spring reference past the stop flings the lever, as ContactBench notes).

Parameters (ContactBench's values and provenance):

    Rotation force   K [N.m/rad]   tau0 [N.m]   fitted to the measured lever push force of printed 5 / 7.5 / 10 mm
    5mm spring       0.48          0.15         springs (UR arm, wrist F/T, lever pushed 85 mm from the spindle at
    7.5mm spring     0.67          0.25         10 mm/s); examples/force_response
    10mm spring      0.78          0.31

    Amount of rotation to unlock: the pinion's pitch radius r_p (CAD) and the latch travel 15.44 mm (CAD) give the
    stop, travel / r_p: 39.3 / 47.2 / 59.0 / 70.8 / 78.6 deg for 40 / 48 / 60 / 72 / 80 deg.

    spindle damping 0.008 N.m.s/rad (stability), armature 1e-3 kg.m^2 (conditioning of the gear equality, as
    ContactBench), grip mu 0.6, latch mu 0.4, masses from the print profile.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .. import collision, mjcf
from ..naming import asset_slug

MM = 1e-3
GEARS = {"40°": (36, 22.50, 40.0), "48°": (30, 18.75, 48.0), "60°": (24, 15.00, 60.0), "72°": (20, 12.50, 72.0),
         "80°": (18, 11.25, 80.0)}
GEAR_MODULE_MM = 1.25
SPRINGS = {"5mm spring": (0.48, 0.15), "7.5mm spring": (0.67, 0.25), "10mm spring": (0.78, 0.31)}
SPRING_KD = 0.008
SPINDLE_ARMATURE = 1.0e-3
LATCH_REST_MM = (0.0, 0.88, -0.5)
LATCH_TRAVEL_MM = 15.44
LATCH_PROTRUSION_MM = 63.88 - 0.88 - 47.25
JAMB_CLEAR_MM = 15.24
LATCH_SLACK_MM = 0.5
GRIP_MU, LATCH_MU, HOUSING_MU = 0.6, 0.4, 0.5
#: impedance of the rack-and-pinion equality: 0.99 at no slip, 0.999 past 1 mm (ContactBench's range).  The door
#: (mechanisms/door.py) sets 0.999 throughout, because there the strike loads the latch (0.33-0.43 mm of slip at
#: 2 ms with this value); here 0.999 made the unloaded push chatter more (2 of 6 push tests failed).
GEAR_SOLIMP = "0.99 0.999 0.001 0.5 2"
GRIPS = {
    "doorknob_1": [lambda v: v[:, 2] >= 35.0],
    "doorknob_2": [lambda v: v[:, 2] >= 41.0],
    "door_handle_1": [lambda v: (v[:, 1] >= 10.0) & (v[:, 2] >= 67.4), lambda v: (v[:, 1] <= 12.6) & (v[:, 2] >= 28.0)],
    "door_handle_2": [lambda v: (v[:, 1] >= 10.0) & (v[:, 2] >= 67.9), lambda v: (v[:, 1] <= 10.1) & (v[:, 2] >= 28.0)],
}
HOUSING_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)
LATCH_DECOMP = collision.Decomp(threshold=0.02, max_hulls=16)


def decomp(asset, part):
    if part.name in ("doorknob_module_bottom", "doorknob_module_top"):
        return HOUSING_DECOMP
    if part.name.startswith("doorknob_module_latch"):
        return LATCH_DECOMP
    return None


def variant_params(choice: dict) -> dict:
    unlock = choice.get("Amount of rotation to unlock") or "60°"
    spring = choice.get("Rotation force") or "5mm spring"
    teeth, rp_mm, nominal = GEARS[unlock]
    K, tau0 = SPRINGS[spring]
    stop = LATCH_TRAVEL_MM / rp_mm
    return {"unlock_label": unlock, "pinion_teeth": teeth, "pitch_radius_mm": rp_mm, "nominal_unlock_deg": nominal,
            "stop_rad": stop, "stop_deg": float(np.degrees(stop)),
            "jamb_clear_deg": float(np.degrees(JAMB_CLEAR_MM / rp_mm)), "jamb_clear_mm": JAMB_CLEAR_MM,
            "latch_travel_mm": LATCH_TRAVEL_MM,
            "spring_label": spring, "K_Nm_per_rad": K, "tau0_Nm": tau0, "spring_kd": SPRING_KD,
            "spindle_armature": SPINDLE_ARMATURE, "grip_mu": GRIP_MU, "latch_mu": LATCH_MU,
            "source": {"pinion": "CAD: tooth count/spacing and tip radius r_p + 1.25 mm",
                       "travel": "CAD: latch frame vs cavity walls",
                       "spring": "ContactBench fit to measured lever push force (examples/force_response)",
                       "damping/armature": "ContactBench conditioning values"}}


def check_pinion(gear_part, rp_mm: float) -> float:
    tm = gear_part.mesh()
    s = tm.section(plane_origin=[0.0, 0.0, tm.bounds.mean(0)[2]], plane_normal=[0.0, 0.0, 1.0])
    r_tip = max(float(np.hypot(e[:, 0], e[:, 1]).max()) for e in s.discrete) / MM
    if abs(r_tip - (rp_mm + GEAR_MODULE_MM)) > 0.05:
        raise ValueError(f"{gear_part.name}: tip radius {r_tip:.3f} mm, expected {rp_mm + GEAR_MODULE_MM:.3f}")
    return r_tip


def grip_hulls(grip_part) -> list[trimesh.Trimesh]:
    v = grip_part.mesh().vertices
    key = next(k for k in GRIPS if grip_part.name.startswith(k))
    return [trimesh.convex.convex_hull(v[f(v / MM)]) for f in GRIPS[key]]


def add_module(model: mjcf.Model, parent: ET.Element, kit, asset, choice: dict, cache, prefix: str = "",
               offset=(0.0, 0.0, 0.0), parent_is_world: bool = True) -> dict:
    """The module's bodies under ``parent`` with the CAD frame at ``offset`` (parent frame); returns its manifest
    info.  ``prefix`` namespaces bodies, joints and geoms (the door carries a module)."""
    prm = variant_params(choice)
    parts = asset.parts(choice)
    by = {p.name: p for p in parts}
    housing = [by["doorknob_module_bottom"], by["doorknob_module_top"]]
    spring_p = next(p for p in parts if p.name.startswith("doorknob_module_spring"))
    gear_p = next(p for p in parts if p.name.startswith("doorknob_module_gear"))
    latch_p = next(p for p in parts if p.name.startswith("doorknob_module_latch"))
    grip_p = next(p for p in parts if p.name.startswith(("doorknob_1", "doorknob_2", "door_handle")))
    prm["r_tip_mm"] = round(check_pinion(gear_p, prm["pitch_radius_mm"]), 3)
    rp = prm["pitch_radius_mm"] * MM
    off = np.asarray(offset, float)
    n = prefix

    # housing on the parent (static when the parent is the world body)
    for p in housing:
        mjcf.visual_geom(parent, f"{n}{p.name}_visual", cache.visual(model, p), p.rgb, pos=off)
        for i, mesh_name in enumerate(cache.pieces(model, p, HOUSING_DECOMP)):
            mjcf.collision_geom(parent, f"{n}{p.name}_c{i:02d}", HOUSING_MU, mesh=mesh_name, pos=off)
    mjcf.visual_geom(parent, f"{n}{spring_p.name}_visual", cache.visual(model, spring_p), spring_p.rgb, pos=off)

    # spindle
    knob = mjcf.body(parent, f"{n}knob", pos=off)
    m_knob = kit.part_mass(asset, grip_p) + kit.part_mass(asset, gear_p)
    mjcf.inertial(knob, [grip_p.mesh(), gear_p.mesh()], m_knob)
    ET.SubElement(knob, "joint", name=f"{n}knob", type="hinge", axis="0 0 1", range=mjcf.fmt([-prm["stop_rad"], 0.0]),
                  stiffness=f"{prm['K_Nm_per_rad']:.6g}", damping=f"{SPRING_KD:.6g}",
                  armature=f"{SPINDLE_ARMATURE:.6g}")
    mjcf.visual_geom(knob, f"{n}{grip_p.name}_visual", cache.visual(model, grip_p), grip_p.rgb)
    mjcf.visual_geom(knob, f"{n}{gear_p.name}_visual", cache.visual(model, gear_p), gear_p.rgb)
    hulls = grip_hulls(grip_p)
    grip_geoms = []
    for i, h in enumerate(hulls):
        file = f"collision/{grip_p.name}_grip/{i:02d}.obj"
        path = cache.dir / "meshes" / file
        if not path.exists():
            mjcf.export_mesh(h, path)
        name = model.mesh(f"c_{grip_p.name}_grip_{i:02d}", file)
        g = f"{n}grip_hull_{i}"
        mjcf.collision_geom(knob, g, GRIP_MU, mesh=name)
        grip_geoms.append(g)

    # latch at its rest offset; its frame keeps the CAD axes
    rest = np.asarray(LATCH_REST_MM) * MM
    latch = mjcf.body(parent, f"{n}latch", pos=off + rest)
    mjcf.inertial(latch, [latch_p.mesh()], kit.part_mass(asset, latch_p))
    ET.SubElement(latch, "joint", name=f"{n}latch", type="slide", axis="0 1 0",
                  range=mjcf.fmt([-LATCH_SLACK_MM * MM, (LATCH_TRAVEL_MM + LATCH_SLACK_MM) * MM]))
    mjcf.visual_geom(latch, f"{n}{latch_p.name}_visual", cache.visual(model, latch_p), latch_p.rgb)
    for i, mesh_name in enumerate(cache.pieces(model, latch_p, LATCH_DECOMP)):
        mjcf.collision_geom(latch, f"{n}{latch_p.name}_c{i:02d}", LATCH_MU, mesh=mesh_name)
    ET.SubElement(model.equality, "joint", name=f"{n}gear", joint1=f"{n}latch", joint2=f"{n}knob",
                  polycoef=mjcf.fmt([0.0, -rp, 0.0, 0.0, 0.0]), solimp=GEAR_SOLIMP)

    # contact policy (ContactBench): spindle and latch are filtered against their housing and each other
    housing_body = parent.get("name") if not parent_is_world else "world"
    if housing_body != "world":
        model.exclude(housing_body, f"{n}knob")
        model.exclude(housing_body, f"{n}latch")
    model.exclude(f"{n}knob", f"{n}latch")

    tip_rest = np.array([0.0, -63.88, 0.0]) * MM + rest
    return {"params": prm, "dof_forces": {f"{n}knob": prm["tau0_Nm"]},
            "joints": {"knob": f"{n}knob", "latch": f"{n}latch"},
            "bodies": {"knob": f"{n}knob", "latch": f"{n}latch"},
            "grip_geoms": grip_geoms, "grip_part": grip_p.name,
            "info": {"spindle_axis": [0.0, 0.0, 1.0], "spindle_point": off.tolist(), "retract_dir": [0.0, 1.0, 0.0],
                     "latch_tip_rest": (off + tip_rest).tolist(), "latch_protrusion_mm": LATCH_PROTRUSION_MM,
                     "pitch_radius_m": rp, "opening_sign": -1}}


def build(kit, asset, choice: dict, slug: str, model_dir, cache) -> dict:
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{slug}")
    housing = mjcf.body(model.worldbody, "housing")
    # the housing is welded to the world (no joint); the module lies on its bottom face at z = 0
    info = add_module(model, housing, kit, asset, choice, cache, parent_is_world=False)
    model.write(model_dir / f"{slug}.xml")
    lo, hi = _bounds(asset, choice)
    return {"files": {"module": f"{slug}.xml"}, "bodies": {"housing": {"body": "housing", "fixed": True,
                                                                     "bounds": [lo, hi], "origin_cad": [0, 0, 0]}},
            **info}


def _bounds(asset, choice):
    tms = [p.mesh() for p in asset.parts(choice)]
    return np.min([m.bounds[0] for m in tms], axis=0).tolist(), np.max([m.bounds[1] for m in tms], axis=0).tolist()
