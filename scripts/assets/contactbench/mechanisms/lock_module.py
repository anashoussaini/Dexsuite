"""Lock module (``lock-module``): housing, lock cylinder (plug + pinion), deadbolt and friction spring; key 1 fits it.

A port of ``force_bench.kit.mechanisms.lock_module`` (contactbench-sim) to MJCF; its docstring has the CAD
measurements.  Module frame = the kit's CAD frame: the plug axis is +z through the origin, the deadbolt points +x,
the housing's bottom is at z = 0.  Bodies and joints:

    housing    static (the file's root body has no joint): bottom and top collide as CoACD pieces (the top's bore,
               r 7.74 mm, keeps >= 6.99 mm clear of the axis, the key needs 5.3 mm), the friction spring is drawn
    plug       hinge ``plug`` about +z, limits [-stop, +0.33 mm / r] (the deadbolt's stops, CAD); turning it
               CLOCKWISE seen from above (negative) retracts the deadbolt.  The gear part (plug + pinion) is drawn;
               the KEYWAY collides: seven convex prisms of the plug's face disc (r 7.5 mm) minus the CAD keyway
               polygon (``KEYWAY_MM``, checked against every plug's section), z 16.0..41.5 mm, and its floor (the
               key's seat, z 16.0) -- so a free key 1 slides in (0.246 mm per side) and turns the plug by contact,
               and keys 2 and 3, whose blades are 0.66-1.08 mm too big for the keyway in every orientation, do not
    deadbolt   slide ``deadbolt`` along -x (retract), limits 0.5 mm outside the plug's; drawn; the bolt (x >= 45 mm,
               the part that leaves the housing) collides as the convex hull of the CAD bolt (the door's strike
               pocket); dry friction ``frictionloss`` = 1.25 N (the printed friction spring, see below)
    equality   ``deadbolt = -r * plug`` (MJCF ``<joint polycoef>``): the printed rack and pinion, bilateral

Contact policy (ContactBench's): plug and deadbolt are excluded against the housing and each other.  A key (a free
entity) touches the keyway, the housing and the robot.

Parameters (ContactBench's values and provenance):

    Amount of rotation to unlock    pinion                     r [mm/rad]   stop (25.01 mm)   clears the jamb (24.49)
    90°                             32 teeth, module 1         16.000       89.6 deg           87.7 deg
    180°                            16 teeth                    8.000      179.1 deg          175.4 deg
    270°                            10 teeth at 33.75 deg       5.333      268.7 deg          263.1 deg
    360°                             8 teeth                    4.000      358.2 deg          350.8 deg

    r from the CAD (tooth spacing against the racks' pi mm pitch; the build checks each pinion's tip radius), travel
    25.01 mm and the 0.33 mm extend slack from the CAD (deadbolt frame vs cavity walls).  Friction spring 1.25 N of
    dry friction on the deadbolt: NOT MEASURED, ContactBench's estimate (0.02 N.m of drag at the 16 mm pinion).
    Plug armature 1e-3 kg.m^2 (ContactBench's conditioning of the gear equality; it also keeps the probe motor's
    50 N.m/rad drive at omega dt = 0.22-0.45 for dt 1-2 ms).  Deadbolt joint ``solimplimit`` 0.99: Genesis applies
    frictionloss through the joint's limit impedance, and at the default (0.9, 0.95) the friction stays viscous up to
    tens of mm/s (the 360 deg bolt moves at 4 mm/s); 0.99 makes it Coulomb above ~1 mm/s at dt 1-2 ms (the same
    problem ContactBench solved with ``solreffriction`` = 2 substeps).  Gear equality ``solimp`` 0.999 (ContactBench:
0.99 rising to 0.999): Genesis clamps its time constant to 2 dt, so the rack's slip against the pinion under the
1.25 N friction grows as dt^2 -- 0.013 / 0.051 / 0.19 mm at dt 0.5 / 1 / 2 ms with 0.99 -- and 0.999 brings it to
0.005 / 0.020 mm at 1 / 2 ms (ContactBench at its 0.52 ms: 0.014 mm).  Masses: the kit's print estimates.

Key 1 seated (``info["key_seat"]``): ContactBench's fit of the blade into the keyway (key x -> module -z, key y -> -y,
key z -> -x, blade centred at x = 1.25 mm; tip on the keyway floor z 16.0, bow shoulder 0.76 mm above the plug
face), and the blade's free turn in the keyway from that fit (CAD: +3.21 / -3.32 deg, the lost motion between a
turning key and the plug).  ContactBench welds the seated key into the plug for its key task; here key 1 is a free
entity that turns the plug through the keyway contact.  The 270° plug's keyway floor is 16.5 mm outside r 2.3 mm on the CAD; it is 16.0 here as in ContactBench
(the key sits <= 0.5 mm deeper in that variant; it does not affect turning).

Runtime states (``info["park"]``): ContactBench parks the module retracted as scenery for the doorknob tasks (plug at
its stop, a 0.5 N.m/rad hold): set the dofs and hold the plug with position control.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .. import collision, mjcf
from ..naming import asset_slug
from . import _door_geom as G

MM = 1e-3
GEARS = {        # unlock-angle label -> (teeth, rack travel per radian [mm], nominal angle [deg], tip radius [mm])
    "90°": (32, 16.0, 90.0, 17.0),
    "180°": (16, 8.0, 180.0, 9.0),
    "270°": (10, 16.0 / 3.0, 270.0, 7.0),
    "360°": (8, 4.0, 360.0, 5.0),
}
TRAVEL_MM = 25.01                 # rest -> deadbolt frame against the cavity's -x wall (CAD)
EXTEND_SLACK_MM = 0.33            # rest -> shoulders against the +x stop (CAD)
JAMB_CLEAR_MM = 24.49             # in the door: retraction at which the tip passes the strike jamb face
FRICTION_N = 1.25                 # friction spring (estimated by ContactBench, not measured)
BOLT_SLACK_MM = 0.5               # the deadbolt joint's own limits sit outside the plug's
BOLT_MU, HOUSING_MU, KEYWAY_MU = 0.4, 0.5, 0.5
SPINDLE_ARMATURE = 1.0e-3         # kg.m^2 on the plug (conditioning, ContactBench's value)
BOLT_SOLIMPLIMIT = "0.99 0.99 0.001 0.5 2"
GEAR_SOLIMP = "0.999 0.999 0.001 0.5 2"    # conditioning: the rack slips 0.020 mm under the friction at 2 ms
#                                          (ContactBench's 0.99 .. 0.999: 0.19 mm; at its 0.52 ms 0.014 mm)
HOLD_KE, HOLD_KD = 0.5, 0.01      # N.m/rad, N.m.s/rad: ContactBench's plug hold of a parked (retracted) module
BOLT_CUT_X_MM = 45.0              # the deadbolt's bolt: x >= 45 mm (it leaves the housing at 47.25)
TIP_REST_MM = (72.25, 0.0, 0.0)
# keyway (CAD section of every plug, z 16.0..41.5, module frame, mm): paracentric, 3.0 x 9.5 mm
KEYWAY_MM = np.array([(0.0, 0.146), (0.0, 0.75), (1.5, 0.75), (1.5, 4.75), (-1.5, 4.75), (-1.5, -0.635),
                      (-0.5, -1.335), (-0.5, -4.75), (1.0, -4.75), (1.0, -0.554)])
KEYWAY_FLOOR_Z_MM, PLUG_FACE_Z_MM, PLUG_FACE_R_MM = 16.0, 41.5, 7.5
FLOOR_DEPTH_MM = 3.0
# the plug face disc minus the keyway, as convex pieces: half-planes a x + b y <= c (mm)
KEYWAY_WALLS = {
    "n": [(0.0, -1.0, -4.75)],
    "s": [(0.0, 1.0, -4.75)],
    "e1": [(-1.0, 0.0, -1.5), (0.0, -1.0, -0.75), (0.0, 1.0, 4.75)],
    "e2": [(-1.0, 0.0, 0.0), (0.0, 1.0, 0.75), (0.0, -1.0, 0.554), (-0.7, -1.0, -0.146)],
    "e3": [(-1.0, 0.0, -1.0), (0.0, 1.0, -0.554), (0.0, -1.0, 4.75)],
    "w1": [(1.0, 0.0, -1.5), (0.0, -1.0, 0.635), (0.0, 1.0, 4.75)],
    "w2": [(1.0, 0.0, -0.5), (0.0, 1.0, -0.635), (0.0, -1.0, 4.75), (0.7, 1.0, -1.685)],
}
# key 1 in the keyway (ContactBench's fit)
KEY_KEY = "key-1"
KEY_SEAT_MM = 25.5
KEY_TIP_X_MM = 38.66
KEY_R = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])    # key frame -> module frame
KEY_X_MM = 1.25
HOUSING_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)


def decomp(asset, part):
    return HOUSING_DECOMP if part.name in ("lock_bottom", "lock_top") else None


def variant_params(choice: dict) -> dict:
    unlock = choice.get("Amount of rotation to unlock") or "90°"
    teeth, r_mm, nominal, tip = GEARS[unlock]
    r = r_mm * MM
    stop = TRAVEL_MM * MM / r
    return {"unlock_label": unlock, "pinion_teeth": teeth, "travel_per_rad_mm": round(r_mm, 4),
            "nominal_unlock_deg": nominal, "tip_radius_mm": tip, "stop_rad": stop, "stop_deg": float(np.degrees(stop)),
            "extend_slack_rad": EXTEND_SLACK_MM * MM / r,
            "jamb_clear_deg": float(np.degrees(JAMB_CLEAR_MM * MM / r)), "deadbolt_travel_mm": TRAVEL_MM,
            "jamb_clear_mm": JAMB_CLEAR_MM, "friction_N": FRICTION_N,
            "friction_torque_Nm": FRICTION_N * r, "spindle_armature": SPINDLE_ARMATURE, "bolt_mu": BOLT_MU,
            "keyway_mu": KEYWAY_MU, "bolt_solimplimit": BOLT_SOLIMPLIMIT, "gear_solimp": GEAR_SOLIMP,
            "source": {"pinion": "CAD: teeth / spacing vs the rack's pi mm pitch, tip radius (checked at build)",
                       "travel": "CAD: deadbolt frame vs cavity walls",
                       "friction": "ContactBench estimate: 0.02 N.m of drag at the 16 mm pinion (not measured)",
                       "keyway": "CAD: plug section z 16.0..41.5 mm (checked at build)",
                       "armature": "ContactBench conditioning value",
                       "bolt_solimplimit": "conditioning (Genesis frictionloss impedance), see the module docstring",
                       "gear_solimp": "conditioning (rack slip under the friction at dt 1-2 ms), see the module "
                                      "docstring"}}


def check_pinion(part, tip_mm: float) -> float:
    tm = part.mesh()
    s = tm.section(plane_origin=[0.0, 0.0, 0.0115], plane_normal=[0.0, 0.0, 1.0])
    r_tip = max(float(np.hypot(e[:, 0], e[:, 1]).max()) for e in s.discrete) / MM
    if abs(r_tip - tip_mm) > 0.05:
        raise ValueError(f"{part.name}: tip radius {r_tip:.3f} mm, expected {tip_mm:.3f}")
    return r_tip


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _poly_dist(pts, poly):
    return np.min([_seg_dist(pts, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))], axis=0)


def check_keyway(part) -> float:
    """Largest distance [mm] between the CAD keyway (plug sections at z 20 / 30 / 40 mm) and ``KEYWAY_MM``."""
    tm = part.mesh()
    worst = 0.0
    for z in (20.0, 30.0, 40.0):
        s = tm.section(plane_origin=[0.0, 0.0, z * MM], plane_normal=[0.0, 0.0, 1.0])
        inner = [e[:, :2] / MM for e in s.discrete if np.hypot(e[:, 0], e[:, 1]).max() < 5.5 * MM]
        if len(inner) != 1:
            raise ValueError(f"{part.name}: {len(inner)} keyway outlines at z {z} mm")
        cad = inner[0]
        worst = max(worst, float(_poly_dist(cad, KEYWAY_MM).max()), float(_poly_dist(KEYWAY_MM, cad).max()))
    if worst > 0.01:
        raise ValueError(f"{part.name}: keyway differs from KEYWAY_MM by {worst:.3f} mm")
    return worst


def keyway_pieces() -> dict[str, np.ndarray]:
    """{name: convex polygon (mm)} of the plug face disc minus the keyway; checked to cover the disc outside the
    keyway and to stay out of it."""
    face = G.disc(PLUG_FACE_R_MM, 96)
    pieces = {k: G.clip_convex(face, hp) for k, hp in KEYWAY_WALLS.items()}
    from matplotlib.path import Path as MPath

    rng = np.random.default_rng(0)
    pts = rng.uniform(-PLUG_FACE_R_MM, PLUG_FACE_R_MM, (20000, 2))
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < PLUG_FACE_R_MM - 0.05]
    in_key = MPath(KEYWAY_MM).contains_points(pts)
    near = _poly_dist(pts, KEYWAY_MM) < 1e-3
    in_piece = np.zeros(len(pts), bool)
    for poly in pieces.values():
        hit = MPath(poly).contains_points(pts, radius=-1e-6)
        if (hit & in_key & ~near).any():
            raise ValueError("keyway wall piece intrudes into the keyway")
        in_piece |= MPath(poly).contains_points(pts, radius=1e-6)
    if not (in_piece | in_key | near).all():
        raise ValueError("keyway wall pieces leave a gap in the plug face")
    return pieces


def key_pose_cad(depth_m: float) -> np.ndarray:
    """Key 1's CAD frame in the lock module's CAD frame at insertion ``depth_m`` (0: tip at the plug face)."""
    return G.T(np.array([KEY_X_MM, 0.0, PLUG_FACE_Z_MM + KEY_TIP_X_MM]) * MM - np.array([0.0, 0.0, depth_m]), KEY_R)


_PLAY: dict[str, tuple[float, float]] = {}


def key_play_deg(kp) -> tuple[float, float]:
    """Key 1's free turn in the keyway (CAD, ``parts/key_1.keyway_play_deg``), cached per part file."""
    if kp.sha256 not in _PLAY:
        from ..parts import key_1

        _PLAY[kp.sha256] = key_1.keyway_play_deg(kp)
    return _PLAY[kp.sha256]


def key_seat(kit, module_T: np.ndarray | None = None, depth_m: float = KEY_SEAT_MM * MM) -> dict:
    """Where to put key 1 (``key_1/key_1.xml``, a free body whose frame is the centre of its bounding box) so that it
    sits in the keyway of a module at ``module_T``: its body pose (pos, quat wxyz) and its CAD frame; and the
    blade's free turn in the keyway about the plug axis (CAD, deg: the lost motion between key and plug)."""
    kp = kit[KEY_KEY].parts()[0]
    lo, hi = kp.mesh().bounds
    cad = (np.eye(4) if module_T is None else np.asarray(module_T, float)) @ key_pose_cad(depth_m)
    body = cad @ G.T(0.5 * (lo + hi))
    return {"asset": asset_slug(KEY_KEY), "variant": "", "depth_mm": depth_m / MM,
            "body_pos": body[:3, 3].tolist(), "body_quat": mjcf.quat_from_matrix(body[:3, :3]).tolist(),
            "cad_pose": cad.tolist(), "key_origin_cad": (0.5 * (lo + hi)).tolist(),
            "play_deg": [round(x, 3) for x in key_play_deg(kp)]}


def add_module(model: mjcf.Model, parent: ET.Element, kit, asset, choice: dict, cache, prefix: str = "",
               module_T: np.ndarray | None = None, housing_body: str | None = None) -> dict:
    """The lock module's bodies under ``parent`` with its CAD frame at ``module_T`` (a 4x4 in the parent's frame,
    default identity);
    ``housing_body`` is the name of ``parent`` (the body that carries the housing: excluded against the plug and the
    deadbolt).  Returns the module's manifest info, positions in the parent's frame."""
    prm = variant_params(choice)
    parts = asset.parts(choice)
    by = {p.name: p for p in parts}
    housing = [by["lock_bottom"], by["lock_top"]]
    fspring = by["lock_friction_spring"]
    plug_p = next(p for p in parts if p.name.startswith("gear_"))
    bolt_p = next(p for p in parts if p.name.startswith("deadbolt_"))
    prm["r_tip_mm"] = round(check_pinion(plug_p, prm["tip_radius_mm"]), 3)
    prm["keyway_cad_dev_mm"] = round(check_keyway(plug_p), 4)
    r = prm["travel_per_rad_mm"] * MM
    stop = prm["stop_rad"]
    n = prefix
    Tm = np.eye(4) if module_T is None else np.asarray(module_T, float)
    pos, quat = Tm[:3, 3], mjcf.quat_from_matrix(Tm[:3, :3])
    q_attr = None if np.allclose(Tm[:3, :3], np.eye(3)) else quat

    # housing (+ the friction spring, drawn) on the parent
    for p in housing:
        mjcf.visual_geom(parent, f"{n}{p.name}_visual", cache.visual(model, p), p.rgb, pos=pos, quat=q_attr)
        for i, mesh_name in enumerate(cache.pieces(model, p, HOUSING_DECOMP)):
            mjcf.collision_geom(parent, f"{n}{p.name}_c{i:02d}", HOUSING_MU, mesh=mesh_name, pos=pos, quat=q_attr)
    mjcf.visual_geom(parent, f"{n}{fspring.name}_visual", cache.visual(model, fspring), fspring.rgb, pos=pos,
                     quat=q_attr)

    # plug: the gear part drawn, the keyway collides
    plug = mjcf.body(parent, f"{n}plug", pos=pos, quat=q_attr)
    mjcf.inertial(plug, [plug_p.mesh()], kit.part_mass(asset, plug_p))
    ET.SubElement(plug, "joint", name=f"{n}plug", type="hinge", axis="0 0 1",
                  range=mjcf.fmt([-stop, prm["extend_slack_rad"]]), armature=f"{SPINDLE_ARMATURE:.6g}")
    mjcf.visual_geom(plug, f"{n}{plug_p.name}_visual", cache.visual(model, plug_p), plug_p.rgb)
    z0, z1 = KEYWAY_FLOOR_Z_MM * MM, PLUG_FACE_Z_MM * MM
    key_geoms = []
    for name, poly in keyway_pieces().items():
        g = f"{n}keyway_{name}"
        G.mesh_geom(model, plug, cache, g, G.prism(poly * MM, z0, z1), f"keyway/{name}.obj", KEYWAY_MU)
        key_geoms.append(g)
    g = f"{n}keyway_floor"
    G.mesh_geom(model, plug, cache, g, G.prism(G.disc(PLUG_FACE_R_MM, 48) * MM, z0 - FLOOR_DEPTH_MM * MM, z0),
                "keyway/floor.obj", KEYWAY_MU)
    key_geoms.append(g)

    # deadbolt: drawn, its bolt collides (the strike pocket)
    bolt = mjcf.body(parent, f"{n}deadbolt", pos=pos, quat=q_attr)
    mjcf.inertial(bolt, [bolt_p.mesh()], kit.part_mass(asset, bolt_p))
    ET.SubElement(bolt, "joint", name=f"{n}deadbolt", type="slide", axis="-1 0 0",
                  range=mjcf.fmt([-(EXTEND_SLACK_MM + BOLT_SLACK_MM) * MM, (TRAVEL_MM + BOLT_SLACK_MM) * MM]),
                  frictionloss=f"{FRICTION_N:.6g}", solimplimit=BOLT_SOLIMPLIMIT)
    mjcf.visual_geom(bolt, f"{n}{bolt_p.name}_visual", cache.visual(model, bolt_p), bolt_p.rgb)
    bolt_hull = G.slab_hull(bolt_p.mesh(), 0, lo=BOLT_CUT_X_MM * MM)
    G.mesh_geom(model, bolt, cache, f"{n}deadbolt_bolt", bolt_hull, f"{bolt_p.name}_bolt.obj", BOLT_MU)
    ET.SubElement(model.equality, "joint", name=f"{n}lock_gear", joint1=f"{n}deadbolt", joint2=f"{n}plug",
                  polycoef=mjcf.fmt([0.0, -r, 0.0, 0.0, 0.0]), solimp=GEAR_SOLIMP)

    # contact policy (ContactBench): plug and deadbolt filtered against the housing and each other
    if housing_body is not None:
        model.exclude(housing_body, f"{n}plug")
        model.exclude(housing_body, f"{n}deadbolt")
    model.exclude(f"{n}plug", f"{n}deadbolt")

    R = Tm[:3, :3]
    tip = Tm @ np.append(np.asarray(TIP_REST_MM) * MM, 1.0)
    bl, bh = bolt_hull.bounds
    return {"params": prm, "dof_forces": {},
            "joints": {"plug": f"{n}plug", "deadbolt": f"{n}deadbolt"},
            "bodies": {"plug": {"body": f"{n}plug", "fixed": False},
                       "deadbolt": {"body": f"{n}deadbolt", "fixed": False}},
            "keyway_geoms": key_geoms, "deadbolt_geoms": [f"{n}deadbolt_bolt"], "plug_part": plug_p.name,
            "deadbolt_part": bolt_p.name,
            "info": {"plug_axis": (R @ [0.0, 0.0, 1.0]).tolist(), "plug_point": pos.tolist(),
                     "retract_dir": (R @ [-1.0, 0.0, 0.0]).tolist(), "deadbolt_tip_rest": tip[:3].tolist(),
                     "stop_rad": stop, "travel_per_rad_m": r, "opening_sign": -1,
                     "plug_face_z_module_m": PLUG_FACE_Z_MM * MM, "cone_top_z_module_m": 0.0425,
                     "deadbolt_bolt_cad_mm": [(bl / MM).round(3).tolist(), (bh / MM).round(3).tolist()],
                     "key_seat": key_seat(kit, Tm),
                     "park": {"positions": {f"{n}plug": -stop, f"{n}deadbolt": stop * r},
                              "hold": {"joint": f"{n}plug", "target": -stop, "kp": HOLD_KE, "kv": HOLD_KD},
                              "note": "ContactBench's hold_retracted: the module as scenery, deadbolt withdrawn"}}}


def build(kit, asset, choice: dict, slug: str, model_dir, cache) -> dict:
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{slug}")
    housing = mjcf.body(model.worldbody, "housing")
    info = add_module(model, housing, kit, asset, choice, cache, housing_body="housing")
    model.write(model_dir / f"{slug}.xml")
    tms = [p.mesh() for p in asset.parts(choice)]
    lo = np.min([m.bounds[0] for m in tms], axis=0).tolist()
    hi = np.max([m.bounds[1] for m in tms], axis=0).tolist()
    bodies = {"housing": {"body": "housing", "fixed": True, "bounds": [lo, hi], "origin_cad": [0, 0, 0]},
              **info.pop("bodies")}
    return {"files": {"module": f"{slug}.xml"}, "bodies": bodies, **info}
