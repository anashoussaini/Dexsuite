"""Ethernet plug and slot (``ethernet-plug-and-slot``): the printed 5-port shell with a slot insert in every port, and the
printed plug whose latch tab is a hinged body on a spring at the printed flexure's estimated stiffness.

A port of ``force_bench.kit.mechanisms.ethernet`` (contactbench-sim) to MJCF for Genesis 0.4.3; its docstring has the
CAD measurements and the latch kinematics, which :func:`measure` and :func:`latch_kinematics` re-derive here (on the
collision geometry built below).  Kit CAD frame, metres: the shell lies on its 98 x 32.5 face (z = 0 at the bottom),
long axis x, five ports facing +y (mouths in the front face, y = 16.25 mm), port k at x = PORT_X[k - 1]; a plug goes
in along -y.

FILES (two roles, ``<variant>.<role>.xml`` as an assembly's; the asset has no variant, so the stem is the slug):

    ethernet_plug_and_slot.slot.xml   ``slot``: static (no joint): the shell and five inserts, CAD frame
    ethernet_plug_and_slot.plug.xml   ``plug``: a free body (``plug_free``) with the latch tab ``plug_tab`` on the
                                      hinge ``tab``; the body frame at the plug body's bounding-box centre

Why two files: the task (25, "Plug in Ethernet") moves the plug as a free part held by the fingers and places the slot
anywhere on the table, so they are separate entities (a Genesis MJCF entity has one root); the tab hinge belongs to
the plug.  ContactBench builds the same three bodies (shell + inserts static, plug body free, tab hinged to it).

COLLISION.  No CoACD: every piece is the convex hull of a crop of the CAD mesh by planes on its own faces, chosen so
that each crop is convex (``_ethernet_geom.bulge`` measures how far a hull leaves its part: 0 to 0.001 mm for every
clearance-critical piece).  The slot: per port the insert's floor (with its 0.5 mm mouth round), back wall, roof (flat
then the 15 deg ramp: one convex piece, the epigraph of a max) and the two lips with their leaning catch faces and
0.5 mm rounds; the shell as its bottom, top and back slabs and the six walls between and around the pockets.  The
plug body: nose block, rear (grasp) block, tail and the root corner the tab is moulded to; the tab: its two ears
(the 11 mm wide part beyond |dx| = 3 mm, with the shoulder's rounded end face, the catch) and its 6 mm centre strip
from the root section to the free end.  The tab collides with everything except its plug (excluded pair).

MODEL (as ContactBench): the plug is cut at the tab's root section (the plane through the notch normal to the tab);
the tab is a second body on a revolute joint about -x through the root section's mid-thickness (positive = pressing
the tab toward the plug).  The printed flexure is the joint's stiffness about the CAD (relaxed) pose, q = 0; the stop
where the tab lies flat on the plug is the joint's upper limit.  No preload (``dof_forces`` is empty).

PARAMETERS (ContactBench's values and provenance; Genesis conditioning recomputed for dt <= DT_MAX = 2 ms):

    hinge stiffness  0.72 N.m/rad   ESTIMATE (ContactBench): plane-stress FEM of the printed tab, E = 3 GPa; not measured
    stop             19.82 deg      CAD: the tab's underside flat on the plug (upper joint limit); outward limit -0.10 rad
    hinge armature   1.15e-5 kg.m2  CONDITIONING: omega * dt = 0.5 at 2 ms for Genesis's explicit joint spring
                                    (ContactBench: 3e-7 for omega * dt = 0.8 at 1/1920 s; the printed tab: 1.6e-8)
    hinge damping    3.0e-3 N.m.s   CONDITIONING: 0.52 of critical with that inertia, ContactBench's ratio
                                    (ContactBench: 5e-4 with its inertia)
    plug mass        15 g           CONDITIONING (ContactBench, docs/physics_notes.md 2.7; print estimate 1.8 g)
    tab mass         solid volume x 1240 kg/m3 (ContactBench)
    mu               0.4            sim.yaml (printed PLA on PLA)
    latch solref     4 ms, 3        CONDITIONING: the lips', roof ramps' and tab's geoms (LATCH_TIMECONST): the latch's
                                    contact the same at every dt <= 2 ms, and above GJK's 1 um tolerance under load

Validation in Genesis 0.4.3 (``scripts/assets/contactbench/probes_ethernet.py``, ``tests/contactbench/
test_ethernet.py``): the hinge law without contact, ContactBench's probe sequence (drive in at 5 mm/s, 10 N and 30 N
pulls, press the tab, pull out, re-insert) at dt 0.5 / 1 / 2 ms, and a free plug left in port 3.  The latch
kinematics on the hulls are the CAD's (first contact 9.9 mm before the seat, 15.2 deg, snap 0.85 mm, seated 4.99 deg,
stop 19.82 deg, play 0.85 mm); the hinge law is exact (K 0.72, the stop within 0.06 deg); the probe passes every
ContactBench criterion at every dt, its force along the stroke within -13..+15 % of ContactBench's (mean +1 %),
the peak 15.9 N against 14.05 N (+13 %: the rigid hulls press the tab along the CAD kinematics, ContactBench's
compliant SDF contact lags them by ~0.8 deg there); the free plug rests 0.745 mm out, tab 3.77 deg (0.771, 3.5).
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .. import mjcf
from ..naming import asset_slug
from . import _ethernet_geom as G

MM = 1e-3
D = 1e-6                                          # m: cut planes stand this far off a CAD face to keep / drop it

# ── geometry (kit CAD frame, m; :func:`measure` re-derives it, ContactBench's numbers) ────────────────────────────
PORT_X = (-0.030, -0.015, 0.0, 0.015, 0.030)      # ports 1..5; the kit's insert STL is the x = 0 one
CAD_PORT = 2                                      # the plug's CAD pose stands in front of port 2
PLUG_X = -0.015                                   # plug centre (x) in its CAD pose
SEAT_DY = -0.022                                  # CAD pose -> fully inserted: the nose on the insert's back wall
MOUTH_Y = 0.01625                                 # shell front face = insert front = the ports' mouths
BACK_WALL_Y = 0.00125                             # the insert's back wall (the plug's stop)
NOSE_Y = 0.02325                                  # plug nose, CAD pose
FLOOR_Z = 0.0116                                  # insert floor top = plug nose bottom
BODY_TOP_Z = 0.0186                               # plug body top face (the tab's stop)
ROOF_Z = 0.0203                                   # insert roof (flat part) and the lips' bottom
RAMP_Y = 0.006652                                 # the roof ramp starts here, 15 deg up to z = 22.87 at the mouth
RAMP_ALPHA = float(np.radians(15.0))
LIP_X = (0.0035, 0.0058)                          # |x| of the lips (port frame)
INSERT_HALF_W = 0.0058
POCKET_HALF_W = 0.0060
PLUG_HALF_W = 0.0055
NOSE_REAR_Y = 0.03840                             # nose | rear block hulls: the top edge of the 60 deg chamfer down to
                                                  # the rear block (the concave round above it is in neither hull)
REAR_Y = (0.0386, 0.04625)                        # the rear (grasp) block, z 10.1..18.6
REAR_Z = (0.0101, 0.0186)
TAIL_Y = 0.04625
TAB_ALPHA = float(np.radians(20.0))               # the tab's faces rise 20.0 deg from the plug axis
TAB_T = 1.064e-3 * float(np.cos(TAB_ALPHA))       # 1.000 mm normal to the tab (1.064 mm measured along z)
TAB_NOTCH = (0.026174, BODY_TOP_Z)                # (y, z): the tab's underside leaves the body's top face
PIVOT_YZ = (TAB_NOTCH[0] - 0.5 * TAB_T * float(np.sin(TAB_ALPHA)),   # the root section's mid-thickness: the hinge
            TAB_NOTCH[1] + 0.5 * TAB_T * float(np.cos(TAB_ALPHA)))
SHOULDER_Y = 0.03499                              # the ears' end face at z = 22.0 (ContactBench's number)
SHOULDER_EDGE_YZ = (0.035055, 0.021833)           # the end face's underside corner; the face is normal to the tab
TAB_NARROW_HALF_W = 0.0030                        # the tab beyond the shoulder (and its centre strip)
TAB_LIMIT = (-0.10, 0.3459)                       # rad: outward / the stop (19.82 deg: flat on the body top)
SEAT_TAB_RAD = float(np.radians(4.99))            # the tab's rest angle in the seat (on the roof ramp's mouth edge)
PASS_RAD = float(np.radians(15.3))                # the deflection that takes the shoulder under the lips
LATCH_PLAY = 0.00085                              # m the latched plug backs off before the shoulder meets the lips
SHELL_Z = (0.0081, 0.0260)                        # the pockets' floor and ceiling
SHELL_BACK_Y = -0.00875                           # the pockets' back
SHELL_WALLS_X = ((-0.0500, -0.0360), (-0.0240, -0.0210), (-0.0090, -0.0060), (0.0060, 0.0090),
                 (0.0210, 0.0240), (0.0360, 0.0500))   # walls between and around the pockets (outer ones to the edge)

# ── model parameters ─────────────────────────────────────────────────────────────────────────────────────────────
KE_TAB = 0.72               # N.m/rad: ContactBench, plane-stress FEM of the printed tab (E = 3 GPa): an estimate
KE_SOURCE = "estimate (ContactBench): plane-stress FEM of the printed tab, E = 3 GPa, nu = 0.35; not measured"
CB_ARMATURE = 3.0e-7        # kg.m^2, ContactBench's conditioning at dt = 1/1920 s (omega * dt = 0.8)
CB_KD = 5.0e-4              # N.m.s/rad, ContactBench's (0.52 of critical with its inertia)
DT_MAX = 0.002              # s: the largest physics step the asset is conditioned for (DexSuite tasks: 1-2 ms)
OMEGA_DT = 0.5              # hinge omega * DT_MAX: Genesis integrates joint stiffness explicitly
ZETA = CB_KD / (2.0 * np.sqrt(KE_TAB * (CB_ARMATURE + 1.6e-8)))   # ContactBench's damping ratio (0.52)
PLUG_MASS = 0.015           # kg, conditioning (ContactBench; print estimate 1.8 g; physics_notes 2.7)
TAB_DENSITY = 1240.0        # kg/m^3, solid (thinner than two perimeters), as ContactBench
MU = 0.4                    # sim.yaml
SOLIMPLIMIT = "0.99 0.99 0.001 0.5 2"     # the stop as stiff as the kit's contacts (ContactBench: hard limits)
#: the latch's contacts (the lips and the roof ramp against the tab): solref on those geoms, CONDITIONING for Genesis.
#: Time constant 2 * DT_MAX instead of the scene's 2 * dt, so that the latch's contact stiffness and damping are the
#: same at every dt <= DT_MAX (Genesis clamps a contact's time constant to >= 2 dt).  Damping ratio 3: under the
#: tab's load a ratio-1 contact settles at < 1 um of penetration, below GJK's 1 um tolerance, and Genesis drops it
#: for a step (the latch chatters: zero-force steps, the drive's stored force throws the plug forward); 3 keeps it
#: at a few um (k 9x softer, damping unchanged).  The rest of the chatter is Genesis's pyramidal friction cone: a
#: sliding contact lifts off at about mu x the sliding speed (``probes_ethernet``: frame-averaged forces).
LATCH_TIMECONST = 2.0 * DT_MAX
LATCH_DAMPRATIO = 3.0
LATCH_INSERT_PIECES = ("roof", "lip_neg", "lip_pos")


def decomp(asset, part):
    return None                 # no CoACD: every collision piece is a convex hull of a crop of the CAD (below)


# ── collision pieces (CAD frame) ─────────────────────────────────────────────────────────────────────────────────
X, Y, Z = np.eye(3)
E_TAB = np.array([0.0, np.cos(TAB_ALPHA), np.sin(TAB_ALPHA)])
N_RAMP = np.array([0.0, -np.sin(RAMP_ALPHA), np.cos(RAMP_ALPHA)])     # up, off the ramp
RAMP_O = np.array([0.0, RAMP_Y, ROOF_Z])
NOTCH = np.array([0.0, *TAB_NOTCH])


def _p(o, n):
    return (np.asarray(o, float), np.asarray(n, float))


def insert_planes() -> dict[str, list]:
    """Crops of the insert (port frame: the kit's x = 0 insert) whose hulls collide; each crop is convex."""
    roof_lo = _p([0, 0, ROOF_Z - D], Z)
    return {
        "floor": [_p([0, 0, FLOOR_Z + D], -Z)],
        "back": [_p([0, 0, FLOOR_Z - D], Z), _p([0, BACK_WALL_Y + D, 0], -Y)],
        "roof": [roof_lo, _p([0, BACK_WALL_Y - D, 0], Y), _p(RAMP_O - D * N_RAMP, N_RAMP)],
        "lip_neg": [roof_lo, _p(RAMP_O - D * N_RAMP, -N_RAMP), _p([0, 0, 0], -X)],
        "lip_pos": [roof_lo, _p(RAMP_O - D * N_RAMP, -N_RAMP), _p([0, 0, 0], X)],
    }


def shell_planes() -> dict[str, list]:
    out = {"bottom": [_p([0, 0, SHELL_Z[0] + D], -Z)],
           "top": [_p([0, 0, SHELL_Z[1] - D], Z)],
           "back": [_p([0, SHELL_BACK_Y + D, 0], -Y), _p([0, 0, SHELL_Z[0] - D], Z), _p([0, 0, SHELL_Z[1] + D], -Z)]}
    for i, (x0, x1) in enumerate(SHELL_WALLS_X):
        out[f"wall{i}"] = [_p([x0 - D, 0, 0], X), _p([x1 + D, 0, 0], -X), _p([0, SHELL_BACK_Y - D, 0], Y),
                           _p([0, 0, SHELL_Z[0] - D], Z), _p([0, 0, SHELL_Z[1] + D], -Z)]
    return out


def plug_planes() -> dict[str, dict[str, list]]:
    """Crops of the plug: {"body": {...}, "tab": {...}} (CAD pose)."""
    below = _p([0, 0, BODY_TOP_Z + D], -Z)
    above = _p([0, 0, BODY_TOP_Z + D], Z)
    tab = [above, _p(NOTCH, E_TAB)]
    xl, xr = PLUG_X - TAB_NARROW_HALF_W, PLUG_X + TAB_NARROW_HALF_W
    return {
        "body": {"nose": [below, _p([0, 0, FLOOR_Z - D], Z), _p([0, NOSE_REAR_Y + D, 0], -Y)],
                 "rear": [below, _p([0, NOSE_REAR_Y, 0], Y), _p([0, TAIL_Y + D, 0], -Y)],
                 "tail": [_p([0, TAIL_Y + D, 0], Y)],
                 "root": [above, _p(NOTCH, -E_TAB)]},
        "tab": {"ear_left": tab + [_p([xl - D, 0, 0], -X)],
                "ear_right": tab + [_p([xr + D, 0, 0], X)],
                "centre": tab + [_p([xl - D, 0, 0], X), _p([xr + D, 0, 0], -X)]},
    }


@functools.lru_cache(maxsize=4)
def _pieces(sha_key: tuple) -> dict:
    from ..kit import load_kit

    a = load_kit()["ethernet-plug-and-slot"]
    parts = {p.name: p.mesh() for p in a.parts()}
    out = {"insert": {k: G.hull(parts["ethernet_slot"], pl) for k, pl in insert_planes().items()},
           "shell": {k: G.hull(parts["ethernet_slot_shell"], pl) for k, pl in shell_planes().items()}}
    pp = plug_planes()
    out["plug_body"] = {k: G.hull(parts["ethernet_plug"], pl) for k, pl in pp["body"].items()}
    out["plug_tab"] = {k: G.hull(parts["ethernet_plug"], pl) for k, pl in pp["tab"].items()}
    plug = parts["ethernet_plug"]
    out["visual_body"] = trimesh.util.concatenate([G.clip(plug, [_p([0, 0, BODY_TOP_Z + D], -Z)]),
                                                   G.clip(plug, pp["body"]["root"])])
    out["visual_tab"] = G.clip(plug, [_p([0, 0, BODY_TOP_Z + D], Z), _p(NOTCH, E_TAB)])
    return out


def pieces() -> dict:
    """The collision hulls (CAD frame): {"insert": {...} (port frame), "shell": {...}, "plug_body": {...},
    "plug_tab": {...}} and the plug's drawing split at the tab root ("visual_body", "visual_tab")."""
    from ..kit import load_kit

    a = load_kit()["ethernet-plug-and-slot"]
    return _pieces(tuple(p.sha256 for p in a.parts()))


def pivot_cad() -> np.ndarray:
    return np.array([PLUG_X, *PIVOT_YZ])


def body_origin_cad() -> np.ndarray:
    """The plug body frame in the CAD pose: the centre of the body's bounding box below the tab (ContactBench's
    ``c_body``)."""
    pb = pieces()["plug_body"]
    lo = np.min([pb[k].bounds[0] for k in ("nose", "rear", "tail")], axis=0)
    hi = np.max([pb[k].bounds[1] for k in ("nose", "rear", "tail")], axis=0)
    return 0.5 * (lo + hi)


def seat_offset(port: int, lift: float = 0.0) -> np.ndarray:
    """Translation (slot frame) from the plug's CAD pose to fully inserted in ``port`` (1..5), then withdrawn by
    ``lift`` [m] along the port axis (+y)."""
    if not 1 <= int(port) <= len(PORT_X):
        raise ValueError(f"ethernet slot: port {port} (ports are 1..{len(PORT_X)})")
    return np.array([PORT_X[int(port) - 1] - PLUG_X, SEAT_DY + lift, 0.0])


def seat_pos(port: int, lift: float = 0.0) -> np.ndarray:
    """The plug body frame's position in the slot frame when fully inserted in ``port`` (then withdrawn ``lift``)."""
    return body_origin_cad() + seat_offset(port, lift)


def tab_mass() -> float:
    return float(sum(h.volume for h in pieces()["plug_tab"].values()) * TAB_DENSITY)


def tab_inertia_about_hinge() -> float:
    """The printed tab's moment of inertia about the hinge axis (solid, its hulls)."""
    piv = pivot_cad()
    J = 0.0
    for h in pieces()["plug_tab"].values():
        m_i = float(h.volume) * TAB_DENSITY
        c = h.center_mass - piv
        # trimesh's moment_inertia is about the centre of mass at unit density: scale it, add the parallel axis
        J += float(h.moment_inertia[0, 0]) / float(h.mass) * m_i + m_i * float(c[1] ** 2 + c[2] ** 2)
    return J


def conditioning(dt_max: float = DT_MAX, omega_dt: float = OMEGA_DT) -> dict:
    """The hinge's armature and damping for Genesis at steps up to ``dt_max``: omega * dt_max = ``omega_dt``
    (explicit joint spring), damping at ContactBench's ratio of critical."""
    j_tab = tab_inertia_about_hinge()
    total = KE_TAB * (dt_max / omega_dt) ** 2
    arm = max(total - j_tab, CB_ARMATURE)
    kd = float(ZETA * 2.0 * np.sqrt(KE_TAB * (arm + j_tab)))
    return {"armature": float(arm), "damping": kd, "tab_inertia": j_tab, "omega_rad_s": float(np.sqrt(KE_TAB / (arm + j_tab))),
            "dt_max": dt_max, "omega_dt_at_dt_max": omega_dt, "zeta": float(ZETA)}


def latch_solref() -> str:
    """The latch geoms' MJCF solref: (time constant, damping ratio), see LATCH_TIMECONST."""
    return f"{LATCH_TIMECONST:g} {LATCH_DAMPRATIO:g}"


def variant_params(kit=None, asset=None) -> dict:
    c = conditioning()
    prm = {"tab_K_Nm_per_rad": KE_TAB, "tab_limit_rad": list(TAB_LIMIT),
           "tab_stop_deg": round(float(np.degrees(TAB_LIMIT[1])), 3),
           "tab_armature_kg_m2": round(c["armature"], 9), "tab_damping_Nms_per_rad": round(c["damping"], 6),
           "tab_inertia_printed_kg_m2": c["tab_inertia"], "tab_mass_kg": tab_mass(), "plug_mass_kg": PLUG_MASS,
           "mu": MU, "conditioning": c, "latch_solref": [LATCH_TIMECONST, LATCH_DAMPRATIO],
           "contactbench": {"tab_armature_kg_m2": CB_ARMATURE, "tab_damping_Nms_per_rad": CB_KD, "dt_s": 1.0 / 1920.0,
                            "plug_mass_kg": PLUG_MASS},
           "source": {"tab_K": KE_SOURCE,
                      "tab_stop": "CAD: the tab's underside flat on the plug's top face (ContactBench)",
                      "tab_armature": f"conditioning: omega * dt = {OMEGA_DT} at dt = {DT_MAX * 1e3:g} ms for Genesis's "
                                      "explicit joint spring (ContactBench: 3e-7 at 1/1920 s)",
                      "tab_damping": f"conditioning: {ZETA:.2f} of critical with that inertia (ContactBench's ratio)",
                      "plug_mass": "conditioning (ContactBench): 15 g instead of the 1.8 g print estimate, so that "
                                   "contacts with the light plug stay stiff",
                      "tab_mass": "solid tab volume x 1240 kg/m^3 (ContactBench)", "mu": "sim.yaml (PLA on PLA)",
                      "latch_solref": f"conditioning for Genesis: the lips', roof ramps' and tab's geoms, time constant "
                                      f"{LATCH_TIMECONST * 1e3:g} ms (2 x DT_MAX: the same latch at every dt <= "
                                      f"{DT_MAX * 1e3:g} ms) and damping ratio {LATCH_DAMPRATIO:g} (the tab-lip contact "
                                      "stays above GJK's 1 um tolerance instead of dropping out for a step)"}}
    if kit is not None and asset is not None:
        prm["plug_mass_print_kg"] = round(kit.part_mass(asset, asset.part("ethernet_plug")), 6)
    return prm


# ── build ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _hull_file(cache, model: mjcf.Model, group: str, name: str, h: trimesh.Trimesh) -> str:
    file = f"collision/{group}/{name}.obj"
    path = cache.dir / "meshes" / file
    mjcf.export_mesh(h, path)
    return model.mesh(f"c_{group}_{name}", file)


def _visual_file(cache, model: mjcf.Model, name: str, m: trimesh.Trimesh) -> str:
    file = f"visual/{name}.stl"
    mjcf.export_mesh(mjcf.decimate(m, 8000), cache.dir / "meshes" / file)
    return model.mesh(f"v_{name}", file)


def build_slot(kit, asset, stem: str, model_dir, cache) -> dict:
    pcs = pieces()
    shell_p, ins_p = asset.part("ethernet_slot_shell"), asset.part("ethernet_slot")
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_slot")
    slot = mjcf.body(model.worldbody, "slot")          # no joint: Genesis fixes the root body to the world
    ins_tm = ins_p.mesh()
    meshes = [shell_p.mesh()] + [ins_tm.copy().apply_translation([x, 0.0, 0.0]) for x in PORT_X]
    mass = kit.part_mass(asset, shell_p) + len(PORT_X) * kit.part_mass(asset, ins_p)
    mjcf.inertial(slot, meshes, mass)
    mjcf.visual_geom(slot, f"{shell_p.name}_visual", cache.visual(model, shell_p), shell_p.rgb)
    v_ins = cache.visual(model, ins_p)
    geoms = {"shell": [], "ports": {}}
    for k, h in pcs["shell"].items():
        g = f"shell_{k}"
        mjcf.collision_geom(slot, g, MU, mesh=_hull_file(cache, model, shell_p.name, k, h))
        geoms["shell"].append(g)
    ins_mesh = {k: _hull_file(cache, model, ins_p.name, k, h) for k, h in pcs["insert"].items()}
    geoms["latch"] = []
    for i, x in enumerate(PORT_X):
        pos = (x, 0.0, 0.0)
        mjcf.visual_geom(slot, f"{ins_p.name}_port{i + 1}_visual", v_ins, ins_p.rgb, pos=pos)
        geoms["ports"][str(i + 1)] = []
        for k, mesh_name in ins_mesh.items():
            g = f"port{i + 1}_{k}"
            extra = {"solref": latch_solref()} if k in LATCH_INSERT_PIECES else {}
            mjcf.collision_geom(slot, g, MU, mesh=mesh_name, pos=pos, **extra)
            geoms["ports"][str(i + 1)].append(g)
            if extra:
                geoms["latch"].append(g)
    file = model.write(model_dir / f"{stem}.slot.xml").name
    lo, hi = kit_bounds(meshes)
    return {"file": file, "body": {"body": "slot", "file": "slot", "fixed": True, "origin_cad": [0.0, 0.0, 0.0],
                                   "bounds": [lo.tolist(), hi.tolist()], "mass": mass,
                                   "parts": [shell_p.name] + [f"{ins_p.name} (port {i + 1})" for i in range(len(PORT_X))]},
            "geoms": geoms}


def build_plug(kit, asset, stem: str, model_dir, cache, prm: dict) -> dict:
    pcs = pieces()
    plug_p = asset.part("ethernet_plug")
    c_body = body_origin_cad()
    piv = pivot_cad()
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_plug")
    plug = mjcf.body(model.worldbody, "plug")
    ET.SubElement(plug, "freejoint", name="plug_free")
    body_hulls = pcs["plug_body"]
    inert = mjcf.inertial(plug, [h.copy().apply_translation(-c_body) for h in body_hulls.values()], PLUG_MASS)
    mjcf.visual_geom(plug, "ethernet_plug_body_visual", _visual_file(cache, model, "ethernet_plug_body",
                                                                      pcs["visual_body"]), plug_p.rgb, pos=-c_body)
    body_geoms = []
    for k, h in body_hulls.items():
        g = f"plug_{k}"
        mjcf.collision_geom(plug, g, MU, mesh=_hull_file(cache, model, plug_p.name, k, h), pos=-c_body)
        body_geoms.append(g)
    tab = mjcf.body(plug, "plug_tab", pos=piv - c_body)
    c = prm["conditioning"]
    ET.SubElement(tab, "joint", name="tab", type="hinge", axis="-1 0 0", range=mjcf.fmt(TAB_LIMIT),
                  stiffness=f"{KE_TAB:.6g}", damping=f"{c['damping']:.6g}", armature=f"{c['armature']:.6g}",
                  solimplimit=SOLIMPLIMIT)
    tab_hulls = pcs["plug_tab"]
    inert_tab = mjcf.inertial(tab, [h.copy().apply_translation(-piv) for h in tab_hulls.values()], prm["tab_mass_kg"])
    mjcf.visual_geom(tab, "ethernet_plug_tab_visual", _visual_file(cache, model, "ethernet_plug_tab",
                                                                    pcs["visual_tab"]), plug_p.rgb, pos=-piv)
    tab_geoms = []
    for k, h in tab_hulls.items():
        g = f"tab_{k}"
        mjcf.collision_geom(tab, g, MU, mesh=_hull_file(cache, model, plug_p.name, f"tab_{k}", h), pos=-piv,
                            solref=latch_solref())
        tab_geoms.append(g)
    model.exclude("plug", "plug_tab")                  # moulded together: the hinge is the joint (ContactBench)
    file = model.write(model_dir / f"{stem}.plug.xml").name
    allm = list(body_hulls.values()) + list(tab_hulls.values())
    lo, hi = kit_bounds(allm)
    return {"file": file,
            "body": {"body": "plug", "file": "plug", "fixed": False, "joint": "plug_free", "origin_cad": c_body.tolist(),
                     "bounds": [(lo - c_body).tolist(), (hi - c_body).tolist()], "mass": PLUG_MASS,
                     "mass_print": prm.get("plug_mass_print_kg"), "inertia_diag": inert["inertia_diag"],
                     "parts": [plug_p.name], "geoms": body_geoms},
            "tab": {"body": "plug_tab", "file": "plug", "parent": "plug", "joint": "tab", "origin_cad": piv.tolist(),
                    "pos_in_plug": (piv - c_body).tolist(), "mass": prm["tab_mass_kg"],
                    "inertia_diag": inert_tab["inertia_diag"], "geoms": tab_geoms}}


def kit_bounds(meshes):
    return np.min([m.bounds[0] for m in meshes], axis=0), np.max([m.bounds[1] for m in meshes], axis=0)


def build(kit, asset, choice: dict, slug: str, model_dir, cache) -> dict:
    stem = slug or asset_slug(asset.key)
    prm = variant_params(kit, asset)
    s = build_slot(kit, asset, stem, model_dir, cache)
    p = build_plug(kit, asset, stem, model_dir, cache, prm)
    report_collision(asset, cache.report)
    c_body = body_origin_cad()
    mid_z = 0.5 * (FLOOR_Z + BODY_TOP_Z)
    info = {
        "frame": "slot = the kit's CAD frame (z = 0 on the shell's base); plug = its body frame (origin_cad)",
        "ports_x_m": list(PORT_X), "port_axis_out": [0.0, 1.0, 0.0], "insert_dir": [0.0, -1.0, 0.0],
        "mouth_points": [[x, MOUTH_Y, mid_z] for x in PORT_X],
        "seat_plug_pos": {str(k): seat_pos(k).tolist() for k in range(1, len(PORT_X) + 1)},
        "seat_tab_rad": SEAT_TAB_RAD, "pass_tab_rad": PASS_RAD, "latch_play_m": LATCH_PLAY,
        "seat_travel_m": -SEAT_DY, "seat_depth_m": MOUTH_Y - BACK_WALL_Y,
        "cad_plug_pos": c_body.tolist(), "cad_port": CAD_PORT,
        "pivot_in_plug": (pivot_cad() - c_body).tolist(), "tab_axis_in_plug": [-1.0, 0.0, 0.0],
        "tab_sign": "positive presses the tab toward the plug (releases the latch)",
        "grasp_block_in_plug": [[PLUG_X - PLUG_HALF_W - c_body[0], REAR_Y[0] - c_body[1], REAR_Z[0] - c_body[2]],
                                [PLUG_X + PLUG_HALF_W - c_body[0], REAR_Y[1] - c_body[1], REAR_Z[1] - c_body[2]]],
        "slot_geoms": s["geoms"],
        "latch_geoms": {"slot": s["geoms"]["latch"], "plug": p["tab"]["geoms"], "solref": latch_solref()},
    }
    plug_body = dict(p["body"], tab=p["tab"])
    return {"files": {"slot": s["file"], "plug": p["file"]},
            "bodies": {"slot": s["body"], "plug": plug_body},
            "joints": {"tab": "tab", "plug": "plug_free"},
            "params": prm, "dof_forces": {}, "info": info}


def report_collision(asset, report: dict) -> None:
    """IMPORT_REPORT lines: every collision piece and how far it leaves its part (0 = exact)."""
    pcs = pieces()
    parts = {p.name: p.mesh() for p in asset.parts()}
    for part, group in (("ethernet_slot", "insert"), ("ethernet_slot_shell", "shell"), ("ethernet_plug", "plug_body"),
                        ("ethernet_plug", "plug_tab")):
        key = f"{part}:{group}" if part == "ethernet_plug" else part
        report[key] = {"mode": "hulls of CAD crops (no CoACD)",
                       "pieces": {k: {"faces": int(len(h.faces)), "bulge_mm": round(G.bulge(h, parts[part]) * 1e3, 3),
                                      "merged_um": round(h.metadata.get("merge_tol_m", 0.0) * 1e6, 1),
                                      "inward_um": round(h.metadata.get("inward_m", 0.0) * 1e6, 1)}
                                  for k, h in pcs[group].items()}}


# ── measured geometry (ray casts and sections of the CAD and of the hulls) ───────────────────────────────────────
def measure() -> dict:
    """The docstring's numbers from ray casts of the final CAD (mm), as ContactBench's ``measure``."""
    from ..kit import load_kit

    a = load_kit()["ethernet-plug-and-slot"]
    plug, ins, shell = (a.part(n).mesh() for n in ("ethernet_plug", "ethernet_slot", "ethernet_slot_shell"))
    r = G.ray_hits
    xc = PLUG_X
    out = {}
    walls = r(shell, [-0.06, 0.010, 0.015], [1.0, 0.0, 0.0])
    out["pockets_x_mm"] = [[round(walls[i] * 1e3, 3), round(walls[i + 1] * 1e3, 3)] for i in range(1, len(walls) - 1, 2)]
    out["pocket_z_mm"] = [round(v * 1e3, 3) for v in r(shell, [0.0, 0.010, -0.005], [0, 0, 1.0])[1:3]]
    out["mouth_y_mm"] = round(r(shell, [0.0075, 0.05, 0.015], [0, -1.0, 0])[-1] * 1e3, 3)
    out["insert"] = {
        "floor_z_mm": round(r(ins, [0.0, 0.005, 0.015], [0, 0, -1.0])[-1] * 1e3, 3),
        "back_wall_y_mm": round(r(ins, [0.0, 0.03, 0.015], [0, -1.0, 0])[-1] * 1e3, 3),
        "roof_z_mm_at_y": {f"{y:g}": round(r(ins, [0.0, y * MM, 0.015], [0, 0, 1.0])[0] * 1e3, 3)
                           for y in (3.0, 6.65, 10.0, 13.0, 16.2)},
        "lip_x_mm": [round(v * 1e3, 3) for v in r(ins, [-0.01, 0.0155, 0.021], [1.0, 0, 0])],
        "lip_bottom_z_mm": round(r(ins, [0.0045, 0.0155, 0.015], [0, 0, 1.0])[0] * 1e3, 3),
        "lip_inner_face_y_mm_at_z": {f"{z:g}": round(r(ins, [0.0045, 0.03, z * MM], [0, -1.0, 0])[-2] * 1e3, 3)
                                     for z in (20.4, 21.0, 21.8, 22.2)},
    }
    out["plug"] = {
        "width_x_mm": [round(v * 1e3, 3) for v in r(plug, [-0.03, 0.030, 0.015], [1.0, 0, 0])],
        "nose_z_mm": [round(v * 1e3, 3) for v in r(plug, [xc, 0.030, 0.0], [0, 0, 1.0])[:2]],
        "rear_z_mm": [round(v * 1e3, 3) for v in r(plug, [xc + 0.0045, 0.044, 0.0], [0, 0, 1.0])],
        "nose_y_mm": round(r(plug, [xc, 0.0, 0.015], [0, 1.0, 0])[0] * 1e3, 3),
        "rear_front_y_mm": round(r(plug, [xc, 0.0, 0.011], [0, 1.0, 0])[0] * 1e3, 3),
        "tail_end_y_mm": round(r(plug, [xc, 0.0, 0.015], [0, 1.0, 0])[-1] * 1e3, 3),
    }
    zt = r(plug, [xc, 0.030, 0.0], [0, 0, 1.0])
    zt2 = r(plug, [xc, 0.033, 0.0], [0, 0, 1.0])
    slope = (zt2[-1] - zt[-1]) / 0.003
    out["tab"] = {
        "slope_deg": round(float(np.degrees(np.arctan(slope))), 3),
        "thickness_vertical_mm": round((zt[-1] - zt[-2]) * 1e3, 3),
        "thickness_normal_mm": round((zt[-1] - zt[-2]) * np.cos(np.arctan(slope)) * 1e3, 3),
        "wide_x_mm": [round(v * 1e3, 3) for v in r(plug, [-0.03, 0.033, zt2[-1] - 0.0005], [1.0, 0, 0])],
        "shoulder_y_mm": round(r(plug, [xc + 0.0045, 0.06, 0.022], [0, -1.0, 0])[-1] * 1e3, 3),
        "narrow_x_mm": [round(v * 1e3, 3) for v in r(plug, [-0.03, 0.040, 0.0242], [1.0, 0, 0])],
        "free_end_y_mm": round(r(plug, [xc, 0.06, 0.0250], [0, -1.0, 0])[-1] * 1e3, 3),
        "notch_y_mm": round(TAB_NOTCH[0] * 1e3, 3), "pivot_yz_mm": [round(v * 1e3, 3) for v in PIVOT_YZ],
    }
    out["clearance_x_per_side_mm"] = round((POCKET_HALF_W - PLUG_HALF_W) * 1e3, 3)
    out["clearance_above_nose_mm"] = round((ROOF_Z - BODY_TOP_Z) * 1e3, 3)
    return out


def _slot_sections(dx: float) -> list[np.ndarray]:
    pcs = pieces()
    secs = [G.section(h, dx) for h in pcs["insert"].values()] + [G.section(h, dx) for h in pcs["shell"].values()]
    return [s for s in secs if len(s) >= 3]


def _sections(group: str, x: float) -> list[np.ndarray]:
    return [s for s in (G.section(h, x) for h in pieces()[group].values()) if len(s) >= 3]


def seat_travel(tol: float = 5e-6) -> float:
    """The plug body's travel [m] from its CAD pose until its hulls meet the slot's (YZ sections at two x), counting
    overlaps beyond ``tol`` (the nose rests on the floor hull within the crops' 1 um offsets)."""
    seat = []
    for dx in (0.0010, 0.0045):
        sl = _slot_sections(dx)
        bd = _sections("plug_body", PLUG_X + dx)

        def hit(dy):
            return any(G.overlap(b + [dy, 0.0], s, tol=tol) for b in bd for s in sl)
        lo, hi = 0.0, -0.030
        for _ in range(50):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if not hit(m) else (lo, m)
        seat.append(lo)
    return -max(seat) - tol


def latch_kinematics(step: float = 0.05e-3) -> dict:
    """The tab's travel along the insertion on the COLLISION GEOMETRY (ContactBench's ``latch_kinematics`` on the
    exact CAD): in the channel (|dx| = 1 mm: the centre strip under the ramp roof) and the ears (|dx| = 4.5 mm: an ear
    against a lip), the least hinge angle at which the rigid tab clears the slot at each insertion depth."""
    piv = np.array(PIVOT_YZ)
    profiles = [(_sections("plug_tab", PLUG_X + dx), _slot_sections(dx)) for dx in (0.0010, 0.0045)]

    def overlap(theta, dy):
        for tb, sl in profiles:
            for t in tb:
                g = G.rotate_yz(t, theta, piv) + [dy, 0.0]
                if any(G.overlap(g, s, tol=1e-9) for s in sl):
                    return True
        return False

    def theta_min(dy):
        if not overlap(0.0, dy):
            return 0.0
        lo, hi = 0.0, 0.40
        if overlap(hi, dy):
            return float("nan")
        for _ in range(24):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if not overlap(m, dy) else (m, hi)
        return hi

    dys = np.append(np.arange(-0.010, SEAT_DY - 1e-9, -step), SEAT_DY)
    th = np.array([theta_min(d) for d in dys])
    i_max = int(np.nanargmax(th))
    after = np.nonzero((np.arange(len(th)) > i_max) & (th < 0.5 * th[i_max]))[0]
    i_snap = int(after[0]) if len(after) else len(th) - 1
    first = np.nonzero(th > 1e-4)[0]
    # the stop: the tab's underside on the body's top face (hull vertices > 2 mm from the hinge)
    v = np.vstack([h.vertices for h in pieces()["plug_tab"].values()])[:, 1:] - piv
    far = np.linalg.norm(v, axis=1) > 0.002
    dz_top = BODY_TOP_Z - piv[1]
    stops = []
    for dy_, dz_ in v[far]:
        rr, psi = np.hypot(dy_, dz_), np.arctan2(dy_, dz_)
        if abs(dz_top / rr) <= 1.0:
            a0 = np.arccos(dz_top / rr)
            stops += [t for t in (a0 - psi, -a0 - psi, a0 - psi + 2 * np.pi) if 0.0 < t < 0.6]
    stop = float(min(stops)) if stops else float("nan")
    ws = np.arange(0.0, 0.0016, 0.01e-3)
    tw = np.array([theta_min(SEAT_DY + w) for w in ws])
    rising = np.nonzero(np.diff(tw) > np.radians(0.2))[0]
    play = float(ws[rising[0]]) if len(rising) else float("nan")
    return {"depth_mm": np.round((dys - SEAT_DY) * 1e3, 3), "theta_deg": np.degrees(th),
            "first_contact_mm_from_seat": round(float((dys[first[0]] - SEAT_DY) * 1e3), 2) if len(first) else None,
            "max_deg": round(float(np.degrees(th[i_max])), 2),
            "max_at_mm_from_seat": round(float((dys[i_max] - SEAT_DY) * 1e3), 2),
            "snap_at_mm_from_seat": round(float((dys[i_snap] - SEAT_DY) * 1e3), 2),
            "seat_deg": round(float(np.degrees(th[-1])), 2), "stop_deg": round(float(np.degrees(stop)), 2),
            "withdrawal_play_mm": round(play * 1e3, 2),
            "tab_deg_at_play": round(float(np.degrees(tw[rising[0]])), 2) if len(rising) else None}
