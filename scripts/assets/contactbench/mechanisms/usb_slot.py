"""USB slot (``usb-slot``): the printed shell, the keyed centre and one printed spring part whose two jaws clamp the
stick.

A port of ``force_bench.kit.mechanisms.usb_slot`` (contactbench-sim) to MJCF; its docstring has the CAD measurements,
the model, the parameters and the probe numbers.  Slot frame = the kit's CAD assembly frame: the shell stands on the
table with its MOUTH ON TOP (top face z = 22 mm), the stick goes in straight down (-z).  Bodies and joints:

    slot        static (the file's root body has no joint): the shell and the centre collide as primitives and
                convex pieces measured on the CAD (:func:`measure_slot`, :func:`slot_shapes`), since Genesis collides
                convex shapes and the plug has 0.175 mm of play per side in the mouth: the 1 mm top wall
                (z 21..22) around the 12.35 x 5.35 mm mouth with its entry round (a 0.5 mm fillet on the CAD;
                ContactBench's docstring says 0.2 mm), the outer walls, the two ribs that narrow the cavity to
                y = +-3.675 mm over |x| <= 4 mm in front of and behind the plug (45 deg lead-in under the mouth),
                the keyed tongue (its hull: x +-4.72, y -1.535..-0.025, z 10..20.5) and the centre block whose
                top (z = 10) stops the plug tip.  The printed spring is drawn (its flexures and frame) and does
                not collide (as in ContactBench).
    jaw_right   slide ``jaw_right`` along +x (outward): the spring part cropped to 5 <= x <= 8.4 mm, z >= 10.25 mm
                (ContactBench's jaw collider: the block with its real lead-in and 0.4 mm of its flexure stubs) as
                one hull, reduced from 696 to 500 faces within 0.012 mm (Genesis would decimate it at load, by
                0.02 mm both ways); the flexure's stiffness ``ke`` toward its CAD pose, travel -0.2 / +1.2 mm; it
                collides only with what enters the slot (excluded against the slot and the other jaw, as
                ContactBench).  Its inertial sits at the hull's centroid, off the body origin (MuJoCo's
                ``body_simple`` shortcut would give the jaw's contacts 3x its translational inverse weight).
    jaw_left    the same at x < 0, opening along -x.

Parameters (ContactBench's values and provenance):

    indent    jaw face |x|   interference   ke [N/m per jaw]   source
    0.2 mm    5.8 mm         0.2 mm         66000              estimate: plane-stress FEM of the printed flexure
    0.4 mm    5.6 mm         0.4 mm         66000              (E = 3 GPa, nu = 0.35); not measured
    0.6 mm    5.4 mm         0.6 mm         66000

    jaw damping 60 N.s/m, jaw mass 30 g (a conditioning value; the printed block is 0.3 g), mu 0.4 (sim.yaml).

Conditioning (:func:`jaw_conditioning`; Genesis integrates joint stiffness explicitly, and drops a sliding contact
for a step when its friction lifts it off): each jaw carries an armature that keeps omega * dt = :data:`OMEGA_DT` =
0.4 at dt = :data:`DT_MAX` (1.62 kg on the 30 g jaw) and ContactBench's damping ratio, 0.67 of critical (kd = 445
N.s/m; ContactBench: 60 N.s/m on its 30 g jaw).  Why: as for the outlet's pads (``outlet.py``), a stick sliding along
a jaw lifts the contact off at about mu x its speed and Genesis drops it for a step; the jaw springs back by
(omega dt)^2 / (1 + 2 zeta omega dt) of its deflection and hits the stick.  With omega * dt = 0.8 and ContactBench's
damping force that chatter costs 4-15 % of the sliding force; with this conditioning the sliding force is within
0..-9 % of ContactBench's measured one at dt 0.5-2 ms (``probes_insertion``).  The price is a damping force kd x the
jaw's speed while the stick's nose opens it, ~2 N at the probe's 5 mm/s, ~20 N at 50 mm/s (ContactBench: 0.3 / 3 N).

CONTACT STIFFNESS (ContactBench's docstring, and fact 6 of the port brief): a jaw loads the stick through a contact
whose stiffness, in Genesis as under MuJoCo, scales with the effective mass of the bodies it acts on over dt^2.  A
gram-scale FREE stick (print estimate 1.5-4 g) sinks into the 66 N/mm jaws instead of opening them; the probes of
``probes_insertion`` measure how much, and a task with a free stick needs the conditioning mass they report
(ContactBench uses 15 g).  On the probe rail (the stick's lateral motion is a joint) the effective mass is the jaw's.

``info["seats"]`` gives every stick's pose in the slot frame (ContactBench's ``seat_pose``): plug tip on the centre
block, plug centred in the mouth, channel over the key; ``flipped`` is half a turn about the slot axis (the channel
away from the key: such a stick stops on the key, 1.5 mm in).
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .. import mjcf
from ..naming import asset_slug
from . import _insertion_geom as G

MM = 1e-3

# ── ContactBench's model (force_bench.kit.mechanisms.usb_slot) ────────────────────────────────────────────────────
KE_JAW = 66000.0
KE_SOURCE = "estimate: plane-stress FEM of the printed flexure (E = 3 GPa, nu = 0.35); not measured"
KD_JAW = 60.0               # ContactBench's jaw damping: 0.67 of critical on its 30 g jaw (JAW_ZETA)
JAW_MASS = 0.030            # kg, ContactBench's conditioning value (printed block: 0.3 g)
JAW_TRAVEL = (-0.0002, 0.0012)
JAW_CROP_X = (0.0050, 0.0084)
JAW_CROP_Z = 0.01025
MU = 0.4                    # sim.yaml usb-slot mu
PLUG_HALF_W = 0.0060
# stick CAD frame -> slot frame: plug (+x in the stick files) points DOWN, the stick's 12 mm axis (y) along the
# slot's x, its 5 mm axis (z, the channel on the +z side) along slot -y, over the key tongue
R_STICK = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
R_FLIP = np.diag([-1.0, -1.0, 1.0])
STICKS = ("usb-stick-1", "usb-stick-2", "usb-stick-3", "usb-stick-4")
START_GAP = 0.002           # approach: plug tip this far above the mouth

# ── Genesis conditioning ─────────────────────────────────────────────────────────────────────────────────────────
DT_MAX = 2.0e-3
OMEGA_DT = 0.4              # jaw spring: omega * dt at DT_MAX (a slow jaw falls little when a contact drops)


def decomp(asset, part):
    return None              # nothing collides as CoACD pieces


def indent_mm(label: str | None) -> float:
    return float(label.split("mm")[0]) if label else 0.2


def spring_params(indent: float) -> dict:
    return {"indent_mm": indent, "ke_N_per_m": KE_JAW, "interference_mm": indent,
            "jaw_force_seated_N": round(KE_JAW * indent * MM, 3), "sliding_N": round(2 * MU * KE_JAW * indent * MM, 3),
            "source": KE_SOURCE}


def jaw_armature(ke: float) -> float:
    """Armature [kg] of a jaw: omega * dt = OMEGA_DT at DT_MAX (omega = sqrt(ke / (mass + armature)))."""
    return max(0.0, ke * DT_MAX ** 2 / OMEGA_DT ** 2 - JAW_MASS)


#: ContactBench's jaw damping ratio, kept on the conditioned jaw
JAW_ZETA = KD_JAW / (2.0 * np.sqrt(KE_JAW * JAW_MASS))


def jaw_conditioning(ke: float) -> tuple[float, float]:
    """The jaw joint's (armature, damping) for Genesis: omega * dt = OMEGA_DT at DT_MAX, ContactBench's ratio."""
    arm = jaw_armature(ke)
    return arm, 2.0 * JAW_ZETA * float(np.sqrt(ke * (JAW_MASS + arm)))


# ── geometry, measured on the CAD ───────────────────────────────────────────────────────────────────────────────
def _holes(mesh, z):
    return [lp for lp in G.section(mesh, 2, z) if lp["depth"] == 1]


def _bounds_at(mesh, z):
    ls = [lp for lp in G.section(mesh, 2, z) if lp["depth"] == 0]
    return (np.min([lp["lo"] for lp in ls], axis=0), np.max([lp["hi"] for lp in ls], axis=0)) if ls else None


def _entry_round(shell: trimesh.Trimesh, top: float, m_lo, m_hi) -> float:
    """Radius of the mouth's entry round: in the vertical sections through the mouth's centre, how far the opening's
    edge on the top face stands back from the mouth's wall."""
    c = 0.5 * (np.asarray(m_lo) + np.asarray(m_hi))
    half = 0.5 * (np.asarray(m_hi) - np.asarray(m_lo))
    r = []
    for axis, k in ((0, 1), (1, 0)):            # section x = c_x: points (y, z); section y = c_y: points (x, z)
        for lp in G.section(shell, axis, float(c[1 - k])):
            p = lp["p2"]
            d = np.abs(p[:, 0] - c[k])
            on_top = (np.abs(p[:, 1] - top) < 1e-7) & (d >= half[k] - 1e-7) & (d < half[k] + 2.0 * MM)
            if on_top.any():
                r.append(float(d[on_top].min() - half[k]))
    return float(np.round(max(r) / (0.001 * MM)) * 0.001 * MM) if r else 0.0


def _crossings(poly: np.ndarray, y: float) -> np.ndarray:
    """x of every crossing of a closed polygon's boundary with the line {second coordinate = y}."""
    a, b = poly, np.roll(poly, -1, axis=0)
    c = (a[:, 1] - y) * (b[:, 1] - y) < 0.0
    return a[c, 0] + (y - a[c, 1]) / (b[c, 1] - a[c, 1]) * (b[c, 0] - a[c, 0])


def measure_slot(shell: trimesh.Trimesh, centre: trimesh.Trimesh) -> dict:
    """The slot's collision-relevant geometry (slot frame, m)."""
    lo, hi = shell.bounds
    top = float(hi[2])
    mouth = min(_holes(shell, top - 0.5 * MM), key=lambda lp: lp["area"])
    m_lo, m_hi = mouth["lo"], mouth["hi"]
    # top wall underside: where the mouth opens into the cavity
    z = top - 0.5 * MM
    while True:
        hs = _holes(shell, z - 0.02 * MM)
        if not hs or max(lp["area"] for lp in hs) > 2.0 * mouth["area"]:
            break
        z -= 0.02 * MM
    wall_bot = round(z / (0.01 * MM)) * 0.01 * MM
    r_e = _entry_round(shell, top, m_lo, m_hi)
    cav = max(_holes(shell, wall_bot - 2.0 * MM), key=lambda lp: lp["area"])
    # the cavity next to the mouth (|x| just past the mouth, mid-height): its front and back walls
    zm = 0.5 * (wall_bot + 10.0 * MM)
    cl = max(_holes(shell, zm), key=lambda lp: lp["area"])["p2"]
    y_front, y_back = G._hline(cl[:, ::-1], float(m_hi[0]) + 1.0 * MM)     # where x = 1 mm past the mouth crosses it
    # ... and how far along x that front wall runs before the cavity deepens (the spring frame's pockets)
    xs = _crossings(cl, 0.5 * (y_front + float(cav["lo"][1])))
    x_inner = float(np.min(np.abs(xs)))
    # the centre: the tongue above the block, the block, the base
    ctop = float(centre.bounds[1][2])
    zs = np.arange(0.2, ctop / MM, 0.1) * MM
    widths = [(_bounds_at(centre, float(z))[1][0] - _bounds_at(centre, float(z))[0][0]) for z in zs]
    block_top = next(float(z) for z, w in zip(zs, widths) if z > 5 * MM and w < 0.0100)       # tongue starts
    block_top = float(np.round(block_top / (0.5 * MM)) * 0.5 * MM)
    base_top = next(float(z) for z, w in zip(zs, widths) if z > 5 * MM and w < 0.0125)
    base_top = float(np.floor(base_top / (0.25 * MM)) * 0.25 * MM)
    b_lo, b_hi = _bounds_at(centre, block_top - 0.5 * MM)
    base_lo, base_hi = _bounds_at(centre, 1.0 * MM)
    tongue = G.region_hull(centre, (None, None, block_top + 1e-6), (None, None, None))
    return {"top_z": top, "bounds": [lo.tolist(), hi.tolist()], "mouth": {"lo": m_lo.tolist(), "hi": m_hi.tolist()},
            "top_wall_bottom_z": wall_bot, "entry_round": r_e,
            "cavity": {"lo": cav["lo"].tolist(), "hi": cav["hi"].tolist(), "front_y": y_front, "back_y": y_back,
                       "inner_half_x": x_inner},
            "block": {"lo": [*b_lo.tolist(), base_top], "hi": [*b_hi.tolist(), block_top]},
            "base": {"lo": [*base_lo.tolist(), 0.0], "hi": [*base_hi.tolist(), base_top]},
            "tongue": tongue, "key_top_z": float(tongue.bounds[1][2]), "seat_tip_z": block_top}


def slot_shapes(meas: dict, shell: trimesh.Trimesh) -> list[dict]:
    """Shell and centre as primitives and convex pieces of the CAD (slot frame): the top wall around the mouth with
    its entry round, the outer walls, the ribs that narrow the cavity in front of and behind the plug (and their
    lead-in under the mouth) and the inner front wall; the centre's block and base (boxes) and its key tongue (its
    hull: its section is convex).  The pockets of the spring's frame (|x| > 15.7 mm) are filled: nothing that
    enters the mouth reaches them."""
    (X0, Y0, _), (X1, Y1, _) = meas["bounds"]
    top, wb, r_e = meas["top_z"], meas["top_wall_bottom_z"], meas["entry_round"]
    (mx0, my0), (mx1, my1) = meas["mouth"]["lo"], meas["mouth"]["hi"]
    cv = meas["cavity"]
    (cx0, cy0), (cx1, cy1) = cv["lo"], cv["hi"]
    yf, yb, xi = cv["front_y"], cv["back_y"], cv["inner_half_x"]
    out = G.plate_pieces([X0, X1, mx0, mx1], [Y0, Y1, my0, my1], [((mx0, my0), (mx1, my1))], wb, top, r_e, "top_wall")
    out += [G.box_shape((X0, Y0, 0.0), (cx0, Y1, wb), "wall_left"),
            G.box_shape((cx1, Y0, 0.0), (X1, Y1, wb), "wall_right"),
            G.box_shape((cx0, Y0, 0.0), (cx1, cy0, wb), "wall_front"),
            G.box_shape((cx0, cy1, 0.0), (cx1, Y1, wb), "wall_back")]
    z0 = meas["seat_tip_z"]
    xw = mx1 + 2.0 * MM
    e = 1e-6
    windows = {"rib_back": ((-xw, my1 - 0.1 * MM), (xw, yb - e)),
               "rib_front": ((-xw, yf + e), (xw, my0 + 0.1 * MM)),
               "wall_front_inner": ((-xi, cy0 + e), (xi, yf))}
    for name, win in windows.items():
        zlo = 0.0 if name == "wall_front_inner" else z0
        for i, h in enumerate(G.convex_pieces(shell, 2, zlo, wb - e, win, tol=G.TOL_CONTACT)):
            out.append(G.as_shape(h, name=f"{name}_{i:02d}"))
    out += [G.box_shape(meas["block"]["lo"], meas["block"]["hi"], "centre_block"),
            G.box_shape(meas["base"]["lo"], meas["base"]["hi"], "centre_base"),
            {"mesh": meas["tongue"], "name": "centre_key"}]
    return out


def jaw_hull(spring: trimesh.Trimesh, side: int) -> tuple[trimesh.Trimesh, float]:
    """The jaw's convex hull, reduced to 500 faces (Genesis would decimate the 696-face hull at load, moving it
    0.1-0.15 mm); returns it and the reduction's deviation [m] (``G.reduce_hull``, an inner approximation)."""
    x0, x1 = JAW_CROP_X
    lo, hi = ((x0, None, JAW_CROP_Z), (x1, None, None)) if side > 0 else ((-x1, None, JAW_CROP_Z), (-x0, None, None))
    return G.reduce_hull(G.region_hull(spring, lo, hi))


def spring_frame(spring: trimesh.Trimesh) -> trimesh.Trimesh:
    """The spring part without its jaw blocks (drawn static; the jaws are drawn on their bodies)."""
    c = spring.triangles_center
    x0, x1 = JAW_CROP_X
    jaw = (np.abs(c[:, 0]) >= x0) & (np.abs(c[:, 0]) <= x1) & (c[:, 2] >= JAW_CROP_Z)
    out = trimesh.Trimesh(spring.vertices, spring.faces[~jaw], process=False)
    out.remove_unreferenced_vertices()
    return out


def jaw_face_x(jaw: trimesh.Trimesh) -> float:
    s = G.hull_section(jaw, 2, 0.015)
    return float(np.min(np.abs(s[:, 0])))


# ── poses of the sticks ──────────────────────────────────────────────────────────────────────────────────────────
def plug_reference(stick: trimesh.Trimesh) -> tuple[float, float, float]:
    """(x_tip, y_c, z_c) in the stick's CAD frame: the plug tip and the centre of the plug's outer section 3 mm
    behind it (ContactBench's plug_reference)."""
    x_tip = float(stick.bounds[1][0])
    ls = [lp for lp in G.section(stick, 0, x_tip - 3.0 * MM) if lp["depth"] == 0]
    lo = np.min([lp["lo"] for lp in ls], axis=0)
    hi = np.max([lp["hi"] for lp in ls], axis=0)
    return x_tip, float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))


def seat_pose(stick: trimesh.Trimesh, seat_tip_z: float, flipped: bool = False, lift: float = 0.0) -> np.ndarray:
    """Slot frame <- stick CAD frame (4x4), fully inserted (or raised by ``lift``); ``flipped``: upside down."""
    x_tip, y_c, z_c = plug_reference(stick)
    T = np.eye(4)
    T[:3, :3] = R_STICK
    T[:3, 3] = -R_STICK @ np.array([x_tip, y_c, z_c]) + np.array([0.0, 0.0, seat_tip_z + lift])
    if flipped:
        F = np.eye(4)
        F[:3, :3] = R_FLIP
        T = F @ T
    return T


@functools.lru_cache(maxsize=None)
def _seats(kit_root: str) -> dict:
    from ..kit import load_kit

    kit = load_kit(kit_root)
    a = kit["usb-slot"]
    meas = measure_slot(a.part("usb_slot_shell").mesh(), a.part("usb_slot_center").mesh())
    out = {}
    for k in STICKS:
        if k not in kit:
            continue
        st = kit[k].parts({})[0].mesh()
        origin = 0.5 * (st.bounds[0] + st.bounds[1])
        lift = (meas["top_z"] - meas["seat_tip_z"]) + START_GAP
        e = {}
        for nm, fl, lf in (("seat", False, 0.0), ("approach", False, lift), ("flipped_approach", True, lift)):
            T = seat_pose(st, meas["seat_tip_z"], fl, lf)
            e[nm] = {"pos": T[:3, 3].round(9).tolist(), "quat_wxyz": mjcf.quat_from_matrix(T[:3, :3]).round(9).tolist(),
                     "body_pos": (T[:3, :3] @ origin + T[:3, 3]).round(9).tolist()}
        x_tip, _, _ = plug_reference(st)
        x_sh = G.usb_plug_frame(st)["x_shoulder"]
        if x_sh is not None:            # the shoulder face: the vertices just in front of the 0.05 mm search step
            v = np.asarray(st.vertices)[:, 0]
            x_sh = float(np.max(v[(v >= x_sh - 1e-9) & (v <= x_sh + 0.06 * MM)], initial=x_sh))
        e["plug_length_mm"] = None if x_sh is None else round((x_tip - x_sh) / MM, 3)
        e["shoulder_gap_mm"] = None if x_sh is None else round(
            (x_tip - x_sh - (meas["top_z"] - meas["seat_tip_z"])) / MM, 3)
        e["seats_on"] = "tip and shoulder" if x_sh is not None and abs(e["shoulder_gap_mm"]) < 0.01 else "tip"
        out[asset_slug(k)] = e
    return out


def stick_seats(kit) -> dict:
    return _seats(str(kit.root.parents[1]))


# ── build ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _mesh_file(model, cache, name: str, mesh: trimesh.Trimesh, sub: str) -> str:
    file = f"{sub}/{name}.{'obj' if sub.startswith('collision') else 'stl'}"
    mjcf.export_mesh(mesh, cache.dir / "meshes" / file)
    return model.mesh(f"{sub.replace('/', '_')}_{name}", file)


def build(kit, asset, choice: dict, slug: str, model_dir, cache, ke: float | None = None,
          kd: float | None = None) -> dict:
    indent = indent_mm(choice.get("Insertion force"))
    prm = spring_params(indent)
    if ke is not None:
        prm.update(ke_N_per_m=float(ke), source="override", jaw_force_seated_N=round(float(ke) * indent * MM, 3),
                   sliding_N=round(2 * MU * float(ke) * indent * MM, 3))
    ke = float(prm["ke_N_per_m"])
    arm, kd_c = jaw_conditioning(ke)
    kd = kd_c if kd is None else float(kd)
    om = float(np.sqrt(ke / (JAW_MASS + arm)))
    parts = asset.parts(choice)
    shell_p, centre_p = asset.part("usb_slot_shell", choice), asset.part("usb_slot_center", choice)
    spring_p = next(p for p in parts if p.name.startswith("usb_slot_spring"))
    meas = measure_slot(shell_p.mesh(), centre_p.mesh())
    spring = spring_p.mesh()
    prm.update(kd=round(kd, 3), kd_contactbench=KD_JAW, mu=MU, jaw_mass_kg=JAW_MASS, jaw_armature_kg=round(arm, 6),
               jaw_travel_mm=[v / MM for v in JAW_TRAVEL],
               conditioning={"jaw_armature_kg": round(arm, 6), "jaw_kd": round(kd, 3),
                             "rule": f"omega*dt = {OMEGA_DT} at dt = {DT_MAX} s, ContactBench's damping ratio",
                             "omega_rad_s": round(om, 3), "omega_dt_at_0p5ms": round(om * 5e-4, 3),
                             "omega_dt_at_1ms": round(om * 1e-3, 3), "omega_dt_at_2ms": round(om * 2e-3, 3),
                             "damping_ratio": round(kd / (2.0 * np.sqrt(ke * (JAW_MASS + arm))), 3),
                             "damping_ratio_contactbench": round(float(JAW_ZETA), 3),
                             "note": "a slow jaw with ContactBench's damping ratio: Genesis drops a sliding jaw "
                                     "contact for a step (pyramidal friction lift-off, no contact margin); the jaw's "
                                     "fall in that step and its impact cost the sliding force (usb_slot.py docstring)"},
               provenance={"ke": KE_SOURCE, "mass, travel, crop, kd_contactbench": "ContactBench usb_slot.py",
                           "mu": "sim.yaml",
                           "jaw armature, kd": "Genesis conditioning (explicit joint stiffness; contact chatter)",
                           "shell, centre": "primitives and convex pieces measured on the CAD (slot_shapes)"})
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{slug}")
    slot = mjcf.body(model.worldbody, "slot")
    mjcf.visual_geom(slot, f"{shell_p.name}_visual", cache.visual(model, shell_p), shell_p.rgb)
    mjcf.visual_geom(slot, f"{centre_p.name}_visual", cache.visual(model, centre_p), centre_p.rgb)
    frame = spring_frame(spring)
    mjcf.visual_geom(slot, f"{spring_p.name}_frame_visual",
                     _mesh_file(model, cache, f"{spring_p.name}_frame", mjcf.decimate(frame, 8000), "visual"),
                     spring_p.rgb)
    shapes = slot_shapes(meas, shell_p.mesh())
    for sh in shapes:
        if "box" in sh:
            mjcf.collision_geom(slot, sh["name"], MU, box=sh["box"], pos=sh["pos"])
        else:
            mjcf.collision_geom(slot, sh["name"], MU, mesh=_mesh_file(model, cache, sh["name"], sh["mesh"],
                                                                     "collision/usb_slot"))
    jaws = {}
    for name, side in (("jaw_right", 1), ("jaw_left", -1)):
        tm, red = jaw_hull(spring, side)
        c = 0.5 * (tm.bounds[0] + tm.bounds[1])
        b = mjcf.body(slot, name, pos=c)
        local = tm.copy()
        local.apply_translation(-c)
        mjcf.inertial(b, [local], JAW_MASS)
        ET.SubElement(b, "joint", name=name, type="slide", axis=mjcf.fmt([float(side), 0.0, 0.0]),
                      range=mjcf.fmt(list(JAW_TRAVEL)), stiffness=f"{ke:.6g}", damping=f"{kd:.6g}",
                      armature=f"{arm:.6g}")
        mname = _mesh_file(model, cache, f"{name}_{slug}", local, "collision/usb_slot_jaws")
        mjcf.collision_geom(b, f"{name}_c", MU, mesh=mname)
        mjcf.visual_geom(b, f"{name}_visual", mname, spring_p.rgb)
        model.exclude("slot", name)
        jaws[name] = {"body": name, "joint": name, "pos": c.tolist(), "open_axis": [float(side), 0.0, 0.0],
                      "face_x_mm": round(jaw_face_x(tm) / MM, 4), "hull_reduced_mm": round(red / MM, 4)}
    model.exclude("jaw_right", "jaw_left")
    model.write(model_dir / f"{slug}.xml")
    lo, hi = meas["bounds"]
    info = {"top_z": meas["top_z"], "mouth": meas["mouth"],
            "mouth_play_mm": round((meas["mouth"]["hi"][0] - PLUG_HALF_W) / MM, 4),
            "top_wall_bottom_z": meas["top_wall_bottom_z"], "entry_round_mm": round(meas["entry_round"] / MM, 3),
            "seat_tip_z": meas["seat_tip_z"], "key_top_z": meas["key_top_z"], "jaws": jaws,
            "insert_axis": [0.0, 0.0, -1.0], "slot_geoms": len(shapes), "seats": stick_seats(kit),
            "seat_start_gap_mm": START_GAP / MM}
    return {"files": {"usb_slot": f"{slug}.xml"},
            "bodies": {"slot": {"body": "slot", "fixed": True, "bounds": [lo, hi], "origin_cad": [0.0, 0.0, 0.0]},
                       "jaw_right": {"body": "jaw_right"}, "jaw_left": {"body": "jaw_left"}},
            "joints": {"jaw_right": "jaw_right", "jaw_left": "jaw_left"},
            "params": prm, "dof_forces": {}, "info": info}
