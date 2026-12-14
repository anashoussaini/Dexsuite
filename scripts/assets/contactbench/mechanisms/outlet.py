"""Outlet (``outlet``): the printed shell with a printed contact spring, as a static shell with one sprung pad per
blade slot.

A port of ``force_bench.kit.mechanisms.outlet`` (contactbench-sim) to MJCF; its docstring and
``examples/force_response/README.md`` describe the pad model and its fit.  Outlet frame = the kit's CAD frame: the
face plate on top (z = 22.5 mm), the blades go in straight down (-z).  Bodies and joints:

    shell       static (the file's root body has no joint).  ContactBench collides the shell as a fine SDF (the
                blades have 0.25 mm of play per side in their slots); Genesis collides convex shapes, so the shell
                is primitives measured on the CAD (:func:`measure_shell`): the 2 mm face plate (z 20.5..22.5)
                around the two blade slots (9.0 x 2.5 and 6.9 x 2.5 mm) with their 0.5 mm entry rounds, the
                D-shaped ground hole (r 2.5 mm + a 2.5 mm flat, blind: floor at z = 4.0, i.e. 18.5 mm deep; its
                round side as tangent wedges, 0.05 mm larger than the CAD at their corners) and the solid blocks
                around the spring pocket (x -10.8..1.0, y +-25.6, open at the bottom).  The printed spring is drawn
                only (ContactBench: not simulated as a deforming body).
    pad_wide    slide ``pad_wide`` normal to the 9 mm slot's outer wall (opening = -y), the pad of
                ``force_bench.tasks.plug_insert_arm``: a prism 11 mm long whose grip face stands ``protrusion`` into
                the slot, with a curved entry tangent to it that recedes to the wall over ``prot / tan(30 deg)``;
                crest 2 mm below the face, bottom at z = 5.5 mm (below the seated blade tips); spring ``ke``
                toward its rest pose on the joint's lower limit, travel 0..3 mm.  It collides with what enters the
                slot only (excluded against the shell, as ContactBench filters it).  Its inertial sits at the
                prism's centroid, off the body origin (MuJoCo's ``body_simple`` shortcut would give the pad's
                contacts 3x its translational inverse weight).
    pad_narrow  the same in the 6.9 mm slot (opening = +y).

The pads stand on the slots' OUTER walls, and the slots are 0.3 mm farther apart than the blades (13.3 vs 13.0 mm):
a centred block has 0.4 mm between each blade and its outer wall, so a pad standing ``protrusion`` = indent +
0.4 mm into its slot is pushed back by the indent, and the sliding insertion force is 2 mu ke indent
(:func:`spring_params`, ``params["plateau_N"]``).

Parameters (ContactBench's values and provenance, examples/force_response/README.md):

    indent    protrusion   ke [N/m]   source
    0.4 mm    0.80 mm      28000      fitted to measured insertion force (UR arm, wrist F/T, 10 trials)
    0.7 mm    1.10 mm      36700      interpolated between the two measured springs
    0.85 mm   1.25 mm      41000      fitted to measured insertion force
    1 mm      1.40 mm      45300      extrapolated (not measured)

    pad damping 15 N.s/m, pad mass 10 g, travel 3 mm, flare 30 deg, crest 2 mm below the face, pad bottom 5.5 mm
    (ContactBench), mu 0.4 (sim.yaml).

Conditioning (:func:`pad_conditioning`; Genesis integrates joint stiffness explicitly, and drops a sliding contact
for a step when its friction lifts it off): each pad carries an armature that keeps omega * dt = :data:`OMEGA_DT` =
0.4 at dt = :data:`DT_MAX` (omega = sqrt(ke / (mass + armature)); 0.69-1.12 kg on the 10 g pad) and is critically
damped (kd = 2 sqrt(ke (mass + armature)) = 280-453 N.s/m; ContactBench: 15 N.s/m, 0.37 of critical on its 10 g
pad).  Why: a blade sliding along a pad lifts the contact off at about mu x its speed (Genesis's pyramidal friction
edges carry the sliding velocity in their reference acceleration) and, with no contact margin, Genesis drops the
contact for a step; the pad springs back by (omega dt)^2 / (1 + 2 zeta omega dt) of its deflection and hits the
blade.  With omega * dt = 0.8 and ContactBench's damping that chatter costs 8-16 % of the sliding force (the pads
open 0.83-0.99 of the indent on average, the impact steps' friction stays inside the cone); with this conditioning
the plateau is within 0..-7 % of 2 mu ke indent at dt 0.5-2 ms (``probes_insertion``).  The price is a damping force
kd x the pad's speed while a blade opens it, 0.4 x the blade's speed on the entry curve: ~1.7 N per pad at the
probe's 10 mm/s, ~8 N at 50 mm/s (ContactBench: 0.06 / 0.3 N).

``info["seats"]`` gives every charging block's pose in the outlet frame (:func:`block_seats`): the yaw that puts the
8 mm blade of blocks 3 and 4 in the 9 mm slot and block 2's ground pin in the D hole, the blades centred in their
slots (max-min clearance, as ``plug_insert_arm.center_in_slots``), the tips 4 mm above the face (``approach``) and
the seat (the travel to first contact of the CAD meshes: the prong base on the face plate; block 2's 19 mm pin on
the hole's floor with its face 0.5 mm proud, as ContactBench's ``plug_in_charger_blocks`` notes).  Block 5 (from the
website, ``kit.EXTRA``) has block 1's non-polarised blades and seats as block 1 does.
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

# ── ContactBench's pad model (force_bench.kit.mechanisms.outlet) ─────────────────────────────────────────────────
MEASURED = {0.4: (0.0008, 28000.0), 0.85: (0.00125, 41000.0)}     # indent mm -> (protrusion m, ke N/m)
CLEARANCE = 0.0004          # blade to outer slot wall, centred block
PAD_KD = 15.0               # ContactBench's pad damping (0.37 of critical on its 10 g pad); see PAD_ZETA
PAD_TRAVEL = 0.003
PAD_MASS = 0.010
PAD_HX = 0.0055
SLOT_HALFWIDTH = 0.00125
CREST_DROP = 0.002          # pad crest below the face plate
PLATE_BOT = 0.0055          # pad bottom: below the seated blade tip
FLARE_DEG = 30.0
PAD_BACK = 0.002            # pad depth behind its full protrusion
MU = 0.4                    # sim.yaml outlet mu
SHELL_MU = 0.4

# ── Genesis conditioning ─────────────────────────────────────────────────────────────────────────────────────────
DT_MAX = 2.0e-3             # the largest physics step the assets are conditioned for
OMEGA_DT = 0.4              # pad spring: omega * dt at DT_MAX (a slow pad falls little when a contact drops)
PAD_ZETA = 1.0              # pad damping ratio with that inertia (implicit damping: the pad's fall per dropped step)

APPROACH = 0.004            # the seat poses' approach: lowest prong tip this far above the face
BLOCKS = ("charging-block-1", "charging-block-2", "charging-block-3", "charging-block-4", "charging-block-5")


def decomp(asset, part):
    return None              # nothing collides as CoACD pieces: the shell is primitives, the pads are prisms


def indent_mm(label: str | None) -> float:
    return float(label.split("mm")[0]) if label else 0.85


def spring_params(indent: float) -> dict:
    """ContactBench's pad of a printed spring (indent in mm): protrusion, ke and their provenance, plus the model's
    quasi-static sliding force 2 mu ke indent."""
    (i0, (_, k0)), (i1, (_, k1)) = sorted(MEASURED.items())
    ke = k0 + (k1 - k0) * (indent - i0) / (i1 - i0)
    src = "measured" if indent in MEASURED else "interpolated" if i0 < indent < i1 else "extrapolated"
    src = {"measured": "fitted to measured insertion force (UR arm, wrist F/T, 10 trials)",
           "interpolated": "interpolated between the two measured springs",
           "extrapolated": "extrapolated from the two measured springs (not measured)"}[src]
    prot = indent * MM + CLEARANCE
    return {"indent_mm": indent, "protrusion_mm": round(prot / MM, 4), "ke_N_per_m": round(ke, 1), "source": src,
            "plateau_N": round(2.0 * MU * ke * indent * MM, 3)}


def pad_armature(ke: float) -> float:
    return max(0.0, ke * DT_MAX ** 2 / OMEGA_DT ** 2 - PAD_MASS)


def pad_conditioning(ke: float) -> tuple[float, float]:
    """The pad joint's (armature, damping) for Genesis: omega * dt = OMEGA_DT at DT_MAX, PAD_ZETA of critical."""
    arm = pad_armature(ke)
    return arm, 2.0 * PAD_ZETA * float(np.sqrt(ke * (PAD_MASS + arm)))


def pad_profile(side: int, prot: float, h_face: float, h_bevel: float, n_arc: int = 24) -> trimesh.Trimesh:
    """ContactBench's pad prism (``outlet.pad_profile_tm``): vertical grip face (0..h_face), then a curved entry
    tangent to it that recedes by ``prot`` over ``h_bevel``.  Local frame: grip face plane y = 0, bottom z = 0,
    extruded along x over +-PAD_HX; the pad lies on the ``side`` (+-1) of its face."""
    s = float(side)
    pts = [(0.0, 0.0), (0.0, h_face)]
    for u in np.linspace(0.0, 1.0, n_arc)[1:]:
        pts.append((s * prot * (1.0 - np.cos(0.5 * np.pi * u)), h_face + u * h_bevel))
    pts += [(s * (prot + PAD_BACK), h_face + h_bevel), (s * (prot + PAD_BACK), 0.0)]
    v = np.array([[x, y, z] for x in (-PAD_HX, PAD_HX) for (y, z) in pts])
    return trimesh.convex.convex_hull(v)


# ── the shell, measured on the CAD ──────────────────────────────────────────────────────────────────────────────
def _holes(mesh, z):
    return [lp for lp in G.section(mesh, 2, z) if lp["depth"] == 1]


def measure_shell(shell: trimesh.Trimesh) -> dict:
    """The shell's collision-relevant geometry (outlet frame, m): face plate, blade slots, ground hole, pocket."""
    lo, hi = shell.bounds
    face_z = float(hi[2])
    top = _holes(shell, face_z - 1.5 * MM)
    slots = []
    d_hole = None
    for lp in top:
        size = (lp["hi"] - lp["lo"]) / MM
        if 1.5 < size[1] < 4.0 and size[0] > 5.0:
            slots.append({"lo": lp["lo"].tolist(), "hi": lp["hi"].tolist(),
                          "center": (0.5 * (lp["lo"] + lp["hi"])).tolist(), "size_mm": size.round(4).tolist()})
        elif 4.0 < size[0] < 6.0 and 4.0 < size[1] < 6.0:
            d_hole = lp
    assert len(slots) == 2 and d_hole is not None, "outlet: expected two blade slots and the ground hole"
    slots.sort(key=lambda s: -s["size_mm"][0])          # widest first, as ContactBench's find_slots
    # plate underside: where the slots open into the spring pocket
    z = face_z - 1.5 * MM
    while len(_holes(shell, z - 0.05 * MM)) == len(top):
        z -= 0.05 * MM
    zz = np.arange(z, z - 0.06 * MM, -0.002 * MM)
    plate_bot = float(next(v for v in zz if len(_holes(shell, v)) != len(top))) + 0.001 * MM
    plate_bot = round(plate_bot / (0.01 * MM)) * 0.01 * MM
    # entry round: the depth below the face where the slot reaches its nominal width
    s0 = slots[0]
    r_e = 0.0
    for dz in np.arange(0.01, 1.5, 0.01) * MM:
        h = min(_holes(shell, face_z - dz), key=lambda lp: np.linalg.norm(0.5 * (lp["lo"] + lp["hi"]) - s0["center"]))
        if np.all(np.abs((h["hi"] - h["lo"]) / MM - np.asarray(s0["size_mm"])) < 2e-3):
            r_e = float(dz)
            break
    # the pocket under the plate and the step of its +x wall
    pocket = max(_holes(shell, plate_bot - 1.0 * MM), key=lambda lp: lp["area"])
    pk_lo, pk_hi = pocket["lo"], pocket["hi"]
    low = max(_holes(shell, 1.0 * MM), key=lambda lp: lp["area"])
    z_step = None
    for zs in np.arange(1.0, plate_bot / MM, 0.1) * MM:
        hs = [lp for lp in _holes(shell, zs) if lp["area"] > 100e-6]
        if hs and abs(hs[0]["hi"][0] - pk_hi[0]) < 1e-5:
            z_step = float(zs)
            break
    # the ground hole: round side (-x) and flat (+x), blind
    p = d_hole["p2"]
    q = p[p[:, 0] < d_hole["lo"][0] + 0.8 * (d_hole["hi"][1] - d_hole["lo"][1]) / 2]
    A = np.c_[2 * q[:, 0], 2 * q[:, 1], np.ones(len(q))]
    c = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    xc, yc = float(c[0]), float(c[1])
    r = float(np.sqrt(c[2] + xc ** 2 + yc ** 2))
    zf = face_z - 1.5 * MM
    while any(abs(lp["lo"][0] - d_hole["lo"][0]) < 1e-4 for lp in _holes(shell, zf - 0.02 * MM)):
        zf -= 0.02 * MM
    return {"face_z": face_z, "bounds": [lo.tolist(), hi.tolist()], "plate_bot": plate_bot, "entry_round": r_e,
            "slots": slots, "d_hole": {"lo": d_hole["lo"].tolist(), "hi": d_hole["hi"].tolist(), "center": [xc, yc],
                                       "r": r, "floor_z": round(zf / (0.01 * MM)) * 0.01 * MM},
            "pocket": {"lo": pk_lo.tolist(), "hi": pk_hi.tolist(), "hi_x_low": float(low["hi"][0]),
                       "z_step": z_step}}


def shell_shapes(meas: dict) -> list[dict]:
    """The shell as primitives (outlet frame): boxes, the face plate's rounded-edge pieces, the ground-hole wedges."""
    (X0, Y0, _), (X1, Y1, _) = meas["bounds"]
    fz, pb, r_e = meas["face_z"], meas["plate_bot"], meas["entry_round"]
    pk = meas["pocket"]
    (px0, py0), (px1, py1) = pk["lo"], pk["hi"]
    d = meas["d_hole"]
    (dx0, dy0), (dx1, dy1) = d["lo"], d["hi"]
    out = [G.box_shape((X0, Y0, 0.0), (px0, Y1, fz), "shell_left"),
           G.box_shape((px0, py1, 0.0), (px1, Y1, fz), "shell_back"),
           G.box_shape((px0, Y0, 0.0), (px1, py0, fz), "shell_front"),
           G.box_shape((px1, Y0, 0.0), (dx0, Y1, fz), "shell_right_a"),
           G.box_shape((dx1, Y0, 0.0), (X1, Y1, fz), "shell_right_b"),
           G.box_shape((dx0, Y0, 0.0), (dx1, dy0, fz), "shell_right_c"),
           G.box_shape((dx0, dy1, 0.0), (dx1, Y1, fz), "shell_right_d"),
           G.box_shape((dx0, dy0, 0.0), (dx1, dy1, d["floor_z"]), "ground_hole_floor")]
    if pk["z_step"] is not None and pk["hi_x_low"] < px1 - 1e-6:
        out.append(G.box_shape((pk["hi_x_low"], py0, 0.0), (px1, py1, pk["z_step"]), "pocket_step"))
    # the ground hole's round side: wedges outside the circle in the box x [dx0, xc] (two quarter turns)
    xc, yc = d["center"]
    k = 0
    for ang in ((90.0, 180.0), (180.0, 270.0)):
        for poly in G.round_hole_fill(xc, yc, d["r"], (dx0, dy0), (xc, dy1), ang):
            out.append({"mesh": G.prism(poly, d["floor_z"], fz), "name": f"ground_hole_wedge_{k}"})
            k += 1
    # the face plate over the pocket, around the blade slots
    holes = [(s["lo"], s["hi"]) for s in meas["slots"]]
    xb = [px0, px1] + [v for s in meas["slots"] for v in (s["lo"][0], s["hi"][0])]
    yb = [py0, py1] + [v for s in meas["slots"] for v in (s["lo"][1], s["hi"][1])]
    out += G.plate_pieces(xb, yb, holes, pb, fz, r_e, "plate")
    return out


# ── poses of the charging blocks ─────────────────────────────────────────────────────────────────────────────────
def _rot(axis: str, deg: float) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(np.radians(deg), {"x": [1, 0, 0], "y": [0, 1, 0],
                                                                     "z": [0, 0, 1]}[axis])[:3, :3]


def _inside_dist(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Signed clearance of points to a closed polygon: + inside (distance to its boundary), - outside."""
    from matplotlib.path import Path as MPath

    q = np.vstack([poly, poly[:1]])
    d = G._seg_dist(pts, q[:-1], q[1:])
    return np.where(MPath(poly).contains_points(pts), d, -d)


def drop_to_contact(moving: trimesh.Trimesh, fixed: trimesh.Trimesh, n: int = 20000) -> float:
    """Straight-down travel of ``moving`` before it touches ``fixed`` (vertical rays both ways)."""
    pts, _ = trimesh.sample.sample_surface(moving, n, seed=0)
    pts = np.vstack([pts, moving.vertices])
    best = np.inf
    for src, dst, sgn in ((pts, fixed, -1.0), (None, moving, 1.0)):
        if src is None:
            src, _ = trimesh.sample.sample_surface(fixed, n, seed=1)
            src = np.vstack([src, fixed.vertices])
            lo, hi = moving.bounds
            src = src[(src[:, 0] > lo[0]) & (src[:, 0] < hi[0]) & (src[:, 1] > lo[1]) & (src[:, 1] < hi[1])]
        if not len(src):
            continue
        dirs = np.tile([0.0, 0.0, sgn], (len(src), 1))
        loc, idx, _ = dst.ray.intersects_location(src + dirs * 1e-7, dirs, multiple_hits=False)
        if len(loc):
            best = min(best, float(np.min(np.abs(loc[:, 2] - src[idx, 2]))))
    return best


def block_seat(block: trimesh.Trimesh, shell: trimesh.Trimesh, meas: dict) -> dict:
    """A charging block's pose in the outlet frame (outlet <- block CAD): yaw, blades centred, approach and seat."""
    x_base, x_tip = G.prong_base(block)
    V = np.asarray(block.vertices)
    prongs = []
    for w in G.prong_windows(block, x_base):
        sel = (V[:, 0] > x_base + 1e-5) & np.all((V[:, 1:] >= w["lo"]) & (V[:, 1:] <= w["hi"]), axis=1)
        prongs.append(V[sel])
    slots = sorted(meas["slots"], key=lambda s: s["center"][1])           # by y
    d = meas["d_hole"]
    d_loop = [lp for lp in G.section(shell, 2, meas["face_z"] - 1.5 * MM) if lp["depth"] == 1
              and abs(lp["lo"][0] - d["lo"][0]) < 1e-4][0]["p2"]
    R0 = _rot("y", 90.0)                     # prongs (+x in the block's CAD) point down
    tried = []
    for yaw in (0.0, 180.0):
        R = _rot("z", yaw) @ R0
        fp = [(R @ P.T).T for P in prongs]
        ext = [P[:, :2].max(0) - P[:, :2].min(0) for P in fp]
        blades = [i for i, e in enumerate(ext) if max(e) > 2.0 * min(e)]
        pins = [i for i in range(len(fp)) if i not in blades]
        if len(blades) != 2:
            raise ValueError(f"expected two blades, found {len(blades)}")
        blades.sort(key=lambda i: fp[i][:, 1].mean())
        bl = [(fp[i][:, :2].min(0), fp[i][:, :2].max(0)) for i in blades]
        mid_b = 0.5 * (0.5 * (bl[0][0] + bl[0][1]) + 0.5 * (bl[1][0] + bl[1][1]))
        mid_s = 0.5 * (np.asarray(slots[0]["center"][:2]) + np.asarray(slots[1]["center"][:2]))
        t = mid_s - mid_b
        shift = np.zeros(2)
        for ax in (0, 1):                     # max-min clearance over both blades
            lo_a = max(s["lo"][ax] - (b[0][ax] + t[ax]) for b, s in zip(bl, slots))
            hi_a = min(s["hi"][ax] - (b[1][ax] + t[ax]) for b, s in zip(bl, slots))
            shift[ax] = 0.5 * (lo_a + hi_a)
        t = t + shift
        play = [np.minimum(b[0] + t - np.asarray(s["lo"][:2]), np.asarray(s["hi"][:2]) - (b[1] + t))
                for b, s in zip(bl, slots)]
        ok = min(float(p.min()) for p in play) > 0.05 * MM
        pin_play = None
        for i in pins:
            c = _inside_dist(d_loop, fp[i][:, :2] + t)
            pin_play = float(c.min())
            ok &= pin_play > 0.1 * MM
        tried.append((yaw, ok))
        if ok:
            break
    else:
        raise ValueError(f"no yaw fits the blades in the slots: {tried}")
    tip_z = min(float(P[:, 2].min()) for P in fp)
    pos_app = np.array([t[0], t[1], meas["face_z"] + APPROACH - tip_z])
    posed = block.copy()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, pos_app
    posed.apply_transform(T)
    travel = drop_to_contact(posed, shell)
    pos_seat = pos_app - np.array([0.0, 0.0, travel])
    base_z = float((R @ np.array([x_base, 0.0, 0.0]))[2] + pos_seat[2])
    origin_cad = 0.5 * (block.bounds[0] + block.bounds[1])        # the free asset's body frame (rigid.py)
    out = {"yaw_deg": yaw, "quat_wxyz": mjcf.quat_from_matrix(R).round(9).tolist(),
           "pos_approach": pos_app.round(9).tolist(), "pos_seat": pos_seat.round(9).tolist(),
           "body_pos_approach": (R @ origin_cad + pos_app).round(9).tolist(),
           "body_pos_seat": (R @ origin_cad + pos_seat).round(9).tolist(),
           "travel_mm": round(travel / MM, 4), "prong_base_above_face_mm": round((base_z - meas["face_z"]) / MM, 4),
           "stop": "prong base on the face plate" if abs(base_z - meas["face_z"]) < 0.02 * MM else
           "ground pin on the hole floor" if pins else "other",
           "blade_play_mm": [(p / MM).round(4).tolist() for p in play],
           "blade_slots": ["pad_wide" if s is meas["slots"][0] else "pad_narrow" for s in slots]}
    if pin_play is not None:
        out["pin_play_mm"] = round(pin_play / MM, 4)
    return out


@functools.lru_cache(maxsize=None)
def _seats(kit_root: str) -> dict:
    from ..kit import load_kit

    kit = load_kit(kit_root)
    shell = kit["outlet"].part("outlet_shell").mesh()
    meas = measure_shell(shell)
    return {asset_slug(k): block_seat(kit[k].parts({})[0].mesh(), shell, meas) for k in BLOCKS if k in kit}


def block_seats(kit) -> dict:
    return _seats(str(kit.root.parents[1]) if kit.root.name == "kit" else str(kit.root))


# ── build ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _mesh_geom(model, cache, body, name: str, mesh: trimesh.Trimesh, sub: str, mu: float, rgb=None):
    file = f"collision/{sub}/{name}.obj"
    mjcf.export_mesh(mesh, cache.dir / "meshes" / file)
    mname = model.mesh(f"c_{sub.replace('/', '_')}_{name}", file)
    mjcf.collision_geom(body, name, mu, mesh=mname)
    if rgb is not None:
        mjcf.visual_geom(body, f"{name}_visual", mname, rgb)


def build(kit, asset, choice: dict, slug: str, model_dir, cache, ke: float | None = None,
          protrusion: float | None = None, kd: float | None = None) -> dict:
    indent = indent_mm(choice.get("Insertion force"))
    prm = spring_params(indent)
    if ke is not None or protrusion is not None:
        prm["source"] = "override"
    ke = float(prm["ke_N_per_m"] if ke is None else ke)
    prot = float(prm["protrusion_mm"] * MM if protrusion is None else protrusion)
    prm.update(ke_N_per_m=ke, protrusion_mm=round(prot / MM, 4), plateau_N=round(2 * MU * ke * (prot - CLEARANCE), 3))
    arm, kd_c = pad_conditioning(ke)
    kd = kd_c if kd is None else float(kd)
    om = float(np.sqrt(ke / (PAD_MASS + arm)))
    parts = asset.parts(choice)
    shell_p = asset.part("outlet_shell", choice)
    spring_p = next(p for p in parts if p.name.startswith("outlet_spring"))
    shell_tm = shell_p.mesh()
    meas = measure_shell(shell_tm)
    face_z = meas["face_z"]
    z_top = face_z - CREST_DROP
    h_bevel = prot / np.tan(np.radians(FLARE_DEG))
    h_face = (z_top - h_bevel) - PLATE_BOT
    prm.update(kd=round(kd, 4), kd_contactbench=PAD_KD, mu=MU, pad_mass_kg=PAD_MASS, pad_travel_mm=PAD_TRAVEL / MM,
               flare_deg=FLARE_DEG,
               crest_drop_mm=CREST_DROP / MM, pad_bottom_z_mm=PLATE_BOT / MM, pad_length_mm=2 * PAD_HX / MM,
               pad_h_face_mm=round(h_face / MM, 4), pad_h_bevel_mm=round(h_bevel / MM, 4), clearance_mm=CLEARANCE / MM,
               pad_armature_kg=round(arm, 6),
               conditioning={"pad_armature_kg": round(arm, 6), "pad_kd": round(kd, 4),
                             "rule": f"omega*dt = {OMEGA_DT} at dt = {DT_MAX} s, damping {PAD_ZETA:g} x critical",
                             "omega_rad_s": round(om, 3), "omega_dt_at_0p5ms": round(om * 5e-4, 3),
                             "omega_dt_at_1ms": round(om * 1e-3, 3), "omega_dt_at_2ms": round(om * 2e-3, 3),
                             "damping_ratio": round(kd / (2.0 * np.sqrt(ke * (PAD_MASS + arm))), 3),
                             "damping_ratio_contactbench": round(PAD_KD / (2.0 * np.sqrt(ke * PAD_MASS)), 3),
                             "note": "a slow, critically damped pad: Genesis drops a sliding pad contact for a step "
                                     "(pyramidal friction lift-off, no contact margin); the pad's fall in that step "
                                     "and its impact cost the sliding force (outlet.py docstring)"},
               provenance={"protrusion, ke": prm["source"] + " (ContactBench examples/force_response)",
                           "mass, travel, flare, crest, bottom, pad length, kd_contactbench": "ContactBench outlet.py",
                           "mu": "sim.yaml",
                           "pad armature, kd": "Genesis conditioning (explicit joint stiffness; contact chatter)",
                           "shell": "primitives measured on the CAD (measure_shell)"})

    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{slug}")
    shell = mjcf.body(model.worldbody, "shell")
    mjcf.visual_geom(shell, f"{shell_p.name}_visual", cache.visual(model, shell_p), shell_p.rgb)
    mjcf.visual_geom(shell, f"{spring_p.name}_visual", cache.visual(model, spring_p), spring_p.rgb)
    shapes = shell_shapes(meas)
    for sh in shapes:
        if "box" in sh:
            mjcf.collision_geom(shell, sh["name"], SHELL_MU, box=sh["box"], pos=sh["pos"])
        else:
            _mesh_geom(model, cache, shell, sh["name"], sh["mesh"], "outlet_shell", SHELL_MU)
    pads = {}
    for slot, side, name in ((meas["slots"][0], -1, "pad_wide"), (meas["slots"][1], +1, "pad_narrow")):
        y_grip = float(slot["center"][1]) + side * (SLOT_HALFWIDTH - prot)
        pos = np.array([float(slot["center"][0]), y_grip, PLATE_BOT])
        b = mjcf.body(shell, name, pos=pos)
        tm = pad_profile(side, prot, float(h_face), float(h_bevel))
        mjcf.inertial(b, [tm], PAD_MASS)
        ET.SubElement(b, "joint", name=name, type="slide", axis=mjcf.fmt([0.0, float(side), 0.0]),
                      range=mjcf.fmt([0.0, PAD_TRAVEL]), stiffness=f"{ke:.6g}", damping=f"{kd:.6g}",
                      armature=f"{arm:.6g}")
        _mesh_geom(model, cache, b, f"{name}_c", tm, f"outlet_pads/{slug}", MU, rgb=spring_p.rgb)
        model.exclude("shell", name)
        pads[name] = {"body": name, "joint": name, "pos": pos.tolist(), "open_axis": [0.0, float(side), 0.0],
                      "grip_face_y": y_grip, "slot_center": slot["center"], "slot_size_mm": slot["size_mm"]}
    model.write(model_dir / f"{slug}.xml")
    lo, hi = meas["bounds"]
    info = {"face_z": face_z, "plate_bottom_z": meas["plate_bot"], "entry_round_mm": round(meas["entry_round"] / MM, 3),
            "slots": {"pad_wide": meas["slots"][0], "pad_narrow": meas["slots"][1]}, "ground_hole": meas["d_hole"],
            "pocket": meas["pocket"], "pads": pads, "shell_geoms": len(shapes), "insert_axis": [0.0, 0.0, -1.0],
            "seats": block_seats(kit), "seat_approach_mm": APPROACH / MM}
    return {"files": {"outlet": f"{slug}.xml"},
            "bodies": {"shell": {"body": "shell", "fixed": True, "bounds": [lo, hi], "origin_cad": [0.0, 0.0, 0.0]},
                       "pad_wide": {"body": "pad_wide"}, "pad_narrow": {"body": "pad_narrow"}},
            "joints": {"pad_wide": "pad_wide", "pad_narrow": "pad_narrow"},
            "params": prm, "dof_forces": {}, "info": info}
