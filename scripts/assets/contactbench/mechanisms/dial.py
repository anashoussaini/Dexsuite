"""Dials (``dial``, ``dial-snap-to-position``, ``dial-push-down-to-turn``): the kit's three printed dials, their
printed springs replaced by sprung contact bodies.

A port of ``force_bench.kit.mechanisms.dial`` (contactbench-sim) to MJCF for Genesis 0.4.3; its docstring has the
CAD measurements, the parameter provenance and the probe protocol.  Module frame = the kit's CAD frame: the dial axis
is +z through the origin, the housing's bottom at z = 0; angles are 0 at the CAD pose (arrow on "0"), positive
counter-clockwise seen from above.  The knob's shape ("Knob geometry": flat wing or round grip) does not change the
mechanism.  Every body sits directly under the world body (a flat file): Genesis filters same-tree pairs that touch
in the file pose and parent-child pairs, and the pads rest on the hub at the file pose.

**standard** (sim.yaml ``type: standard``): six rigid pads on radial slides press on the knob's ROUND hub (r 16.00 mm)
from a hexagon of inscribed radius 15.25 mm: 0.75 mm of interference x 29 kN/m = 21.75 N per pad, a six-shoe
friction brake (Coulomb 6 x 0.5 x 21.75 N x 16 mm = 1.04 N.m) that holds the knob at any angle.

**snap** (``type: snap``): the same pads on a ROUNDED-HEXAGON hub (corners r 16.43 mm at 0, 60, ... deg, corner radius
9.5 mm, flats 15.50 mm): seated, each pad is out 0.25 mm (7.25 N); a 30 deg turn lifts all six to 1.18 mm (34.2 N),
so the torque peaks and falls every 60 deg: six detents, one per numeral; friction (mu > ~0.2) keeps them from
self-centring.

**push** (``type: push``): two sprung plates (the D-shaped accordion springs, 3.94 kN/m each, zero preload) push the
knob UP against the cover; the cover's key tooth (180 deg) and peg (0 deg) sit in the knob's rim notch and window, so
the knob is locked up (0.93 deg of play).  Pressed 3.0 mm it clears the gate and turns (stroke 3.5 mm to the post);
let go away from 0 deg, the springs hold its face against the tooth and peg (it stays down and keeps its angle);
turned back to 0 deg it pops up and locks.

Bodies, joints and collision (all shapes are primitives or convex prisms built from CAD measurements; the CAD meshes
are drawn only, except the housing shells, which collide through CoACD pieces so a robot can touch them):

    housing   static: bottom + top shells collide (CoACD), grid and the printed springs drawn (push: the springs'
              lower part; their top plates are drawn on the plate bodies)
    knob      standard / snap: hinge ``knob`` about +z.  push: slide ``knob_press`` along +z (0 = up against the
              cover, 0.5 mm above the CAD pose; stop at -3.5 mm) and hinge ``knob``.  The grip collides through
              convex hulls of the knob above its flange (z >= 24.1 mm), what a robot can reach.
              standard: the hub as an oblate ellipsoid (16.00, 16.00, 4.25 mm) at mid pad height; its equator is the
              hub circle (exact support: no tessellation ripple); snap: six corner ellipsoids (9.5, 9.5, 4.25 mm) at
              the hexagon's corners, whose hull is the rounded hexagon.  push: the knob's flange (z 20-24 mm CAD)
              as convex prisms: the core (r 22.49, the window's inner wall), the rim ring (to r 32.5) with the
              window (+-11.12 deg at 0 deg, r 22.49-27.89 open) and the notch (+-10.93 deg at 180 deg, r > 27.39
              open), the window's outer bridge in 4.45 deg pieces (a hull's chord stays 0.03 mm off the arc).
    pad_k     standard / snap, k = 0..5 at -150, -90, -30, 30, 90, 150 deg: slide ``pad_k`` along its radial
              direction; a box with the CAD pad's face (r 15.25 mm, +-7.94 mm wide, z 8.5-18.5 mm, back at
              r 18.0 mm).  The file pose (q = 0) has the face on the hub; the spring rests 0.75 / 0.25 mm further
              in (the CAD pose), applied as the constant joint force ``dof_forces[pad_k] = -k_pad x q0`` plus
              ``stiffness = k_pad`` (Genesis 0.4.3 ignores ``springref``).  Stops at the CAD pose - 0.3 mm and
              + 2.0 mm (ContactBench's travel).
    gate      push, static: tooth (r 27.89-32.6 mm, +-10 deg, z 21.5-24.4 mm) and peg (r 22.79-27.40 mm, +-10 deg,
              same z) as annular-sector prisms in 5 deg pieces.
    plate_mx  push: the top plates of ``dial_push_spring_1`` (x < 0) and ``_2`` (x > 0): slide along +z, rest at
    plate_px  the CAD pose (zero preload: the bump top touches the knob face at the up rest), stops -4.5 / +0.2 mm;
              the bump as a half-ring (r 18.38-21.61 mm, top z 20.5 mm, 1.5 mm thick) in 30 deg pieces.

Contact policy (ContactBench's filters): the knob does not touch the housing (running fits below contact
resolution, carried by the joints), the pads and plates do not touch the housing, the gate or each other.

Parameters (ContactBench's values and provenance; Genesis conditioning recomputed for dt <= 2 ms):

    k_pad        29.0 kN/m per pad   ContactBench ESTIMATE: plane-strain FEM of the serpentine CAD section, PLA
                                     E 3.0 GPa (beam frame 30.2; E 2.5-3.5 GPa gives 24-34)
    k_push       3.94 kN/m per plate ContactBench ESTIMATE: beam frame of one accordion half (3.3-4.6 for E 2.5-3.5)
    mu           0.5                 sim.yaml PLA on PLA (knob, pads, plates' bumps, tooth, peg); housing 0.5
    pad mass     0.27 kg             CONDITIONING (ContactBench: 10 g; real pad ~0.5 g): Genesis integrates joint
                                     stiffness explicitly, omega dt = sqrt(k / m) dt = 0.66 at dt 2 ms; the mass
                                     also sets Genesis's contact regularisation (link invweight 1 / (3 m); the
                                     knob's hinge adds none), so a heavy pad holds static friction; horizontal
                                     slide, no weight.  The mass sits at the pad's centre: with it at the body
                                     origin MuJoCo (whose compiled invweight Genesis copies) calls the +-90 deg
                                     pads, sliding along a frame axis, "simple" and gives them 1 / m (3x softer)
    pad damping  0.4 of critical     70.8 N.s/m on the conditioning mass (ContactBench 15 on 10 g)
    plate mass   10 g + 0.027 kg     ContactBench's 10 g conditioning mass (it sets the gravity sag, 0.04 mm with
                 armature            the knob, as ContactBench's) + armature to omega dt = 0.66 at dt 2 ms
    plate damping 0.4 of critical    9.7 N.s/m (ContactBench 6 on 10 g)
    knob         print mass          sim.yaml print profile (catalog.print_mass), knob + arrow; bearing damping
                                     2e-4 N.m.s/rad (ContactBench)
    knob armature 1e-4 kg.m^2        CONDITIONING (ContactBench 2e-6; push 2.5e-3): with the bare knob a slip burst
                                     starts below the static limit (breakaway standard 0.97-1.05 N.m, snap 0.50-0.57
                                     at dt 1-2 ms); at 1e-4 the friction re-catches (1.03-1.06 / 0.57-0.61 N.m)
    push slide   0.03 kg armature    CONDITIONING: holds the knob face on the tooth and peg against the plates'
                                     armature-loaded push at dt 2 ms (the bare 15-23 g knob wanders into the gate)
    stops        solimplimit 0.99    stiff mechanism stops (ContactBench: hard joint limits)

Every joint writes its armature (pads 0, knob 1e-4 kg.m^2, push knob slide 0.03 kg, plates 0.027 kg), so
``gs.morphs.MJCF``'s ``default_armature`` (0.1 kg.m^2 / kg on a joint without one) never applies.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .. import collision, mjcf
from ..naming import asset_slug

MM = 1e-3
TYPE_OF_KEY = {"dial": "standard", "dial-push-down-to-turn": "push", "dial-snap-to-position": "snap"}

# ── ContactBench parameters ───────────────────────────────────────────────────────────────────────────────────────
K_PAD = 29.0e3              # N/m per pad (FEM estimate)
K_PUSH_HALF = 3.94e3        # N/m per accordion half (beam estimate)
MU = 0.5                    # PLA on PLA (sim.yaml)
HOUSING_MU = 0.5
PAD_TRAVEL_OUT = 2.0e-3     # m, outward stop from the CAD pose
PAD_TRAVEL_IN = 0.3e-3      # m, inward stop past the CAD pose
PLATE_TRAVEL = 4.5e-3       # m, downward stop of a plate (the knob's own stop is 3.5 mm)
PLATE_UP = 0.2e-3           # m, upward stop of a plate
PLATE_MASS = 0.010          # kg, ContactBench's conditioning mass of a plate
KNOB_ANG_DAMPING = 2.0e-4   # N.m.s/rad, light bearing damping
# ── Genesis conditioning (dt <= 2 ms) ─────────────────────────────────────────────────────────────────────────────
DT_MAX = 2.0e-3
OMEGA_DT = 0.66
PAD_MASS = 0.27             # kg: K_PAD (DT_MAX / OMEGA_DT)^2 = 0.266
PAD_KD = 0.4 * 2.0 * np.sqrt(K_PAD * PAD_MASS)
PLATE_ARMATURE = 0.027      # kg: K_PUSH_HALF (DT_MAX / OMEGA_DT)^2 = 0.0362 = PLATE_MASS + armature
PLATE_KD = 0.4 * 2.0 * np.sqrt(K_PUSH_HALF * (PLATE_MASS + PLATE_ARMATURE))
KNOB_ARMATURE = 1.0e-4      # kg.m^2 on the knob's rotation (the knob: 3.2e-6 / 5.4e-6 standard and snap, 5.2e-6 /
                            # 7.1e-6 push, flat / round; ContactBench 2e-6, push 2.5e-3).  At 2e-6 a slip burst
                            # starts below the static limit (breakaway at dt 1-2 ms: standard 0.97-1.05 N.m, snap
                            # 0.50-0.57); at 1e-4 the friction re-catches (1.03-1.06, 0.57-0.61; ContactBench 1.04,
                            # 0.58).  Inertial torque of a 30 rad/s^2 spin-up: 3e-3 N.m.
KNOB_SLIDE_ARMATURE = 0.03  # kg on the push knob's slide (knob 15-23 g): the plates (10 g + 27 g armature each) push
                            # the knob face into the tooth and peg; with the bare knob mass the gate contact gives
                            # (the knob let go at 90 deg wanders 0.0-1.2 mm into the gate at dt 2 ms); 0.03 holds it
                            # at 3.000 mm.  Adds 0.03 N per m/s^2 of press acceleration.
STOP_SOLIMP = "0.99 0.99 0.001 0.5 2"

# ── CAD measurements (mm, CAD frame; ContactBench's _pad_geometry / _push_geometry, re-checked at build) ─────────
Z_PAD = (8.5, 18.5)                     # pad prism height (the spring section)
Z_HUB = (10.0, 18.5)                    # hub band the pads ride on (the hub's chamfer ends at z 10)
PAD_PHI_DEG = (-150.0, -90.0, -30.0, 30.0, 90.0, 150.0)
R_FACE = 15.25                          # pad faces: hexagon of this inscribed radius
R_PAD_BACK = 18.00                      # pad back edge (where the serpentine stems start)
PAD_HALF_WIDTH = 7.94                   # flat part of the pad face
R_HUB = 16.00                           # standard hub
SNAP_CORNER_C = 6.9282                  # snap hub: hexagon circumradius (corners at 0, 60, ... deg)
SNAP_RHO = 9.5                          # snap hub: corner radius; flats at C cos 30 + rho = 15.50, corners 16.43
Z_GRIP = 24.1                           # the knob's grip (what a robot can reach) starts above its flange top (24.0)
Z_FIN = 28.0                            # flat knob: the wing above its base disk
PUSH = {
    "up_gap": 0.5,                      # knob face to the cover ceiling at the CAD pose (the knob rests up)
    "engage": 3.0,                      # gate engagement at the up rest
    "stroke": 3.5,                      # the knob's bore bottoms on the centre post (from the up rest)
    "flange_z": (20.0, 24.0),           # the knob's flange (CAD pose): bottom on the bumps, top face under the gate
    "core_r": 22.49,                    # flange core = window inner wall
    "rim_r": 32.5,
    "window_r": (22.49, 27.89), "window_half_deg": 11.12,       # at 0 deg
    "notch_floor_r": 27.39, "notch_half_deg": 10.93,            # at 180 deg
    "tooth": {"r": (27.89, 32.6), "half_deg": 10.0, "z": (21.5, 24.4), "at_deg": 180.0},
    "peg": {"r": (22.79, 27.40), "half_deg": 10.0, "z": (21.5, 24.4), "at_deg": 0.0},
    "bump_r": (18.08, 21.91), "bump_inset": 0.3, "bump_z_top": 20.5, "bump_thick": 1.5,
    "plate_cut_z": 16.95,               # the springs' top plate (drawn on the plate body) above this height
}
HOUSING_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)


def dial_type(asset) -> str:
    return asset.sim.get("type") or TYPE_OF_KEY[asset.key]


def decomp(asset, part):
    if part.name.endswith(("_bottom", "_top")):
        return HOUSING_DECOMP
    return None


def _roles(parts) -> dict:
    out = {"spring": []}
    for p in parts:
        n = p.name
        if "knob" in n:
            out["knob"] = p
        elif n.startswith("dial_arrow"):
            out["arrow"] = p
        elif n.endswith("_bottom"):
            out["bottom"] = p
        elif n.endswith("_top"):
            out["top"] = p
        elif n.endswith("_grid"):
            out["grid"] = p
        elif "spring" in n:
            out["spring"].append(p)
    out["spring"].sort(key=lambda p: p.name)
    return out


# ── geometry helpers (trimesh only) ───────────────────────────────────────────────────────────────────────────────
def _section(tm: trimesh.Trimesh, z_mm: float) -> np.ndarray:
    """(n, 2, 2) planar section segments (mm, xy) of a CAD mesh at height z."""
    lines = trimesh.intersections.mesh_plane(tm, plane_normal=[0, 0, 1], plane_origin=[0, 0, z_mm * MM])
    return np.asarray(lines)[:, :, :2] / MM


def _ray_hits(seg: np.ndarray, ang: float, r1: float = 80.0) -> np.ndarray:
    """Sorted radii (mm) where the ray from the axis at angle ``ang`` crosses the section."""
    d = np.array([np.cos(ang), np.sin(ang)])
    a, e = seg[:, 0], seg[:, 1] - seg[:, 0]
    den = e[:, 0] * d[1] - e[:, 1] * d[0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    t = -(a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
    s = -(a[:, 0] * d[1] - a[:, 1] * d[0]) / den
    hit = ok & (s >= -1e-9) & (s <= 1 + 1e-9) & (t >= 0) & (t <= r1)
    return np.sort(np.unique(np.round(t[hit], 4)))


def _support(seg: np.ndarray, ang: float) -> float:
    return float((seg.reshape(-1, 2) @ np.array([np.cos(ang), np.sin(ang)])).max())


def _z_hits(tm: trimesh.Trimesh, x_mm: float, y_mm: float) -> np.ndarray:
    loc, _, _ = tm.ray.intersects_location([[x_mm * MM, y_mm * MM, 1.0]], [[0.0, 0.0, -1.0]])
    return np.sort(loc[:, 2]) / MM if len(loc) else np.array([])


def _gap_half_deg(tm: trimesh.Trimesh, z_mm: float, r_mm: float, at_deg: float, span_deg: float = 16.0) -> float:
    """Half angle (deg) of the gap in ``tm`` around ``at_deg`` on the circle of radius r at height z."""
    a = np.radians(at_deg + np.arange(-span_deg, span_deg + 1e-9, 0.01))
    pts = np.stack([r_mm * np.cos(a), r_mm * np.sin(a), np.full_like(a, z_mm)], 1) * MM
    inside = tm.contains(pts)
    mid = len(a) // 2
    if inside[mid]:
        return 0.0
    lo = mid
    while lo > 0 and not inside[lo - 1]:
        lo -= 1
    hi = mid
    while hi < len(a) - 1 and not inside[hi + 1]:
        hi += 1
    return float(0.5 * np.degrees(a[hi] - a[lo]) + 0.005)


def sector_prism(r_in: float, r_out: float, a0: float, a1: float, z0: float, z1: float, n: int = 8) -> trimesh.Trimesh:
    """Convex prism of an annular sector (mm, deg in; metres out): the hull of its arcs' vertices.  Keep the span
    small where the inner arc matters: the hull replaces it by its chord, r_in (1 - cos(span / 2)) inside it."""
    t = np.radians(np.linspace(a0, a1, n + 1))
    ring = [np.stack([r * np.cos(t), r * np.sin(t)], 1) for r in (r_in, r_out)] if r_in > 0 else \
        [np.zeros((1, 2)), np.stack([r_out * np.cos(t), r_out * np.sin(t)], 1)]
    xy = np.vstack(ring)
    pts = np.vstack([np.c_[xy, np.full(len(xy), z0)], np.c_[xy, np.full(len(xy), z1)]]) * MM
    return trimesh.convex.convex_hull(pts)


def disk_prism(r: float, z0: float, z1: float, n: int = 96) -> trimesh.Trimesh:
    """Convex n-gon prism whose flats are at radius r (mm in, metres out)."""
    rc = r / np.cos(np.pi / n)
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    xy = np.stack([rc * np.cos(t), rc * np.sin(t)], 1)
    pts = np.vstack([np.c_[xy, np.full(n, z0)], np.c_[xy, np.full(n, z1)]]) * MM
    return trimesh.convex.convex_hull(pts)


def _split(a0: float, a1: float, max_span: float) -> list[tuple[float, float]]:
    n = max(1, int(np.ceil((a1 - a0) / max_span - 1e-9)))
    e = np.linspace(a0, a1, n + 1)
    return list(zip(e[:-1], e[1:], strict=True))


def snap_support(alpha: np.ndarray) -> np.ndarray:
    """Rounded-hexagon hub support (mm) in direction alpha (rad, knob frame; corners at 0, 60, ... deg)."""
    a = np.mod(np.asarray(alpha, float) + np.pi / 6, np.pi / 3) - np.pi / 6     # to the nearest corner
    return SNAP_CORNER_C * np.cos(a) + SNAP_RHO


def snap_torque(theta: np.ndarray, mu: float = MU, k_pad: float = K_PAD) -> np.ndarray:
    """Quasi-static torque (N.m) that turns the snap knob forward at angle theta (rad): every pad (by symmetry)
    pushes with N = k (h - r_face), a lever dh/dtheta for the normal force and h for the friction (mu N)."""
    th = np.asarray(theta, float)
    h = snap_support(np.radians(30.0) - th) * MM
    eps = 1e-6
    dh = (snap_support(np.radians(30.0) - th - eps) - snap_support(np.radians(30.0) - th + eps)) * MM / (2 * eps)
    n = k_pad * np.maximum(h - R_FACE * MM, 0.0)
    return 6.0 * n * (dh + mu * h)


# ── CAD checks ────────────────────────────────────────────────────────────────────────────────────────────────────
def _close(name: str, got: float, want: float, tol: float) -> float:
    if not abs(got - want) <= tol:
        raise ValueError(f"dial CAD check {name}: measured {got:.3f}, expected {want:.3f} (+-{tol})")
    return round(float(got), 3)


def check_pads(spring: trimesh.Trimesh, knob: trimesh.Trimesh, kind: str) -> dict:
    zc = 0.5 * (Z_PAD[0] + Z_PAD[1])
    S = _section(spring, zc)
    H = _section(knob, 14.0)
    faces = [float(_ray_hits(S, np.radians(p))[0]) for p in PAD_PHI_DEG]
    # off the pad centre the face stays flat (+-7.9 mm) and the slits between pads read the outer ring
    side = [float(_ray_hits(S, np.radians(p) + np.arctan2(7.0, R_FACE))[0]) * np.cos(np.arctan2(7.0, R_FACE))
            for p in PAD_PHI_DEG]
    out = {"pad_face_radius_mm": [_close("pad face", f, R_FACE, 0.02) for f in faces],
           "pad_face_flat_at_7mm": [_close("pad face flat", f, R_FACE, 0.03) for f in side]}
    backs = []
    for p in PAD_PHI_DEG:
        h = _ray_hits(S, np.radians(p))
        backs.append(float(h[1]))
    out["pad_back_radius_mm"] = [_close("pad back", b, R_PAD_BACK, 0.06) for b in backs]
    sup = np.array([_support(H, a) for a in np.radians(np.arange(0.0, 360.0, 0.5))])
    if kind == "standard":
        out["hub_radius_min_max_mm"] = [_close("hub r min", sup.min(), R_HUB, 0.02), _close("hub r max", sup.max(),
                                                                                             R_HUB, 0.01)]
    else:
        want = snap_support(np.radians(np.arange(0.0, 360.0, 0.5)))
        err = float(np.abs(sup - want).max())
        _close("snap hub profile max error", err, 0.0, 0.02)
        out["hub_radius_min_max_mm"] = [round(float(sup.min()), 3), round(float(sup.max()), 3)]
        out["hub_profile_max_error_mm"] = round(err, 4)
    out["hub_support_at_pads_mm"] = [round(_support(H, np.radians(p)), 3) for p in PAD_PHI_DEG]
    return out


def check_push(roles: dict) -> dict:
    top, knob, bottom = roles["top"].mesh(), roles["knob"].mesh(), roles["bottom"].mesh()
    P = PUSH
    t, pg = P["tooth"], P["peg"]
    rt, rp = 0.5 * (t["r"][0] + t["r"][1]), 0.5 * (pg["r"][0] + pg["r"][1])
    z_tooth = _z_hits(top, -rt, 0.0)
    z_peg = _z_hits(top, rp, 0.0)
    z_ceiling = _z_hits(top, -27.0, 15.0)
    z_face = _z_hits(knob, -0.5 * (t["r"][0] + 22.0), 12.0)
    K = _section(knob, P["flange_z"][1] - 1.0)
    T = _section(top, 23.0)
    at0, at180 = _ray_hits(K, 0.0), _ray_hits(K, np.pi)
    out = {
        "tooth_z0_mm": _close("tooth bottom", z_tooth.min(), t["z"][0], 0.02),
        "peg_z0_mm": _close("peg bottom", z_peg.min(), pg["z"][0], 0.02),
        "ceiling_z_mm": _close("cover ceiling", z_ceiling.min(), P["flange_z"][1] + P["up_gap"], 0.02),
        "knob_face_z_mm": _close("knob face", z_face.max(), P["flange_z"][1], 0.02),
        "knob_bottom_z_mm": _close("knob bottom", knob.bounds[0][2] / MM, P["flange_z"][0], 0.02),
        "window_r_mm": [_close("window inner", at0[1], P["window_r"][0], 0.03),
                        _close("window outer", at0[2], P["window_r"][1], 0.03)],
        "rim_r_mm": _close("rim", at0[3], P["rim_r"], 0.03),
        "notch_floor_r_mm": _close("notch floor", at180[1], P["notch_floor_r"], 0.03),
        "tooth_r_in_mm": _close("tooth inner", _ray_hits(T, np.pi)[0], t["r"][0], 0.03),
        "notch_half_deg": _close("notch half angle", _gap_half_deg(knob, P["flange_z"][1] - 1.0, rt, 180.0),
                                 P["notch_half_deg"], 0.05),
        "window_half_deg": _close("window half angle", _gap_half_deg(knob, P["flange_z"][1] - 1.0, rp, 0.0),
                                  P["window_half_deg"], 0.05),
    }
    # the gate's own width: the solid arc of the cover at the tooth / peg radius
    for name, f, r in (("tooth", t, rt), ("peg", pg, rp)):
        a = np.radians(f["at_deg"] + np.arange(-14.0, 14.0001, 0.01))
        pts = np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, 22.5)], 1) * MM
        ins = top.contains(pts)
        out[f"{name}_half_deg"] = _close(f"{name} half angle", 0.5 * np.degrees(a[ins].max() - a[ins].min()),
                                         f["half_deg"], 0.05)
    peg_r = _ray_hits(T, 0.0)
    out["peg_r_mm"] = [_close("peg inner", peg_r[0], pg["r"][0], 0.03), _close("peg outer", peg_r[1], pg["r"][1], 0.03)]
    z_post = _z_hits(bottom, 0.0, 0.0).max()
    z_bore = _z_hits(knob, 0.0, 0.0)
    out["stroke_mm"] = _close("press stroke", z_bore[z_bore > z_post - 1e-6].min() - z_post + P["up_gap"],
                              P["stroke"], 0.02)
    out["engage_mm"] = _close("gate engagement", z_face.max() + P["up_gap"] - z_tooth.min(), P["engage"], 0.02)
    bumps = []
    for sp in roles["spring"]:
        m = sp.mesh()
        cx = 1.0 if m.bounds[0][0] > -1e-4 else -1.0
        zz = _z_hits(m, cx * 20.0, 0.0)
        S = _section(m, float(zz.max()) - 0.6)
        r = np.hypot(S[..., 0], S[..., 1])
        bumps.append({"part": sp.name, "side": cx, "z_top": _close("bump top", zz.max(), P["bump_z_top"], 0.02),
                      "r": [_close("bump inner", r.min(), P["bump_r"][0], 0.05),
                            _close("bump outer", r.max(), P["bump_r"][1], 0.05)]})
    out["bumps"] = bumps
    return out


# ── MJCF ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _mesh_geom(model: mjcf.Model, cache, body: ET.Element, name: str, tm: trimesh.Trimesh, mu: float, pos=None) -> str:
    """A generated convex collision mesh (always rewritten: the file depends on the constants above)."""
    file = f"collision/dial_gen/{name}.obj"
    mjcf.export_mesh(tm, cache.dir / "meshes" / file)
    mjcf.collision_geom(body, name, mu, mesh=model.mesh(f"c_{name}", file), pos=pos)
    return name


def _drawing(model: mjcf.Model, cache, body: ET.Element, name: str, tm: trimesh.Trimesh, rgb, pos=None) -> None:
    file = f"visual/{name}.stl"
    mjcf.export_mesh(mjcf.decimate(tm, 8000), cache.dir / "meshes" / file)
    mjcf.visual_geom(body, f"{name}_visual", model.mesh(f"v_{name}", file), rgb, pos=pos)


def _grip_hulls(knob_part) -> list[trimesh.Trimesh]:
    v = knob_part.mesh().vertices
    z = v[:, 2] / MM
    if knob_part.name.endswith("_flat"):
        return [trimesh.convex.convex_hull(v[(z >= Z_GRIP) & (z <= Z_FIN + 0.05)]),
                trimesh.convex.convex_hull(v[z >= Z_FIN])]
    return [trimesh.convex.convex_hull(v[z >= Z_GRIP])]


def _housing(model, cache, roles, extra_drawn=()) -> ET.Element:
    housing = mjcf.body(model.worldbody, "housing")
    for role in ("bottom", "top"):
        p = roles[role]
        mjcf.visual_geom(housing, f"{p.name}_visual", cache.visual(model, p), p.rgb)
        for i, mesh_name in enumerate(cache.pieces(model, p, HOUSING_DECOMP)):
            mjcf.collision_geom(housing, f"{p.name}_c{i:02d}", HOUSING_MU, mesh=mesh_name)
    p = roles["grid"]
    mjcf.visual_geom(housing, f"{p.name}_visual", cache.visual(model, p), p.rgb)
    for p in extra_drawn:
        mjcf.visual_geom(housing, f"{p.name}_visual", cache.visual(model, p), p.rgb)
    return housing


def _knob(model, kit, asset, cache, roles, up_mm: float, mu: float, kind: str) -> tuple:
    knob_p, arrow_p = roles["knob"], roles["arrow"]
    # the knob's frame sits ``up_mm`` above the CAD frame (push: the up rest), its geometry in CAD coordinates, so
    # the file pose is the CAD pose raised by up_mm
    knob = mjcf.body(model.worldbody, "knob", pos=(0.0, 0.0, up_mm * MM))
    m_knob = kit.part_mass(asset, knob_p) + kit.part_mass(asset, arrow_p)
    inert = mjcf.inertial(knob, [knob_p.mesh(), arrow_p.mesh()], m_knob)
    if kind == "push":
        ET.SubElement(knob, "joint", name="knob_press", type="slide", axis="0 0 1",
                      range=mjcf.fmt([-PUSH["stroke"] * MM, 0.0]), damping="0", armature=f"{KNOB_SLIDE_ARMATURE:g}",
                      solimplimit=STOP_SOLIMP)
    ET.SubElement(knob, "joint", name="knob", type="hinge", axis="0 0 1", damping=f"{KNOB_ANG_DAMPING:g}",
                  armature=f"{KNOB_ARMATURE:g}")
    mjcf.visual_geom(knob, f"{knob_p.name}_visual", cache.visual(model, knob_p), knob_p.rgb)
    mjcf.visual_geom(knob, f"{arrow_p.name}_visual", cache.visual(model, arrow_p), arrow_p.rgb)
    grips = []
    for i, h in enumerate(_grip_hulls(knob_p)):
        file = f"collision/{knob_p.name}_grip/{i:02d}.obj"
        mjcf.export_mesh(h, cache.dir / "meshes" / file)
        g = f"grip_hull_{i}"
        mjcf.collision_geom(knob, g, mu, mesh=model.mesh(f"c_{knob_p.name}_grip_{i:02d}", file))
        grips.append(g)
    return knob, m_knob, grips, inert


def _build_hub_pads(model, kit, asset, cache, roles, kind, mu) -> dict:
    spring_p = roles["spring"][0]
    cad = check_pads(spring_p.mesh(), roles["knob"].mesh(), kind)
    _housing(model, cache, roles, extra_drawn=[spring_p])
    knob, m_knob, grips, inert = _knob(model, kit, asset, cache, roles, 0.0, mu, kind)
    zc, hz = 0.5 * (Z_HUB[0] + Z_HUB[1]) * MM, 0.5 * (Z_HUB[1] - Z_HUB[0]) * MM
    hub = []
    if kind == "standard":
        mjcf.collision_geom(knob, "hub", mu, pos=(0.0, 0.0, zc), type="ellipsoid",
                            size=mjcf.fmt([R_HUB * MM, R_HUB * MM, hz]))
        hub.append("hub")
        h0 = R_HUB
    else:
        for k in range(6):
            a = np.radians(60.0 * k)
            mjcf.collision_geom(knob, f"hub_corner_{k}", mu, type="ellipsoid",
                                pos=(SNAP_CORNER_C * MM * np.cos(a), SNAP_CORNER_C * MM * np.sin(a), zc),
                                size=mjcf.fmt([SNAP_RHO * MM, SNAP_RHO * MM, hz]))
            hub.append(f"hub_corner_{k}")
        h0 = float(snap_support(np.radians(30.0)))
    q0 = (h0 - R_FACE) * MM                                   # the hub pushes every pad out by q0 at the CAD pose
    half_r = 0.5 * (R_PAD_BACK - R_FACE) * MM
    pads, dof_forces, joints = [], {}, {"knob": "knob"}
    for k, phi_deg in enumerate(PAD_PHI_DEG):
        phi = np.radians(phi_deg)
        u = np.array([np.cos(phi), np.sin(phi), 0.0])
        b = mjcf.body(model.worldbody, f"pad_{k}", pos=q0 * u)
        ET.SubElement(b, "joint", name=f"pad_{k}", type="slide", axis=mjcf.fmt(u),
                      range=mjcf.fmt([-(q0 + PAD_TRAVEL_IN), PAD_TRAVEL_OUT - q0]), stiffness=f"{K_PAD:g}",
                      damping=f"{PAD_KD:.5g}", armature="0", solimplimit=STOP_SOLIMP)
        centre = (R_FACE * MM + half_r) * u + np.array([0.0, 0.0, 0.5 * (Z_PAD[0] + Z_PAD[1]) * MM])
        # the mass at the pad's centre, off the body origin: MuJoCo (whose compiled invweight Genesis copies) treats
        # a body with its inertia at the origin and a slide along a frame axis as "simple" and gives it invweight
        # 1/m instead of 1/(3m): the pads at +-90 deg would get 3x the contact softness of the others (their
        # friction creeps 3x faster and lets go first: standard breakaway 0.90-0.97 instead of 1.04 N.m)
        ET.SubElement(b, "inertial", pos=mjcf.fmt(centre), mass=f"{PAD_MASS:g}", diaginertia="1e-5 1e-5 1e-5")
        mjcf.collision_geom(b, f"pad_{k}", mu, box=[2 * half_r, 2 * PAD_HALF_WIDTH * MM, (Z_PAD[1] - Z_PAD[0]) * MM],
                            pos=centre, quat=[np.cos(phi / 2), 0.0, 0.0, np.sin(phi / 2)])
        pads.append(f"pad_{k}")
        dof_forces[f"pad_{k}"] = round(-K_PAD * q0, 6)
        joints[f"pad_{k}"] = f"pad_{k}"
    model.exclude("knob", "housing")
    for i, p in enumerate(pads):
        model.exclude(p, "housing")
        for p2 in pads[i + 1:]:
            model.exclude(p, p2)
    pre_n = K_PAD * q0
    info = {"type": kind, **cad, "pad_angles_deg": list(PAD_PHI_DEG), "pad_preload_mm": round(q0 / MM, 4),
            "pad_preload_force_N": round(pre_n, 3), "hub_geoms": hub,
            "pad_deflection_note": "pad joint q = 0 with the face on the hub (file pose); deflection from the CAD "
                                   "pose = q + pad_preload_mm"}
    if kind == "standard":
        info["coulomb_brake_Nm"] = round(6 * mu * pre_n * R_HUB * MM, 4)
    else:
        th = np.radians(np.arange(0.0, 60.0, 0.05))
        tau = snap_torque(th, mu)
        info.update({"pad_peak_mm": round(SNAP_CORNER_C + SNAP_RHO - R_FACE, 4), "detent_deg": [0.0, 60.0, 120.0, 180.0, 240.0, 300.0],
                     "analytic_torque_Nm": {"0+": round(float(tau[1]), 3), "1deg": round(float(snap_torque(
                         np.radians(1.0), mu)), 3), "peak": round(float(tau.max()), 3),
                         "peak_deg": round(float(np.degrees(th[np.argmax(tau)])), 2)}})
    params = {"type": kind, "k_pad_N_per_m": K_PAD, "mu": mu, "pad_mass_kg": PAD_MASS, "pad_armature_kg": 0.0,
              "pad_kd_N_s_per_m": round(float(PAD_KD), 3),
              "pad_travel_mm": [-PAD_TRAVEL_IN / MM, PAD_TRAVEL_OUT / MM],
              "knob_mass_kg": round(m_knob, 5), "knob_inertia_zz_kg_m2": round(inert["inertia_diag"][2], 9),
              "knob_armature_kg_m2": KNOB_ARMATURE, "knob_damping_N_m_s": KNOB_ANG_DAMPING,
              "source": {"k_pad": "ContactBench estimate: plane-strain FEM of the CAD serpentine, PLA E 3.0 GPa",
                         "mu": "sim.yaml (PLA on PLA)",
                         "pad_mass": "conditioning: omega dt = 0.66 at dt 2 ms (Genesis explicit joint stiffness); "
                                     "sets the contact regularisation (static friction holds)",
                         "pad_armature": "explicit 0 (not Genesis's default 0.1): the pad's conditioning is its body "
                                         "mass, which, unlike an armature, also sets the contact regularisation",
                         "pad_kd": "0.4 of critical on the conditioning mass",
                         "geometry": "CAD (pad faces, hub radii, checked at build)",
                         "knob": "sim.yaml print profile mass; ContactBench bearing damping",
                         "knob_armature": "conditioning: static friction re-catches after a slip burst"}}
    return {"dof_forces": dof_forces, "joints": joints, "bodies": {"knob": "knob", **{p: p for p in pads}},
            "grip_geoms": grips, "info": info, "params": params}


def _build_push(model, kit, asset, cache, roles, mu) -> dict:
    P = PUSH
    cad = check_push(roles)
    springs = roles["spring"]
    # springs: lower part drawn on the housing, top plate (+ bump) drawn on its sprung body
    housing = _housing(model, cache, roles)
    cut = P["plate_cut_z"] * MM
    uppers = {}
    for sp in springs:
        m = sp.mesh()
        above = m.triangles_center[:, 2] > cut               # faces of the top plate (drawing only: no exact cut)
        lower = m.submesh([np.flatnonzero(~above)], append=True)
        uppers[sp.name] = m.submesh([np.flatnonzero(above)], append=True)
        _drawing(model, cache, housing, f"{sp.name}_lower", lower, sp.rgb)
    # gate (static, separate from the housing so that the knob-housing filter does not remove it)
    gate = mjcf.body(model.worldbody, "gate")
    gate_geoms = []
    for name in ("tooth", "peg"):
        f = P[name]
        for i, (a0, a1) in enumerate(_split(f["at_deg"] - f["half_deg"], f["at_deg"] + f["half_deg"], 5.0)):
            gate_geoms.append(_mesh_geom(model, cache, gate, f"gate_{name}_{i}",
                                         sector_prism(f["r"][0], f["r"][1], a0, a1, f["z"][0], f["z"][1], 6), mu))
    # knob: written at the up rest, 0.5 mm above the CAD pose
    knob, m_knob, grips, inert = _knob(model, kit, asset, cache, roles, P["up_gap"], mu, "push")
    z0, z1 = P["flange_z"]
    rc, ro = P["core_r"], P["rim_r"]
    wh, nh = P["window_half_deg"], P["notch_half_deg"]
    pieces = [("flange_core", disk_prism(rc, z0, z1))]
    for side, (a0, a1) in enumerate(((wh, 180.0 - nh), (180.0 + nh, 360.0 - wh))):
        for i, (b0, b1) in enumerate(_split(a0, a1, 30.0)):
            pieces.append((f"flange_rim_{side}{i}", sector_prism(rc, ro, b0, b1, z0, z1, 8)))
    for i, (b0, b1) in enumerate(_split(-wh, wh, 4.5)):
        pieces.append((f"flange_bridge_{i}", sector_prism(P["window_r"][1], ro, b0, b1, z0, z1, 3)))
    for i, (b0, b1) in enumerate(_split(180.0 - nh, 180.0 + nh, 11.0)):
        pieces.append((f"flange_notch_{i}", sector_prism(rc, P["notch_floor_r"], b0, b1, z0, z1, 8)))
    flange = [_mesh_geom(model, cache, knob, n, tm, mu) for n, tm in pieces]
    # plates
    plates, joints = [], {"knob": "knob", "press": "knob_press"}
    r_in, r_out = P["bump_r"][0] + P["bump_inset"], P["bump_r"][1] - P["bump_inset"]
    zt = P["bump_z_top"]
    for sp in springs:
        side = 1.0 if sp.mesh().bounds[0][0] > -1e-4 else -1.0
        name = "plate_px" if side > 0 else "plate_mx"
        b = mjcf.body(model.worldbody, name)
        ET.SubElement(b, "joint", name=name, type="slide", axis="0 0 1", range=mjcf.fmt([-PLATE_TRAVEL, PLATE_UP]),
                      stiffness=f"{K_PUSH_HALF:g}", damping=f"{PLATE_KD:.5g}", armature=f"{PLATE_ARMATURE:g}",
                      solimplimit=STOP_SOLIMP)
        ET.SubElement(b, "inertial", pos=mjcf.fmt([side * 20.0 * MM, 0.0, (zt - 1.0) * MM]), mass=f"{PLATE_MASS:g}",
                      diaginertia="1e-6 1e-6 1e-6")
        _drawing(model, cache, b, f"{sp.name}_plate", uppers[sp.name], sp.rgb)
        a0, a1 = (-90.0 + 1.72, 90.0 - 1.72) if side > 0 else (90.0 + 1.72, 270.0 - 1.72)
        for i, (b0, b1) in enumerate(_split(a0, a1, 30.0)):
            _mesh_geom(model, cache, b, f"{name}_bump_{i}",
                       sector_prism(r_in, r_out, b0, b1, zt - P["bump_thick"], zt, 8), mu)
        plates.append(name)
        joints[name] = name
    model.exclude("knob", "housing")
    for p in plates:
        model.exclude(p, "housing")
        model.exclude(p, "gate")
    model.exclude(plates[0], plates[1])
    k2 = 2 * K_PUSH_HALF
    info = {"type": "push", **cad, "up_gap_mm": P["up_gap"], "gate_engagement_mm": P["engage"],
            "press_stroke_mm": P["stroke"], "gate_clearance_at_stop_mm": P["stroke"] - P["engage"],
            "gate_play_deg": round(min(P["notch_half_deg"] - P["tooth"]["half_deg"],
                                       P["window_half_deg"] - P["peg"]["half_deg"]), 3),
            "spring_force_at_gate_clear_N": round(k2 * P["engage"] * MM, 3),
            "spring_force_at_stop_N": round(k2 * P["stroke"] * MM, 3),
            "coulomb_pressed_turn_Nm": round(mu * k2 * P["stroke"] * MM * 0.5 * (r_in + r_out) * MM, 4),
            "gate_geoms": gate_geoms, "flange_geoms": flange,
            "knob_press_note": "knob_press q = 0 up against the cover (0.5 mm above the CAD pose), negative = pressed"}
    params = {"type": "push", "k_push_half_N_per_m": K_PUSH_HALF, "mu": mu, "plate_mass_kg": PLATE_MASS,
              "plate_armature_kg": PLATE_ARMATURE, "plate_kd_N_s_per_m": round(float(PLATE_KD), 3),
              "plate_travel_mm": [-PLATE_TRAVEL / MM, PLATE_UP / MM], "knob_mass_kg": round(m_knob, 5),
              "knob_inertia_zz_kg_m2": round(inert["inertia_diag"][2], 9), "knob_armature_kg_m2": KNOB_ARMATURE,
              "knob_slide_armature_kg": KNOB_SLIDE_ARMATURE, "knob_damping_N_m_s": KNOB_ANG_DAMPING,
              "source": {"k_push": "ContactBench estimate: beam frame of one accordion half, PLA E 3.0 GPa",
                         "mu": "sim.yaml (PLA on PLA)",
                         "plate_mass": "ContactBench conditioning mass (sets the gravity sag)",
                         "plate_armature": "conditioning: omega dt = 0.66 at dt 2 ms with the mass",
                         "plate_kd": "0.4 of critical on mass + armature",
                         "geometry": "CAD (gate, window, notch, bumps, stroke; checked at build)",
                         "knob": "sim.yaml print profile mass; ContactBench bearing damping",
                         "knob_armature": "conditioning: friction re-catch (rotation), gate contact under the "
                                          "plates' armature (slide)"}}
    return {"dof_forces": {}, "joints": joints, "bodies": {"knob": "knob", "gate": "gate", **{p: p for p in plates}},
            "grip_geoms": grips, "info": info, "params": params}


def build(kit, asset, choice: dict, slug: str, model_dir, cache) -> dict:
    kind = dial_type(asset)
    mu = float(asset.sim.get("mu", MU))
    parts = asset.parts(choice)
    roles = _roles(parts)
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{slug}")
    if kind == "push":
        out = _build_push(model, kit, asset, cache, roles, mu)
    else:
        out = _build_hub_pads(model, kit, asset, cache, roles, kind, mu)
    model.write(model_dir / f"{slug}.xml")
    tms = [p.mesh() for p in parts]
    lo = np.min([m.bounds[0] for m in tms], axis=0).tolist()
    hi = np.max([m.bounds[1] for m in tms], axis=0).tolist()
    out["info"]["angle_convention"] = "0 at the CAD pose (arrow on '0'), positive counter-clockwise seen from above"
    out["info"]["knob_part"] = roles["knob"].name
    bodies = {"housing": {"body": "housing", "fixed": True, "bounds": [lo, hi], "origin_cad": [0, 0, 0]},
              **out.pop("bodies")}
    return {"files": {"module": f"{slug}.xml"}, "bodies": bodies, **out}
