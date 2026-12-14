"""Build the toy assembly block's free halves and its nut-rooted screw pairs for ``cb_assemble_toy_block`` (C01).

The kit's toy block (``toy_assembly_block/toy_assembly_block.xml``) is one body: both halves and their 90 convex
collision pieces.  C01 needs each half a body of its own, a screw that passes through both halves' holes and a nut
that goes into its pocket.  Around the holes and the pockets the kit's automatic decomposition does not follow the
part (measured by ray casts through the pieces' hulls, ``--check``): its pieces stand into the 5.25 mm holes down to
4.73 mm from the axis (the screw's thread reaches 4.95 mm), and into the hex pockets down to 7.25 mm from the axis
(the nut's flats are 7.75 mm out).  Here every kit piece is cut by the CAD's voids, measured on the visual meshes:

* the screw holes, r 5.25 mm through both halves at x = +-25 mm, as a 16-sided prism whose sides touch the circle;
* the nut pockets, open on the bottom half's lower face: a hexagon 16.00 mm across the flats (corners on the block's
  x axis), up to z 7.5 mm, its mouth chamfered 1.0 mm at 45 deg (9.0 mm to the flats at the face, z 0.5 mm).

A convex piece minus a convex void is the union of convex cells, the piece inside the void's first k-1 walls and
outside its k-th; each cell is an intersection of half-spaces (scipy's HalfspaceIntersection), kept if a ball of
0.02 mm fits in it.  The cells of one kit piece are then merged two at a time while the convex hull of the two stays
out of every void (it stays inside the kit piece, which is convex: the merge adds no material), most of a piece's
16-odd cells round a hole into a few (the scene steps faster with fewer pieces: 207 pieces for the bottom half
before the merge).  The kit's pieces elsewhere are kept as they are.

The halves meet on their mating faces (CAD z 11 mm: the bottom half's top face, the top half's lower face), where
the pieces round the holes made about 400 piece pairs and 635 contacts between the seated halves (the constraint
solver then took 180 ms a physics step, against 2.4 ms with the top half lifted off).  So each half's pieces are
cut at the planes of its skin, the layer SKIN (3.5 mm) deep from its face (z 7.5 to 11 mm in the bottom half, its
pockets' ceiling up; 11 to 14.5 mm in the top half, cut at 11 mm too where a few kit pieces run on from a tab into
the block): the skin pieces meet everything a piece meets but the other half's skin (SKIN_BITS); the two skins
meet through the halves' slabs instead (SLAB_BITS: each other alone; no mass): the convex hull of a half's skin, in
the bottom half one each side of its notches and one between them.  A slab holds its skin and adds only the holes
(the other half has no material over them in the assembled pose), so wherever the two skins would meet, the slabs
do; seated, the plane contact is three slab pairs (a rigid plane contact needs only the hull of its region), about
15 contacts.  The skin is deeper than a landing goes in (a 0.5 mm skin's thin pieces, 0.7 mm into the other half's
after a 20 mm drop, met them with sideways normals and held the top half there).

Writes, in ``dexsuite/models/objects/contactbench/toy_assembly_block/``:

* ``meshes/collision/c01_bottom/*.obj``, ``meshes/collision/c01_top/*.obj``: the cut pieces, the skin's last, and
  the slabs (``slab<j>.obj``; CAD frame, metres);
* ``toy_assembly_block.c01-bottom.xml``: the bottom half on a free joint;
* ``toy_assembly_block.c01-bottom-fixed.xml``: the bottom half fixed (the task's Velcro switch puts it in the free
  half's place);
* ``toy_assembly_block.c01-top.xml``: the top half on a free joint;
* ``toy_assembly_block.c01-nut-screw-l6p5.xml``, ``...-l7p5.xml``: the kit's installed screw pairs
  (``installed-screw-<l>``) re-rooted at the nut: the nut fixed, the screw on the kit's slide, hinge and helix at the
  kit's pose relative to the nut, so that the threads family's ``pair_copies`` makes the static nut, the free screw
  and the installed pair from it.  The joints, the equality, the contact bits (the nut 4/5, the screw 2/3: they do
  not touch each other) and the inertia are the kit's; the screw's body frame is turned 90 deg about its y axis
  (geoms, joints and inertia with it) so that its z axis is the thread axis, as ``ThreadStart`` reads a moving part
  (the kit's screw frame has the axis along x).

Both halves keep the kit block's body frame (its origin at CAD (0, 0, 10.25 mm)), so the assembled block has both
halves at the same pose.  Masses: the kit's block mass (22.18 g) split by the visual meshes' volumes (20230 and
20965 mm^3: 538.4 kg/m^3), inertia from the visual meshes.

    python scripts/assets/contactbench/toy_block_halves.py [--check]
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

KIT = Path(__file__).resolve().parents[3] / "dexsuite/models/objects/contactbench"
BLOCK = KIT / "toy_assembly_block"
ORIGIN_Z = 10.25            # mm: the kit block's body origin in the CAD frame
HOLE_X = (25.0, -25.0)      # mm: the screw holes' (and pockets') axes on the block's x axis
HOLE_R = 5.25               # mm
HOLE_SIDES = 16
POCKET_FLAT = 8.0           # mm, axis to flat (16.0 across the flats)
POCKET_TOP = 7.5            # mm, the pocket's ceiling (CAD z)
CHAMFER_FLAT = 9.0          # mm, axis to flat at the bottom face ...
BOTTOM_Z = 0.5              # mm ... the bottom face (CAD z)
CHAMFER_TOP = 1.5           # mm, the chamfer ends here
MIN_BALL = 0.02             # mm: a cell is kept if a ball this big fits in it
MATE_Z = 11.0               # mm: the mating faces (CAD z): the bottom half's top face, the top half's lower one
SKIN = 3.5                  # mm: each half's layer at its mating face, its skin pieces (the bottom half's from its
                            # pockets' ceiling up)
NOTCH_X = 10.25             # mm: the bottom half's side notches (the top half's tabs go in): |x| <= 10.25 and
NOTCH_Y = 9.75              # mm  |y| >= 9.75 (visual mesh), from z 5.8 mm up
SKIN_BITS = {"bottom": ("128", "7"), "top": ("64", "7")}    # contype, conaffinity: a piece's, but not the other skin
SLAB_BITS = {"bottom": ("16", "32"), "top": ("32", "16")}   # the two halves' slabs: each other alone
KIT_MASS = 0.02218078       # kg, the kit block's inertial mass
NUT_IN_BLOCK = (0.025, 0.0, -0.006286439)   # m: the nut body's origin in the kit block's frame (installed pairs)
NUT_GEOM_POS = "0 0 -0.003498076"           # the nut's geoms in its own body frame (nut/nut.xml)
PIECE = {"group": "3", "friction": "0.5 0.005 0.0001", "solimp": "0.99 0.99 0.001 0.5 2", "rgba": "0.8 0.2 0.2 0"}
HALVES = {"bottom": "toy_assembly_block_bottom", "top": "toy_assembly_block_top"}
SCREWS = ("l6p5", "l7p5")


# ── geometry ─────────────────────────────────────────────────────────────────────────────────────────────────────
def read_obj(path: Path) -> np.ndarray:
    return np.array([[float(t) for t in ln.split()[1:4]] for ln in path.read_text().splitlines()
                     if ln.startswith("v ")])


def write_obj(path: Path, V: np.ndarray) -> None:
    """A convex piece's hull, vertices in metres, faces wound outward."""
    h = ConvexHull(V)
    c = V[h.vertices].mean(0)
    faces = []
    for s in h.simplices:
        a, b, d = V[s]
        if np.dot(np.cross(b - a, d - a), a - c) < 0:
            s = s[[0, 2, 1]]
        faces.append(s)
    used = np.unique(np.array(faces))
    remap = {int(k): i + 1 for i, k in enumerate(used)}
    path.write_text("".join(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in V[used])
                    + "".join(f"f {remap[int(a)]} {remap[int(b)]} {remap[int(d)]}\n" for a, b, d in faces))


def halfspaces(V: np.ndarray) -> np.ndarray:
    """(m, 4) rows [a, b] of a convex hull's walls, a . x + b <= 0 inside (scipy's convention)."""
    return ConvexHull(V).equations


def chebyshev(H: np.ndarray) -> tuple[np.ndarray, float]:
    """The centre and radius of the largest ball inside {a . x + b <= 0}."""
    A, b = H[:, :3], H[:, 3]
    norm = np.linalg.norm(A, axis=1)
    res = linprog(np.r_[0, 0, 0, -1.0], A_ub=np.c_[A, norm], b_ub=-b, bounds=[(None, None)] * 3 + [(0, None)],
                  method="highs")
    if not res.success:
        return np.zeros(3), -1.0
    return res.x[:3], float(res.x[3])


def cell(H: np.ndarray) -> np.ndarray | None:
    """The vertices of {a . x + b <= 0} if a MIN_BALL ball fits in it."""
    c, r = chebyshev(H)
    if r < MIN_BALL:
        return None
    return HalfspaceIntersection(H, c).intersections


def void_walls(kind: str, cx: float) -> np.ndarray:
    """(m, 4) walls of a convex void about the axis (cx, 0), a . x + b <= 0 inside (mm, CAD frame)."""
    rows = []
    if kind == "hole_bottom" or kind == "hole_top":
        for j in range(HOLE_SIDES):
            t = 2 * math.pi * (j + 0.5) / HOLE_SIDES
            n = np.array([math.cos(t), math.sin(t), 0.0])
            rows.append([*n, -(HOLE_R + n[0] * cx)])
        lo, hi = (7.0, 13.0) if kind == "hole_bottom" else (4.0, 22.0)
    else:
        for k in range(6):
            t = math.radians(30.0 + 60.0 * k)
            n = np.array([math.cos(t), math.sin(t), 0.0])
            if kind == "pocket":
                rows.append([*n, -(POCKET_FLAT + n[0] * cx)])
            else:                                   # the chamfer: n . (p - c) <= CHAMFER_FLAT + BOTTOM_Z - z
                rows.append([n[0], n[1], 1.0, -(CHAMFER_FLAT + BOTTOM_Z + n[0] * cx)])
        lo, hi = -2.0, (POCKET_TOP if kind == "pocket" else CHAMFER_TOP)
    rows += [[0, 0, -1.0, lo], [0, 0, 1.0, -hi]]
    return np.array(rows, float)


def cut(V: np.ndarray, W: np.ndarray) -> list[np.ndarray]:
    """A convex piece (vertices, mm) minus a convex void (walls W): its convex cells (the piece itself if the two do
    not overlap)."""
    H = halfspaces(V)
    if chebyshev(np.vstack([H, W]))[1] < 1e-6:
        return [V]
    out = []
    for k in range(len(W)):
        flip = -W[k:k + 1]
        Ck = cell(np.vstack([H, W[:k], flip]))
        if Ck is not None:
            out.append(Ck)
    return out


def voids(half: str) -> list[np.ndarray]:
    kinds = ("chamfer", "pocket", "hole_bottom") if half == "bottom" else ("hole_top",)
    return [void_walls(k, cx) for cx in HOLE_X for k in kinds]


MERGE_TOL = 0.002           # mm: a merged hull may meet a void this deep (the cells touch the voids' walls)


def merge(cells: list[np.ndarray], walls: list[np.ndarray]) -> list[np.ndarray]:
    """Merge cells two at a time while the convex hull of the two stays out of every void (``walls``)."""
    cells = [V[ConvexHull(V).vertices] for V in cells]
    done = False
    while not done:
        done = True
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                V = np.vstack([cells[i], cells[j]])
                H = halfspaces(V)
                if all(chebyshev(np.vstack([H, W]))[1] < MERGE_TOL for W in walls):
                    cells[i] = V[ConvexHull(V).vertices]
                    del cells[j]
                    done = False
                    break
            if not done:
                break
    return cells


def cut_half(half: str) -> list[np.ndarray]:
    walls = voids(half)
    out = []
    for f in sorted((BLOCK / "meshes/collision" / HALVES[half]).glob("*.obj")):
        cells = [read_obj(f) * 1e3]
        for W in walls:
            cells = [c for p in cells for c in cut(p, W)]
        out += merge(cells, walls) if len(cells) > 1 else cells
    return out


def split_skin(pieces: list[np.ndarray], half: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(the pieces off the skin, the skin pieces): every piece across a plane of the skin's band (z 7.5 to 11 mm in
    the bottom half, 11 to 14.5 mm in the top half, where a few of the kit's pieces run on from a tab into the block)
    cut there; a skin piece lies within the band."""
    band = (MATE_Z - SKIN, MATE_Z) if half == "bottom" else (MATE_Z, MATE_Z + SKIN)
    cells = list(pieces)
    for zs in band:
        out = []
        for V in cells:
            if V[:, 2].min() < zs - 1e-6 and V[:, 2].max() > zs + 1e-6:
                H = halfspaces(V)
                out += [c for c in (cell(np.vstack([H, [[0.0, 0.0, 1.0, -zs]]])),
                                    cell(np.vstack([H, [[0.0, 0.0, -1.0, zs]]]))) if c is not None]
            else:
                out.append(V)
        cells = out
    on = [bool(c[:, 2].min() >= band[0] - 1e-6 and c[:, 2].max() <= band[1] + 1e-6) for c in cells]
    return [c for c, k in zip(cells, on) if not k], [c for c, k in zip(cells, on) if k]


def slabs(skin: list[np.ndarray], half: str) -> list[np.ndarray]:
    """The slabs of a half's skin: the convex hull of its skin pieces, in the bottom half one each side of the
    notches and one between them (the hull of the whole skin would close the notches the tabs go in); the half's
    walls are upright there, so a slab is the skin's outline as a prism: in the half's material and its holes."""
    if half == "top":
        regions = [np.zeros((0, 4))]
    else:
        regions = [np.array([[1.0, 0.0, 0.0, NOTCH_X]]), np.array([[-1.0, 0.0, 0.0, NOTCH_X]]),
                   np.array([[1.0, 0.0, 0.0, -NOTCH_X], [-1.0, 0.0, 0.0, -NOTCH_X], [0.0, 1.0, 0.0, -NOTCH_Y],
                             [0.0, -1.0, 0.0, -NOTCH_Y]])]
    out = []
    for W in regions:
        parts = [V if len(W) == 0 else cell(np.vstack([halfspaces(V), W])) for V in skin]
        P = np.vstack([c for c in parts if c is not None])
        out.append(P[ConvexHull(P).vertices])
    return out


# ── checks ───────────────────────────────────────────────────────────────────────────────────────────────────────
def ray_entry(Hs: list[np.ndarray], p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """First entry distance of rays p + s d into any of the hulls (walls a . x + b <= 0); inf if none."""
    best = np.full(len(p), np.inf)
    for H in Hs:
        A, b = H[:, :3], H[:, 3]
        nd, r = d @ A.T, -(b[None] + p @ A.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = r / nd
        tin = np.where(nd < -1e-12, s, -np.inf).max(1)
        tout = np.where(nd > 1e-12, s, np.inf).min(1)
        ok = np.where(np.abs(nd) <= 1e-12, r >= -1e-9, True).all(1) & (tin <= tout) & (tout >= 0)
        best = np.where(ok, np.minimum(best, np.maximum(tin, 0.0)), best)
    return best


def free_radius(pieces: list[np.ndarray], cx: float, z: float) -> tuple[float, float]:
    """(min over 720 directions, the min over the flats' directions) of the distance from the axis (cx, 0) at height
    z to the nearest piece (mm)."""
    Hs = [halfspaces(V) for V in pieces]
    a = np.radians(np.arange(0.0, 360.0, 0.5))
    p = np.tile([cx, 0.0, z], (len(a), 1))
    r = ray_entry(Hs, p, np.stack([np.cos(a), np.sin(a), 0 * a], 1))
    flats = r[(np.round(np.degrees(a)) % 60 == 30)]
    return float(r.min()), float(flats.min())


def check(new: dict[str, list[np.ndarray]]) -> None:
    for half, zs in (("bottom", (0.6, 1.0, 2.0, 4.0, 7.0, 7.4, 7.6, 9.0, 10.9)), ("top", (11.1, 15.0, 19.9))):
        old = [read_obj(f) * 1e3 for f in sorted((BLOCK / "meshes/collision" / HALVES[half]).glob("*.obj"))]
        print(f"{half}: {len(old)} kit pieces -> {len(new[half])}")
        for cx in HOLE_X:
            for z in zs:
                ro, rn = free_radius(old, cx, z), free_radius(new[half], cx, z)
                print(f"  axis x {cx:+.0f} z {z:5.2f} mm: free radius kit {ro[0]:.3f} (flats {ro[1]:.3f}), "
                      f"cut {rn[0]:.3f} (flats {rn[1]:.3f})")
        vo = sum(ConvexHull(V).volume for V in old)
        vn = sum(ConvexHull(V).volume for V in new[half])
        print(f"  piece volume kit {vo:.0f} mm^3, cut {vn:.0f} mm^3")


# ── files ────────────────────────────────────────────────────────────────────────────────────────────────────────
def mass_properties() -> dict[str, dict]:
    import trimesh

    meshes = {h: trimesh.load(BLOCK / "meshes/visual" / f"{n}.stl", force="mesh") for h, n in HALVES.items()}
    rho = KIT_MASS / sum(m.volume for m in meshes.values())
    out = {}
    for h, m in meshes.items():
        m.density = rho
        com = np.asarray(m.center_mass) - [0.0, 0.0, ORIGIN_Z * 1e-3]
        I = np.asarray(m.moment_inertia)
        out[h] = {"mass": float(m.mass), "pos": com, "I": I, "volume_mm3": float(m.volume * 1e9), "rho": rho}
    return out


def f9(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.atleast_1d(v))


def half_xml(half: str, n_off: int, n_skin: int, n_slab: int, mp: dict, free: bool) -> ET.ElementTree:
    """A half's file: its pieces off the skin, its skin pieces (SKIN_BITS) and its slabs (SLAB_BITS, no mass)."""
    name = HALVES[half]
    n_pieces = n_off + n_skin
    tag = f"c01-{half}" + ("" if free else "-fixed")
    root = ET.Element("mujoco", {"model": f"contactbench_toy_assembly_block_{tag}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": "meshes", "inertiafromgeom": "false",
                                     "autolimits": "true"})
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", {"name": f"v_{name}", "file": f"visual/{name}.stl"})
    for k in range(n_pieces):
        ET.SubElement(asset, "mesh", {"name": f"c_{half}_{k:03d}", "file": f"collision/c01_{half}/{k:03d}.obj"})
    for j in range(n_slab):
        ET.SubElement(asset, "mesh", {"name": f"s_{half}_{j}", "file": f"collision/c01_{half}/slab{j}.obj"})
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", {"name": f"toy_block_{half}"})
    if free:
        ET.SubElement(body, "freejoint", {"name": f"toy_block_{half}_free"})
    I = mp["I"]
    ET.SubElement(body, "inertial", {"pos": f9(mp["pos"]), "mass": f"{mp['mass']:.9g}",
                                     "fullinertia": f9([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])})
    ET.SubElement(body, "geom", {"name": f"{name}_visual", "type": "mesh", "mesh": f"v_{name}", "contype": "0",
                                 "conaffinity": "0", "group": "2", "rgba": "1 1 0 1", "pos": f"0 0 {-ORIGIN_Z * 1e-3:.9g}"})
    z0 = f"0 0 {-ORIGIN_Z * 1e-3:.9g}"
    for k in range(n_pieces):
        if k < n_off:
            ET.SubElement(body, "geom", {"name": f"{name}_c{k:03d}", **PIECE, "type": "mesh",
                                         "mesh": f"c_{half}_{k:03d}", "pos": z0})
        else:
            ct, ca = SKIN_BITS[half]
            ET.SubElement(body, "geom", {"name": f"{name}_skin{k:03d}", **PIECE, "type": "mesh",
                                         "mesh": f"c_{half}_{k:03d}", "pos": z0, "contype": ct, "conaffinity": ca})
    for j in range(n_slab):
        ct, ca = SLAB_BITS[half]
        ET.SubElement(body, "geom", {"name": f"{name}_slab{j}", **PIECE, "group": "4", "rgba": "0 0 0 0",
                                     "type": "mesh", "mesh": f"s_{half}_{j}", "pos": z0, "contype": ct,
                                     "conaffinity": ca})
    ET.indent(root)
    return ET.ElementTree(root)


R_FIX = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])   # old screw frame <- new: new z = old x
Q_FIX = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)


def qmul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def floats(s: str | None, default: str) -> np.ndarray:
    return np.array([float(x) for x in (s or default).split()])


def turn_screw_frame(b: ET.Element) -> None:
    """Turn a screw body's frame so that its z axis is the old x axis (the thread axis); its children with it."""
    b.set("quat", f9(qmul(floats(b.get("quat"), "1 0 0 0"), Q_FIX)))
    Rt = R_FIX.T
    for g in b.findall("geom"):
        g.set("pos", f9(Rt @ floats(g.get("pos"), "0 0 0")))
        g.set("quat", f9(qmul(qconj(Q_FIX), floats(g.get("quat"), "1 0 0 0"))))
    for j in b.findall("joint"):
        j.set("pos", f9(Rt @ floats(j.get("pos"), "0 0 0")))
        j.set("axis", f9(Rt @ floats(j.get("axis"), "0 0 1")))
    ine = b.find("inertial")
    ine.set("pos", f9(Rt @ floats(ine.get("pos"), "0 0 0")))
    a = floats(ine.get("fullinertia"), "0 0 0 0 0 0")
    I = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    I = Rt @ I @ R_FIX
    ine.set("fullinertia", f9([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))


def pair_xml(screw: str) -> ET.ElementTree:
    """The kit's installed screw pair re-rooted at the nut (module docstring)."""
    src = ET.parse(BLOCK / f"toy_assembly_block.installed-screw-{screw}.xml").getroot()
    nut_src = ET.parse(KIT / "nut/nut.xml").getroot()
    root = ET.Element("mujoco", {"model": f"contactbench_toy_assembly_block_c01-nut-screw-{screw}"})
    root.append(src.find("compiler"))
    sb = src.find("worldbody").find("body")
    screw_b = sb.find("body")
    nut_geoms = [g for g in sb.findall("geom") if g.get("name", "").startswith("nut_")]
    used = {g.get("mesh") for g in nut_geoms} | {g.get("mesh") for g in screw_b.iter("geom")}
    asset = ET.SubElement(root, "asset")
    for m in src.find("asset").findall("mesh"):
        if m.get("name") in used:
            asset.append(m)
    wb = ET.SubElement(root, "worldbody")
    nut = ET.SubElement(wb, "body", {"name": "nut"})
    nut.append(nut_src.find("worldbody").find("body").find("inertial"))
    for g in nut_geoms:
        g.set("pos", NUT_GEOM_POS)
        nut.append(g)
    p = np.array([float(x) for x in screw_b.get("pos").split()]) - np.array(NUT_IN_BLOCK)
    screw_b.set("pos", f9(p))
    turn_screw_frame(screw_b)
    nut.append(screw_b)
    root.append(src.find("equality"))
    ET.indent(root)
    return ET.ElementTree(root)


def build(do_check: bool) -> None:
    new = {h: cut_half(h) for h in HALVES}
    if do_check:
        check(new)
    mp = mass_properties()
    for half, pieces in new.items():
        off, skin = split_skin(pieces, half)
        slab = slabs(skin, half)
        d = BLOCK / "meshes/collision" / f"c01_{half}"
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.obj"):
            f.unlink()
        for k, V in enumerate(off + skin):
            write_obj(d / f"{k:03d}.obj", V * 1e-3)
        for j, V in enumerate(slab):
            write_obj(d / f"slab{j}.obj", V * 1e-3)
        for free in ((True, False) if half == "bottom" else (True,)):
            tag = f"c01-{half}" + ("" if free else "-fixed")
            half_xml(half, len(off), len(skin), len(slab), mp[half], free).write(BLOCK / f"toy_assembly_block.{tag}.xml")
        m = mp[half]
        print(f"{half}: {len(pieces)} pieces, {len(off)} off the skin and {len(skin)} on it, {len(slab)} slabs; "
              f"volume {m['volume_mm3']:.1f} mm^3, mass {m['mass'] * 1e3:.3f} g ({m['rho']:.1f} kg/m^3), "
              f"com {np.round(m['pos'] * 1e3, 4).tolist()} mm")
    for s in SCREWS:
        pair_xml(s).write(BLOCK / f"toy_assembly_block.c01-nut-screw-{s}.xml")
        print(f"pair {s}: written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="print the free radius round the holes and pockets")
    build(ap.parse_args().check)
