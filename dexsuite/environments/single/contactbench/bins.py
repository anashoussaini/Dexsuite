"""ContactBench bin tasks: the kit's utensils and fasteners, picked from and put into its storage bins.

``cb_retrieve_single_utensil_from_bin``   website task 02 (paper 2)
``cb_retrieve_single_fastener_from_bin``  website task 03 (paper 3)
``cb_collect_utensils``                   website task 07 (paper 7)
``cb_collect_fasteners``                  website task 08 (paper 8)
``cb_place_utensil_into_bin``             website task 10 (paper 10)
``cb_sort_utensils``                      website task C04 (paper C2.4, long-horizon)
``cb_sort_fasteners``                     website task C05 (paper C2.5, long-horizon)

Each class docstring gives the task, its name tokens and the choices behind them.

Objects.  The kit's free parts (``chopstick`` ``fork`` ``knife`` ``spoon``, ``screw`` ``bolt`` ``nut``) collide as
the kit's convex pieces of their meshes, with the kit's print-estimate masses (0.95 g for the nut to 8.2 g for the
spoon).  The bins (``utensil_bin_horizontal``, 220 x 57 x 41.5 mm; ``utensil_bin_vertical``, 45 x 65 x 92 mm;
``fastener_bin``, 56.5 x 40.7 x 46 mm) are fixtures on the table, as ContactBench's are (fixed with Velcro in the
paper).  Their inner footprints are measured on the kit's CAD when the scene is built (``bin_geom``).

Start states.  Every start is made by physics before the episode, as ContactBench's simulation fills its utensil bin
(``appendix_tasks/retrieve_utensil_from_bin.py``): the parts go in one at a time, in a random order and at random
places drawn from ``self._rng``, each released clear of everything already there, and the scene runs until nothing
moves.  No part is placed for a grasp.  The arm is held at its home pose meanwhile.  Bins in vertical ("standing")
fills get ContactBench's drop plan (head up, leaning away from the robot); flat fills lower each part lying along the
bin; fastener fills drop each part in a uniformly random orientation; scattered starts lay each part at rest on the
table where its footprint clears the others'.  The parts settle slowly: while a bin is filled or a pile made, no
point of a part moves faster than FILL_SPEED, and the next part goes in once the last has landed.  Dropped freely,
parts wedged into each other, and Genesis's no-slip pass (the base's ``NOSLIP_ITERATIONS``, kept for the grasps)
keeps wedged parts where they are: in the fastener bin (nine fasteners, 0.15 N of them) the contacts between the
parts and the bin carried 2.1 and 1.4 N at rest (seeds 0 and 1), and a part pulled up dragged its neighbours 1.6 and
1.1 mm; after the slow settle 2.4 and 0.4 N, and 0.9 and 0.2 mm.  A slow settle still wedges some parts (in the mixed
bin, seed 0, a knife slid between a fork's tines and the two pressed on each other with 78 N; pulled up at 5 cm/s
the knife moved 1.3 mm and took the fork along), so once a fill has settled, every part in a contact carrying more
than the weight of all the parts in the fill is taken out and put in again, and the fill settles again (up to
WEDGE_ROUNDS times; ``fill_report`` lists them).  A class that hands its start over at rest (``START_REST``) makes
none when the scene is built, nor, with ``defer_auto_reset`` set, in the step that ends an episode: the parts wait
parked off the table until a reset makes the start, and a step with none made since makes it first.

Success.  ContactBench's simulation decides "in the bin" by a part's lowest point: inside the bin's inner footprint at
that height (with its draft, +1 mm) and at most 10 mm above the rim; "on the table" by the lowest point less than
2 mm above the table, the part slower than 5 mm/s and no point over the bin's outer footprint grown by 2 mm.  The
paper's "the robot movement stops" is every arm joint slower than ``STILL_RAD_S`` and "the robot should not remain in
contact with the task objects" is no contact force above ``CONTACT_N`` between the robot and any part or bin.

Physics.  A bin of fasteners has a few hundred convex pieces in contact, so these scenes allow ``MAX_COLLISION_PAIRS``
collision pairs (Genesis's default of 150 overflows with twelve nuts in the fastener bin).  The bins' floors reach
``FLOOR_DEPTH`` into the table (``DeepFloorBin``), so that a part landing on one is pushed back up out of it, not on
through it into the table.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import (
    _CACHE, TABLE_Z, Axis, ContactBenchEnv, Part, parse_variant, register_cb_task)
from dexsuite.utils import contactbench as cb

MM = 1e-3
DEG = math.pi / 180.0

UTENSILS = ("chopstick", "fork", "knife", "spoon")
# the kit's fasteners by the kit's own variant tokens (docs/contactbench.md): screws l6p5 l7p5, bolts l7 l8 l9 llong
FASTENERS = {"l6p5": ("screw", "l6p5"), "l7p5": ("screw", "l7p5"), "l7": ("bolt", "l7"), "l8": ("bolt", "l8"),
             "l9": ("bolt", "l9"), "llong": ("bolt", "llong"), "nut": ("nut", "")}
FASTENER_LABELS = {"l6p5": "Screw, 6.5 revolutions", "l7p5": "Screw, 7.5 revolutions", "l7": "Bolt, 7 revolutions",
                   "l8": "Bolt, 8 revolutions", "l9": "Bolt, 9 revolutions", "llong": "Bolt, long", "nut": "Nut"}

# ContactBench's criterion state (appendix_tasks/retrieve_utensil_from_bin.py: IN_BIN_ABOVE_RIM, ON_TABLE_MAX, AT_REST)
IN_BIN_ABOVE_RIM = 0.010     # m, a part's lowest point at most this above the rim is in the bin
FOOTPRINT_TOL = 0.001        # m, added to the inner half-widths
ON_TABLE_MAX = 0.002         # m, lowest point above the table
AT_REST = 0.005              # m/s
FOOTPRINT_GROW = 0.002       # m, the bin's outer footprint grown by this must be clear of a part on the table
STILL_RAD_S = 0.05           # rad/s, every arm joint slower than this: the robot has stopped
CONTACT_N = 0.05             # N, a robot-part contact force above this: the robot is still in contact
# the fill (ContactBench's schedule: drops 0.24 s apart for chopsticks, 0.45 s for mixed utensils, 0.30 s lowered
# flat; 0.9 s settle; up to 3 re-drops; still = no part faster than 1 mm/s, no axis turning 0.5 deg/s)
SETTLE_S = 0.9
REDROPS = 3
STILL_WATCH_S = 0.5
STILL_SPEED = 0.001
STILL_TURN = 0.5 * DEG
VERTS_PER_PART = 1200        # collision vertices kept per part for footprints (ContactBench subsamples to ~1200)
SURFACE_SPACING = 0.0015     # m, spacing of the surface points of a part's clearance test
DROP_CLEARANCE = 0.0015      # m, a part dropped into a bin keeps this from everything already in (ContactBench: 1 mm)
# the fill's slow settle (module docstring): while a bin is filled or a pile made no point of a part moves faster than
# FILL_SPEED; a part just put in has landed once no point of it is faster than LANDED_SPEED (waited for at most
# LAND_MAX_S, and at least ContactBench's interval)
FILL_SPEED = 0.10            # m/s
# the damping ratio of the parts' contacts while the robot does not touch them (a contact takes the mean of its two
# geoms' solref: FILL_DAMPRATIO between such parts, (FILL_DAMPRATIO + 1) / 2 on a bin or the table).  CONDITIONING
# (tables in docs/contactbench_tasks/bins.md): at the ratio the parts are built with (1) the fills crept and slipped
# with nothing touching them, for seconds after the start was handed over at rest.  With the arm held at home for 12 s
# after reset, the largest motion of any point of a part in each 0.5 s window, summed over the 12 s and at most over the
# last 2 s, as built and at FILL_DAMPRATIO: 03 l8-n9 seed 1, 18.4 and 1.76 mm against 0.42 and 0.011 mm; 02
# vertical-knife-n12 seed 0, 22.2 and 0.54 mm against 2.4 and 0.14 mm; horizontal-chopstick-n14 seed 0, 16.2 and 0.46 mm
# against 3.7 and 0.16 mm.  Higher ratios did no better (at 10, horizontal-chopstick-n12 seed 1 moved 22.4 mm in all),
# nor did joint damping on the parts as built (12-20 mm in all on the chopstick scenes), nor ratio 3 for the settle
# alone (the piles moved as the contacts stiffened: 36.8 mm in all on horizontal-chopstick-n12 seed 1, 8.8 mm as built)
FILL_DAMPRATIO = 3.0
# a part the robot (arm or gripper) touches has its contact parameters as built, so the robot meets the parts as they
# are built: at FILL_DAMPRATIO a pinch's light squeeze pressed a knife with 1.50 and 1.30 N, as built with 2.85 N on
# each pad, as with every part as built (07 knife-n3 seed 0).  It keeps them until the robot has not touched it for
# TOUCH_HOLD_S, so a contact that comes and goes does not switch it back and forth.  Over the 0.1 s after the first
# touch the part moved 0.47 mm, 0.52 mm with every part as built (07; 08 l6p5-n4 seed 0: 0.05 and 0.07 mm)
TOUCH_HOLD_S = 0.2           # s
# the start is handed over at rest: once the start is made, the arm still held at home, the scene runs in
# STILL_WATCH_S windows until no point of any part moved more than START_STILL in START_STILL_WINDOWS windows in a
# row (one quiet window is not enough: in the fastener bin parts slip in bursts, 0.03 mm in one window and 2-4 mm in
# the next two), at most START_SETTLE_MAX_S.  In the scenes above this took 1-2 s and left 0.02-0.43 mm of motion
# in the last window; at ratio 1 without it the first 0.5 s of the episode moved a part by up to 14.5 mm (03)
START_STILL = 0.0005         # m per STILL_WATCH_S
START_STILL_WINDOWS = 2
START_SETTLE_MAX_S = 10.0    # s
# the stricter start (``START_REST``, a class opts in).  The rule above hands over starts that still move: in a 4 s hold
# with the arm at home right after it, a part moved more than 0.5 mm in 24 of 28 02 starts (seeds 100-102 of each
# variant), 21 of 45 03 starts (100-104), 8 of 13 C04 starts (0-2, 100-109) and all five task-10 fork-vertical starts
# (0.8-5.7 mm), and in C05 seed 102 a nut slid 10.3 mm.  So the start runs on until each of the last REST_WINDOWS
# windows (4 s) moved no point of any part more than REST_WINDOW and the windows sum to less than REST_SUM: a part that
# slides inside those 4 s starts the wait again.  The parts never come fully to rest in Genesis 0.4.3 (a 20 s hold after
# the start still moved 0.01-0.38 mm per window at 16-20 s; docs/contactbench_tasks/bins.md), so the sum leaves room for
# that creep.  A start that does not pass within REST_MAX_S is drawn again, up to REST_TRIES starts; if none passes, the
# one closest to passing is drawn once more and handed over, flagged (``_start_at_rest``).  02, 03, 10, C04 and C05 opt
# in; 07 and 08 keep the rule above
REST_WINDOW = 0.0005         # m, the largest motion of any point of any part in each window
REST_SUM = 0.002             # m, those largest motions summed over the last REST_WINDOWS windows
REST_WINDOWS = 8             # STILL_WATCH_S windows (4 s)
REST_MAX_S = 15.0            # s per start drawn
REST_TRIES = 5               # starts drawn before the fallback
# a part is wedged when a contact of it carries more than the weight of all the parts in the fill; it is taken out
# and put in again (up to WEDGE_ROUNDS times)
WEDGE_G = 9.81               # m/s^2 (weights)
WEDGE_ROUNDS = 3
LANDED_SPEED = 0.01          # m/s
LAND_MAX_S = 1.5             # s
BIN_SURFACE_SPACING = 0.002  # m, spacing of the points of a bin's surface (the experts' clearance tests)
PARK_XY = (3.0, 3.0)         # parts not yet in the scene wait here, on the floor far from the table


# ── the bins, measured on the kit's CAD ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class BinGeom:
    """A kit bin's inner and outer footprint in its CAD frame (base at z = 0, centred in x and y), measured as
    ContactBench measures it: the rim is the mesh top, the floor the downward ray hit at the centre, the inner
    half-widths ray hits at 3 mm above the base and 1 mm below the rim, linear in height between them (the draft)."""

    asset: str
    origin_z: float              # the body frame's z in the CAD frame (the body origin is the mesh's bbox centre)
    rim: float
    floor: float
    inner_floor: tuple[float, float]
    inner_rim: tuple[float, float]
    outer: tuple[float, float]

    def half_width(self, ax: int, z):
        u = np.clip((np.asarray(z, float) - 0.003) / (self.rim - 0.004), 0.0, 1.0)
        return self.inner_floor[ax] + u * (self.inner_rim[ax] - self.inner_floor[ax])


@functools.lru_cache(maxsize=None)
def bin_geom(asset: str) -> BinGeom:
    import trimesh

    v = cb.variant(asset)
    tm = trimesh.load(cb.ROOT / asset / "meshes" / "visual" / f"{asset}.stl", force="mesh")
    rim = float(tm.bounds[1][2])
    hits, _, _ = tm.ray.intersects_location([[0.0, 0.0, rim + 0.05]], [[0.0, 0.0, -1.0]])
    floor = float(hits[:, 2].max())

    def inner(ax, z):
        d = np.zeros(3)
        d[ax] = 1.0
        loc, _, _ = tm.ray.intersects_location([[0.0, 0.0, z]], [d])
        return float(loc[:, ax].min())

    body = next(iter(v.entry["bodies"].values()))
    return BinGeom(asset, float(body["origin_cad"][2]), rim, floor,
                   (inner(0, 0.003), inner(1, 0.003)), (inner(0, rim - 0.001), inner(1, rim - 0.001)),
                   tuple(float(x) for x in 0.5 * np.asarray(tm.extents[:2])))


# ── the bins' floors, deep into the table ────────────────────────────────────────────────────────────────────────
FLOOR_DEPTH = 0.010          # m below a bin's base: the bottom of its deep floor pieces, inside the table
FLOOR_LEVEL = 0.005          # m: a collision piece whose top is at most this above the bin's base is floor-level
_ON_TABLE = 1e-6             # m: a vertex this close to the base is on the table
_SLIVER = 1e-6               # m: a cut of a piece less than this thick is no piece


def _obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, 0-based triangles) of an OBJ file."""
    V, F = [], []
    for ln in path.read_text().splitlines():
        if ln.startswith("v "):
            V.append([float(t) for t in ln.split()[1:4]])
        elif ln.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in ln.split()[1:4]])
    return np.array(V), np.array(F, int)


def _write_hull_obj(path: Path, V: np.ndarray) -> None:
    """The convex hull of V as an OBJ file (outward triangles), written atomically."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(V)
    c = V[h.vertices].mean(0)
    faces = []
    for f in h.simplices:
        a, b, d = V[f]
        faces.append(f if np.dot(np.cross(b - a, d - a), a - c) >= 0 else f[[0, 2, 1]])
    used = np.unique(np.array(faces))
    remap = {int(k): i + 1 for i, k in enumerate(used)}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("".join(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in V[used])
                   + "".join(f"f {remap[int(a)]} {remap[int(b)]} {remap[int(d)]}\n" for a, b, d in faces))
    os.replace(tmp, path)


def _cut(V: np.ndarray, planes: np.ndarray) -> np.ndarray | None:
    """The corners of the convex hull of V cut by the half-spaces ``planes`` (rows (a, d), unit a: a.x + d <= 0), or
    None if what is left is less than _SLIVER thick."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    hs = np.vstack([ConvexHull(V).equations, planes])
    lp = linprog([0.0, 0.0, 0.0, -1.0], A_ub=np.hstack([hs[:, :3], np.ones((len(hs), 1))]), b_ub=-hs[:, 3],
                 bounds=[(None, None)] * 3 + [(0.0, None)])
    if not lp.success or lp.x[3] < 0.5 * _SLIVER:
        return None
    return HalfspaceIntersection(hs, lp.x[:3]).intersections


@functools.lru_cache(maxsize=None)
def deep_floor(asset: str) -> tuple[str, tuple[str, ...], tuple[str, ...], float]:
    """The kit bin ``asset``'s file with its floor deep into the table, written to the families' file cache: (that
    file, the names of the kit's geoms given deep meshes, the names of the geoms added, the base's height in the
    body frame).  ``DeepFloorBin``.

    Each floor-level collision piece K that stands on the table (its lowest vertices at the base, around a footprint
    F) is cut by the vertical prism over F: K inside the prism, swept straight down to FLOOR_DEPTH below the base,
    takes K's place, and each part of K outside one side of the prism (a rounded or chamfered foot, a drafted side)
    is a piece of its own, added after the file's geoms.  K inside the prism is convex with F as its bottom face and
    no cross-section wider than F, so the sweep adds nothing above the base; with the cuts beside it, the pieces fill
    K above the base, no more and no less.  The other pieces' meshes, the visual and the inertial are the file's."""
    import xml.etree.ElementTree as ET

    from scipy.spatial import ConvexHull, QhullError

    v = cb.variant(asset)
    src = Path(v.file()).resolve()
    root = ET.parse(src).getroot()
    comp = root.find("compiler")
    meshdir = (src.parent / comp.get("meshdir", "")).resolve()
    comp.set("meshdir", str(meshdir))
    assets = root.find("asset")
    meshes = {m.get("name"): m for m in assets.findall("mesh")}
    body = root.find("worldbody").find("body")
    pieces = []
    for g in body.findall("geom"):
        if g.get("contype") == "0" and g.get("conaffinity") == "0":
            continue                                               # visual
        m = meshes.get(g.get("mesh"))
        if g.get("type") != "mesh" or m is None or any(g.get(k) for k in ("quat", "euler", "axisangle")) \
                or m.get("scale") is not None:
            raise ValueError(f"{src}: collision geom {g.get('name')} is not an unrotated, unscaled mesh")
        t = np.array([float(x) for x in (g.get("pos") or "0 0 0").split()])
        pieces.append((g, m, t, _obj_mesh(meshdir / m.get("file"))[0] + t))
    if len({id(m) for _, m, _, _ in pieces}) != len(pieces):
        raise ValueError(f"{src}: a mesh is shared by two collision geoms")
    base = min(float(V[:, 2].min()) for *_, V in pieces)
    out_dir = _CACHE / src.parent.name / "deep_floor"
    out_dir.mkdir(parents=True, exist_ok=True)
    swept, added = [], []
    for g, m, t, V in pieces:
        if float(V[:, 2].max()) - base > FLOOR_LEVEL or float(V[:, 2].min()) > base + _ON_TABLE:
            continue                                               # not floor-level, or not on the table
        try:
            foot = ConvexHull(V[V[:, 2] <= base + _ON_TABLE][:, :2])
        except QhullError:
            continue                                               # on the table along an edge at most
        sides = np.insert(foot.equations, 2, 0.0, axis=1)         # the prism's sides: a.x + d <= 0 inside
        inner = _cut(V, sides)
        if inner is None:
            continue
        bottom = np.insert(foot.points[foot.vertices], 2, base - FLOOR_DEPTH, axis=1)
        obj = out_dir / f"{g.get('name')}.obj"
        _write_hull_obj(obj, np.vstack([inner, bottom]) - t)
        m.set("file", str(obj))
        swept.append(g.get("name"))
        for k, side in enumerate(sides):
            if float((V @ side[:3] + side[3]).max()) <= _SLIVER:
                continue                                           # K does not reach out of this side
            rest = _cut(V, -side[None])
            if rest is None:
                continue
            name = f"{g.get('name')}_side{k}"
            obj = out_dir / f"{name}.obj"
            _write_hull_obj(obj, rest - t)
            ET.SubElement(assets, "mesh", {**m.attrib, "name": name, "file": str(obj)})
            added.append((name, ET.Element("geom", {**g.attrib, "name": name, "mesh": name})))
    last = list(body).index(body.findall("geom")[-1])
    for i, (_, el) in enumerate(added):
        body.insert(last + 1 + i, el)
    out = _CACHE / src.parent.name / f"{src.stem}.deep-floor.xml"
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp)
    os.replace(tmp, out)
    return str(out), tuple(swept), tuple(n for n, _ in added), base


class DeepFloorBin(cb.Variant):
    """A kit bin as a fixture on the table, its floor deep into the table: each floor-level collision piece that
    stands on the table (its top at most FLOOR_LEVEL above the base) reaches FLOOR_DEPTH below the base
    (``deep_floor``).

    The kit's floor pieces are 1.0-2.5 mm thick.  Genesis pushes two convex pieces apart along the shorter way out,
    so a part whose piece crosses more than about half of a floor piece in one physics step (a nut let go over the
    rim lands at 1 m/s, 2 mm per 2 ms step) is pushed on down through it into the table, and the pinch between the
    floor and the table throws the part out of the bin or leaves it stuck in the floor.  With the floor FLOOR_DEPTH
    deep the way back up stays the shorter one.  Above the table the bin is the kit's: its pieces there fill the
    kit's pieces exactly, a piece's rounded foot and drafted sides cut off into pieces of their own.  The bin and the
    table are both fixed, and Genesis drafts no collision pair between two fixed links, so the pieces in the table
    cost nothing.  The bin's surface points (``Bin.surf``) are drawn on the kit's pieces: a deep piece's on its
    kit mesh (the kit OBJ's triangles), none on the side pieces cut off it (``BinTask._kit_floor``)."""

    @staticmethod
    def of(asset: str) -> DeepFloorBin:
        v = cb.variant(asset)
        return DeepFloorBin(v.asset, v.name, v.kind, v.entry)

    def file(self, role: str | None = None):
        return Path(deep_floor(self.asset)[0])


# ── rotations ────────────────────────────────────────────────────────────────────────────────────────────────────
def rot(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def mat_quat(R) -> np.ndarray:
    """wxyz quaternion of a rotation matrix."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def flat_rotation(kind: str, flip: bool) -> np.ndarray:
    """Body -> world rotation of a utensil lying flat along x (ContactBench's ``flat_rotation``: the knife on its
    flat side, the others CAD z up; ``flip``: head towards -x)."""
    R = rot((1, 0, 0), -math.pi / 2) if kind == "knife" else np.eye(3)
    return (rot((0, 0, 1), math.pi) @ R) if flip else R


def standing_rotation(lean_dir, tilt: float, spin: float) -> np.ndarray:
    """A utensil standing head up (its CAD +x up), turned ``spin`` about its axis, then tilted ``tilt`` towards the
    horizontal direction ``lean_dir`` (ContactBench's ``standing_rotation``)."""
    R_up = rot((0, 1, 0), -math.pi / 2)
    d = unit([lean_dir[0], lean_dir[1], 0.0])
    return rot(np.cross([0.0, 0.0, 1.0], d), tilt) @ rot((0, 0, 1), spin) @ R_up


def random_rotation(rng) -> np.ndarray:
    """A uniformly random rotation (a unit quaternion with normal components)."""
    q = rng.normal(size=4)
    return quat_mat(q / np.linalg.norm(q))


def lying_rotation(kind: str, rng) -> np.ndarray:
    """A resting orientation on a flat surface, before the yaw: utensils flat (either way up), the nut on a face,
    screws and bolts on their side, turned about their axis at random."""
    if kind in UTENSILS:
        return flat_rotation(kind, bool(rng.integers(2))) if kind != "knife" else (
            rot((1, 0, 0), math.pi * rng.integers(2)) @ flat_rotation(kind, False))
    if kind == "nut":
        return rot((1, 0, 0), math.pi * rng.integers(2))
    return rot((1, 0, 0), rng.uniform(-math.pi, math.pi))


# ── parts and bins in a scene ────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Item:
    """A free part of the task: its kit object, kind (utensil type or fastener kind) and token (the fastener's kit
    token; the utensil type)."""

    part: Part
    kind: str
    token: str
    label: str
    local: np.ndarray = field(default=None, repr=False)      # (n, 3) collision vertices (subsampled), body frame
    full: np.ndarray = field(default=None, repr=False)       # (m, 3) every collision vertex, body frame
    surf: np.ndarray = field(default=None, repr=False)       # (k, 3) points on the collision surface, body frame
    lo: np.ndarray = field(default=None, repr=False)         # body-frame AABB of the collision geometry
    hi: np.ndarray = field(default=None, repr=False)
    geoms: tuple[int, int] = (0, 0)                          # global geom index range
    link: int = -1                                           # global link index of its body

    @property
    def entity(self):
        return self.part.entity


@dataclass
class Bin:
    """A kit bin in the scene and its CAD measurements."""

    part: Part
    geom: BinGeom
    label: str
    geoms: tuple[int, int] = (0, 0)
    # (k, 3) points on the collision surface, body frame; a deep-floor bin's on the kit's pieces, its deep pieces'
    # drawn on their kit meshes (the kit OBJ's triangles), none on the side pieces (DeepFloorBin, _kit_floor)
    surf: np.ndarray = field(default=None, repr=False)

    @property
    def entity(self):
        return self.part.entity


def _np(t) -> np.ndarray:
    return np.asarray(t.detach().cpu() if torch.is_tensor(t) else t, dtype=float)


def np1_int(t) -> np.ndarray:
    a = t.to_numpy() if hasattr(t, "to_numpy") else np.asarray(t)
    return np.asarray(a).reshape(-1).astype(int)


def _largest_motion(before: list, after: list) -> float:
    """The largest motion (m) of any point of any part between two lists of the parts' points."""
    return max(float(np.linalg.norm(b - a, axis=1).max()) for a, b in zip(before, after, strict=True))


def _surface_samples(ent, local_verts: np.ndarray, spacing: float) -> np.ndarray:
    """Points on an entity's collision hulls (body frame), about ``spacing`` apart: the hulls' triangles sampled in
    proportion to their area, plus every hull vertex.  A clearance test on hull vertices alone misses a large flat
    face (a knife's blade, a chopstick's length) crossing another part."""
    pieces = []
    for g in ent.geoms:
        k0 = g.vert_start - ent.vert_start
        pieces.append((local_verts[k0:k0 + g.n_verts], np.asarray(g.init_faces)))
    return _hull_samples(local_verts, pieces, spacing)


def _hull_samples(verts: np.ndarray, pieces: list, spacing: float) -> np.ndarray:
    """``_surface_samples`` of hulls given as [(vertices, triangles)] (``verts``: all their vertices)."""
    rng = np.random.default_rng(0)
    pts = [verts]
    for V, F in pieces:
        if len(F) == 0:
            continue
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
        n = rng.poisson(area / spacing ** 2)
        if n.sum() == 0:
            continue
        tri = np.repeat(np.arange(len(F)), n)
        u, v = rng.uniform(size=(2, len(tri)))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        pts.append(A[tri] + u[:, None] * (B[tri] - A[tri]) + v[:, None] * (C[tri] - A[tri]))
    return np.vstack(pts)


# ── the family's base ────────────────────────────────────────────────────────────────────────────────────────────
class BinTask(ContactBenchEnv):
    """Parts in and out of the kit's bins: the scene, the fills, the in-bin and on-table tests, robot release."""

    START_REST = False           # opt-in: the start is handed over to the stricter rule (``_start_at_rest``)
    # opt-in, for a runner that stops when an episode ends (``Episode.run``): the reset that BaseEnv.step makes when
    # an episode ends makes no start (a START_REST class), the next step or reset does; the obs that step returns
    # are then the parked scene's (its info is computed before the reset)
    defer_auto_reset = False
    HORIZON = 1200               # control steps (60 s at 20 Hz: the paper's rollout limit)
    # ContactBench's utensil row (retrieve_utensil_from_bin): finger drive ke 8000 N/m, 15 N per pad
    GRIP_KP, GRIP_FORCE = 8000.0, 15.0
    MAX_COLLISION_PAIRS = 2000   # per env (see the module docstring)
    SKILLS = ()

    def __init__(self, *, robot, cameras, sim, render_mode=None, variant: str = "", seed=None, **scene_kw):
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(
            enable_joint_limit=True, use_gjk_collision=True, constraint_timeconst=2.0 * self.SIM_DT,
            max_collision_pairs=self.MAX_COLLISION_PAIRS, noslip_iterations=int(self.NOSLIP_ITERATIONS)))
        self.items: list[Item] = []
        self.bins: list[Bin] = []
        self.fill_report: dict | None = None   # the start's report (``_reset_task``); None before the build's reset
        self._in_step = False                  # in BaseEnv.step: a reset there is its auto-reset (``step``)
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, variant=variant, seed=seed,
                         **scene_kw)

    # ── the scene ──
    def _scene_spec(self) -> tuple[list[str], list[tuple[str, str]]]:
        """(bin assets, [(kind, token)] of the free parts in their fill order)."""
        raise NotImplementedError

    def _build_scene(self) -> None:
        bins, parts = self._scene_spec()
        for k, asset in enumerate(bins):
            p = self.add_part(DeepFloorBin.of(asset), pos=(0.5, 0.3 * k, 0.0))
            self.bins.append(Bin(p, bin_geom(asset), f"{asset}_{k}"))
        seen: dict[str, int] = {}
        for k, (kind, token) in enumerate(parts):
            asset, var = FASTENERS[token] if kind in ("screw", "bolt", "nut") else (kind, "")
            p = self.add_part(cb.variant(asset, var), pos=self._park_pos(k), fixed=False)
            label = f"{token}_{seen.get(token, 0)}"
            seen[token] = seen.get(token, 0) + 1
            self.items.append(Item(p, kind, token, label))

    @staticmethod
    def _kit_floor(b: Bin, local_verts: np.ndarray) -> tuple[float, np.ndarray]:
        """A deep-floor bin's base (its z_lo: the kit's lowest point) and its surface points drawn on the kit's
        pieces (``deep_floor``'s deep geoms on their kit meshes, the geoms it added left out)."""
        import xml.etree.ElementTree as ET

        _, deep, added, base = deep_floor(b.part.v.asset)
        src = Path(cb.variant(b.part.v.asset).file()).resolve()
        root = ET.parse(src).getroot()
        meshdir = (src.parent / root.find("compiler").get("meshdir", "")).resolve()
        meshes = {m.get("name"): m for m in root.find("asset").findall("mesh")}
        geoms = {g.get("name"): g for g in root.find("worldbody").find("body").findall("geom")}
        ent = b.entity
        verts, pieces = [], []
        for g in ent.geoms:
            name = g.metadata.get("name")
            if name in added:
                continue
            k0 = g.vert_start - ent.vert_start
            V, F = local_verts[k0:k0 + g.n_verts], np.asarray(g.init_faces)
            if name in deep:
                x = geoms[name]
                V, F = _obj_mesh(meshdir / meshes[x.get("mesh")].get("file"))
                V = V + np.array([float(t) for t in (x.get("pos") or "0 0 0").split()])
            verts.append(V)
            pieces.append((V, F))
        return base, _hull_samples(np.vstack(verts), pieces, BIN_SURFACE_SPACING)

    def _park_pos(self, k: int) -> tuple[float, float, float]:
        return (PARK_XY[0] + 0.3 * k, PARK_XY[1], TABLE_Z - 0.80)

    def _after_build(self) -> None:
        super()._after_build()
        for it in self.items:
            it.sol_built = [g.sol_params.cpu().numpy().copy().reshape(-1) for g in it.entity.geoms]
            it.sol_fill = [np.concatenate([sp[:1], [FILL_DAMPRATIO], sp[2:]]) for sp in it.sol_built]
            for g, sp in zip(it.entity.geoms, it.sol_fill, strict=True):
                g.set_sol_params(sp)
        for it in self.items:
            ent = it.entity
            v = _np(ent.get_verts()).reshape(-1, 3)
            p = _np(ent.get_pos()).reshape(-1, 3)[0]
            R = quat_mat(_np(ent.get_quat()).reshape(-1, 4)[0])
            loc = (v - p) @ R
            it.full = loc
            it.local = loc[::max(1, len(loc) // VERTS_PER_PART)].copy()
            it.lo, it.hi = loc.min(0), loc.max(0)
            it.surf = _surface_samples(ent, loc, SURFACE_SPACING)
            it.geoms = (ent.geom_start, ent.geom_end)
            it.link = ent.base_link.idx
        for b in self.bins:
            b.geoms = (b.entity.geom_start, b.entity.geom_end)
            ent = b.entity
            v = _np(ent.get_verts()).reshape(-1, 3)
            p = _np(ent.get_pos()).reshape(-1, 3)[0]
            R = quat_mat(_np(ent.get_quat()).reshape(-1, 4)[0])
            if isinstance(b.part.v, DeepFloorBin):
                b.part.z_lo, b.surf = self._kit_floor(b, (v - p) @ R)
            else:
                b.surf = _surface_samples(ent, (v - p) @ R, BIN_SURFACE_SPACING)
        hand = getattr(self.robot, "hand_ent", None)
        self._robot_ents = [e for e in {id(e): e for e in (self.robot.arm_ent, hand) if e is not None}.values()]
        self._robot_geoms = [(e.geom_start, e.geom_end) for e in self._robot_ents]
        self._pad_links = [hand.get_link(n).idx for n in self.robot.gripper.tactile_links] if hand is not None else []
        self._item_links = [it.link for it in self.items]
        n_geoms = int(self.scene.rigid_solver.n_geoms)
        self._geom_item = np.full(n_geoms, -1)
        for k, it in enumerate(self.items):
            self._geom_item[it.geoms[0]:it.geoms[1]] = k
        self._geom_robot = np.zeros(n_geoms, bool)
        for g0, g1 in self._robot_geoms:
            self._geom_robot[g0:g1] = True
        self._as_built = np.zeros(len(self.items), bool)      # parts with their contact parameters as built
        self._untouched_s = np.full(len(self.items), np.inf)  # s since the robot last touched each part
        self._phys_dt = float(self.scene.dt)
        self.left_out: list[Item] = []
        self._view_key = None

    # ── poses, vertices and contacts of env 0, read once per physics step ──
    def _view(self) -> dict:
        """Every part's pose and velocity and the contacts of the last physics step (env 0), read in one go and kept
        until the scene steps or a part is moved."""
        key = int(self.scene.t)
        if self._view_key == key:
            return self._view_cache
        solver = self.scene.rigid_solver
        idx = self._item_links
        P = _np(solver.get_links_pos(idx)).reshape(self._B, -1, 3)[0]
        Q = _np(solver.get_links_quat(idx)).reshape(self._B, -1, 4)[0]
        Vel = _np(solver.get_links_vel(idx)).reshape(self._B, -1, 3)[0]
        R = np.stack([quat_mat(q) for q in Q])
        view = {"P": P, "R": R, "vel": Vel, "W": {}}
        c = solver.collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
        if len(c.get("geom_a", [])) and c["geom_a"].numel():
            n = int(np1_int(solver.collider._collider_state.n_contacts)[0])
            ga = _np(c["geom_a"]).reshape(self._B, -1)[0][:n].astype(int)
            gb = _np(c["geom_b"]).reshape(self._B, -1)[0][:n].astype(int)
            la = _np(c["link_a"]).reshape(self._B, -1)[0][:n].astype(int)
            lb = _np(c["link_b"]).reshape(self._B, -1)[0][:n].astype(int)
            f = np.linalg.norm(_np(c["force"]).reshape(self._B, -1, 3)[0][:n], axis=-1)
        else:
            ga = gb = la = lb = np.zeros(0, int)
            f = np.zeros(0)
        view["contacts"] = (ga, gb, la, lb, f)
        self._view_key, self._view_cache = key, view
        return view

    def item_pose(self, it: Item) -> tuple[np.ndarray, np.ndarray]:
        """(position (3,), rotation (3, 3)) of a part's body frame in env 0."""
        v, k = self._view(), self.items.index(it)
        return v["P"][k], v["R"][k]

    def item_verts(self, it: Item, full: bool = False) -> np.ndarray:
        """(n, 3) world collision vertices of a part (subsampled unless ``full``)."""
        v = self._view()
        k = self.items.index(it)
        if full:
            if k not in v["W"]:
                v["W"][k] = it.full @ v["R"][k].T + v["P"][k]
            return v["W"][k]
        return it.local @ v["R"][k].T + v["P"][k]

    def item_surface(self, it: Item) -> np.ndarray:
        p, R = self.item_pose(it)
        return it.surf @ R.T + p

    def bin_pose(self, b: Bin) -> tuple[np.ndarray, np.ndarray]:
        """(the bin's CAD-frame origin, i.e. its base centre, (3,); rotation (3, 3)) in env 0."""
        p = _np(b.entity.get_pos()).reshape(-1, 3)[0]
        R = quat_mat(_np(b.entity.get_quat()).reshape(-1, 4)[0])
        return p - R[:, 2] * b.geom.origin_z, R

    def bin_surface(self, b: Bin) -> np.ndarray:
        """(n, 3) world points on a bin's collision surface, about BIN_SURFACE_SPACING apart."""
        p = _np(b.entity.get_pos()).reshape(-1, 3)[0]
        R = quat_mat(_np(b.entity.get_quat()).reshape(-1, 4)[0])
        return b.surf @ R.T + p

    def to_bin(self, b: Bin, pts) -> np.ndarray:
        o, R = self.bin_pose(b)
        return (np.atleast_2d(pts) - o) @ R

    def from_bin(self, b: Bin, pts) -> np.ndarray:
        o, R = self.bin_pose(b)
        return np.atleast_2d(pts) @ R.T + o

    def lowest(self, it: Item) -> np.ndarray:
        W = self.item_verts(it, full=True)
        return W[np.argmin(W[:, 2])]

    def in_bin(self, it: Item, b: Bin) -> bool:
        """ContactBench's test: the part's lowest point inside the bin's inner footprint at that height (+1 mm) and
        at most IN_BIN_ABOVE_RIM above the rim."""
        p = self.to_bin(b, self.lowest(it))[0]
        g = b.geom
        z = min(p[2], g.rim)
        return bool(abs(p[0]) < g.half_width(0, z) + FOOTPRINT_TOL and abs(p[1]) < g.half_width(1, z) + FOOTPRINT_TOL
                    and p[2] < g.rim + IN_BIN_ABOVE_RIM)

    def over_footprint(self, it: Item, b: Bin) -> bool:
        P = self.to_bin(b, self.item_verts(it, full=True))
        g = b.geom
        return bool(np.any((np.abs(P[:, 0]) < g.outer[0] + FOOTPRINT_GROW)
                           & (np.abs(P[:, 1]) < g.outer[1] + FOOTPRINT_GROW)))

    def speed(self, it: Item) -> float:
        return float(np.linalg.norm(self._view()["vel"][self.items.index(it)]))

    def on_table(self, it: Item) -> bool:
        """The part rests on the table: its lowest point less than ON_TABLE_MAX above it, slower than AT_REST and
        clear of every bin's outer footprint (grown by FOOTPRINT_GROW)."""
        low = float(self.lowest(it)[2]) - TABLE_Z
        return (low < ON_TABLE_MAX and self.speed(it) < AT_REST
                and not any(self.over_footprint(it, b) for b in self.bins))

    def where(self, it: Item) -> int:
        """Index of the bin the part is in, or -1."""
        for k, b in enumerate(self.bins):
            if self.in_bin(it, b):
                return k
        return -1

    # ── the robot ──
    def robot_contact_force(self) -> dict[str, float]:
        """{part or bin label: total contact force between it and the robot (arm and gripper), N} in env 0."""
        ga, gb, _, _, f = self._view()["contacts"]
        robot = np.zeros(len(ga), bool)
        for g0, g1 in self._robot_geoms:
            robot |= (ga >= g0) & (ga < g1)
        other = np.where(robot, gb, ga)
        robot_b = np.zeros(len(gb), bool)
        for g0, g1 in self._robot_geoms:
            robot_b |= (gb >= g0) & (gb < g1)
        touching = robot | robot_b
        out: dict[str, float] = {}
        for obj in [*self.items, *self.bins]:
            g0, g1 = obj.geoms
            m = touching & (other >= g0) & (other < g1)
            if m.any():
                out[obj.label] = float(f[m].sum())
        return out

    def robot_released(self) -> bool:
        return all(v <= CONTACT_N for v in self.robot_contact_force().values())

    def robot_stopped(self) -> bool:
        return float(self.arm_speed().reshape(-1)[0]) < STILL_RAD_S

    def pad_force(self, it: Item) -> list[float]:
        """Contact force between each of the gripper's pads and the part (N)."""
        _, _, la, lb, f = self._view()["contacts"]
        out = []
        for pl in self._pad_links:
            m = ((la == pl) & (lb == it.link)) | ((lb == pl) & (la == it.link))
            out.append(float(f[m].sum()))
        return out

    def held(self, it: Item, min_n: float = 0.3) -> bool:
        """Both of the gripper's pads touch the part (more than ``min_n`` each)."""
        return all(v > min_n for v in self.pad_force(it))

    # ── the start state: fills by physics ──
    def _hold_home(self) -> None:
        """Put the arm and gripper at home; the robot's reset also sets their drives' targets there, which hold them
        while the fill runs."""
        self.robot.reset()

    def _run(self, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds / self.SIM_DT)))):
            self.scene.step()

    def _run_fill(self, seconds: float, until: Item | None = None) -> None:
        """Physics while a bin is filled or a pile made: a slow settle, every part slowed each step so that no point
        of it is faster than FILL_SPEED.  Runs ``seconds`` and, given ``until``, on until that part has landed
        (LANDED_SPEED, at most LAND_MAX_S)."""
        solver = self.scene.sim.rigid_solver
        if getattr(self, "_fill_dofs", None) is None:
            dofs, reach = [], []
            for it in self.items:
                e = it.entity
                dofs += list(range(e.dof_start, e.dof_start + e.n_dofs))
                com = _np(e.base_link.inertial_pos).reshape(-1)
                reach.append(float(np.linalg.norm(it.local, axis=1).max() + np.linalg.norm(com)))
            self._fill_dofs = dofs
            self._fill_reach = torch.tensor(reach, dtype=torch.float32, device=self.device)
        k = self.items.index(until) if until is not None else None
        n_min = max(1, int(round(seconds / self.SIM_DT)))
        n_max = n_min if k is None else max(n_min, int(round(LAND_MAX_S / self.SIM_DT)))
        for n in range(n_max):
            self.scene.step()
            v = solver.get_dofs_velocity(self._fill_dofs).reshape(-1, 6)
            sp = v[:, :3].norm(dim=1) + v[:, 3:].norm(dim=1) * self._fill_reach   # bound on a point's speed
            if bool((sp > FILL_SPEED).any()):
                f = torch.clamp(FILL_SPEED / sp.clamp(min=1e-9), max=1.0)
                solver.set_dofs_velocity((v * f[:, None]).reshape(-1), self._fill_dofs)
            if k is not None and n + 1 >= n_min and float(sp[k]) < LANDED_SPEED:
                break

    def _set_pose(self, it: Item, pos, R) -> None:
        pos = torch.tensor(np.asarray(pos, float).reshape(3), dtype=torch.float32, device=self.device)
        quat = torch.tensor(mat_quat(R), dtype=torch.float32, device=self.device)
        if self.n_envs > 1:
            pos, quat = pos.reshape(1, 3).repeat(self._B, 1), quat.reshape(1, 4).repeat(self._B, 1)
        it.entity.set_pos(pos, zero_velocity=True)
        it.entity.set_quat(quat, zero_velocity=True)
        self._view_key = None

    def _park(self, it: Item) -> None:
        self._set_pose(it, self._park_pos(self.items.index(it)), np.eye(3))

    def _place_world(self, it: Item, R: np.ndarray, low_xy, low_z: float) -> None:
        """Put a part with body rotation R so that the centre of its rotated AABB is over low_xy and its lowest
        point at low_z."""
        V = it.local @ R.T
        lo, hi = V.min(0), V.max(0)
        c = 0.5 * (lo + hi)
        self._set_pose(it, (low_xy[0] - c[0], low_xy[1] - c[1], low_z - lo[2]), R)

    def _motion(self, before: dict, after: dict) -> tuple[float, float]:
        sp, tu = 0.0, 0.0
        for k in before:
            (l0, a0), (l1, a1) = before[k], after[k]
            sp = max(sp, float(np.linalg.norm(l1 - l0)) / STILL_WATCH_S)
            tu = max(tu, float(np.arccos(np.clip(abs(a0 @ a1), -1.0, 1.0))) / STILL_WATCH_S)
        return sp, tu

    def _snapshot(self, items) -> dict:
        """Per part, its body origin and its long axis (ContactBench follows the lowest point instead, which jumps
        from end to end when a long part lying level rocks)."""
        out = {}
        for it in items:
            p, R = self.item_pose(it)
            out[it.label] = (p, R[:, int(np.argmax(it.hi - it.lo))])
        return out

    def _settle_until_still(self, items, rounds: int = 8) -> dict:
        sp = tu = float("inf")
        for _ in range(rounds):
            s0 = self._snapshot(items)
            self._run_fill(STILL_WATCH_S)
            sp, tu = self._motion(s0, self._snapshot(items))
            if sp < STILL_SPEED and tu < STILL_TURN:
                break
        return {"settled": bool(sp < STILL_SPEED and tu < STILL_TURN), "max_speed_mm_s": round(sp * 1e3, 2),
                "max_turn_deg_s": round(tu / DEG, 2)}

    def _settle_start(self) -> dict:
        """Run the scene, the arm held at home, in STILL_WATCH_S windows until no point of any part has moved more
        than START_STILL in START_STILL_WINDOWS windows in a row, at most START_SETTLE_MAX_S: the episode starts on
        parts at rest.  Returns how long it ran (``start_settle_s``), the largest motion of a point in the last window
        (``start_residual_mm``) and whether the parts came to rest (``start_still``)."""
        items = self.active()
        ran, moved, quiet = 0.0, 0.0, 0
        while items and quiet < START_STILL_WINDOWS and ran < START_SETTLE_MAX_S - 1e-9:
            self._view_key = None
            before = [self.item_verts(it).copy() for it in items]
            self._run_fill(STILL_WATCH_S)
            ran += STILL_WATCH_S
            self._view_key = None
            moved = max(float(np.linalg.norm(self.item_verts(it) - b0, axis=1).max())
                        for it, b0 in zip(items, before, strict=True))
            quiet = quiet + 1 if moved < START_STILL else 0
        return {"start_settle_s": round(ran, 2), "start_residual_mm": round(moved * 1e3, 3),
                "start_still": bool(quiet >= START_STILL_WINDOWS or not items)}

    def _fill_bin(self, b: Bin, items: list[Item], style: str) -> dict:
        """Fill a bin by physics, one part at a time (see the module docstring); ``style`` is ``standing`` (the
        vertical bin), ``flat`` (lying along the bin) or ``random`` (fasteners).  Parts that do not land in the bin,
        or that the settle after the fill lets out of it, are put in again (up to REDROPS rounds in all) and, failing
        that, taken out of the scene (``left_out``)."""
        report = {"order": [it.label for it in items], "redropped": []}
        dropped: list[Item] = []
        plan = self._standing_plan(b, items) if style == "standing" else {}
        gap = {"standing": 0.45 if any(it.kind != "chopstick" for it in items) else 0.24, "flat": 0.30,
               "random": 0.20}[style]
        todo = list(items)

        def put_in(it, again):
            others = [o for o in dropped if o is not it]
            if style == "standing":
                self._drop_standing(b, it, plan[it.label], others, retry=again)
            elif style == "flat":
                self._lower_flat(b, it, others)
            else:
                self._drop_random(b, it, others)
            if it not in dropped:
                dropped.append(it)
            self._run_fill(gap, until=it)

        for rnd in range(REDROPS + 1):
            for it in todo:
                put_in(it, rnd > 0)
            self._run_fill(SETTLE_S if rnd == 0 else 0.8)
            todo = [it for it in items if not self.in_bin(it, b)]
            if not todo:
                break
            if rnd < REDROPS:
                report["redropped"] += [it.label for it in todo]
        self._unwedge(items, lambda it: put_in(it, True), report)
        used, unwedged = (rnd if not todo else REDROPS), list(report["unwedged"])
        while used < REDROPS:                      # a part the settle let out of the bin: in again, in the rounds left
            todo = [it for it in items if not self.in_bin(it, b)]
            if not todo:
                break
            used += 1
            report["redropped"] += [it.label for it in todo]
            for it in todo:
                put_in(it, True)
            self._run_fill(0.8)
            self._unwedge(items, lambda it: put_in(it, True), report)
            unwedged += report["unwedged"]
        report["unwedged"] = unwedged
        for it in [it for it in items if not self.in_bin(it, b)]:
            self._park(it)
            self.left_out.append(it)
        report["left_out"] = [it.label for it in self.left_out]
        return report

    def _unwedge(self, items: list[Item], put_in, report: dict) -> None:
        """Let the parts settle, then take out every wedged part and put it in again (``put_in``), until none is
        wedged or WEDGE_ROUNDS have been made.  Adds to ``report`` the parts put in again (``unwedged``), those
        still wedged and how still the parts are (``_settle_until_still``)."""
        report["unwedged"] = []
        for rnd in range(WEDGE_ROUNDS + 1):
            report.update(self._settle_until_still(items))
            wedged = self._wedged(items)
            if not wedged or rnd == WEDGE_ROUNDS:
                break
            report["unwedged"] += [it.label for it in wedged]
            for it in wedged:
                self._park(it)
            self._run_fill(0.3)
            for it in wedged:
                put_in(it)
        report["wedged"] = [it.label for it in wedged]

    def _wedged(self, items: list[Item]) -> list[Item]:
        """The parts wedged in the fill: those in a contact (with a part or a bin) carrying more than all the parts'
        weight together, at most one per touching pair (the higher one, to be put in again)."""
        ga, gb, _, _, f = self._view()["contacts"]
        own = np.full(int(self.scene.rigid_solver.n_geoms), -1)
        for k, it in enumerate(self.items):
            own[it.geoms[0]:it.geoms[1]] = k
        for j, b in enumerate(self.bins):
            own[b.geoms[0]:b.geoms[1]] = len(self.items) + j
        pair: dict = {}
        for a_, b_, ff in zip(own[ga], own[gb], f, strict=True):
            if a_ >= 0 and b_ >= 0 and a_ != b_:
                key = (min(a_, b_), max(a_, b_))
                pair[key] = pair.get(key, 0.0) + float(ff)
        keep = {self.items.index(it) for it in items}
        limit = WEDGE_G * sum(float(it.entity.get_mass()) for it in items)
        out: list[Item] = []
        for (a_, b_), ff in sorted(pair.items(), key=lambda kv: -kv[1]):
            if ff <= limit:
                break
            ks = [k for k in (a_, b_) if k in keep]
            if not ks or any(self.items[k] in out for k in ks):
                continue
            out.append(self.items[max(ks, key=lambda k: float(self.lowest(self.items[k])[2]))])
        return out

    def _top(self, b: Bin, dropped: list[Item]) -> float:
        """Height (bin frame) of the highest point of the parts already in the bin (or the floor)."""
        return max([float(self.to_bin(b, self.item_verts(o))[:, 2].max()) for o in dropped], default=b.geom.floor)

    def _lower_flat(self, b: Bin, it: Item, dropped: list[Item]) -> None:
        """ContactBench's ``lowered``: lying along the bin, flipped at random, turned up to +-4 deg, at a random
        place across and along it, its lowest point 2 mm above the highest point of the parts already in."""
        rng, g = self._rng, b.geom
        top = self._top(b, dropped)
        _, Rb = self.bin_pose(b)
        for _ in range(400):
            Rl = rot((0, 0, 1), 4.0 * DEG * rng.uniform(-1.0, 1.0)) @ flat_rotation(it.kind, bool(rng.integers(2)))
            V = it.local @ Rl.T
            lo, hi = V.min(0), V.max(0)
            room = np.asarray(g.inner_floor) - 0.5 * (hi - lo)[:2] - 0.001
            if np.any(room < 0.0):
                continue
            xy = rng.uniform(-room, room)
            self._place_world(it, Rb @ Rl, self.from_bin(b, [xy[0], xy[1], 0.0])[0][:2],
                              float(self.from_bin(b, [0.0, 0.0, top + 0.002])[0][2]))
            return
        raise RuntimeError(f"{it.label} does not fit along the {b.geom.asset}")

    def _drop_random(self, b: Bin, it: Item, dropped: list[Item]) -> None:
        """A fastener in a uniformly random orientation, at a random place over the floor, released 2 mm above the
        highest point of the parts already in."""
        rng, g = self._rng, b.geom
        top = self._top(b, dropped)
        _, Rb = self.bin_pose(b)
        for _ in range(400):
            Rl = random_rotation(rng)
            V = it.local @ Rl.T
            lo, hi = V.min(0), V.max(0)
            room = np.asarray(g.inner_floor) - 0.5 * (hi - lo)[:2] - 0.001
            if np.any(room < 0.0):
                continue
            xy = rng.uniform(-room, room)
            self._place_world(it, Rb @ Rl, self.from_bin(b, [xy[0], xy[1], 0.0])[0][:2],
                              float(self.from_bin(b, [0.0, 0.0, top + 0.002])[0][2]))
            return
        raise RuntimeError(f"{it.label} does not fit in the {b.geom.asset}")

    # ContactBench's vertical drop plan (vertical_plan, drop_direction, drop_pose, free_spots, dropper)
    def _standing_plan(self, b: Bin, items: list[Item]) -> dict:
        rng, g = self._rng, b.geom
        hx, hy = np.asarray(g.inner_floor) - 0.004
        mixed = any(it.kind != "chopstick" for it in items)
        if mixed:
            wide, tall = (-hx, hx, -hy, hy), (-hx, hx, -hy, 0.0)
        else:
            wide = tall = (-0.85 * hx, 0.85 * hx, -hy, 0.10 * hy)
        plan = {}
        for it in items:
            u = rng.uniform(-1.0, 1.0, 4)
            region = tall if it.kind in ("knife", "chopstick") else wide
            foot = (region[0] + (region[1] - region[0]) * 0.5 * (u[0] + 1.0),
                    region[2] + (region[3] - region[2]) * 0.5 * (u[1] + 1.0))
            ang = (20.0 if mixed else 35.0) * DEG * u[2]
            d = None if mixed else np.array([math.sin(ang), -math.cos(ang)])
            plan[it.label] = dict(foot=foot, dir=d, jitter=ang, tilt=5.0 * DEG, region=region,
                                  spin=(math.pi * u[3]) if it.kind == "chopstick" else None,
                                  spin_off=25.0 * DEG * u[3], outward=hx, mixed=mixed)
        return plan

    @staticmethod
    def _drop_direction(p: dict, foot) -> tuple[np.ndarray, float]:
        d = p["dir"]
        if d is None:
            base = unit([0.9 * foot[0] / p["outward"], -1.0])
            d = rot((0, 0, 1), p["jitter"])[:2, :2] @ base
        if p.get("spin") is not None:
            spin = p["spin"]
        else:
            k = np.cross([0.0, 0.0, 1.0], unit([d[0], d[1], 0.0]))
            spin = float(np.arctan2(-k[0], k[1])) + p.get("spin_off", 0.0)
        return d, spin

    def _free_spots(self, b: Bin, planned, region, dropped: list[Item]) -> list:
        x0, x1, y0, y1 = region
        C = np.array([(x, y) for x in np.arange(x0, x1 + 1e-9, 0.0025) for y in np.arange(y0, y1 + 1e-9, 0.0025)])
        P = np.vstack([self.to_bin(b, self.item_verts(o)) for o in dropped]) if dropped else np.zeros((0, 3))
        P = P[(P[:, 2] > b.geom.floor) & (P[:, 2] < b.geom.rim + 0.21), :2]
        d = np.sqrt(((C[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min(1) if len(P) else np.full(len(C), 1.0)
        score = np.minimum(d, 0.012) - 0.2 * np.linalg.norm(C - np.asarray(planned), axis=1)
        return [tuple(c) for c in C[np.argsort(-score)]]

    def _drop_standing(self, b: Bin, it: Item, p: dict, dropped: list[Item], retry: bool = False) -> None:
        """The best spot where the whole part, as dropped head up, keeps 1 mm from everything already in the bin;
        higher above the rim if no spot is free (ContactBench's ``dropper``)."""
        from scipy.spatial import cKDTree

        g = b.geom
        if retry:
            u = self._rng.uniform(-1.0, 1.0, 2)
            p = dict(p, dir=None if p["mixed"] else unit([0.3 * u[0], -1.0]), tilt=4.0 * DEG,
                     foot=(0.5 * p["region"][0] * u[1], 0.0), jitter=0.0)
        others = [o for o in dropped if o is not it]
        tree = cKDTree(np.vstack([self.to_bin(b, self.item_surface(o)) for o in others])) if others else None
        spots = self._free_spots(b, p["foot"], p["region"], others)
        best = None
        for above in (0.004, 0.030, 0.060, 0.100, 0.140):
            for foot in spots[:40]:
                d, spin = self._drop_direction(p, foot)
                R = standing_rotation(d, p["tilt"], spin)
                V = it.full @ R.T
                low = V[np.argmin(V[:, 2])]
                t = np.array([foot[0] - low[0], foot[1] - low[1], g.rim + above - low[2]])
                if tree is None or tree.query(it.surf @ R.T + t)[0].min() > DROP_CLEARANCE:
                    best = (R, t)
                    break
            if best is not None:
                break
        if best is None:
            d, spin = self._drop_direction(p, spots[0])
            R = standing_rotation(d, p["tilt"], spin)
            V = it.full @ R.T
            low = V[np.argmin(V[:, 2])]
            best = (R, np.array([spots[0][0] - low[0], spots[0][1] - low[1], g.rim + 0.18 - low[2]]))
        R, t = best
        o, Rb = self.bin_pose(b)
        self._set_pose(it, o + Rb @ t, Rb @ R)

    # ── scattered on the table ──
    def _scatter(self, items: list[Item], region, keepout: list, margin: float = 0.012) -> None:
        """Lay each part at rest on the table, at a random place in ``region`` ((x0, x1, y0, y1), world) and a
        random yaw, where its footprint (the rotated vertices' 2D hull, grown by ``margin``) clears the others' and
        the ``keepout`` boxes ((x0, x1, y0, y1)); then let them settle."""
        from scipy.spatial import ConvexHull

        rng = self._rng
        placed: list[np.ndarray] = [np.array([[a, c], [b_, c], [b_, d], [a, d]]) for a, b_, c, d in keepout]
        for it in items:
            for _ in range(2000):
                R = rot((0, 0, 1), rng.uniform(-math.pi, math.pi)) @ lying_rotation(it.kind, rng)
                V = it.local @ R.T
                lo, hi = V.min(0), V.max(0)
                xy = np.array([rng.uniform(region[0], region[1]), rng.uniform(region[2], region[3])])
                P = V[:, :2] - 0.5 * (lo + hi)[:2] + xy
                if P[:, 0].min() < region[0] or P[:, 0].max() > region[1] or P[:, 1].min() < region[2] \
                        or P[:, 1].max() > region[3]:
                    continue
                hull = P[ConvexHull(P).vertices]
                if any(_polys_within(hull, q, margin) for q in placed):
                    continue
                placed.append(hull)
                self._place_world(it, R, xy, TABLE_Z + 0.001)
                break
            else:
                raise RuntimeError(f"no room on the table for {it.label}")
        self._run_fill(0.3)

    def _pile(self, items: list[Item], centre, radius: float) -> dict:
        """A tight pile on the table: each part in a uniformly random orientation over a random point of a disc of
        ``radius`` about ``centre``, released 2 mm above the highest point of the parts already there, the next one
        put in once it has landed (at least 0.2 s later); then the parts settle and wedged parts are put in again
        (``_unwedge``, whose report is returned)."""
        rng = self._rng
        dropped: list[Item] = []

        def put_in(it):
            R = random_rotation(rng)
            r, a = radius * math.sqrt(rng.uniform()), rng.uniform(-math.pi, math.pi)
            xy = np.asarray(centre, float) + r * np.array([math.cos(a), math.sin(a)])
            top = max([float(self.item_verts(o)[:, 2].max()) for o in dropped if o is not it], default=TABLE_Z)
            self._place_world(it, R, xy, top + 0.002)
            if it not in dropped:
                dropped.append(it)
            self._run_fill(0.2, until=it)

        for it in items:
            put_in(it)
        rep: dict = {}
        self._unwedge(items, put_in, rep)
        return rep

    # ── the parts' contact parameters while the robot touches them (CONDITIONING) ──
    def _scene_step_with_robot_hooks(self) -> None:
        if getattr(self, "_cb_built", False):
            self._robot_contact_params()
        super()._scene_step_with_robot_hooks()

    def _robot_contact_params(self) -> None:
        """Before every physics step: a part that the robot (arm or gripper) touched within the last TOUCH_HOLD_S
        has the contact parameters it was built with, every other part FILL_DAMPRATIO."""
        solver = self.scene.rigid_solver
        touched = np.zeros(len(self.items), bool)
        n = int(np1_int(solver.collider._collider_state.n_contacts)[0])
        if n:
            c = solver.collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
            ga = _np(c["geom_a"]).reshape(self._B, -1)[0][:n].astype(int)
            gb = _np(c["geom_b"]).reshape(self._B, -1)[0][:n].astype(int)
            ia, ib = self._geom_item[ga], self._geom_item[gb]
            touched[ia[self._geom_robot[gb] & (ia >= 0)]] = True
            touched[ib[self._geom_robot[ga] & (ib >= 0)]] = True
        self._untouched_s = np.where(touched, 0.0, self._untouched_s + self._phys_dt)
        self._set_contact_params(self._untouched_s < TOUCH_HOLD_S)

    def _set_contact_params(self, built: np.ndarray) -> None:
        """Parts flagged in ``built`` get their contact parameters as built, the others FILL_DAMPRATIO (only those
        that change are written)."""
        for k in np.flatnonzero(built != self._as_built):
            it = self.items[k]
            for g, sp in zip(it.entity.geoms, it.sol_built if built[k] else it.sol_fill, strict=True):
                g.set_sol_params(sp)
        self._as_built = built.copy()

    # ── episode bookkeeping ──
    def _reset_task(self, envs_idx) -> None:
        if self.n_envs > 1:
            raise NotImplementedError("the bin tasks fill their scenes by physics: one env per scene")
        self._set_contact_params(np.zeros(len(self.items), bool))
        self._untouched_s[:] = np.inf
        self.left_out = []
        self._hold_home()
        for it in self.items:
            self._park(it)
        if self.START_REST and (self.fill_report is None or (self.defer_auto_reset and self._in_step)):
            # no start at the build's own reset (the first, in BaseEnv.__init__: the first reset() replaces it) nor,
            # with ``defer_auto_reset``, at BaseEnv.step's auto-reset: a start at rest takes minutes of physics.  The
            # parts wait parked off the table until a reset makes the start; a step before then makes it (``step``)
            self.fill_report = {"start_due": True}
        elif self.START_REST:
            self.fill_report = self._start_at_rest()
        else:
            self.fill_report = self._make_start()
            self.fill_report.update(self._settle_start())

    def step(self, action):
        if self.fill_report.get("start_due"):
            # no start since the build or a deferred auto-reset (``_reset_task``): made first, as reset() makes it
            # (unseeded, drawn on from the env's generator), and the step runs from it
            self.reset()
        self._in_step = True
        try:
            return super().step(action)
        finally:
            self._in_step = False

    def _make_start(self) -> dict:
        raise NotImplementedError

    def _start_at_rest(self) -> dict:
        """Make the start and run it with the arm at home until it passes (``_settle_draw``).  A start that does not
        pass within REST_MAX_S is drawn again (``_make_start`` drawing on from the episode's generator, so the same seed
        draws the same starts), up to REST_TRIES starts.  If none passes, the one with the lowest score is drawn once
        more (the generator set back to where that draw began, the parts parked and the arm held at home first, so the
        same start comes out), runs its REST_MAX_S again and is handed over as it is: the reset always returns a start.
        The report adds ``start_tries`` (starts drawn, the repeat not counted), each one's settle time and final sum
        (``start_tries_s``, ``start_tries_sum_mm``), and for the start handed over its settle time (``start_settle_s``),
        the sum and the largest of its last REST_WINDOWS windows (``start_sum_mm``, ``start_window_mm``), every window
        (``start_win_mm``), whether it passed (``start_still``) and whether it is the fallback (``start_fallback``, with
        the draw it repeats in ``start_redrawn``)."""
        times, sums, best = [], [], None
        for k in range(REST_TRIES):
            began = self._rng.bit_generator.state
            rep, score, ran, wins = self._settle_draw(again=k > 0)
            times.append(round(ran, 2))
            sums.append(round(sum(wins[-REST_WINDOWS:]) * 1e3, 3))
            if score < 1.0:
                break
            if best is None or score < best[0]:
                best = (score, began, k)
        else:
            self._rng.bit_generator.state = best[1]
            rep, score, ran, wins = self._settle_draw(again=True)
            rep["start_redrawn"] = best[2]
        last = wins[-REST_WINDOWS:]
        rep.update({"start_tries": len(times), "start_tries_s": times, "start_tries_sum_mm": sums,
                    "start_settle_s": round(ran, 2), "start_sum_mm": round(sum(last) * 1e3, 3),
                    "start_window_mm": round(max(last, default=0.0) * 1e3, 3),
                    "start_win_mm": [round(w * 1e3, 3) for w in wins], "start_still": bool(score < 1.0),
                    "start_fallback": "start_redrawn" in rep})
        return rep

    def _settle_draw(self, again: bool) -> tuple[dict, float, float, list[float]]:
        """One start for ``_start_at_rest``: the parts parked again and the arm held at home first (``again``),
        ``_make_start``, then the scene run, the arm held at home, in STILL_WATCH_S windows until the last REST_WINDOWS
        windows pass (no point of any part moved more than REST_WINDOW in any of them, and their largest motions sum to
        less than REST_SUM), at most REST_MAX_S.  Returns the start's report, its score (the larger of the largest of
        the last windows over REST_WINDOW and their sum over REST_SUM: under 1 passes), how long it ran (s) and each
        window's largest motion (m)."""
        if again:
            # as ``_reset_task`` before the first draw
            self._set_contact_params(np.zeros(len(self.items), bool))
            self._untouched_s[:] = np.inf
            self.left_out = []
            self._hold_home()
            for it in self.items:
                self._park(it)
        rep = self._make_start()
        items = self.active()
        self._view_key = None
        prev = [self.item_verts(it).copy() for it in items]
        wins, ran, score = [], 0.0, (np.inf if items else 0.0)
        while items and ran < REST_MAX_S - 1e-9:
            self._run_fill(STILL_WATCH_S)
            ran += STILL_WATCH_S
            self._view_key = None
            now = [self.item_verts(it).copy() for it in items]
            wins.append(_largest_motion(prev, now))
            prev = now
            if len(wins) >= REST_WINDOWS:
                last = wins[-REST_WINDOWS:]
                score = max(max(last) / REST_WINDOW, sum(last) / REST_SUM)
                if score < 1.0:
                    break
        return rep, score, ran, wins

    def _get_info(self, obs) -> dict:
        info = super()._get_info(obs)
        if self.START_REST:
            # the episode's start (``_start_at_rest``): its settle time, the starts drawn, its last windows' sum and
            # largest window, and whether it is the fallback
            rep = getattr(self, "fill_report", None) or {}
            dev = self._unstable.device

            def full(v, dtype=torch.float32):
                return torch.full((self._B,), v, dtype=dtype, device=dev)
            info["start_settle_s"] = full(float(rep.get("start_settle_s", 0.0)))
            info["start_tries"] = full(int(rep.get("start_tries", 1)), torch.int32)
            info["start_sum_mm"] = full(float(rep.get("start_sum_mm", 0.0)))
            info["start_window_mm"] = full(float(rep.get("start_window_mm", 0.0)))
            info["start_fallback"] = full(bool(rep.get("start_fallback", False)), torch.bool)
            info["start_still"] = full(bool(rep.get("start_still", True)), torch.bool)
        return info

    def _progress(self) -> torch.Tensor:
        self._update_stages()
        return super()._progress()

    def _update_stages(self) -> None:
        """Record the stages reached, once per control step, on the state the checks see (``info["progress"]`` is
        read after them).  Recorded one physics step earlier, the episode could end on a step whose last stage
        went unrecorded: the verdicts in docs/contactbench_tasks/bins.md were made that way (see Results there)."""

    def active(self) -> list[Item]:
        return [it for it in self.items if it not in self.left_out]

    def _flag(self, ok: bool) -> torch.Tensor:
        return torch.full((self._B,), bool(ok), dtype=torch.bool, device=self.device)

    def _robot_checks(self) -> dict[str, torch.Tensor]:
        return {"robot_stopped": self._flag(self.robot_stopped()), "robot_released": self._flag(self.robot_released())}

    def _task_obs(self) -> dict[str, torch.Tensor]:
        pos = torch.cat([it.entity.get_pos().reshape(self._B, 3) for it in self.items], dim=-1)
        quat = torch.cat([it.entity.get_quat().reshape(self._B, 4) for it in self.items], dim=-1)
        bpos = torch.cat([b.entity.get_pos().reshape(self._B, 3) for b in self.bins], dim=-1)
        bquat = torch.cat([b.entity.get_quat().reshape(self._B, 4) for b in self.bins], dim=-1)
        return {"parts_pos": pos, "parts_quat": quat, "bins_pos": bpos, "bins_quat": bquat}


def _polys_within(a: np.ndarray, b: np.ndarray, margin: float) -> bool:
    """Two convex polygons (counter-clockwise or not) come closer than ``margin`` (separating axis test on the
    polygons grown by margin / 2 each)."""
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            e = poly[(i + 1) % n] - poly[i]
            nrm = np.array([-e[1], e[0]])
            ln = np.linalg.norm(nrm)
            if ln < 1e-12:
                continue
            nrm /= ln
            pa, pb = a @ nrm, b @ nrm
            if pa.max() + margin < pb.min() or pb.max() + margin < pa.min():
                return False
    return True


# ── variation axes ───────────────────────────────────────────────────────────────────────────────────────────────
ARRANGEMENT = Axis("Scene arrangement", {"horizontal": "horizontal", "vertical": "vertical", "mixed": "mixed"},
                   "horizontal", {"horizontal": "Chopsticks in horizontal bin",
                                  "vertical": "Chopsticks in vertical bin", "mixed": "Mixed utensils in vertical bin"})
# per arrangement (ContactBench's ARRANGEMENTS): the bin, the video's count, the counts offered, the default target
ARRANGEMENTS = {"horizontal": ("utensil_bin_horizontal", "n12", ("n12", "n14"), "chopstick"),
                "vertical": ("utensil_bin_vertical", "n14", ("n12", "n14"), "chopstick"),
                "mixed": ("utensil_bin_vertical", "n20", ("n12", "n14", "n20"), "spoon")}
MIX = (("knife", 6), ("fork", 5), ("spoon", 4), ("chopstick", 5))   # the video's mixed bin (ContactBench's MIX)
UTENSIL_TARGET = Axis("Object type (target)", {u: u for u in UTENSILS}, "chopstick",
                      {u: u.capitalize() for u in UTENSILS})
UTENSIL_COUNT = Axis("Number of objects", {"n12": 12, "n14": 14, "n20": 20}, "n12")
FASTENER_TARGET = Axis("Object geometry", {t: t for t in FASTENERS}, "l6p5", FASTENER_LABELS)
FASTENER_COUNT = Axis("Number of objects", {"n9": 9, "n12": 12}, "n12")
COLLECT_UTENSILS = Axis("Object geometry", {"mixed": "mixed", **{u: u for u in UTENSILS}}, "mixed",
                        {"mixed": "Mixed utensils", **{u: u.capitalize() + "s" for u in UTENSILS}})
COLLECT_UTENSIL_COUNT = Axis("Number of objects", {"n3": 3, "n6": 6}, "n6")
COLLECT_FASTENERS = Axis("Object geometry", {"nut": "nut", "mixed": "mixed", **{t: t for t in FASTENERS if t != "nut"}},
                         "nut", {"mixed": "Mixed fasteners", **FASTENER_LABELS})
COLLECT_FASTENER_COUNT = Axis("Number of objects", {"n4": 4, "n8": 8}, "n8")
HELD_UTENSIL = Axis("Object geometry", {"fork": "fork", "chopstick": "chopstick", "knife": "knife", "spoon": "spoon"},
                    "fork", {u: u.capitalize() for u in UTENSILS})
STORED = Axis("Scene arrangement", {"mixed": "mixed", "vertical": "vertical", "horizontal": "horizontal"}, "mixed",
              ARRANGEMENT.labels)
MIXED_UTENSIL_CYCLE = ("fork", "knife", "spoon", "chopstick")       # the collect photo shows knives and forks
MIXED_FASTENER_CYCLE = ("nut", "l6p5", "l7", "l7p5", "l8", "l9", "llong")

# The robot's base is at the origin, facing +x.  ContactBench's utensil bins stand 0.51 m (horizontal) and 0.54 m
# (vertical) from its robot's base; here the bins' nominal places are at the same distances in front of the base.
BIN_XY = {"horizontal": (0.50, 0.0), "vertical": (0.53, 0.0), "mixed": (0.53, 0.0)}
BIN_YAW = {"horizontal": 0.5 * math.pi, "vertical": 0.5 * math.pi, "mixed": 0.5 * math.pi}
BIN_XY_BAND = 0.075          # m: the paper's 0.15 x 0.15 m square (ContactBench's SEED_DXY)
BIN_YAW_BAND = 15.0 * DEG    # ContactBench's SEED_DYAW
# the workspace parts are scattered over: the paper's 24 x 24 inch board, cut to where the arm reaches a part from
# above (x 0.30-0.72 m)
BOARD = (0.30, 0.72, -0.28, 0.28)
KEEPOUT_MARGIN = 0.04        # m around a bin's outer footprint, kept free of scattered parts


def utensil_counts(arr: str, n: int, target: str) -> dict[str, int]:
    """ContactBench's ``composition``: chopstick arrangements hold n - 1 chopsticks and one utensil of the target's
    type; the mixed bin the video's proportions scaled to n (largest remainders), the target's type at least once."""
    if arr != "mixed":
        cnt = {u: 0 for u in UTENSILS}
        cnt["chopstick"] = n - 1
        cnt[target] += 1
        return cnt
    total = sum(c for _, c in MIX)
    raw = {k: c * n / total for k, c in MIX}
    cnt = {k: int(math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - cnt[k], reverse=True)[:n - sum(cnt.values())]:
        cnt[k] += 1
    if cnt[target] == 0:
        cnt[max(cnt, key=cnt.get)] -= 1
        cnt[target] += 1
    return cnt


def stored_spec(cnt: dict[str, int]) -> list[tuple[str, str]]:
    """The utensils of a filled bin in the mixed bin's drop order (wide heads first, ContactBench's)."""
    return [(u, u) for u in ("spoon", "fork", "knife", "chopstick") for _ in range(cnt.get(u, 0))]


def cycle(seq, n: int) -> list:
    return [seq[i % len(seq)] for i in range(n)]


class _Placing(BinTask):
    """Placing bins on the table and sampling their poses."""

    def place_bin(self, b: Bin, xy0, yaw0, dxy: float = BIN_XY_BAND, dyaw: float = BIN_YAW_BAND) -> dict:
        r = self._rng
        xy = (xy0[0] + r.uniform(-dxy, dxy), xy0[1] + r.uniform(-dxy, dxy))
        yaw = yaw0 + r.uniform(-dyaw, dyaw)
        self.place(b.part, xy, yaw)
        return {"xy": [round(float(v), 4) for v in xy], "yaw_deg": round(math.degrees(yaw), 2)}

    def bin_keepout(self, b: Bin, margin: float = KEEPOUT_MARGIN) -> tuple[float, float, float, float]:
        """World xy box around a bin's outer footprint grown by ``margin``."""
        g = b.geom
        c = np.array([[sx * g.outer[0], sy * g.outer[1], 0.0] for sx in (-1, 1) for sy in (-1, 1)])
        P = self.from_bin(b, c)[:, :2]
        return (P[:, 0].min() - margin, P[:, 0].max() + margin, P[:, 1].min() - margin, P[:, 1].max() + margin)

    def fill_arrangement(self, b: Bin, items: list[Item], arr: str) -> dict:
        """A utensil bin in one of ContactBench's arrangements (chopstick bins in a random drop order)."""
        rep = {"bin": self.place_bin(b, BIN_XY[arr], BIN_YAW[arr])}
        if arr != "mixed":
            items = [items[i] for i in self._rng.permutation(len(items))]
        rep.update(self._fill_bin(b, items, "flat" if arr == "horizontal" else "standing"))
        return rep


class _Retrieve(_Placing):
    """One copy of the target out of the bin onto the table, the rest left in the bin."""

    STAGES = ("target grasped", "target out of the bin", "single target on the table", "robot stopped and released")

    def is_target(self, it: Item) -> bool:
        raise NotImplementedError

    def targets(self) -> list[Item]:
        return [it for it in self.active() if self.is_target(it)]

    def _state(self) -> dict:
        b = self.bins[0]
        out = [it for it in self.active() if not self.in_bin(it, b)]
        target_out = len(out) == 1 and self.is_target(out[0])
        return {"out": out, "single": target_out and self.on_table(out[0]),
                "others_in_bin": len(out) == 0 or target_out}

    def _update_stages(self) -> None:
        b = self.bins[0]
        self.reach_stage(1, self._flag(any(self.held(it) for it in self.targets())))
        self.reach_stage(2, self._flag(any(not self.in_bin(it, b) for it in self.targets())))
        st = self._state()
        done = st["single"] and st["others_in_bin"]
        self.reach_stage(3, self._flag(done))
        self.reach_stage(4, self._flag(done and self.robot_stopped() and self.robot_released()))

    def _criteria(self) -> dict[str, torch.Tensor]:
        st = self._state()
        return {"single_target_on_table": self._flag(st["single"]), "others_in_bin": self._flag(st["others_in_bin"]),
                **self._robot_checks()}


@register_cb_task
class RetrieveSingleUtensilFromBin(_Retrieve):
    """Retrieve single utensil from bin (website task 02, paper task 2).

    A utensil storage bin is placed in the workspace.  The target utensil is placed in the bin alongside multiple
    other utensils.  Pick up a single copy of the target utensil from the cluttered storage bin and place it on the
    table without removing other objects from the bin.

    Name tokens:

    * Scene arrangement (the website's three videos, ContactBench's ``--arrangement``): ``horizontal`` (default;
      chopsticks in the horizontal bin), ``vertical`` (chopsticks in the vertical bin), ``mixed`` (mixed utensils in
      the vertical bin);
    * Object type (target) (ContactBench's ``--target``): ``chopstick`` ``fork`` ``knife`` ``spoon``.  Left out, it
      is the arrangement's default: a chopstick in the chopstick bins, a spoon in the mixed bin (the video's);
    * Number of objects, the utensils in the bin, the target's copies included (ContactBench's ``--n-objects``; the
      paper does not enumerate it): ``n12`` ``n14`` ``n20``.  Left out, it is the arrangement's video count, as in
      ContactBench's simulation: 12 in the horizontal bin, 14 in the vertical bin, 20 in the mixed bin.  ``n12`` and
      ``n14`` exist for every arrangement (ContactBench allows 10-14, 2-16 and 4-22), ``n20`` only for the mixed bin.

    ``cb_retrieve_single_utensil_from_bin-mixed-fork-n14``.  The bin holds ContactBench's composition: in the
    chopstick bins n - 1 chopsticks and one utensil of the target's type (a chopstick target makes n chopsticks),
    dropped in a random order, but in the horizontal bin a fork, knife or spoon target goes in last, onto the
    chopsticks (as one copy of 03's target does; lowered in among them, it can be out of the fingers' reach); in
    the mixed bin knives, forks, spoons and chopsticks in the video's proportions (6 / 5 / 4 / 5 of 20), dropped
    spoons first.  The bin stands where ContactBench's stands relative to its robot (0.50 m in front of the base
    for the horizontal bin, 0.53 m for the vertical one), with its length across the robot's view (horizontal) or
    its long inner axis towards the robot (vertical), sampled in the paper's 0.15 x 0.15 m square and turned by up
    to +-15 deg.

    The start is handed over at rest (``START_REST``, ``_start_at_rest``).

    Success: exactly one utensil is outside the bin, it is a copy of the target and it rests on the table clear of
    the bin (``single_target_on_table``); every other utensil is in the bin (``others_in_bin``); the robot has
    stopped (``robot_stopped``) and touches neither the utensils nor the bin (``robot_released``).
    """

    TASK = "retrieve_single_utensil_from_bin"
    NAME = "Retrieve single utensil from bin"
    WEB_ID, PAPER_ID = "02", "2"
    SKILLS = ("Grasping from Clutter", "Grasping Thin or Small Objects")
    SUCCESS_CRITERION = ("The robot movement stops after separating a single copy of the target utensil and placing "
                         "it on the table. Other utensils should remain in the storage bin. The robot should not "
                         "remain in contact with the task objects.")
    AXES = (ARRANGEMENT, UTENSIL_TARGET, UTENSIL_COUNT)
    START_REST = True            # the start is handed over at rest (``_start_at_rest``)

    @classmethod
    def resolve_variant(cls, variant: str = "") -> dict[str, str]:
        given = {t for t in variant.lower().split("-") if t}
        chosen = parse_variant(cls.AXES, variant, cls.TASK)
        _, n0, _, t0 = ARRANGEMENTS[chosen[ARRANGEMENT.name]]
        if not given & set(UTENSIL_TARGET.values):
            chosen[UTENSIL_TARGET.name] = t0
        if not given & set(UTENSIL_COUNT.values):
            chosen[UTENSIL_COUNT.name] = n0
        return chosen

    @classmethod
    def valid_combination(cls, chosen: dict[str, str]) -> bool:
        return chosen[UTENSIL_COUNT.name] in ARRANGEMENTS[chosen[ARRANGEMENT.name]][2]

    @property
    def arrangement(self) -> str:
        return self.chosen[ARRANGEMENT.name]

    @property
    def target(self) -> str:
        return self.chosen[UTENSIL_TARGET.name]

    def is_target(self, it: Item) -> bool:
        return it.kind == self.target

    def _scene_spec(self):
        cnt = utensil_counts(self.arrangement, self.value(UTENSIL_COUNT.name), self.target)
        return [ARRANGEMENTS[self.arrangement][0]], stored_spec(cnt)

    def _make_start(self) -> dict:
        b = self.bins[0]
        if self.arrangement != "horizontal" or self.target == "chopstick":
            return self.fill_arrangement(b, self.items, self.arrangement)
        # the horizontal bin with a single fork, knife or spoon among the chopsticks: the random order, but the
        # target goes in last, onto the others (as one copy of 03's target goes in last)
        rep = {"bin": self.place_bin(b, BIN_XY["horizontal"], BIN_YAW["horizontal"])}
        order = [self.items[i] for i in self._rng.permutation(len(self.items))]
        k = next(k for k, it in enumerate(order) if self.is_target(it))
        order.append(order.pop(k))
        rep.update(self._fill_bin(b, order, "flat"))
        return rep


@register_cb_task
class RetrieveSingleFastenerFromBin(_Retrieve):
    """Retrieve single fastener from bin (website task 03, paper task 3).

    A fastener storage bin is placed in the workspace.  The target fastener is placed in the bin alongside multiple
    other fasteners.  Pick up a single copy of the target fastener from the cluttered storage bin and place it on the
    table without removing other objects from the bin.

    Name tokens (the paper lists "Object geometry" and "Number of objects" and enumerates neither):

    * Object geometry, the target fastener, by the kit's own tokens: ``l6p5`` (default; the 6.5-revolution screw:
      the website's video retrieves a screw), ``l7p5`` (the 7.5-revolution screw), ``l7`` ``l8`` ``l9`` ``llong``
      (the bolts), ``nut``;
    * Number of objects, the fasteners in the bin: ``n9``, ``n12`` (default).  The kit's fastener bin is 52 x 37 mm
      inside and 45 mm deep.  The kit's photo (ContactBench's teaser) shows it filled to about 10 mm under its rim, as
      twelve fasteners fill it (three layers); nine fill it about two layers deep.  Fewer are left out: six lie in one
      layer on its floor, under where a parallel gripper's fingers reach in a bin this narrow (the UMI's, 2.2 mm
      thick at the tips and 0.45 mm thicker per mm up, reach to 12 mm above the floor at its middle).

    ``cb_retrieve_single_fastener_from_bin-nut-n9``.  A third of the fasteners are copies of the target, so that "a
    single copy" is a choice (as with ContactBench's chopsticks; the paper: "screws and nuts of the same size share a
    storage bin"); the rest are the kit's other fastener geometries in the kit's order (screw 6.5 and 7.5, bolt 7, 8,
    9, long, nut).  They are dropped in a random order, but one copy of the target goes into the bin last, onto the
    others (the paper: the target "is placed in the bin alongside multiple other fasteners"), each in a uniformly
    random orientation over a random point of the floor, 2 mm above the parts already in.  The bin stands 0.50 m in
    front of the robot's base with its length across the robot's view, sampled in the paper's 0.15 x 0.15 m square
    and turned by up to +-15 deg.

    The start is handed over at rest (``START_REST``, ``_start_at_rest``).

    Success: as for ``cb_retrieve_single_utensil_from_bin`` (``single_target_on_table``, ``others_in_bin``,
    ``robot_stopped``, ``robot_released``), with ContactBench's in-bin and on-table tests.
    """

    TASK = "retrieve_single_fastener_from_bin"
    NAME = "Retrieve single fastener from bin"
    WEB_ID, PAPER_ID = "03", "3"
    SKILLS = ("Grasping from Clutter", "Grasping Thin or Small Objects")
    SUCCESS_CRITERION = ("The robot movement stops after separating a single copy of the target fastener and placing "
                         "it on the table. Other fasteners should remain in the storage bin. The robot should not "
                         "remain in contact with the task objects.")
    AXES = (FASTENER_TARGET, FASTENER_COUNT)
    START_REST = True            # the start is handed over at rest (``_start_at_rest``)
    BIN_XY, BIN_YAW = (0.50, 0.0), 0.5 * math.pi

    @property
    def target(self) -> str:
        return self.chosen[FASTENER_TARGET.name]

    def is_target(self, it: Item) -> bool:
        return it.token == self.target

    def _scene_spec(self):
        n = self.value(FASTENER_COUNT.name)
        k = n // 3
        others = [t for t in FASTENERS if t != self.target]
        toks = [self.target] * k + cycle(others, n - k)
        return ["fastener_bin"], [(FASTENERS[t][0], t) for t in toks]

    def _make_start(self) -> dict:
        b = self.bins[0]
        rep = {"bin": self.place_bin(b, self.BIN_XY, self.BIN_YAW)}
        order = [self.items[i] for i in self._rng.permutation(len(self.items))]
        last = max(k for k, it in enumerate(order) if self.is_target(it))
        order.append(order.pop(last))      # the copy that comes last in the random order goes in last of all
        rep.update(self._fill_bin(b, order, "random"))
        return rep


class _Collect(_Placing):
    """Every part scattered on the table into the one bin."""

    BIN_ASSET = ""
    BIN_XY, BIN_YAW = (0.62, 0.0), 0.5 * math.pi
    BIN_BAND = (0.05, 15.0 * DEG)
    REGION = BOARD

    def parts_spec(self) -> list[tuple[str, str]]:
        raise NotImplementedError

    def _scene_spec(self):
        spec = self.parts_spec()
        self.STAGES = tuple(f"{k} of {len(spec)} in the bin" for k in range(1, len(spec) + 1)) + (
            "robot stopped and released",)
        return [self.BIN_ASSET], spec

    def _make_start(self) -> dict:
        b = self.bins[0]
        rep = {"bin": self.place_bin(b, self.BIN_XY, self.BIN_YAW, *self.BIN_BAND)}
        self._scatter(self.items, self.REGION, [self.bin_keepout(b)])
        rep.update(self._settle_until_still(self.items))
        return rep

    def _update_stages(self) -> None:
        b = self.bins[0]
        n_in = sum(self.in_bin(it, b) for it in self.active())
        for k in range(1, n_in + 1):
            self.reach_stage(k, self._flag(True))
        n = len(self.active())
        if n_in == n:
            self.reach_stage(n + 1, self._flag(self.robot_stopped() and self.robot_released()))

    def _criteria(self) -> dict[str, torch.Tensor]:
        b = self.bins[0]
        return {"all_in_bin": self._flag(all(self.in_bin(it, b) for it in self.active())), **self._robot_checks()}


@register_cb_task
class CollectUtensils(_Collect):
    """Collect utensils (website task 07, paper task 7).

    Collect all utensils scattered across the workspace and place them into the storage bin.  Being able to hold
    multiple utensils simultaneously will greatly increase task completion efficiency.

    Name tokens (the paper lists "Object geometry" and "Number of objects" and enumerates neither):

    * Object geometry, the utensils scattered: ``mixed`` (default: forks, knives, spoons and chopsticks in turn; the
      task's photo shows knives and forks), or all of one type, ``chopstick`` ``fork`` ``knife`` ``spoon``;
    * Number of objects: ``n3``, ``n6`` (default; the photo shows about six).

    ``cb_collect_utensils-spoon-n3``.  The storage bin is the kit's horizontal utensil bin, 0.62 m in front of the
    robot's base with its length across the robot's view, sampled in a 0.10 x 0.10 m square and +-15 deg.  The
    utensils lie at rest on the table, each at a random place and yaw on the paper's 24 inch board (cut to x
    0.30-0.72 m, where the arm reaches a part from above), their footprints 12 mm clear of each other and 40 mm
    clear of the bin.  A parallel-jaw gripper holds one utensil at a time, so the task is a series of single picks
    (the reason ContactBench's simulation left it out); the multi-object grasp is an efficiency, not a criterion.

    Success: every utensil is in the bin (ContactBench's in-bin test, ``all_in_bin``), the robot has stopped
    (``robot_stopped``) and touches neither the utensils nor the bin (``robot_released``).
    """

    TASK = "collect_utensils"
    NAME = "Collect utensils"
    WEB_ID, PAPER_ID = "07", "7"
    SKILLS = ("Grasping Multiple Objects", "Placing under Constraints")
    SUCCESS_CRITERION = ("The robot movement stops after placing all utensils inside the storage bin. The robot "
                         "should not remain in contact with the task objects.")
    AXES = (COLLECT_UTENSILS, COLLECT_UTENSIL_COUNT)
    HORIZON = 2400               # control steps (120 s; the paper's experiments stop at 60 s, it times no C1 task)
    BIN_ASSET = "utensil_bin_horizontal"

    def parts_spec(self):
        g, n = self.chosen[COLLECT_UTENSILS.name], self.value(COLLECT_UTENSIL_COUNT.name)
        kinds = cycle(MIXED_UTENSIL_CYCLE, n) if g == "mixed" else [g] * n
        return [(k, k) for k in kinds]


@register_cb_task
class CollectFasteners(_Collect):
    """Collect fasteners (website task 08, paper task 8).

    Collect all fasteners scattered across the workspace and place them into the storage bin.  Being able to hold
    multiple fasteners simultaneously will greatly increase task completion efficiency.

    Name tokens (the paper lists "Object geometry" and "Number of objects" and enumerates neither):

    * Object geometry, the fasteners scattered, by the kit's tokens: ``nut`` (default; the website's video collects
      nuts), ``l6p5`` ``l7p5`` (screws), ``l7`` ``l8`` ``l9`` ``llong`` (bolts), or ``mixed`` (the seven in turn:
      nut, screw 6.5, bolt 7, screw 7.5, bolt 8, bolt 9, bolt long);
    * Number of objects: ``n4``, ``n8`` (default; the photo shows about eight nuts).

    ``cb_collect_fasteners-mixed-n4``.  The storage bin is the kit's fastener bin, 0.62 m in front of the robot's
    base with its length across the robot's view, sampled in a 0.10 x 0.10 m square and +-15 deg.  The fasteners lie
    at rest on the table in front of it (the photo's layout), each at a random place and yaw in x 0.33-0.55 m,
    y -0.20-0.20 m, nuts on a face, screws and bolts on their side, 12 mm clear of each other.  As for
    ``cb_collect_utensils``, the parallel-jaw gripper makes it a series of single picks.

    Success: every fastener is in the bin (``all_in_bin``), the robot has stopped (``robot_stopped``) and touches
    neither the fasteners nor the bin (``robot_released``).
    """

    TASK = "collect_fasteners"
    NAME = "Collect fasteners"
    WEB_ID, PAPER_ID = "08", "8"
    SKILLS = ("Grasping Multiple Objects", "Placing under Constraints")
    SUCCESS_CRITERION = ("The robot movement stops after placing all fasteners inside the storage bin. The robot "
                         "should not remain in contact with the task objects.")
    AXES = (COLLECT_FASTENERS, COLLECT_FASTENER_COUNT)
    HORIZON = 2400
    BIN_ASSET = "fastener_bin"
    REGION = (0.33, 0.55, -0.20, 0.20)

    def parts_spec(self):
        g, n = self.chosen[COLLECT_FASTENERS.name], self.value(COLLECT_FASTENER_COUNT.name)
        toks = cycle(MIXED_FASTENER_CYCLE, n) if g == "mixed" else [g] * n
        return [(FASTENERS[t][0], t) for t in toks]


@register_cb_task
class PlaceUtensilIntoBin(_Placing):
    """Place utensil into bin (website task 10, paper task 10).

    A utensil bin with utensils already stored in it is placed in the workspace.  Starting with a utensil held in
    hand, find an open pocket in the cluttered utensil storage bin and place the held utensil in it.

    Name tokens (the paper lists "Object geometry" and does not enumerate it):

    * Object geometry, the utensil held: ``fork`` (default; the website's video places a fork) ``chopstick``
      ``knife`` ``spoon``;
    * Scene arrangement, the bin and what is stored in it: ContactBench's three arrangements of task 02 at their video
      counts, ``mixed`` (default; 20 mixed utensils in the vertical bin, as in this task's photo), ``vertical`` (14
      chopsticks in the vertical bin), ``horizontal`` (12 chopsticks in the horizontal bin).

    ``cb_place_utensil_into_bin-spoon-horizontal``.  The bin is filled and placed as in
    ``cb_retrieve_single_utensil_from_bin``.  The held utensil starts pinched between the pads at the arm's home
    pose, placed there and squeezed with HOLD_N per finger at reset (an initial state, not a weld): upright and head up
    for the vertical bin (the stored utensils stand head up), the pads centred PINCH_FROM_TOP below its top end
    (a spoon SPOON_FROM_TOP: just under its bowl the handle bends 2-4 mm proud of the bowl's rim, and with the pads
    reaching that bend they met it and the back of the bowl, diagonally, and the spoon slid in them), across its
    thickness (a fork across the width of its head: the head bends 18 mm across its thickness over the pads' length,
    so the pads touched it only at the two ends of the bend, and it slid out of them within 0.2 s);
    lying flat for the horizontal bin, pinched across its width as near its centre of mass as the part of it between
    the pads is at most PIN_WIDTH wide and nothing of it under the fingers' full width (the frames beside the pads),
    down to the fingertips, is wider (a spoon at the neck of its bowl).

    The start is handed over at rest (``START_REST``, ``_start_at_rest``).

    Success: the held utensil is in the bin (ContactBench's in-bin test, ``target_in_bin``), the robot has stopped
    (``robot_stopped``) and touches neither the utensils nor the bin (``robot_released``).
    """

    TASK = "place_utensil_into_bin"
    NAME = "Place utensil into bin"
    WEB_ID, PAPER_ID = "10", "10"
    SKILLS = ("Placing under Constraints",)
    SUCCESS_CRITERION = ("The robot movement stops after placing the target object into the storage bin. The robot "
                         "should not remain in contact with the task objects.")
    AXES = (HELD_UTENSIL, STORED)
    START_REST = True            # the start is handed over at rest (``_start_at_rest``)
    STAGES = ("utensil over the bin", "utensil in the bin", "robot stopped and released")
    HOLD_N = 4.0                 # N per finger on the held utensil at the start
    PINCH_FROM_TOP = 0.030       # m, pad centre below the top end of an upright utensil
    SPOON_FROM_TOP = 0.022       # m, for a spoon (the docstring)
    PAD_HALF = 0.0333            # m, the UMI pad's half-length along the approach (66.65 mm pads)
    PIN_WIDTH = 0.016            # m, the widest section a lying utensil is held across (the handles are 9-12 mm)
    ACROSS_WIDTH = ("fork",)     # held upright across its width, not its thickness (the docstring)
    # the UMI finger's convex hulls: pads 26 mm wide, the frames beside them 24-28 mm wide within 25 mm of the tips
    # and 0.3 mm behind the pad faces; the fingertips 1.7 mm below the pads' lower end
    PAD_HALF_W = 0.013           # m
    FINGER_HALF_W = 0.0145       # m
    FRAME_RECESS = 0.0002        # m, a part under a frame may be this much wider than between the pads
    TIP_BELOW_PAD = 0.0017       # m

    @property
    def arrangement(self) -> str:
        return self.chosen[STORED.name]

    @property
    def held_item(self) -> Item:
        return self.items[-1]

    def _scene_spec(self):
        arr = self.arrangement
        count = {"horizontal": 12, "vertical": 14, "mixed": 20}[arr]
        cnt = utensil_counts(arr, count, "spoon" if arr == "mixed" else "chopstick")
        held = self.chosen[HELD_UTENSIL.name]
        return [ARRANGEMENTS[arr][0]], stored_spec(cnt) + [(held, held)]

    def _make_start(self) -> dict:
        rep = self.fill_arrangement(self.bins[0], self.items[:-1], self.arrangement)
        self._pending_hold = True
        return rep

    def _scene_step_with_robot_hooks(self) -> None:
        if getattr(self, "_pending_hold", False):        # right after the base's robot.reset(): the grasp
            self._pending_hold = False
            self._hold_in_hand(self.held_item, upright=self.arrangement != "horizontal")
        super()._scene_step_with_robot_hooks()

    def _hold_in_hand(self, it: Item, upright: bool) -> None:
        """Pinch ``it`` between the pads at the home pose and squeeze it with HOLD_N per finger."""
        hand = self.robot.hand_ent
        g = self.robot.gripper
        pads = [_np(hand.get_link(n).get_AABB()).reshape(-1, 2, 3)[0].mean(0) for n in g.tactile_links]
        gp = 0.5 * (pads[0] + pads[1])
        Rh = quat_mat(_np(hand.get_link(g.root_link).get_quat()).reshape(-1, 4)[0])
        a = Rh[:, 2]                                   # the UMI's fingers point along its hand's +z
        c = unit(pads[1] - pads[0])
        c = unit(c - a * float(c @ a))
        w = np.cross(a, c)
        thin = {"knife": 1, "chopstick": 1}.get(it.kind, 2)    # the body axis across the utensil's thickness
        if upright:
            # body x (head) up = -approach, the thickness (a fork: the width) across the pads
            cols = {0: -a, (3 - thin if it.kind in self.ACROSS_WIDTH else thin): c}
        else:
            # lying flat: body x along the fingers' width, the thickness vertical (-approach), the width across
            cols = {0: w, thin: -a}
        k = 3 - sum(cols)                              # the remaining body axis
        cols[k] = np.cross(cols[(k + 1) % 3], cols[(k + 2) % 3])
        R = np.stack([cols[0], cols[1], cols[2]], axis=1)
        loc = it.surf                                  # points on its surface, body frame
        across = R.T @ c                               # the closing axis in the body frame
        third = R.T @ (w if upright else a)            # the gripper axis neither along the part nor across it
        if upright:                                    # the pads (66 mm along the approach) on its top end
            x_pin = loc[:, 0].max() - (self.SPOON_FROM_TOP if it.kind == "spoon" else self.PINCH_FROM_TOP)
            sec = loc[np.abs(loc[:, 0] - x_pin) < self.PAD_HALF]
        else:                                          # the pads across it near its centre of mass
            x_pin = self._lying_pin_x(it, loc, across, third)
            sec = loc[np.abs(loc[:, 0] - x_pin) < self.PAD_HALF_W]
        s, o = sec @ across, sec @ third
        width = float(s.max() - s.min())
        centre_local = x_pin * np.array([1.0, 0.0, 0.0]) + 0.5 * (s.max() + s.min()) * across
        if upright:
            centre_local = centre_local + 0.5 * (o.max() + o.min()) * third
            p_pad = gp
        else:                                          # its underside 1 mm above the pads' lower end
            centre_local = centre_local + o.max() * third
            p_pad = gp + a * (self.PAD_HALF - 0.001)
        self._set_pose(it, p_pad - R @ centre_local, R)
        # finger positions with the pad faces on the utensil, and a target HOLD_N / kp further in
        dof = int(g.dof)
        idx = list(range(hand.n_dofs))[-dof:]
        q = np.abs(_np(hand.get_dofs_position()).reshape(-1)[-dof:])
        sep = float(np.linalg.norm(pads[1] - pads[0]))
        thick = float(np.abs((_np(hand.get_link(g.tactile_links[0]).get_AABB()).reshape(-1, 2, 3)[0] @ c)
                             @ np.array([-1.0, 1.0])))
        q_c = sep - 2 * float(q.mean())
        q_touch = max(0.0, (width + thick - q_c) / 2)
        q_tgt = max(0.0, q_touch - self.HOLD_N / float(self.GRIP_KP))
        sign = np.sign(_np(g.q_hi)[-dof:] + _np(g.q_lo)[-dof:])
        pos = torch.tensor(sign * q_touch, dtype=torch.float32, device=self.device)
        tgt = torch.tensor(sign * q_tgt, dtype=torch.float32, device=self.device)
        hand.set_dofs_position(pos, idx, zero_velocity=True)
        hand.control_dofs_position(tgt, idx)
        self._untouched_s[self.items.index(it)] = 0.0  # in the hand from the start: as built (CONDITIONING)
        self._set_contact_params(self._untouched_s < TOUCH_HOLD_S)
        self._run(0.2)

    def _lying_pin_x(self, it: Item, loc: np.ndarray, across: np.ndarray, down: np.ndarray) -> float:
        """Where along a lying utensil (body x) the pads go: the place nearest its centre of mass where the part of
        it between the pads is at most PIN_WIDTH wide and nothing of it under the fingers, down to the fingertips, is
        wider.  A spoon's centre of mass is in its bowl: pinched in the middle of its length it turned 54 deg in the
        pads within 3 s, and pinched where only the pads were clear of the bowl, the bowl hanging below the handle
        met a fingertip (37 N on that finger against 3 N on the other)."""
        com = getattr(it.entity.base_link, "inertial_pos", None)
        com_x = 0.0 if com is None else float(_np(com).reshape(-1)[0])
        x, s, o = loc[:, 0], loc @ across, loc @ down
        best = None
        for xp in np.arange(float(x.min()) + self.PAD_HALF_W, float(x.max()) - self.PAD_HALF_W + 1e-9, 0.002):
            pad = np.abs(x - xp) < self.PAD_HALF_W
            if not pad.any():
                continue
            lo, hi = float(s[pad].min()), float(s[pad].max())
            if hi - lo > self.PIN_WIDTH:
                continue
            tips = float(o[pad].max()) + 0.001 + self.TIP_BELOW_PAD      # its underside is 1 mm over the pads' end
            under = (np.abs(x - xp) < self.FINGER_HALF_W) & (o < tips)
            if float(s[under].min()) < lo - self.FRAME_RECESS or float(s[under].max()) > hi + self.FRAME_RECESS:
                continue
            if best is None or abs(xp - com_x) < abs(best - com_x):
                best = float(xp)
        return 0.5 * float(x.min() + x.max()) if best is None else best

    def _update_stages(self) -> None:
        b, it = self.bins[0], self.held_item
        P = self.to_bin(b, self.lowest(it))[0]
        over = abs(P[0]) < b.geom.outer[0] and abs(P[1]) < b.geom.outer[1]
        self.reach_stage(1, self._flag(over))
        inside = self.in_bin(it, b)
        self.reach_stage(2, self._flag(inside))
        self.reach_stage(3, self._flag(inside and self.robot_stopped() and self.robot_released()))

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {"target_in_bin": self._flag(self.in_bin(self.held_item, self.bins[0])), **self._robot_checks()}


class _Sort(_Placing):
    """A pile of mixed parts sorted into bins, one type per bin."""

    PILE_BIN = False             # the pile stands in a bin (bins[0]) rather than on the table

    def sorting_bins(self) -> list[Bin]:
        return self.bins[1:] if self.PILE_BIN else self.bins

    def kind_of(self, it: Item) -> str:
        return it.token

    def _scene_spec(self):
        bins, spec = self.layout_spec()
        self.STAGES = tuple(f"{k} of {len(spec)} sorted" for k in range(1, len(spec) + 1)) + (
            "robot stopped and released",)
        return bins, spec

    def layout_spec(self):
        raise NotImplementedError

    def _sorted(self) -> dict:
        sb = self.sorting_bins()
        where = {it.label: next((k for k, b in enumerate(sb) if self.in_bin(it, b)), -1) for it in self.active()}
        types: dict[int, set] = {}
        for it in self.active():
            if where[it.label] >= 0:
                types.setdefault(where[it.label], set()).add(self.kind_of(it))
        bins_of: dict[str, set] = {}
        for it in self.active():
            bins_of.setdefault(self.kind_of(it), set()).add(where[it.label])
        return {"where": where, "all": all(v >= 0 for v in where.values()),
                "one_type_per_bin": all(len(s) == 1 for s in types.values()),
                "each_type_in_one_bin": all(len(s) == 1 and -1 not in s for s in bins_of.values())}

    def _update_stages(self) -> None:
        st = self._sorted()
        good = [it for it in self.active() if st["where"][it.label] >= 0]
        for k in range(1, len(good) + 1):
            self.reach_stage(k, self._flag(True))
        n = len(self.active())
        if st["all"] and st["one_type_per_bin"] and st["each_type_in_one_bin"]:
            self.reach_stage(n + 1, self._flag(self.robot_stopped() and self.robot_released()))

    def _criteria(self) -> dict[str, torch.Tensor]:
        st = self._sorted()
        return {"all_sorted": self._flag(st["all"]), "one_type_per_bin": self._flag(st["one_type_per_bin"]),
                "each_type_in_one_bin": self._flag(st["each_type_in_one_bin"]), **self._robot_checks()}


@register_cb_task
class SortUtensils(_Sort):
    """Sort utensils (website task C04, paper Table C2 task 4; long-horizon).

    A tight pile of mixed utensils is placed in the workspace or a storage bin in the workspace.  Sort the utensils
    and place different types of utensils into their corresponding storage bins.  Being able to hold multiple utensils
    simultaneously will greatly increase task completion efficiency.

    No name tokens (the website lists no variations).  The scene follows the task's photo: a vertical bin holding
    the pile, and four empty vertical bins, one per utensil type.  The pile is PILE utensils, two of each type (the
    photo does not give a count; two per type makes every sorting bin take more than one utensil), dropped in as
    ContactBench fills its mixed bin.  The pile bin stands 0.42 m in front of the robot's base, the four sorting bins
    in a row 0.62 m in front of it, 0.12 m apart; each bin is jittered by up to +-2 cm and +-10 deg (the paper samples
    each object in a 0.15 m square; five bins sampled independently there would overlap).  Long axes towards the
    robot, as ContactBench stands its vertical bin.

    The start is handed over at rest (``START_REST``, ``_start_at_rest``).

    Success: every utensil is in one of the sorting bins (ContactBench's in-bin test, ``all_sorted``), no bin holds
    two types (``one_type_per_bin``), all utensils of a type share one bin (``each_type_in_one_bin``: "its
    corresponding bin"), the robot has stopped (``robot_stopped``) and touches neither the utensils nor the bins
    (``robot_released``).
    """

    TASK = "sort_utensils"
    NAME = "Sort utensils"
    WEB_ID, PAPER_ID = "C04", "C2.4"
    SKILLS = ("Grasping Thin or Small Objects", "Grasping Multiple Objects", "Grasping from Clutter",
              "Placing under Constraints")
    SUCCESS_CRITERION = ("The robot movement stops after sorting every utensil in the pile into its corresponding "
                         "bin. Only utensils of the same type should be in the same bin. The robot should not remain "
                         "in contact with the task objects.")
    HORIZON = 6620               # control steps (331 s: 1.5 x the slowest validation success, 4413 steps (220.65 s))
    START_REST = True            # the start is handed over at rest (``_start_at_rest``)
    PILE_BIN = True
    PILE = 8
    PILE_XY = (0.42, 0.0)
    SORT_XY = tuple((0.62, y) for y in (-0.18, -0.06, 0.06, 0.18))
    JITTER = (0.02, 10.0 * DEG)

    def layout_spec(self):
        cnt = {u: self.PILE // len(UTENSILS) for u in UTENSILS}
        return ["utensil_bin_vertical"] * 5, stored_spec(cnt)

    def kind_of(self, it: Item) -> str:
        return it.kind

    def _make_start(self) -> dict:
        rep = {"bins": [self.place_bin(b, xy, 0.5 * math.pi, *self.JITTER)
                        for b, xy in zip(self.bins, (self.PILE_XY, *self.SORT_XY), strict=True)]}
        rep.update(self._fill_bin(self.bins[0], self.items, "standing"))
        return rep


@register_cb_task
class SortFasteners(_Sort):
    """Sort fasteners (website task C05, paper Table C2 task 5; long-horizon).

    A tight pile of mixed fasteners is placed in the workspace or a storage bin in the workspace.  Sort the fasteners
    and place different types of fasteners into their corresponding storage bins.  Being able to hold multiple
    fasteners simultaneously will greatly increase task completion efficiency.

    No name tokens (the website lists no variations).  The scene follows the task's photo and video
    (sort_screws_and_nuts): a pile of screws and nuts on the table and two fastener bins.  The pile is PILE_SCREWS
    6.5-revolution screws and PILE_NUTS nuts (the photo does not give a count), dropped one at a time in uniformly
    random orientations over a PILE_R disc, each 2 mm above the parts already there, so they come to rest on and
    against each other.  The pile is 0.44 m in front of the robot's base, the two bins 0.62 m in front and 0.10 m to
    either side, their length across the robot's view; the pile and each bin are jittered by up to +-2 cm and +-10 deg.

    The start is handed over at rest (``START_REST``, ``_start_at_rest``).

    Success: every fastener is in one of the bins (``all_sorted``), no bin holds both types (``one_type_per_bin``),
    each type is in one bin (``each_type_in_one_bin``), the robot has stopped (``robot_stopped``) and touches neither
    the fasteners nor the bins (``robot_released``).
    """

    TASK = "sort_fasteners"
    NAME = "Sort fasteners"
    WEB_ID, PAPER_ID = "C05", "C2.5"
    SKILLS = ("Grasping Thin or Small Objects", "Grasping Multiple Objects", "Grasping from Clutter",
              "Placing under Constraints")
    SUCCESS_CRITERION = ("The robot movement stops after sorting every fastener in the pile into its corresponding "
                         "bin. Only fasteners of the same type should be in the same bin. The robot should not remain "
                         "in contact with the task objects.")
    HORIZON = 3876               # control steps (194 s: 1.5 x the slowest validation success, 2584 steps (129.20 s))
    START_REST = True            # the start is handed over at rest (``_start_at_rest``)
    PILE_SCREWS, PILE_NUTS = 4, 4
    PILE_XY, PILE_R = (0.44, 0.0), 0.02
    SORT_XY = ((0.62, -0.10), (0.62, 0.10))
    JITTER = (0.02, 10.0 * DEG)

    def layout_spec(self):
        toks = cycle(("l6p5", "nut"), self.PILE_SCREWS + self.PILE_NUTS)
        return ["fastener_bin"] * 2, [(FASTENERS[t][0], t) for t in toks]

    def _make_start(self) -> dict:
        r = self._rng
        rep = {"bins": [self.place_bin(b, xy, 0.5 * math.pi, *self.JITTER)
                        for b, xy in zip(self.bins, self.SORT_XY, strict=True)]}
        c = (self.PILE_XY[0] + r.uniform(-self.JITTER[0], self.JITTER[0]),
             self.PILE_XY[1] + r.uniform(-self.JITTER[0], self.JITTER[0]))
        order = [self.items[i] for i in r.permutation(len(self.items))]
        rep.update(self._pile(order, c, self.PILE_R))
        rep["pile_xy"] = [round(float(v), 4) for v in c]
        return rep
