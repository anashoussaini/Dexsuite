"""ContactBench long-horizon task C01: the kit's toy block assembled from its two halves with two screws and two nuts.

``cb_assemble_toy_block``  Assemble toy block (website task C01, paper Table C2, first row).

    On the table: the kit's toy block in its two halves (the bottom half on its lower face, the hex pockets down; the
    top half standing on its two tabs), two of the kit's fastener bins, free on the table (three 6.5-revolution
    screws in one, three nuts in the other) and the kit's Allen key, screwdriver and wrench (the website's tools; the kit's own wrench
    file, not the wrench tasks' planar-jaw rebuild: no nut is turned here, and its 38 pieces lying flat on the table
    made 177 of the start's 440 contacts, against about 110 for the kit's 16: the solver's no-slip pass costs the
    square of the contact count, 70 against 34 ms a physics step).  Stand two nuts on the table, put the bottom
    half over them, a nut in each hex pocket, and press it onto the table (the paper's Velcro); put the top half on
    it, its tabs in the bottom half's notches; put a screw through each hole and start it on its nut; tighten both
    with a tool; let go and move away.  No name tokens (the website lists no variations).

    Success (the paper's criterion, split into checks):
    * ``bottom_half_fixed_on_table``: the bottom half's Velcro switch has fired (it lay flat on the table, pressed);
    * ``nuts_in_both_pockets``: each pocket captured a nut when the half was fixed;
    * ``top_half_on_bottom_half``: the top half sits on the bottom half in the assembled pose, within 0.5 mm and
      1 deg (the tabs leave it 0.25 mm in the notches, the holes 0.30 mm round the screws), either way round (the
      halves are the same turned half a turn about their z axis);
    * ``top_half_held_by_both_screw_heads``: both screws on their thread and seated, each head at most 0.2 mm above
      the top half's face round its hole (the top half cannot come off);
    * ``both_screws_tightened``: each screw seated after a seating torque of at least 24 mN m through a tool (the
      screw tasks' test, website tasks 13 and 15);
    * ``robot_released_block``: no contact above 0.05 N between the robot, or a tool it holds, and the block (the
      halves, the screws and the nuts in it);
    * ``robot_stopped``: the grasp point under 5 mm/s and every arm joint under 0.05 rad/s for the last second.

THE HALVES (``scripts/assets/contactbench/toy_block_halves.py``).  The kit's block is one body; here each half is a
body of its own with the kit's convex pieces cut by the CAD's screw holes (r 5.25 mm) and hex pockets (16.0 mm across
the flats, a 1 mm chamfer at the mouth): the kit's pieces stood into the holes down to 4.73 mm from the axis (the
screw's thread reaches 4.95 mm) and into the pockets down to 7.25 mm (the nut's flats are 7.75 mm out).  The kit's
block mass is split by the halves' volumes (10.89 and 11.29 g).  Both halves keep the kit block's frame, so the
assembled block has both at the same pose.

THE VELCRO SWITCH.  The paper fixes the assembly block on its board with Velcro (Sec. V-A: "so they can be fixed at
any location on the board ... lets a single robot arm perform tasks that would otherwise require a second arm to
stabilize the object").  Here the bottom half is a free body with the kit's contact model until it is placed: a
pocket that misses its nut lands on the nut and the half does not lie flat.  After each physics step, when the free
half lies flat on the table (its lower face within 0.5 mm of the table top, tilted less than 1 deg) and the table's
contact force on it, directly and through the nuts standing in its pockets (the kit's nut is 0.023 mm taller than the
pocket is deep: pressed down over its nuts, the half rests on them), is at least 3 N (0.11 N of it its weight) for
0.2 s, a fixed copy of the half takes its place
(the same pose: no jump) and the free half is parked.  The robot may still be touching it (it is pressing it down).
The switch fires once: a half fixed in the wrong place stays there, and the episode has failed.

THE NUTS' CAPTURE.  When the half is fixed, each pocket takes the free nut inside it: its axis within 0.30 mm of the
pocket's (the hexagons' clearance is 0.25 mm a side), tilted less than 1 deg, its flats within 6 deg of the pocket's
(the hexagon lets the nut turn 5.5 deg in it) and its top face between 0.5 mm below the pocket's ceiling and 0.1 mm
above it (the kit's nut is 0.023 mm taller than the pocket is deep).  A fixed copy of the nut takes its pose (no jump)
and the free nut is parked; a nut lying the other way up is put in turned 180 deg about its x axis, through two of its
corners: the hexagon maps onto itself (the copy's outline is the free nut's), its thread is the same hand either way.  The half's walls and ceiling hold a nut in its pocket
against turning and lifting, the table under it against falling: in the fixed half it stays where it is.  A nut
outside its pocket when the half is fixed stays free; that pocket stays empty, the screw has nothing to start on and
the episode has failed.

STARTING THE SCREWS: the threads family's thread start (``threads.ThreadStart``, website task 21's), the captured
nut its static part.  The pair is the kit's installed screw (``cb.installed("toy_assembly_block", "",
"screw-l6p5")``) re-rooted at the nut (``toy_assembly_block.c01-nut-screw-l6p5.xml``): the kit's slide, hinge and
helix, lead, seat and thread friction.  Each hole has its own copies (the static nut, the installed pair) and takes
as its free part whichever free screw stands in it; the capture's conditions and pose changes are the threads
module's.  The free screws are the pair's moving body on a free joint (``pair_copies``).

TIGHTENING.  On its thread a screw carries the kit's screw friction (``cb.ThreadFriction``); its seat is the slide's
lower limit, the kit's: the head on the top face at the kit's pose of the nut in the block.  Standing on the table,
the nut sits 0.035 mm higher in the block than in that pose, so a seated head stands up to 0.035 mm above the top
half's face: the top half is held between the heads and the bottom half (the seat itself carries the screw's load,
the kit's 1e6 N/m against about 1e4 N/m for a contact of the 1.6 g screw).  The torque through a tool is that of the
contacts of the tools on the screw about its axis.

CONTACTS.  A free part meets the table through the convex hull of its collision pieces alone (one more geom,
``TableHull``: the screw one for its head and one for its shank): a part meets a plane at its hull's vertices, the
same contacts as its pieces' and fewer of them (the solver's cost grows with their square).  Genesis applies an
MJCF entity's contype/conaffinity between its own bodies only; every entity here but the robot is made to apply them
between entities too, the robot keeps its own (its pads' 0/1 meet the parts' 6/7 pieces through that), so the pairs
of the robot's geoms with the hulls and the halves' slabs are taken out of the collider's pair table after the build
(``_robot_off``): the robot meets the pieces, not the hulls (a bin's closes its top, the Allen key's its bend).  The
halves meet on their mating faces through their slabs, not their skins (``toy_block_halves.py``): the top half
seated on the bottom half makes 10-15 contacts, and the scene's physics step takes 14-16 ms against 11-12 ms with the
top half lifted clear (between the kit's cut pieces: 635 contacts, the constraint solver alone 180 ms a physics step).

PARKED PARTS.  The free parts not in use (the spare screw and nut before their fill, a part the fill left out, a free
half, nut or screw while its fixed copy stands in for it) wait off the table, 3 m out, floating with their weight
compensated (Genesis's per-entity gravity compensation, set when a part is parked and cleared when it is put back),
touching nothing.

THE BINS are free bodies on the table (the kit's ``fastener_bin.xml`` on a free joint, its mass and collision pieces
the kit's; the paper does not say how they are fixed).  With three fasteners in a bin they lie on its floor, their
tops 7-10 mm up, and the UMI's fingers (their collision hulls 25 mm thick, 33 mm wide) reach no lower than about
12 mm above a fastener bin's floor (the bins family's notes, task 03): no pinch on a part in the bin keeps clear of
its walls.  A free bin can be picked up and emptied onto the table.

THE START.  The scene is made by physics before the episode (the bins family's fills, ``bins.BinTask``): the bins at
the fastener sort's places (``(0.62, -0.10)`` and ``(0.62, 0.10)``, +-20 mm, 90 +- 10 deg), the screws and then the
nuts dropped into them one at a time in random orientations; the halves and the tools laid at rest at their places,
each drawn +-15 mm and +-15 deg about it (the paper draws each object's pose in a 0.15 m square on the board; the
parts here need a place each to not lie on each other): the halves at (0.36, -+0.19), the Allen key at (0.36, 0.27),
the screwdriver at (0.46, -0.26) its tip toward the robot, the wrench at (0.46, 0.26); clear of each other, of the
bins, of the table beside each bin on its outer side (where it can be emptied), of the place in front of the robot
where the block is put together and of the paths of the hand's palm (``REACH_KEEPOUT``).  The robot starts at its
home pose, the gripper open.  The copies not in
use wait off the table: the fixed ones in the air behind the robot, each at a place of its own, the free ones on the
floor.

HORIZON.  12756 control steps (637.8 s at 20 Hz).  The paper's rollouts stop at 60 s; ContactBench has no simulation of
the task.  The expert's stages: see the tools family's notes (``docs/contactbench_tasks/tools.md``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import _CACHE, TABLE_Z, Part, register_cb_task
from dexsuite.environments.single.contactbench.bins import (
    BIN_SURFACE_SPACING, PARK_XY, SURFACE_SPACING, VERTS_PER_PART, Bin, Item, _np, _Placing, _polys_within, bin_geom,
    mat_quat, quat_mat, rot)
from dexsuite.environments.single.contactbench.threads import (
    RELEASE_HYST, START_BAND, PairCopy, PairGeometry, ThreadStart, pair_copies, rot_angle, rz)
from dexsuite.environments.single.contactbench.tools import NUT_HALF, SEAT_TORQUE_MIN
from dexsuite.utils import contactbench as cb

MM = 1e-3
DEG = math.pi / 180.0

SCREW = "l6p5"                    # the kit's 6.5-revolution screw (its default variant)
N_SCREWS, N_NUTS = 3, 3           # in their bins: one spare each
BLOCK_FILES = {"bottom": "toy_assembly_block.c01-bottom.xml", "bottom_fixed": "toy_assembly_block.c01-bottom-fixed.xml",
               "top": "toy_assembly_block.c01-top.xml", "pair": "toy_assembly_block.c01-nut-screw-{}.xml"}
TOOLS = ("allen_key", "screwdriver", "wrench")

# the halves' frame (the kit block's: CAD (0, 0, 10.25 mm))
HOLE_X = (0.025, -0.025)          # m, the holes' and the pockets' axes
FRAME_Z = 0.00975                 # m, the frame above the bottom half's lower face (CAD z 0.5 mm)
POCKET_TOP = -0.00275             # m, the pockets' ceiling (CAD z 7.5 mm)
TOP_FACE = 0.00975                # m, the top half's face (CAD z 20 mm)
NUT_IN_BLOCK_Z = -0.006286439     # m, the nut's centre in the kit's installed pairs (block frame)

# the Velcro switch
FLAT_Z = 0.5 * MM                 # the lower face within this of the table top
FLAT_TILT = 1.0 * DEG
PRESS_N = 3.0                     # N, the table's contact force on the half ...
PRESS_T = 0.2                     # s ... for this long

# the nuts' capture
NUT_AXIS_TOL = 0.30 * MM
NUT_TILT_TOL = 1.0 * DEG
NUT_FLAT_TOL = 6.0 * DEG
NUT_DEEP = 0.5 * MM               # its top this far below the pocket's ceiling at most ...
NUT_PROUD = 0.1 * MM              # ... and this far above it
FLIP = np.diag([1.0, -1.0, -1.0])  # 180 deg about the nut's x axis (a corner): the hexagon onto itself

# the checks
ASSEMBLED_POS = 0.5 * MM
ASSEMBLED_ROT = 1.0 * DEG
HEAD_GAP = 0.2 * MM
TOUCH_N = 0.05                    # N, contact (the robot or a tool it holds on the block, a tool on a screw)
HOLD_N = 0.5                      # N, the robot holds a tool
SEAT_NEAR = 0.5 * MM              # a screw's slide this close to the seat: its tool torque is read
STOP_SPEED = 0.005                # m/s, the grasp point (low-passed over SPEED_TC)
STOP_JOINT_SPEED = 0.05           # rad/s, every arm joint
STOP_TIME = 1.0                   # s
SPEED_TC = 0.05                   # s

# the start: places on the table (x, y, yaw), each drawn +-PLACE_XY, +-PLACE_YAW
BIN_XY = ((0.62, -0.10), (0.62, 0.10))      # the screws' bin, the nuts' bin (the fastener sort's places)
BIN_JITTER = (0.02, 10.0 * DEG)
PLACES = {"bottom": (0.36, -0.19, 0.0), "top": (0.36, 0.19, 0.0), "allen_key": (0.36, 0.27, 0.0),
          "screwdriver": (0.46, -0.26, math.pi), "wrench": (0.46, 0.26, 0.0)}
PLACE_XY = 0.015
PLACE_YAW = 15.0 * DEG
CLEAR_MARGIN = 0.010              # m, between the footprints
ASSEMBLY_KEEPOUT = (0.45, 0.58, -0.06, 0.06)   # m, world x0 x1 y0 y1: the block is put together here
# kept clear (world x0 x1 y0 y1): beside each bin on its outer side, where it can be emptied; in front of the bins,
# where the hand's palm passes as it takes a bin from the robot's side (the UMI's palm is 200 mm across its closing
# axis and reaches 32 mm below the grasp point); in front of the block's place, where the palm passes as the hand
# holds a screw over a hole from the robot's side
SPILL_KEEPOUT = ((0.56, 0.70, -0.30, -0.15), (0.56, 0.70, 0.15, 0.30))
REACH_KEEPOUT = ((0.42, 0.56, -0.22, 0.22), (0.30, 0.42, -0.13, 0.13))
# the parts not in use: the free ones float weightless (their gravity compensated) off the table, out of reach and
# touching nothing (resting on the floor, as the bin tasks park theirs, their 400-odd floor contacts cost more than
# the rest of the scene); the fixed copies in the air behind the robot, each at its own place
PARK_Z = TABLE_Z - 0.40
PARKED_X = 2.0                    # m: a free part this far out is parked
PARK_FIXED_HALF = (-1.0, 0.0, -0.40)
PARK_STATIC = ((-1.0, -0.6, -0.40), (-1.0, -0.8, -0.40))
PARK_PAIR = ((-1.0, 0.6, -0.40), (-1.0, 0.8, -0.40))


# the table's contact through the free parts' hulls (module docstring, THE TABLE'S CONTACTS)
TABLE_BITS = (8, 1)               # the table's contype, conaffinity (the robot's and the copies' 1/1 still meet it)
PIECE_BITS = (6, 7)               # a free part's collision pieces: everything (the kit's pairs' 2/3 and 4/5 too) but
                                  # the table
HULL_BITS = (0, 8)                # a free part's convex hull: the table alone
SKIN_TAG, SLAB_TAG = "_skin", "_slab"   # the halves' skin pieces and slabs: their files' bits (toy_block_halves.py)
SLAB_BITS = ((16, 32), (32, 16))  # the bottom half's slabs, the top half's: each other alone
SCREW_HEAD_UNDER = 0.00473        # m, the screw's head from here up (body z, its collision pieces)
HULL_TOOLS = ("allen_key", "wrench")   # the tools with a hull (the screwdriver's 4 pieces meet the table as
                                       # they are)


def _mesh_verts(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".obj":
        return np.array([[float(t) for t in ln.split()[1:4]] for ln in path.read_text().splitlines()
                         if ln.startswith("v ")])
    import trimesh

    return np.asarray(trimesh.load(path, force="mesh").vertices, float)


def _write_hull_obj(path: Path, V: np.ndarray) -> None:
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


class TableHull:
    """A free part's file with its table contact through the convex hull of its collision pieces (module docstring):
    a copy of ``inner``'s file in the families' cache, its pieces' contype/conaffinity PIECE_BITS and one more geom,
    the pieces' convex hull in the body frame, HULL_BITS, with the pieces' contact parameters and no mass (the
    file's inertial is explicit).  Everything else is ``inner``'s."""

    def __init__(self, inner, split=None):
        self.__dict__["inner"] = inner
        self.__dict__["split"] = split           # piece (body-frame vertices) -> its hull's key (one hull if None)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def file(self, role: str | None = None):
        import xml.etree.ElementTree as ET

        src = Path(self.inner.file(role)).resolve()
        root = ET.parse(src).getroot()
        comp = root.find("compiler")
        meshdir = (src.parent / comp.get("meshdir", "")).resolve()
        comp.set("meshdir", str(meshdir))
        if comp.get("inertiafromgeom") != "false":
            raise ValueError(f"{src}: the hull must not add mass (inertiafromgeom is not false)")
        asset = root.find("asset")
        meshes = {m.get("name"): m for m in asset.findall("mesh")}
        body = root.find("worldbody").find("body")
        if body.find("body") is not None or body.find("inertial") is None:
            raise ValueError(f"{src}: one body with an explicit inertial expected")
        pts, ref = {}, None
        for g in body.findall("geom"):
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                continue                                   # visual
            if g.get("type") != "mesh":
                raise ValueError(f"{src}: collision geom {g.get('name')} is not a mesh")
            if SLAB_TAG in (g.get("name") or ""):
                continue                                   # a half's slab: inside its pieces' hull, its bits its own
            m = meshes[g.get("mesh")]
            scale = np.array([float(x) for x in (m.get("scale") or "1 1 1").split()])
            V = _mesh_verts(meshdir / m.get("file")) * scale
            q = np.array([float(x) for x in (g.get("quat") or "1 0 0 0").split()])
            t = np.array([float(x) for x in (g.get("pos") or "0 0 0").split()])
            W = V @ quat_mat(q / np.linalg.norm(q)).T + t
            key = 0 if self.__dict__["split"] is None else self.__dict__["split"](W)
            pts.setdefault(key, []).append(W)
            if SKIN_TAG not in (g.get("name") or ""):     # a half's skin piece keeps its file's bits
                g.set("contype", str(PIECE_BITS[0]))
                g.set("conaffinity", str(PIECE_BITS[1]))
            ref = g if ref is None else ref
        out_dir = _CACHE / "c01"
        out_dir.mkdir(parents=True, exist_ok=True)
        attrs = {k: ref.get(k) for k in ("friction", "solimp", "solref", "condim", "margin", "gap", "priority")
                 if ref.get(k) is not None}
        for j, key in enumerate(sorted(pts)):
            hull = out_dir / f"{src.stem}.table-hull{j}.obj"
            _write_hull_obj(hull, np.vstack(pts[key]))
            ET.SubElement(asset, "mesh", {"name": f"c01_table_hull{j}", "file": str(hull)})
            ET.SubElement(body, "geom", {"name": f"{body.get('name')}_table_hull{j}", "type": "mesh",
                                         "mesh": f"c01_table_hull{j}", "contype": str(HULL_BITS[0]),
                                         "conaffinity": str(HULL_BITS[1]), "group": "4", "rgba": "0 0 0 0", **attrs})
        out = out_dir / f"{src.stem}.table-hull.xml"
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        ET.ElementTree(root).write(tmp)
        os.replace(tmp, out)
        return out


def _samples_without(ent, local_verts: np.ndarray, spacing: float, skip: set) -> tuple[np.ndarray, np.ndarray]:
    """The bins family's surface samples of an entity (``bins._surface_samples``) without the geoms ``skip``; and
    the mask of the vertices kept."""
    rng = np.random.default_rng(0)
    keep = np.ones(len(local_verts), bool)
    for g in ent.geoms:
        if g.idx in skip:
            k0 = g.vert_start - ent.vert_start
            keep[k0:k0 + g.n_verts] = False
    pts = [local_verts[keep]]
    for g in ent.geoms:
        if g.idx in skip:
            continue
        k0 = g.vert_start - ent.vert_start
        V = local_verts[k0:k0 + g.n_verts]
        F = np.asarray(g.init_faces)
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
    return np.vstack(pts), keep


@dataclass(frozen=True)
class FreeBinFile(cb.Variant):
    """The kit's fastener bin on a free joint: its file with a ``<freejoint>`` added to its body, written to the
    families' file cache (the meshes stay where they are)."""

    def file(self, role: str | None = None):
        import xml.etree.ElementTree as ET

        src = (cb.ROOT / self.asset / self.entry["files"][self.asset]).resolve()
        root = ET.parse(src).getroot()
        comp = root.find("compiler")
        comp.set("meshdir", str((src.parent / comp.get("meshdir", "")).resolve()))
        body = root.find("worldbody").find("body")
        body.insert(0, ET.Element("freejoint", {"name": f"{self.asset}_free"}))
        out = _CACHE / src.parent.name / (src.stem + ".c01-free.xml")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        ET.ElementTree(root).write(tmp)
        os.replace(tmp, out)
        return out


@dataclass(frozen=True)
class BlockFile(cb.Variant):
    """A file of the toy block's directory (the C01 halves and pairs, ``toy_block_halves.py``)."""

    path: str = ""

    def file(self, role: str | None = None):
        return cb.ROOT / self.asset / self.path


def angle_mod(a: float, period: float) -> float:
    """``a`` wrapped into [-period / 2, period / 2)."""
    return (a + 0.5 * period) % period - 0.5 * period


# ── the thread start of one hole ──────────────────────────────────────────────────────────────────────────────────
class HoleThread(ThreadStart):
    """The thread start of one of the block's holes (module docstring): the threads family's ThreadStart with the
    nut captured in the pocket as its static part, armed once the pocket has its nut; its free part is whichever free
    screw stands in the hole (``AssembleToyBlock.screw_candidates``); its copies wait at places of their own."""

    def __init__(self, env: AssembleToyBlock, k: int, static: Part, pair: Part, hook: cb.ThreadFriction,
                 geo: PairGeometry):
        super().__init__(env, static, env.screws[0].part, pair, hook, geo)
        self.k = k
        self.park_static, self.park_pair = np.asarray(PARK_STATIC[k], float), np.asarray(PARK_PAIR[k], float)
        self.armed = False
        self.screw: Item | None = None            # the free screw on the thread (or last on it)
        self.watched: Item | None = None          # a free screw read after every step (``st``) for a controller

    def reset(self, envs_idx=None, pos=None, quat=None) -> None:
        idx = np.arange(self.B)
        self.set_fixture(idx, np.tile(self.park_static, (self.B, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (self.B, 1)))
        self.engaged[idx] = False
        self.z_capture[idx], self.q_capture[idx] = self.z_top, 0.0
        self.captures[idx], self.releases[idx] = 0, 0
        self.jump_mm[idx], self.jump_deg[idx] = 0.0, 0.0
        self.probe_tau[idx] = 0.0
        self.set_pose(self.pair.entity, np.tile(self.park_pair, (self.B, 1)), self.S_quat[idx], idx)
        self.set_pose(self.static.entity, np.tile(self.park_static, (self.B, 1)), self.S_quat[idx], idx)
        self.set_q(np.zeros(self.B), idx)
        self.armed, self.screw, self.watched = False, None, None
        self.st = {}

    def arm(self, pos, quat) -> None:
        """The pocket has captured its nut: the static copy at the nut's pose, the thread axis from it."""
        idx = np.arange(self.B)
        self.set_fixture(idx, np.tile(pos, (self.B, 1)), np.tile(quat, (self.B, 1)))
        self.set_pose(self.static.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.armed = True

    def post_step(self) -> None:
        """Each candidate screw read and tested for the capture; once engaged, the installed pair read and tested for
        the release.  ``st`` is left on the screw on the thread, or else on the ``watched`` screw (if not parked)."""
        if not self.armed:
            return
        if not self.engaged.all():
            cands = self.env.screw_candidates(self)
            for it in cands:
                self.free = it.part
                self.read()
                c = self.capture_conditions()
                if c["all"].any():
                    self.screw = it
                    self.engage(c["all"], c["q_star"])
                    self.read()
                    return
            w = self.watched
            if w is not None and not self.env.parked(w) and (not cands or cands[-1] is not w):
                self.free = w.part
                self.read()
            return
        self.read()
        z = float(self.st["pair_z"][0])
        if z >= min(float(self.z_capture[0]) + self.L * RELEASE_HYST, self.z_top - 1e-5):
            self.free = self.screw.part
            self.release(self.engaged.copy())
            self.read()

    def engage(self, mask: np.ndarray, q_star: np.ndarray) -> None:
        """ThreadStart's switch, the static copy and the free screw parked at their own places."""
        idx = np.flatnonzero(mask)
        st, r = self.st, self.st["rel"]
        n = len(idx)
        self.set_pose(self.pair.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_q(q_star[idx], idx, st["free_omega"][idx])
        self.set_pose(self.static.entity, np.tile(self.park_static, (n, 1)), self.S_quat[idx], idx)
        self.env.park_item(self.screw)
        self.hook.reset(envs_idx=idx if self.batched else None)
        e = r["z"][idx] - self.L * q_star[idx]
        self.jump_mm[idx] = np.hypot(r["radial"][idx], e) / MM
        self.jump_deg[idx] = rot_angle(np.swapaxes(rz(q_star[idx]), -1, -2) @ r["R"][idx]) / DEG
        self.engaged[idx] = True
        self.z_capture[idx] = self.L * q_star[idx]
        self.q_capture[idx] = q_star[idx]
        self.captures[idx] += 1

    def release(self, mask: np.ndarray) -> None:
        """ThreadStart's reverse switch, the installed pair parked at its own place."""
        idx = np.flatnonzero(mask)
        st = self.st
        n = len(idx)
        self.env.unpark(self.screw)
        self.set_pose(self.free.entity, st["link_pos"][idx], st["link_quat"][idx], idx)
        qd, d = st["pair_qd"][idx], self.axis_d[idx]
        v = np.concatenate([d * (self.L * qd)[:, None], d * qd[:, None]], -1)
        self.free.entity.set_dofs_velocity(self._t(v), list(range(6)), envs_idx=self._ei(idx))
        self.set_pose(self.static.entity, self.S_pos[idx], self.S_quat[idx], idx)
        self.set_pose(self.pair.entity, np.tile(self.park_pair, (n, 1)), self.S_quat[idx], idx)
        self.set_q(np.zeros(n), idx)
        self.hook.reset(envs_idx=idx if self.batched else None)
        self.engaged[idx] = False
        self.z_capture[idx] = self.z_top
        self.releases[idx] += 1
        self.env._view_key = None


# ── the Velcro ───────────────────────────────────────────────────────────────────────────────────────────────────
class Velcro:
    """The bottom half's Velcro switch and the nuts' capture (module docstring), after every physics step."""

    def __init__(self, env: AssembleToyBlock):
        self.env = env
        self.reset()

    def reset(self, envs_idx=None) -> None:
        self.fired = False
        self.t_press = 0.0
        self.press_n = 0.0
        self.report: dict = {}

    def pre_step(self) -> None:
        pass

    def post_step(self) -> None:
        if self.fired:
            return
        env = self.env
        p, R = env.free_half_pose()
        lift, tilt = env.lie_of(p, R)
        if abs(lift) > FLAT_Z or tilt > FLAT_TILT:
            self.t_press = 0.0
            return
        self.press_n = env.half_table_force()
        self.t_press = self.t_press + env.SIM_DT if self.press_n >= PRESS_N else 0.0
        if self.t_press >= PRESS_T - 1e-9:
            self.report = env.fix_bottom_half(p, R)
            self.fired = True


# ── the task ─────────────────────────────────────────────────────────────────────────────────────────────────────
@register_cb_task
class AssembleToyBlock(_Placing):
    """Assemble toy block (module docstring)."""

    TASK = "assemble_toy_block"
    NAME = "Assemble toy block"
    WEB_ID, PAPER_ID = "C01", "C2.1"
    SKILLS = ("Grasping Thin or Small Objects", "Grasping from Clutter", "In-hand Repositioning",
              "Insertion and Alignment", "Extrinsic Contact Control")
    SUCCESS_CRITERION = ("The robot movement stops after fully assembling the block with screws tightened and placing "
                         "the assembled block onto the table. The robot should not remain in contact with the block.")
    HORIZON = 12756                              # 637.80 s: 1.5 x the validation's slowest success (425.20 s)
    START_REST = True                            # the start handed over at rest (bins.py ``_start_at_rest``): under
                                                 # the old rule it moved 0.5-2.0 mm in a 4 s hold with the arm at
                                                 # home right after it (a nut; seed 102: 2.0 mm)
    GRIP_KP, GRIP_FORCE = 5000.0, 40.0           # the tool tasks' finger drive (a tool turns a screw on its seat)
    STAGES = ("bottom half fixed over both nuts", "top half on the bottom half", "first screw started",
              "both screws started", "both screws seated", "both screws tightened", "released and stopped")

    # ── the scene ──
    def _build_scene(self) -> None:
        table = getattr(self.arena, "table_ent", None)
        if table is None:
            raise RuntimeError("cb_assemble_toy_block: the arena's table must exist before the parts are added")
        for g in table.geoms:                      # the collision pairs are drawn up when the scene is built
            g._contype, g._conaffinity = TABLE_BITS
        kit_bin = cb.variant("fastener_bin")
        for k in range(2):
            v = TableHull(FreeBinFile(kit_bin.asset, kit_bin.name, kit_bin.kind, kit_bin.entry))
            p = self.add_part(v, pos=(0.5, 0.3 * k, 0.0), fixed=False)
            self.bins.append(Bin(p, bin_geom("fastener_bin"), ("screw_bin", "nut_bin")[k]))
        blk = cb.variant("toy_assembly_block")
        self.pair_v = cb.installed("toy_assembly_block", "", f"screw-{SCREW}")
        src = str(cb.ROOT / blk.asset / BLOCK_FILES["pair"].format(SCREW))
        self.geo = PairGeometry.of(src)
        z_top = float(self.pair_v.thread["disengage_rise_mm"]) * MM + START_BAND
        copies = pair_copies(src, z_top)

        def item(v, kind: str, token: str, label: str) -> Item:
            part = self.add_part(v, pos=self._park_pos(len(self.items)), fixed=False)
            it = Item(part, kind, token, label)
            self.items.append(it)
            return it

        def block_file(key: str) -> BlockFile:
            return BlockFile(blk.asset, blk.name, blk.kind, blk.entry, BLOCK_FILES[key])

        head = lambda V: int(float(V[:, 2].mean()) >= SCREW_HEAD_UNDER)  # noqa: E731  the head's and the shank's hulls
        self.screws = [item(TableHull(PairCopy(self.pair_v, copies["free"]), head), "screw", SCREW, f"{SCREW}_{i}")
                       for i in range(N_SCREWS)]
        self.nuts = [item(TableHull(cb.variant("nut")), "nut", "nut", f"nut_{i}") for i in range(N_NUTS)]
        self.bottom = item(TableHull(block_file("bottom")), "half", "bottom", "bottom_half")
        self.top = item(TableHull(block_file("top")), "half", "top", "top_half")
        self.tools = [item(TableHull(cb.variant(name)) if name in HULL_TOOLS else cb.variant(name), "tool", name, name)
                      for name in TOOLS]
        self.bottom_fixed = self.add_part(block_file("bottom_fixed"), pos=PARK_FIXED_HALF)
        self.static_nuts = [self.add_part(PairCopy(self.pair_v, copies["static"]), pos=PARK_STATIC[k])
                            for k in range(2)]
        self.pairs = [self.add_part(PairCopy(self.pair_v, copies["installed"]), pos=PARK_PAIR[k]) for k in range(2)]
        # Genesis applies an MJCF entity's contype/conaffinity between its own bodies only; here they hold between
        # entities too (the hulls meet the table alone), so every entity's masks are made global (the bits within
        # each entity are its file's, as before)
        robot = {id(e) for e in (getattr(self.robot, "arm_ent", None), getattr(self.robot, "hand_ent", None))
                 if e is not None}
        for e in self.scene.sim.rigid_solver.entities:
            if id(e) not in robot:
                e._is_local_collision_mask = False

    def _after_build(self) -> None:
        super()._after_build()
        robot = {id(e) for e in (getattr(self.robot, "arm_ent", None), getattr(self.robot, "hand_ent", None))
                 if e is not None}
        local = [e.idx for e in self.scene.sim.rigid_solver.entities
                 if e.is_local_collision_mask and id(e) not in robot]
        if local:
            raise RuntimeError(f"cb_assemble_toy_block: entities {local} were added with local collision masks")
        # the bins family's vertex and surface samples (pinch planning, clearance, in-bin tests) without the hulls
        ents = [it.entity for it in self.items] + [b.entity for b in self.bins]
        skip = {g.idx for e in ents for g in e.geoms if (int(g.contype), int(g.conaffinity)) == HULL_BITS}
        self._hull_geoms = set(skip)
        skip |= {g.idx for e in ents for g in e.geoms if (int(g.contype), int(g.conaffinity)) in SLAB_BITS}
        self._robot_pairs_off = self._robot_off()
        for obj, spacing in [(it, SURFACE_SPACING) for it in self.items] + [(b, BIN_SURFACE_SPACING)
                                                                            for b in self.bins]:
            ent = obj.entity
            v = _np(ent.get_verts()).reshape(-1, 3)
            p = _np(ent.get_pos()).reshape(-1, 3)[0]
            R = quat_mat(_np(ent.get_quat()).reshape(-1, 4)[0])
            surf, keep = _samples_without(ent, (v - p) @ R, spacing, skip)
            obj.surf = surf
            if isinstance(obj, Item):
                loc = ((v - p) @ R)[keep]
                obj.full = loc
                obj.local = loc[::max(1, len(loc) // VERTS_PER_PART)].copy()
                obj.lo, obj.hi = loc.min(0), loc.max(0)
        self.threads = [self.add_thread(p) for p in self.pairs]
        self.holes = [HoleThread(self, k, self.static_nuts[k], self.pairs[k], self.threads[k], self.geo)
                      for k in range(2)]
        self._hooks += self.holes
        self.velcro = Velcro(self)
        self._hooks.append(self.velcro)
        g = lambda e: (e.geom_start, e.geom_end)  # noqa: E731
        self._g_tools = [g(t.entity) for t in self.tools]
        self._g_support = [g(self.arena.table_ent), *(g(it.entity) for it in self.nuts)]
        self._g_block = [g(e) for e in (self.bottom_fixed.entity, self.top.entity,
                                        *(p.entity for p in self.pairs), *(s.entity for s in self.static_nuts))]
        self._screw_links = [p.entity.get_link(self.geo.role).idx for p in self.pairs]
        # the head's underside on the screw's axis, in the screw's frame: the kit's seat, the top face
        self._head_under = (TOP_FACE - NUT_IN_BLOCK_Z) - float(self.geo.seat_pos[2])
        self._screw_links_free = [it.link for it in self.screws]
        self._tc = {"t": -1}
        B, dev = self._B, self.device
        self._t_ep = 0.0
        self._v_f = np.zeros(3)
        self._gp_prev = None
        self._still_t = 0.0
        self._peak_seat = np.zeros(2)
        self._tau = np.zeros(2)

    def _robot_off(self) -> int:
        """Take the pairs of the robot's geoms with the hulls and the slabs out of the collider's pair table (module
        docstring, CONTACTS); the number taken out."""
        solver = self.scene.sim.rigid_solver
        info = solver.collider._collider_info
        ents = [e for e in (getattr(self.robot, "arm_ent", None), getattr(self.robot, "hand_ent", None)) if e is not None]
        rob = np.array([g.idx for e in ents for g in e.geoms], int)
        off = np.array([g.idx for e in solver.entities for g in e.geoms
                        if (int(g.contype), int(g.conaffinity)) in (HULL_BITS, *SLAB_BITS)], int)
        if len(rob) == 0 or len(off) == 0:
            return 0
        a, b = np.meshgrid(rob, off, indexing="ij")
        lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
        table = info.collision_pair_idx.to_numpy()
        n = int((table[lo, hi] != -1).sum())
        table[lo, hi] = -1
        info.collision_pair_idx.from_numpy(table)
        return n

    # ── the start ──
    def _reset_task(self, envs_idx) -> None:
        if getattr(self, "velcro", None) is not None:
            self.velcro.reset()
            for h in self.holes:
                h.reset()
        self._set_part_pose(self.bottom_fixed, PARK_FIXED_HALF, np.eye(3))
        self._t_ep, self._still_t, self._gp_prev = 0.0, 0.0, None
        self._v_f[:] = 0.0
        self._peak_seat[:] = 0.0
        self._tau[:] = 0.0
        self._tc = {"t": -1}
        super()._reset_task(envs_idx)

    def _make_start(self) -> dict:
        rep = {"bins": [self.place_bin(b, xy, 0.5 * math.pi, *BIN_JITTER) for b, xy in zip(self.bins, BIN_XY)]}
        rep["screws"] = self._fill_bin(self.bins[0], self.screws, "random")
        rep["nuts"] = self._fill_bin(self.bins[1], self.nuts, "random")
        rep["laid"] = self._lay_out()
        self._view_key = None
        return rep

    def _lay_out(self) -> dict:
        """The halves and the tools at rest on the table at their places (module docstring)."""
        from scipy.spatial import ConvexHull

        r = self._rng
        keep = [self.bin_keepout(b, CLEAR_MARGIN) for b in self.bins] + [ASSEMBLY_KEEPOUT, *SPILL_KEEPOUT, *REACH_KEEPOUT]
        placed = [np.array([[a, c], [b_, c], [b_, d], [a, d]]) for a, b_, c, d in keep]
        out = {}
        for it in (self.bottom, self.top, *self.tools):
            x0, y0, yaw0 = PLACES[it.token]
            for _ in range(500):
                xy = np.array([x0, y0]) + r.uniform(-PLACE_XY, PLACE_XY, 2)
                yaw = yaw0 + r.uniform(-PLACE_YAW, PLACE_YAW)
                R = rot((0, 0, 1), yaw)
                V = it.local @ R.T
                lo, hi = V.min(0), V.max(0)
                P = V[:, :2] - 0.5 * (lo + hi)[:2] + xy
                hull = P[ConvexHull(P).vertices]
                if any(_polys_within(hull, q, CLEAR_MARGIN) for q in placed):
                    continue
                placed.append(hull)
                self._place_world(it, R, xy, TABLE_Z + 0.0005)
                out[it.label] = {"xy": [round(float(v), 4) for v in xy], "yaw_deg": round(math.degrees(yaw), 2)}
                break
            else:
                raise RuntimeError(f"no room on the table for the {it.label}")
        self._run_fill(0.6)
        return out

    # ── poses ──
    def _set_part_pose(self, part: Part, pos, R) -> None:
        dev = self.device
        p = torch.tensor(np.asarray(pos, float).reshape(3), dtype=torch.float32, device=dev)
        q = torch.tensor(mat_quat(R), dtype=torch.float32, device=dev)
        if self.n_envs > 1:
            p, q = p.reshape(1, 3).repeat(self._B, 1), q.reshape(1, 4).repeat(self._B, 1)
        part.entity.set_pos(p, zero_velocity=True)
        part.entity.set_quat(q, zero_velocity=True)
        self._view_key = None

    def _park_pos(self, k: int) -> tuple[float, float, float]:
        return (PARK_XY[0] + 0.3 * k, PARK_XY[1], PARK_Z)

    def _set_pose(self, it: Item, pos, R) -> None:
        super()._set_pose(it, pos, R)
        self._weightless(it, float(np.asarray(pos, float).reshape(3)[0]) > PARKED_X)

    def _weightless(self, it: Item, on: bool) -> None:
        """A parked part floats: its entity's gravity compensated (1) or not (0)."""
        gc = self.scene.sim.rigid_solver.entities_info.gravity_compensation
        gc[it.entity._idx_in_solver] = 1.0 if on else 0.0

    def part_pose(self, part: Part) -> tuple[np.ndarray, np.ndarray]:
        """(position (3,), rotation (3, 3)) of a part's base link in env 0."""
        e = part.entity
        return _np(e.get_pos()).reshape(-1, 3)[0], quat_mat(_np(e.get_quat()).reshape(-1, 4)[0])

    def park_item(self, it: Item) -> None:
        self._park(it)

    def unpark(self, it: Item) -> None:
        """A parked part is about to be put back by setting its pose directly (the thread start's release)."""
        self._weightless(it, False)
        self._view_key = None

    def parked(self, it: Item) -> bool:
        return float(self.part_pose(it.part)[0][0]) > PARKED_X

    def free_half_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.part_pose(self.bottom.part)

    def fixed_half_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.part_pose(self.bottom_fixed)

    def lie_of(self, p, R) -> tuple[float, float]:
        """(the bottom half's lower face above the table top (m), its tilt (rad)) at frame pose (p, R)."""
        return float(p[2] - R[2, 2] * FRAME_Z - TABLE_Z), float(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))

    def half_table_force(self) -> float:
        """The upward contact force on the free bottom half from the table, directly and through the free nuts (the
        nuts standing in its pockets carry some of it: the kit's nut is 0.023 mm taller than the pocket is deep), this
        physics step (N)."""
        fe = self.bottom.entity
        c = fe.get_contacts()
        if not c or "force_a" not in c or c["force_a"].numel() == 0:
            return 0.0
        ga, gb = _np(c["geom_a"]).reshape(-1), _np(c["geom_b"]).reshape(-1)
        on_a = (ga >= fe.geom_start) & (ga < fe.geom_end)
        other = np.where(on_a, gb, ga)
        f = np.where(on_a[:, None], _np(c["force_a"]).reshape(-1, 3), _np(c["force_b"]).reshape(-1, 3))
        if "valid_mask" in c:
            f = f * _np(c["valid_mask"]).reshape(-1, 1)
        keep = self._in(other, self._g_support)
        return float(f[keep, 2].sum())

    # ── the switches ──
    def nut_in_pocket(self, it: Item, p, R, k: int) -> tuple[bool, dict]:
        """Whether a free nut is inside pocket ``k`` of the bottom half at frame pose (p, R), and its measures."""
        pn, Rn = self.part_pose(it.part)
        q = R.T @ (pn - p)
        Rh = R.T @ Rn
        radial = float(math.hypot(q[0] - HOLE_X[k], q[1]))
        tilt = float(math.acos(min(1.0, abs(float(Rh[2, 2])))))
        flat = angle_mod(math.atan2(float(Rh[1, 0]), float(Rh[0, 0])), math.pi / 3)
        top = float(q[2]) + NUT_HALF * abs(float(Rh[2, 2]))
        m = {"radial_mm": radial / MM, "tilt_deg": tilt / DEG, "flat_deg": flat / DEG,
             "top_mm": (top - POCKET_TOP) / MM, "flipped": bool(Rh[2, 2] < 0.0)}
        ok = (radial <= NUT_AXIS_TOL and tilt <= NUT_TILT_TOL and abs(flat) <= NUT_FLAT_TOL
              and POCKET_TOP - NUT_DEEP <= top <= POCKET_TOP + NUT_PROUD)
        return ok, m

    def fix_bottom_half(self, p, R) -> dict:
        """The Velcro switch (module docstring): the fixed copy at the free half's pose, the free half parked, and
        each pocket's nut captured.  Returns the report."""
        self._set_part_pose(self.bottom_fixed, p, R)
        self._park(self.bottom)
        lift, tilt = self.lie_of(p, R)
        rep = {"t": round(self._t_ep, 3), "lift_mm": round(lift / MM, 4), "tilt_deg": round(tilt / DEG, 4),
               "press_N": round(self.velcro.press_n, 3), "pockets": []}
        free = [it for it in self.nuts if not self.parked(it)]
        for k in range(2):
            got = None
            for it in free:
                ok, m = self.nut_in_pocket(it, p, R, k)
                if ok:
                    got = (it, m)
                    break
            if got is None:
                rep["pockets"].append(None)
                continue
            it, m = got
            free.remove(it)
            pn, Rn = self.part_pose(it.part)
            Rs = Rn @ FLIP if m["flipped"] else Rn
            self.holes[k].arm(pn, mat_quat(Rs))
            self._park(it)
            ps, Rs2 = self.part_pose(self.static_nuts[k])
            m["jump_mm"] = float(np.linalg.norm(ps - pn)) / MM
            dR = Rn.T @ Rs2 @ (FLIP if m["flipped"] else np.eye(3))
            m["jump_deg"] = float(rot_angle(dR[None])[0]) / DEG
            m["nut"] = it.label
            rep["pockets"].append({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in m.items()})
        self._view_key = None
        return rep

    def screw_candidates(self, hole: HoleThread) -> list[Item]:
        """The free screws standing in a hole: their thread axis within 1 mm of the hole's, not on another hole's
        thread, nearest first (read once per physics step)."""
        t = int(self.scene.t)
        if self._tc.get("t") != t:
            solver = self.scene.rigid_solver
            idx = self._screw_links_free
            P = _np(solver.get_links_pos(idx)).reshape(-1, 3)[: len(idx)]
            Q = _np(solver.get_links_quat(idx)).reshape(-1, 4)[: len(idx)]
            self._tc = {"t": t, "P": P, "R": np.stack([quat_mat(q) for q in Q])}
        busy = {id(h.screw) for h in self.holes if h is not hole and h.engaged.any()}
        a = np.asarray(self.geo.axis_point)
        out = []
        for j, it in enumerate(self.screws):
            if id(it) in busy:
                continue
            P, R = self._tc["P"][j], self._tc["R"][j]
            d = P + R @ a - hole.axis_p[0]
            ax = hole.axis_d[0]
            along = float(d @ ax)
            radial = float(np.linalg.norm(d - along * ax))
            # ``along``: the rise above the seated pose (axis_p is the seated screw's axis point)
            if radial <= 1.0 * MM and hole.z_dis - 1.0 * MM <= along <= hole.z_top + 1.0 * MM:
                out.append((radial, it))
        return [it for _, it in sorted(out, key=lambda x: x[0])]

    # ── the tools on the screws ──
    def _contacts(self) -> dict[str, np.ndarray]:
        """This physics step's contacts in env 0: geoms, links, positions and the force on geom b."""
        c = self.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
        if c["geom_a"].numel() == 0:
            z = np.zeros(0, int)
            return {"ga": z, "gb": z, "la": z, "lb": z, "pos": np.zeros((0, 3)), "f": np.zeros((0, 3))}
        ga = _np(c["geom_a"]).reshape(self._B, -1)[0].astype(int)
        keep = ga >= 0
        out = {"ga": ga[keep], "gb": _np(c["geom_b"]).reshape(self._B, -1)[0].astype(int)[keep],
               "la": _np(c["link_a"]).reshape(self._B, -1)[0].astype(int)[keep],
               "lb": _np(c["link_b"]).reshape(self._B, -1)[0].astype(int)[keep],
               "pos": _np(c["position"]).reshape(self._B, -1, 3)[0][keep],
               "f": _np(c["force"]).reshape(self._B, -1, 3)[0][keep]}
        return out

    @staticmethod
    def _in(g: np.ndarray, ranges) -> np.ndarray:
        m = np.zeros(len(g), bool)
        for lo, hi in ranges:
            m |= (g >= lo) & (g < hi)
        return m

    def _tool_torques(self, c: dict) -> tuple[np.ndarray, np.ndarray]:
        """(2,) each installed screw's torque from the tools' contacts about its axis (N m, + = loosening) and (2,)
        the tools' contact force on it (N)."""
        ta, tb = self._in(c["ga"], self._g_tools), self._in(c["gb"], self._g_tools)
        tau, fn = np.zeros(2), np.zeros(2)
        for k, h in enumerate(self.holes):
            if not h.engaged[0]:
                continue
            lk = self._screw_links[k]
            ab, ba = ta & (c["lb"] == lk), tb & (c["la"] == lk)
            on = ab | ba
            if not on.any():
                continue
            f = np.where(ab[:, None], c["f"], -c["f"])[on]          # the force on the screw
            link = self.pairs[k].entity.get_link(self.geo.role)
            p0 = _np(link.get_pos()).reshape(-1, 3)[0]
            ax = quat_mat(_np(link.get_quat()).reshape(-1, 4)[0])[:, 2]
            tau[k] = float((np.cross(c["pos"][on] - p0, f) @ ax).sum())
            fn[k] = float(np.linalg.norm(f, axis=1).sum())
        return tau, fn

    # ── every physics step ──
    def _track(self) -> None:
        super()._track()
        dt = self.SIM_DT
        self._t_ep += dt
        gp = _np(self.grasp_point()).reshape(-1)[:3]
        v = np.zeros(3) if self._gp_prev is None else (gp - self._gp_prev) / dt
        self._gp_prev = gp
        self._v_f += (dt / (SPEED_TC + dt)) * (v - self._v_f)
        still = (float(np.linalg.norm(self._v_f)) < STOP_SPEED
                 and float(_np(self.arm_speed()).reshape(-1)[0]) < STOP_JOINT_SPEED)
        self._still_t = self._still_t + dt if still else 0.0
        near = [bool(h.engaged[0]) and float(self.threads[k]._z()[0]) < SEAT_NEAR for k, h in enumerate(self.holes)]
        if any(near):
            tau, fn = self._tool_torques(self._contacts())
            self._tau = np.where(near, tau, 0.0)
            for k in range(2):
                if near[k] and fn[k] > TOUCH_N and self.seated(k):
                    self._peak_seat[k] = max(self._peak_seat[k], -tau[k])
        else:
            self._tau[:] = 0.0

    # ── the checks ──
    def top_on_bottom(self) -> bool:
        """The top half in the assembled pose on the fixed bottom half, either way round: the halves are the same
        turned half a turn about their z axis (each CAD mesh maps onto itself to 0.000 mm; holes, tabs and notches
        swap), so the top half turned that way is the same assembly."""
        if not self.velcro.fired:
            return False
        pb, Rb = self.fixed_half_pose()
        pt, Rt = self.part_pose(self.top.part)
        dp = Rb.T @ (pt - pb)
        rel = Rb.T @ Rt
        rot = min(rot_angle(rel[None])[0], rot_angle((np.diag([-1.0, -1.0, 1.0]) @ rel)[None])[0])
        return bool(np.linalg.norm(dp) <= ASSEMBLED_POS and rot <= ASSEMBLED_ROT)

    def seated(self, k: int) -> bool:
        """Screw k on its hole's thread within the kit's seat tolerance (1 deg) of the seat, read on its turn as
        ContactBench reads it (the thread's own test reads the slide, which jitters past that tolerance's 6.5 um
        rise: ``tools.ScrewTask.seated``)."""
        if not bool(self.holes[k].engaged[0]):
            return False
        th = self.threads[k]
        q = float(_np(th.ent.get_dofs_position([th.jq])).reshape(-1)[0])
        return q <= math.radians(float(th.p["seat_tol_deg"]))

    def head_gap(self, k: int) -> float:
        """The screw head's underside above the top half's face round hole k (m; inf off the thread)."""
        if not self.holes[k].engaged[0]:
            return math.inf
        link = self.pairs[k].entity.get_link(self.geo.role)
        ps = _np(link.get_pos()).reshape(-1, 3)[0]
        Rs = quat_mat(_np(link.get_quat()).reshape(-1, 4)[0])
        a = np.asarray(self.geo.axis_point)
        head = ps + Rs @ np.array([a[0], a[1], self._head_under])
        pt, Rt = self.part_pose(self.top.part)
        face = pt + Rt @ np.array([HOLE_X[k], 0.0, TOP_FACE])
        return float((head - face) @ Rt[:, 2])

    def tool_torque(self, k: int) -> float:
        """The tools' tightening torque on screw k at the last physics step (N m, from their contacts; read while the
        screw is on its thread within SEAT_NEAR of its seat, else 0): what a wrist torque sensor reads."""
        return float(-self._tau[k])

    def head_holds(self, k: int) -> bool:
        return self.seated(k) and self.head_gap(k) <= HEAD_GAP

    def tightened(self, k: int) -> bool:
        return self.seated(k) and self._peak_seat[k] >= SEAT_TORQUE_MIN

    def block_released(self) -> bool:
        """No contact above TOUCH_N between the robot, or a tool it holds, and the block."""
        c = self._contacts()
        fn = np.linalg.norm(c["f"], axis=1)
        ra, rb = self._in(c["ga"], self._robot_geoms), self._in(c["gb"], self._robot_geoms)
        ba, bb = self._in(c["ga"], self._g_block), self._in(c["gb"], self._g_block)
        if float(fn[(ra & bb) | (rb & ba)].sum()) > TOUCH_N:
            return False
        for g in self._g_tools:
            ta, tb = self._in(c["ga"], [g]), self._in(c["gb"], [g])
            held = float(fn[(ta & rb) | (tb & ra)].sum()) > HOLD_N
            if held and float(fn[(ta & bb) | (tb & ba)].sum()) > TOUCH_N:
                return False
        return True

    def robot_still(self) -> bool:
        return self._still_t >= STOP_TIME

    def _criteria(self) -> dict[str, torch.Tensor]:
        f = self._flag
        return {
            "bottom_half_fixed_on_table": f(self.velcro.fired),
            "nuts_in_both_pockets": f(all(h.armed for h in self.holes)),
            "top_half_on_bottom_half": f(self.top_on_bottom()),
            "top_half_held_by_both_screw_heads": f(all(self.head_holds(k) for k in range(2))),
            "both_screws_tightened": f(all(self.tightened(k) for k in range(2))),
            "robot_released_block": f(self.block_released()),
            "robot_stopped": f(self.robot_still()),
        }

    def _update_stages(self) -> None:
        f = self._flag
        self.reach_stage(1, f(self.velcro.fired and all(h.armed for h in self.holes)))
        self.reach_stage(2, f(self.top_on_bottom()))
        n_on = sum(bool(h.engaged[0]) for h in self.holes)
        self.reach_stage(3, f(n_on >= 1))
        self.reach_stage(4, f(n_on == 2))
        self.reach_stage(5, f(all(self.seated(k) for k in range(2))))
        self.reach_stage(6, f(all(self.tightened(k) for k in range(2))))
        if int(self._stage[0]) >= 6:
            self.reach_stage(7, f(self.robot_still() and self.block_released()))

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = super()._task_obs()
        dev, B = self.device, self._B
        pb, Rb = self.fixed_half_pose() if self.velcro.fired else (np.zeros(3), np.eye(3))
        t = lambda x: torch.tensor(np.asarray(x, float), dtype=torch.float32, device=dev).reshape(B, -1)  # noqa: E731
        out["block_fixed"] = t([float(self.velcro.fired)])
        out["fixed_half_pose"] = t(np.r_[pb, mat_quat(Rb)])
        out["screws_on_thread"] = t([float(h.engaged[0]) for h in self.holes])
        out["screw_turns"] = t([float(self.threads[k]._z()[0]) / (2 * math.pi * self.holes[k].L) for k in range(2)])
        return out
