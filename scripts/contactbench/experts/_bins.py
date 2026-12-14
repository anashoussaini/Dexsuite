"""Helpers shared by the bin experts (``retrieve_single_utensil_from_bin``, ``retrieve_single_fastener_from_bin``,
``collect_utensils``, ``collect_fasteners``, ``place_utensil_into_bin``, ``sort_utensils``, ``sort_fasteners``).

A pick is planned on the measured state of the scene.  Candidate pinches on the part are generated (an approach
direction, a closing axis, a place along the part the pads centre on, and how deep the fingertips go); for each the
section of the part between the pads gives the grasp point and the opening.  Each candidate is checked with the
gripper's own collision surface (points on the hand's convex hulls, the fingers moved to the opening) swept along
its approach: clear of the bins by CLEAR_WALL, of the part itself by CLEAR_SELF, the fingertips above the table,
and nothing else between the pads (a double grasp); coming closer than CLEAR_PART to the other parts is allowed at a
cost (PUSH_COST per mm, summed over the gripper's points), as a hand pushes into loose clutter.  The best clear
candidate is then executed with guarded moves: a slow descent that stops on contact, a slow close that stops at a
set squeeze, and a check that both pads hold the part and nothing else.  Every place is checked the same way on the
measured result, and a failed pick or place is planned again from the new state.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from scripts.contactbench.experts._common import Pilot, axis_angle, mat_to_quat, quat_mul, quat_inv, quat_to_mat, \
    smooth, unit

DEG = math.pi / 180.0
UP = np.array([0.0, 0.0, 1.0])
DOWN = -UP

FINGER_SPACING = 0.003       # m, spacing of the points on the fingers' and pads' hulls
PALM_SPACING = 0.008         # m, on the hand's body
CLEAR_WALL = 0.002           # m, the gripper's clearance from the bins along its approach
# the wrist's turn from its home orientation: kept within WRIST_MAX, and a turn larger than VIA_HOME made through the
# home orientation.  Joint 7 is at -45 deg at home and stops at -166 deg: over the bins, at (0.45, 0, 0.12) m, turns
# about the vertical of up to 120 deg one way (211 deg the other) move joint 7 alone (with ARM); at 135 deg joint 1
# swings by 77 deg and the grasp point lags 7.5 mm, at 180 deg it misses by 42 mm
WRIST_MAX = 120.0 * math.pi / 180.0
VIA_HOME = 90.0 * math.pi / 180.0
# the arm controller's settings for these experts (make_env's ``arm``): joint 7 out of the IK's posture task, so that
# a turn of the wrist turns joint 7 and does not swing the arm about (held to the posture like the other joints, a
# turn of 30 deg about the vertical over the bins, at (0.45, 0, 0.12) m, swung joint 1 by 70 deg; with ARM, by 0 deg)
ARM = {"posture_cost": [0.1] * 6 + [0.0]}
CLEAR_PART = 0.002           # m, from the other parts; closer is pushing into them
PUSH_COST = 0.1              # score per mm the gripper pushes into the other parts (summed over its points)
CLEAR_SELF = 0.0006          # m, from the part to be pinched before the fingers close
TIP_ABOVE_TABLE = 0.0015     # m, the fingertips' lowest point above the table (the arm settles within 0.8 mm)
TOUCH_N = 0.3                # N, the table's push on the fingertips that ends a touch-down
TOUCH_STEP = 0.0001          # m per control step of a touch-down (the arm is stiff: 0.25 mm steps hit with 20 N)
THIN = 0.007                 # m, a part lower than this on the table is pinched with the fingertips touched down
OPEN_MARGIN = 0.003          # m, the pads' clearance on each side of the section as they come down
FASTENER_MARGIN = 0.0018     # m, the same for a fastener (they are rigid prisms; the bin is tight)
STEEP = 30.0 * DEG           # a screw or bolt whose axis rises more than this is also pinched on its upper end
POCKET_WALL = 0.0015         # m, a part lowered into a bin keeps this from the bin's walls
POCKET_GUARD_N = 4.0         # N on the hand that stops lowering a part into a bin
STAND_CLEAR = 0.008          # m, with parts standing out of a bin, what is carried into it (the part and the fingers)
                             # passes this far over every part on the way and is let go this far over those under it
STAND_MARGIN = 0.003         # m, around the footprint of what is carried: parts there count as under it
STAND_ZONE = 0.012           # m, the last of the way down there, at DESCEND_SPEED and guarded
POCKET_IN = 0.005            # m, a part whose lowest point is this little over the rim is let go where it is
# a part held by its upper end can turn in the pads under its own weight while it is carried: before the pads had
# torsional friction a fork pinched across its head turned from 3 to 7 deg in 3 s, its lowest point, 190 mm under
# the pads, 13 mm off the pocket and outside the vertical bin (10, seed 0); with it the fork stays within 0.5 deg.
# Lowering a part, the hand moves to keep its lowest point over the pocket, by up to this
POCKET_FOLLOW = 0.02         # m
SCORE_CLEAR_CAP = 0.006      # m, clearance beyond this does not score
REACH_OF_HAND = 0.25         # m, every point of the hand is closer than this to the grasp point
SWEEP = (0.0, 0.004, 0.01, 0.02, 0.035, 0.06)   # m back along the approach where a pinch's clearance is checked
PRE_DIST = 0.06              # m, the pre-grasp point back along the approach
DESCEND_SPEED = 0.04         # m/s, the last PRE_DIST of an approach
# a pinch planned to push into other parts lying on the table meets them from above and presses them into the table:
# at DESCEND_SPEED (2 mm per control step) the force on the hand passed 30-40 N within a step, before the guard
# stopped the descent (C05, seed 2: pushes 87-115, 32-40 N); with ``slow_push`` such a pinch comes down at
PUSH_DESCEND = 0.01          # m/s, if it pushes more than
PUSH_SLOW = 10.0             # PUSH_COST's sum (mm)
# coming down at PUSH_DESCEND all the way, a pinch planned to push took 6 s of the 7-8 s it took in all (03 l8-n12,
# seed 0); with ``two_stage`` it comes down at DESCEND_SPEED to this far before the fingers first come within
# CLEAR_PART of another part (``first_touch``)
PUSH_ZONE = 0.010            # m
TOUCH_SCAN = 0.002           # m, the steps along the approach in which ``first_touch`` looks
LIFT_SPEED = 0.05            # m/s, the first part of a lift
TRAVEL_SPEED = 0.15          # m/s
TURN_SPEED = 60.0 * DEG      # rad/s
LAG_MAX = 0.012              # m, the measured grasp point this far behind its target holds the target (the arm
ROT_LAG_MAX = 8.0 * DEG      # loses its posture when the IK is fed targets far from where it is)
GUARD_N = 3.0                # N, contact force on the hand that stops a descent
HELD_N = 0.3                 # N per pad: the part is held
OTHER_N = 0.2                # N on a pad from another part: a double grasp
SETTLE_S = 0.6               # s, waited after a release before the result is checked
# squeeze per finger by part kind (N): the kit's printed parts weigh 1-8 g; Genesis's contact stiffness scales with
# the lighter body's mass, so a light part is squeezed lightly (more and the pads push it out of the pinch)
# a part pulled out from among others is squeezed harder: with 2-2.5 N per pad a chopstick and a knife slid out of the
# pads while being pulled out of the vertical bin (02 and C04, seed 0)
EXTRACT_N = 5.0              # N per finger
TRACK_MAX = 0.008            # m, a part that moved more than this between the plan and the close is planned again
FIRM_STEP = 0.0002           # m of gap command per control step while firming up a hold (1.6 N per finger on a rigid
                             # part, at the bins tasks' GRIP_KP of 8000 N/m)
FIRM_MAX = 0.004             # m, the most a hold is closed past its squeeze
FIRM_SLIP_BACK = 0.0004      # m, the gap command opened back by this when a firm-up stops on a slip (``firm_up``'s
                             # ``slip``)
CENTRE_SPEED = 0.01          # m/s of gap, a centring close (``close_centred``): a pad moves 0.25 mm a control step,
                             # so the first touch is seen before that pad has pushed the part far (``Pilot.close``,
                             # 0.75 mm)
CENTRE_TOUCH_N = 0.1         # N on a pad: it touches something
CENTRE_SHIFT = 0.004         # m, the most the hand moves towards the touching pad (the plan leaves FASTENER_MARGIN,
                             # 1.8 mm, each side, and the arm settles within 1.5 mm of its target)
CENTRE_GUARD_N = 4.0         # N on the hand that stops that move
SQUEEZE_N = {"nut": 1.0, "screw": 1.5, "bolt": 1.5, "chopstick": 2.0, "knife": 2.5, "fork": 2.5, "spoon": 2.5}


def slerp(q0, q1, s: float) -> np.ndarray:
    """The orientation a fraction ``s`` of the way from quaternion ``q0`` to ``q1`` (wxyz, shortest way)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


def quat_angle(q0, q1) -> float:
    d = quat_mul(np.asarray(q1, float), quat_inv(np.asarray(q0, float)))
    return 2.0 * math.acos(min(1.0, abs(float(d[0]))))


def hull_points(V: np.ndarray, F: np.ndarray, spacing: float, rng) -> np.ndarray:
    """Points on a triangle mesh about ``spacing`` apart (each triangle sampled in proportion to its area), with its
    vertices."""
    if len(F) == 0:
        return V
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    n = np.ceil(area / spacing ** 2).astype(int)
    tri = np.repeat(np.arange(len(F)), n)
    u, v = rng.uniform(size=(2, len(tri)))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return np.vstack([V, A[tri] + u[:, None] * (B[tri] - A[tri]) + v[:, None] * (C[tri] - A[tri])])


class Gripper:
    """The gripper's collision surface in the wrist frame (read from the hand's convex hulls at calibration, the
    fingers open), with the fingers moved to any gap: points on the hulls (for fast nearest-point tests) and the hulls'
    face planes (for exact ones)."""

    def __init__(self, env, pilot: Pilot):
        hand = env.robot.hand_ent
        V = np.asarray(hand.get_verts().cpu() if hasattr(hand.get_verts(), "cpu") else hand.get_verts(),
                       float).reshape(-1, 3)
        wp, wq = pilot._wrist()
        R = quat_to_mat(wq)
        rng = np.random.default_rng(0)
        pads = set(env.robot.gripper.tactile_links)
        pts, side, pad_pts = [], [], []
        self.hulls = []          # (side, finger, vertices, face normals, face offsets): inside where N x + d <= 0
        for g in hand.geoms:
            k0 = g.vert_start - hand.vert_start
            name = g.link.name
            finger = "left" in name or "right" in name
            sd = 0.0 if not finger else (-1.0 if "left" in name else 1.0)
            P = hull_points(V[k0:k0 + g.n_verts], np.asarray(g.init_faces), FINGER_SPACING if finger else
                            PALM_SPACING, rng)
            P = (P - wp) @ R
            pts.append(P)
            side.append(np.full(len(P), sd))
            if name in pads:
                pad_pts.append(P)
            Vg = (V[k0:k0 + g.n_verts] - wp) @ R
            eq = ConvexHull(Vg).equations
            self.hulls.append((sd, finger, Vg, eq[:, :3], eq[:, 3]))
        self.pts, self.side = np.vstack(pts), np.concatenate(side)
        self.a_w, self.c_w = pilot.approach_w, pilot.closing_w
        self.w_w = np.cross(self.a_w, self.c_w)
        self.g_w = pilot.grasp_w
        self.gap0 = pilot.gap_now()
        rel = self.pts - self.g_w
        self.near = rel @ self.a_w > -0.06          # the points within 60 mm behind the grasp point (the fingers)
        self._near_pts, self._near_side = self.pts[self.near], self.side[self.near]
        P = np.vstack(pad_pts) - self.g_w
        self.pad_a = (float((P @ self.a_w).min()), float((P @ self.a_w).max()))
        self.pad_w = float(np.abs(P @ self.w_w).max())
        self.tip = pilot.tip_reach
        self.max_gap = pilot.max_gap

    def rotation(self, a, c) -> np.ndarray:
        """Wrist-to-world rotation for approach ``a`` and closing axis ``c`` (orthonormal)."""
        Gw = np.stack([self.a_w, self.c_w, self.w_w], 1)
        return np.stack([a, c, np.cross(a, c)], 1) @ Gw.T

    def world(self, p, a, c, gap: float, near: bool = False) -> np.ndarray:
        P, sd = (self._near_pts, self._near_side) if near else (self.pts, self.side)
        P = P + np.outer(sd * 0.5 * (gap - self.gap0), self.c_w)
        return (P - self.g_w) @ self.rotation(a, c).T + p

    def vertices(self, p, a, c, gap: float) -> np.ndarray:
        """The hulls' vertices (world)."""
        return np.vstack(self.hull_vertices(p, a, c, gap))

    def hull_vertices(self, p, a, c, gap: float) -> list:
        """Each hull's vertices (world), one array per hull."""
        Rw = self.rotation(a, c)
        return [(Vg + (sd * 0.5 * (gap - self.gap0)) * self.c_w - self.g_w) @ Rw.T + p
                for sd, _, Vg, _, _ in self.hulls]

    def clearance(self, X: np.ndarray, p, a, c, gap: float, fingers: bool = True) -> float:
        """The smallest clearance of the world points ``X`` from the gripper's hulls (negative: inside one) for grasp
        point ``p``, approach ``a``, closing axis ``c`` and opening ``gap`` (only the fingers' hulls if ``fingers``):
        per hull, a point's largest height over the hull's face planes (its distance when a face is nearest, less
        than that when an edge is)."""
        X = X[np.linalg.norm(X - p, axis=1) < REACH_OF_HAND] if len(X) else X
        if not len(X):
            return np.inf
        Q = (X - p) @ self.rotation(a, c) + self.g_w
        best = np.inf
        for sd, finger, _, N, d in self.hulls:
            if fingers and not finger:
                continue
            Qs = Q - (sd * 0.5 * (gap - self.gap0)) * self.c_w
            best = min(best, float((Qs @ N.T + d).max(1).min()))
        return best

    def lowest(self, p, a, c, gap: float) -> float:
        """The gripper's lowest point (world z), from its hulls' vertices."""
        return float(self.vertices(p, a, c, gap)[:, 2].min())


@dataclass
class Pinch:
    """A planned pinch: grasp point, approach, closing axis, the opening on the way in and the part's width there."""

    p: np.ndarray
    a: np.ndarray
    c: np.ndarray
    gap: float
    width: float
    cover: float                 # fraction of the part's depth (along the approach) between the pads
    station: np.ndarray
    depth: float = 0.0           # the fingertips past the part's near end, along the approach
    clear: float = 0.0
    push: float = 0.0
    score: float = -np.inf
    pre: float = PRE_DIST

    @property
    def w(self) -> np.ndarray:
        return np.cross(self.a, self.c)


@dataclass
class Clutter:
    """The obstacles of a pick, as surface points: the bins (rigid: the gripper keeps CLEAR_WALL from them), the
    other parts (free and light: the fingers may push them aside, at a cost), and the target itself.  ``apart``: the
    other parts that must not be pinched with the target (all of them unless given)."""

    walls: np.ndarray
    parts: np.ndarray
    target: np.ndarray
    boxes: list = field(default_factory=list)   # per bin: (origin, rotation, BinGeom), for in_opening
    apart: np.ndarray | None = None
    wtree: cKDTree = field(init=False)
    ptree: cKDTree = field(init=False)
    ttree: cKDTree = field(init=False)
    atree: cKDTree = field(init=False)

    def __post_init__(self):
        far = np.full((1, 3), 1e3)
        self.wtree = cKDTree(self.walls if len(self.walls) else far)
        self.ptree = cKDTree(self.parts if len(self.parts) else far)
        self.ttree = cKDTree(self.target)
        if self.apart is None:
            self.apart, self.atree = self.parts, self.ptree
        else:
            self.atree = cKDTree(self.apart if len(self.apart) else far)


def clutter_for(env, target, around: float = 0.30, mates=None) -> Clutter:
    """The clutter around ``target``.  ``mates(o)``: whether part ``o`` may be pinched along with it (sorting: a
    part of the same type goes to the same bin)."""
    P = env.item_surface(target)
    c = P.mean(0)

    def near(X):
        return X[np.linalg.norm(X - c, axis=1) < around] if len(X) else X
    others = [it for it in env.active() if it is not target]
    surf = {it.label: env.item_surface(it) for it in others}
    walls = near(np.vstack([env.bin_surface(b) for b in env.bins])) if env.bins else np.zeros((0, 3))
    boxes = [(*env.bin_pose(b), b.geom) for b in env.bins]
    parts = near(np.vstack([surf[it.label] for it in others])) if others else np.zeros((0, 3))
    apart = None
    if mates is not None:
        rest = [surf[it.label] for it in others if not mates(it)]
        apart = near(np.vstack(rest)) if rest else np.zeros((0, 3))
    return Clutter(walls, parts, P, boxes, apart)


def in_opening(cl: Clutter, V: np.ndarray, clear: float, hulls=None) -> bool:
    """Every point of ``V`` (world; the gripper's hull vertices) that is over a bin's outer footprint and below its
    rim is inside its inner footprint at that height, ``clear`` in from the walls (a fast test of the bins as the
    boxes they are; ``exact_fit`` tests their surfaces).  Given ``hulls`` (each hull's vertices, world), the hulls'
    sections in the rim's plane are tested too: the UMI's fingers flare, 2 mm thick at the tips and 22 mm 40 mm
    above them, so a finger can have every vertex under the rim inside the opening and still cross the bin's wall
    where it passes the rim."""
    for o, R, g in cl.boxes:
        Q = (V - o) @ R
        m = (Q[:, 2] < g.rim) & (np.abs(Q[:, 0]) < g.outer[0] + clear) & (np.abs(Q[:, 1]) < g.outer[1] + clear)
        if not m.any():
            continue
        Qm = Q[m]
        z = np.clip(Qm[:, 2], 0.0, g.rim)
        if np.any((np.abs(Qm[:, 0]) > g.half_width(0, z) - clear) | (np.abs(Qm[:, 1]) > g.half_width(1, z) - clear)
                  | (Qm[:, 2] < g.floor)):
            return False
        if hulls is not None and not rim_sections_inside(o, R, g, hulls, clear):
            return False
    return True


def rim_sections_inside(o, R, g, hulls, clear: float) -> bool:
    """Each hull's section in the rim's plane of a bin (origin ``o``, rotation ``R``, geometry ``g``) is inside its
    opening, ``clear`` in from the walls, where it is over the bin's outer footprint (the crossings of the lines
    between the hull's vertices under and over the rim bound the section)."""
    hx, hy = g.half_width(0, g.rim), g.half_width(1, g.rim)
    for H in hulls:
        Q = (H - o) @ R
        lo, hi = Q[Q[:, 2] < g.rim], Q[Q[:, 2] >= g.rim]
        if not len(lo) or not len(hi):
            continue
        t = (g.rim - lo[None, :, 2]) / (hi[:, None, 2] - lo[None, :, 2])
        X = (lo[None, :, :2] + t[..., None] * (hi[:, None, :2] - lo[None, :, :2])).reshape(-1, 2)
        over = (np.abs(X[:, 0]) < g.outer[0] + clear) & (np.abs(X[:, 1]) < g.outer[1] + clear)
        if np.any(over & ((np.abs(X[:, 0]) > hx - clear) | (np.abs(X[:, 1]) > hy - clear))):
            return False
    return True


def frames_lying(axis, tilts=(0.0, 15.0, -15.0, 30.0, -30.0)) -> list:
    """Grasp frames on a part lying along ``axis``: the closing axis across it, horizontal; the approach from above,
    tilted about the part's axis by each of ``tilts`` (deg); both closing senses."""
    e = unit(axis - UP * float(axis @ UP))
    c0 = unit(np.cross(UP, e))
    out = []
    for t in tilts:
        R = axis_angle(e, t * DEG)
        a, c = R @ DOWN, R @ c0
        out += [(a, c), (a, -c)]
    return out


def frames_axial(axis, blends=(0.0, 0.5, 1.0), n_turns: int = 12) -> list:
    """Grasp frames on a standing part's top end: the approach down its axis (``axis`` points to the top), blended
    towards straight down by each of ``blends``; the closing axis turned about the approach in ``n_turns`` steps
    over a half turn (a pinch and its half-turn are the same)."""
    out = []
    for b in blends:
        a = unit((1 - b) * -unit(axis) + b * DOWN)
        u = unit(np.cross(a, UP if abs(a @ UP) < 0.95 else np.array([1.0, 0, 0])))
        v = np.cross(a, u)
        for k in range(n_turns):
            th = math.pi * k / n_turns
            out.append((a, math.cos(th) * u + math.sin(th) * v))
    return out


def frames_free(tilts=(0.0, 15.0, 30.0), n_az: int = 6, n_turns: int = 12) -> list:
    """Grasp frames for a part in any orientation: the approach from above, tilted by each of ``tilts`` (deg)
    towards ``n_az`` azimuths; the closing axis turned about it in ``n_turns`` steps over a half turn."""
    out = []
    for t in tilts:
        for k in range(n_az if t > 0 else 1):
            az = 2 * math.pi * k / n_az
            a = unit(axis_angle([math.cos(az + math.pi / 2), math.sin(az + math.pi / 2), 0.0], t * DEG) @ DOWN)
            u = unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0]))
            v = np.cross(a, u)
            for j in range(n_turns):
                th = math.pi * j / n_turns
                out.append((a, math.cos(th) * u + math.sin(th) * v))
    return out


def depths_bottom(top: float, bot: float) -> list:
    """Fingertip depths (along the approach) for a pinch across a part from above: the fingertips past its far side,
    level with it, or a little short of it (a part on the table: just over the table, TIP_ABOVE_TABLE)."""
    return [bot + 0.0025, bot + TIP_ABOVE_TABLE + 0.0001, bot + 0.001, bot - 0.0005, bot - 0.002, bot - 0.0035]


def depths_upper(top: float, bot: float) -> list:
    """``depths_bottom`` and the fingertips 6, 9 and 12 mm past a part's near side, short of its far side: a pinch
    on its upper part, where the fingers fit into a bin that the deeper ones do not (in the fastener bin they reach
    7 mm over the floor only at its middle; see BIN_TILTS)."""
    return depths_bottom(top, bot) + [top + d for d in (0.006, 0.009, 0.012) if top + d < bot - 0.001]


def depths_top(*ds):
    """Fingertip depths below a part's near end (along the approach) for a pinch on its end."""
    def f(top: float, bot: float) -> list:
        return [top + d for d in ds if top + d < bot + 0.002]
    return f


def candidates(grip: Gripper, P: np.ndarray, frames, stations, depths, margin: float = OPEN_MARGIN) -> list:
    """Candidate pinches on a part (surface points ``P``, world): per grasp frame and station (a world point the
    pads centre on across their width), the part's section between the fingers (the pads and the 1.7 mm of finger
    below them, which meet a part thinner than that) at each fingertip depth gives the grasp point (centred on the
    section) and the opening (its width and ``margin`` each side)."""
    out = []
    for a, c in frames:
        w = np.cross(a, c)
        A, C, W = P @ a, P @ c, P @ w
        for s in stations:
            slab = np.abs(W - float(s @ w)) < grip.pad_w - 0.001
            if slab.sum() < 4:
                continue
            As, Cs = A[slab], C[slab]
            top, bot = float(As.min()), float(As.max())
            for tip in depths(top, bot):
                gA = tip - grip.tip
                lo, hi = gA + grip.pad_a[0] + 0.0005, tip - 0.0003
                band = (As > lo) & (As < hi)
                if band.sum() < 3:
                    continue
                cs = Cs[band]
                width = float(cs.max() - cs.min())
                gap = width + 2 * margin
                if gap > grip.max_gap - 0.002:
                    continue
                p = a * gA + c * (0.5 * float(cs.max() + cs.min())) + w * float(s @ w)
                cover = (min(bot, hi) - max(top, lo)) / max(bot - top, 1e-4)
                out.append(Pinch(p=p, a=a, c=c, gap=gap, width=width, cover=float(cover), station=s,
                                 depth=tip - top))
    return out


@dataclass
class Fit:
    """How a pinch fits among the obstacles, swept back along its approach."""

    wall: float                  # clearance from the bins (m)
    part: float                  # clearance from the other parts (m)
    self_: float                 # clearance from the target (m)
    table: float                 # the gripper's lowest point above the table (m)
    push: float                  # how far the gripper pushes into the other parts: sum over its points (mm)
    between: bool                # another part where the closing fingers would meet it (a double grasp)

    def ok(self, clear_wall: float = CLEAR_WALL) -> bool:
        return self.wall >= clear_wall and self.self_ >= CLEAR_SELF and self.table >= TIP_ABOVE_TABLE \
            and not self.between


def check(grip: Gripper, cl: Clutter, pin: Pinch, table_z: float, steps=SWEEP, near: bool = False) -> Fit:
    """How the pinch fits, from the gripper's surface points (fast; the points lie up to half their spacing off
    the hulls' edges, so this is a first cut)."""
    wall = part = self_ = h = np.inf
    push = 0.0
    for s in steps:
        X = grip.world(pin.p - s * pin.a, pin.a, pin.c, pin.gap, near=near)
        wall = min(wall, float(cl.wtree.query(X, distance_upper_bound=SCORE_CLEAR_CAP)[0].min()))
        d = cl.ptree.query(X, distance_upper_bound=CLEAR_PART)[0]
        part = min(part, float(d.min()))
        push = max(push, float(np.sum(CLEAR_PART - d[np.isfinite(d)])) * 1e3)
        self_ = min(self_, float(cl.ttree.query(X, distance_upper_bound=0.004)[0].min()))
        h = min(h, float(X[:, 2].min()) - table_z)
    # another part where the closing fingers would meet it would be pinched with the target: in the pads' area down
    # to the fingertips, inside the opening and not within the target's width (the fingers stop on the target
    # before they reach anything within it)
    idx = cl.atree.query_ball_point(pin.p, r=0.06)
    between = False
    if idx and len(cl.apart):
        Q = cl.apart[idx] - pin.p
        A, C, W = Q @ pin.a, np.abs(Q @ pin.c), Q @ pin.w
        between = bool(np.any((A > grip.pad_a[0]) & (A < grip.tip) & (np.abs(W) < grip.pad_w)
                              & (C > 0.5 * pin.width - 0.0005) & (C < 0.5 * pin.gap + 0.0005)))
    return Fit(wall, part, self_, h, push, between)


def first_touch(grip: Gripper, cl: Clutter, pin: Pinch, step: float = TOUCH_SCAN) -> float:
    """How far back along the approach from the grasp point the gripper's surface points first come within
    CLEAR_PART of another part, on the way down from the pre-grasp point (m; 0 if they never do)."""
    for s in np.arange(pin.pre, -1e-9, -step):
        X = grip.world(pin.p - s * pin.a, pin.a, pin.c, pin.gap)
        if np.isfinite(cl.ptree.query(X, distance_upper_bound=CLEAR_PART)[0]).any():
            return float(s)
    return 0.0


def exact_fit(grip: Gripper, cl: Clutter, pin: Pinch, table_z: float, clear_wall: float = CLEAR_WALL,
              steps=SWEEP) -> bool:
    """The pinch checked with the gripper's hulls themselves along its approach: CLEAR_SELF from the target, the
    whole hand ``clear_wall`` from the bins, the fingertips TIP_ABOVE_TABLE over the table."""
    for s in steps:
        p = pin.p - s * pin.a
        if grip.clearance(cl.target, p, pin.a, pin.c, pin.gap) < CLEAR_SELF:
            return False
        if grip.clearance(cl.walls, p, pin.a, pin.c, pin.gap, fingers=False) < clear_wall:
            return False
        if grip.lowest(p, pin.a, pin.c, pin.gap) - table_z < TIP_ABOVE_TABLE:
            return False
    return True


def rate(pin: Pinch, fit: Fit, prefer) -> float:
    """A pinch's score: clearance from the other parts (capped), less how far it pushes into them, the part's
    depth between the pads, and the task's preference."""
    return 300.0 * min(fit.part, SCORE_CLEAR_CAP) - PUSH_COST * fit.push + pin.cover + (prefer(pin) if prefer else 0.0)


def best_pinch(grip: Gripper, cl: Clutter, cands: list, table_z: float, prefer=None, keep: int = 40,
               clear_wall: float = CLEAR_WALL, max_push: float = np.inf, rim: bool = False):
    """The best candidate that keeps clear of the bins, the target and the table and pinches nothing else: first
    ranked on the fingers at the grasp pose alone, then the ``keep`` best swept along their approach, the best of
    those that passes ``exact_fit``.  Pushing into
    the other parts costs PUSH_COST per mm (summed over the gripper's points), at most ``max_push``.
    ``prefer(pin)`` adds a task's preference (the part's middle, an upright approach).  ``rim``: the opening test
    includes the hulls' sections in the bins' rim planes (``in_opening``)."""
    rough = []
    for pin in cands:
        if cl.boxes:
            H = grip.hull_vertices(pin.p, pin.a, pin.c, pin.gap)
            if not in_opening(cl, np.vstack(H), clear_wall, hulls=H if rim else None):
                continue
        fit = check(grip, cl, pin, table_z, steps=(0.0,), near=True)
        if not fit.ok(clear_wall) or fit.push > max_push:
            continue
        pin.score = rate(pin, fit, prefer)
        rough.append(pin)
    rough.sort(key=lambda p: -p.score)
    swept = []
    for pin in rough[:keep]:
        fit = check(grip, cl, pin, table_z)
        if not fit.ok(clear_wall) or fit.push > max_push:
            continue
        pin.clear, pin.push = fit.part, fit.push
        pin.score = rate(pin, fit, prefer)
        swept.append(pin)
    swept.sort(key=lambda p: -p.score)
    return next((pin for pin in swept if exact_fit(grip, cl, pin, table_z, clear_wall)), None)


def tilt_of(a) -> float:
    """Angle (rad) of an approach direction from straight down."""
    return math.acos(max(-1.0, min(1.0, float(np.asarray(a) @ DOWN))))


class Picker:
    """Moves and checks of the bin experts, as generators of actions (``yield from``); the values they return say
    whether the move did what it should."""

    def __init__(self, env, pilot: Pilot, hold_on_hit: bool = False):
        """``hold_on_hit``: a guarded move that stops holds the hand where it is measured (``guarded``)."""
        from dexsuite.environments.single.contactbench._base import TABLE_Z

        self.env, self.pilot = env, pilot
        self.hold_on_hit = hold_on_hit
        self.dt = env.control_dt
        self.grip = Gripper(env, pilot)
        self.table_z = TABLE_Z
        self.p = pilot.grasp_now()
        self.q = np.asarray(pilot.origin_q, float)
        self.gap = self.grip.max_gap
        self.home = (self.p.copy(), self.q.copy())

    # ── orientation ──
    def quat(self, a, c) -> np.ndarray:
        """The wrist quaternion for approach ``a`` and closing axis ``c``, or ``-c`` (the same pinch) if that is the
        smaller turn from the wrist's home orientation.  (Chosen by the present orientation instead, the turns can
        add up from pick to pick until joint 7 reaches its limit; see WRIST_MAX.)"""
        q1, q2 = self.pilot.quat_for(a, c), self.pilot.quat_for(a, -c)
        ref = self.home[1]
        return q1 if quat_angle(ref, q1) <= quat_angle(ref, q2) else q2

    # ── moves ──
    def lag(self) -> tuple[float, float]:
        """How far the measured grasp point and wrist are behind their targets (m, rad)."""
        e = float(np.linalg.norm(self.pilot.grasp_now() - self.p - self.pilot.bias))
        return e, self.pilot.rot_err(self.q)

    def glide(self, p1, q1, gap: float, speed: float = TRAVEL_SPEED, t_min: float = 0.3, wait: float = 1.0,
              guard=None):
        """Straight to (p1, q1), position and orientation interpolated together (smoothstep); the interpolation
        waits (up to ``wait`` s in all) while the arm is more than LAG_MAX or ROT_LAG_MAX behind it.  With
        ``guard`` (N), it stops once the contact force on the hand passes that (with the Picker's ``hold_on_hit``,
        holding the hand where it is measured: the target runs up to 8 mm ahead of the hand, and held there the arm
        kept pressing on a bolt standing out of the bin at 14-49 N for 1.4 s, 08 llong n4, seed 1).  Returns whether
        it stopped."""
        p0, q0 = self.p.copy(), self.q.copy()
        p1, q1 = np.asarray(p1, float), np.asarray(q1, float)
        T = max(t_min, float(np.linalg.norm(p1 - p0)) / speed, quat_angle(q0, q1) / TURN_SPEED)
        n = max(1, int(T / self.dt))
        k, held = 0, 0
        while k < n:
            e, r = self.lag()
            if (e > LAG_MAX or r > ROT_LAG_MAX) and held < wait / self.dt:
                held += 1
            else:
                k += 1
            s = smooth(k / n)
            self.p, self.q = p0 + (p1 - p0) * s, slerp(q0, q1, s)
            yield self.pilot.action(self.p, self.q, gap)
            if guard is not None and float(np.linalg.norm(self.pilot.hand_force())) > guard:
                if self.hold_on_hit:
                    self.p = self.pilot.grasp_now() - self.pilot.bias
                self.gap = gap
                return True
        self.p, self.q, self.gap = p1, q1, gap
        return False

    def settle(self, tol: float = 0.002, timeout: float = 1.5):
        yield from self.pilot.reach(self.p, self.q, self.gap, tol=tol, rot_tol=1.0 * DEG, timeout=timeout)

    def wrist_off(self, q) -> float:
        """How far wrist orientation ``q`` is turned from the home orientation (rad)."""
        return quat_angle(self.home[1], q)

    def turned(self, R_turn) -> np.ndarray:
        """The wrist orientation after turning the hand by ``R_turn``."""
        return mat_to_quat(R_turn @ quat_to_mat(self.q))

    def travel(self, p1, q1, gap: float, z_clear: float = 0.0, speed: float = TRAVEL_SPEED, guard=None):
        """Up to a clear height, across (turning on the way) and down to (p1, q1).  A turn of more than VIA_HOME
        goes through the home orientation first: the shorter way round can pass behind it, past the end of the
        wrist's range.  With ``guard`` (N), the way down stops once the contact force on the hand passes it;
        returns whether it did."""
        zc = max(self.p[2], p1[2], z_clear)
        if zc > self.p[2] + 0.002:
            yield from self.glide(np.array([self.p[0], self.p[1], zc]), self.q, gap, speed)
        if quat_angle(self.q, q1) > VIA_HOME:
            yield from self.glide(np.array([self.p[0], self.p[1], zc]), self.home[1], gap, speed)
        if np.linalg.norm(self.p[:2] - p1[:2]) > 0.002 or quat_angle(self.q, q1) > 0.5 * DEG:
            yield from self.glide(np.array([p1[0], p1[1], zc]), q1, gap, speed)
        stopped = False
        if zc > p1[2] + 0.002:
            stopped = yield from self.glide(p1, q1, gap, speed, guard=guard)
        yield from self.settle()
        return stopped

    def guarded(self, p1, gap: float, speed: float = DESCEND_SPEED, guard: float = GUARD_N, follow=None,
                stop=None):
        """Straight to p1 at ``speed``; stops (returns True) as soon as the contact force on the hand passes
        ``guard`` (or ``stop()`` is true).  ``follow``: a function giving a displacement (world, m) added to the
        path at every step (a moving part's, see ``Picker.motion_since``), already added to the present position.
        With the Picker's ``hold_on_hit`` the target is then put where the hand is measured: it runs a few mm ahead
        of the hand, and held there while the fingers open the arm pressed on the part it met at 60-82 N within
        0.25 s (C04, seeds 0 and 2)."""
        shift = follow if follow is not None else (lambda: 0.0)
        p0 = self.p - shift()
        n = max(1, int(float(np.linalg.norm(p1 - p0)) / speed / self.dt))
        for k in range(n):
            self.p = p0 + (p1 - p0) * smooth((k + 1) / n) + shift()
            yield self.pilot.action(self.p, self.q, gap)
            if float(np.linalg.norm(self.pilot.hand_force())) > guard or (stop is not None and stop()):
                if self.hold_on_hit:
                    self.p = self.pilot.grasp_now() - self.pilot.bias
                return True
        self.gap = gap
        return False

    def hold(self, seconds: float):
        for _ in range(max(1, int(seconds / self.dt))):
            yield self.pilot.action(self.p, self.q, self.gap)

    # ── picks ──
    def holds(self, it, mates=None) -> bool:
        """Both pads on the part and no other part on a pad.  With ``mates`` (``mates(it, o)``: part ``o`` may go
        along with ``it``), such parts may be on the pads too (``bundle_held``)."""
        env = self.env
        if mates is None:
            if not env.held(it, HELD_N):
                return False
            return not any(max(env.pad_force(o)) > OTHER_N for o in env.active() if o is not it)
        if any(max(env.pad_force(o)) > OTHER_N for o in env.active() if o is not it and not mates(it, o)):
            return False
        return self.bundle_held(it, mates)

    def bundle_held(self, it, mates) -> bool:
        """``it`` on a pad and each pad on ``it`` or on a part that goes along with it (``mates(it, o)``): two
        parts side by side, or one between a pad and ``it``."""
        env = self.env
        per_pad = np.zeros(2)
        for o in env.active():
            if o is it or mates(it, o):
                per_pad = np.maximum(per_pad, np.asarray(env.pad_force(o), float))
        return max(env.pad_force(it)) >= HELD_N and bool(np.all(per_pad >= HELD_N))

    def pinch(self, it, pin: Pinch, z_clear: float = 0.0, squeeze: float | None = None, track: bool = False,
              mates=None, slow_push: bool = False, track_max: float | None = None, push_guard: float | None = None,
              held_check=None, firm: float | None = None, firm_slip: float | None = None, give=None,
              centre: bool = False, two_stage: bool = False):
        """Over the pre-grasp point, down the approach (guarded), close to a squeeze and check the hold.  ``track``:
        the grasp point follows the part's measured motion since the plan, at the pre-grasp point, at every step of
        the descent and before the close (parts leaning on others in a bin jitter and sink: 2.2 and 6.1 mm between
        plan and close in 02, seed 0), and a part that moved more than TRACK_MAX (or ``track_max``, which also stops
        the descent once it is passed) is left to be planned again.  ``slow_push``: a pinch planned to push into the
        other parts more than PUSH_SLOW comes down at PUSH_DESCEND, guarded at ``push_guard`` if given (GUARD_N
        stops it on the first part it was planned to push aside: 2.9 N on a bolt, 03 nut n9, seed 1).  Returns
        whether the part is held (alone, or with ``mates`` as in ``holds``; or, given ``held_check``, whether
        ``held_check()`` is true after the close).  ``firm`` (N): after the close, ``firm_up`` to that (with
        ``firm_slip`` as its ``slip``).  ``give``: the directions the arm yields along while the fingers close
        (``Pilot.close``; by default all three), or a function of the pinch giving them.  ``centre``: close with
        ``close_centred`` instead of ``Pilot.close``.  ``two_stage``: a pinch that comes down at PUSH_DESCEND
        comes down at DESCEND_SPEED (guarded at GUARD_N) until PUSH_ZONE before the fingers first come near
        another part (``first_touch``, on the parts as they are at the pre-grasp point); if that guard stops it,
        the rest is at PUSH_DESCEND from where it stopped."""
        self.pilot.bias[:] = 0.0
        q = self.quat(pin.a, pin.c)
        moved = self.motion_since(it, pin.station) if track else (lambda: np.zeros(3))
        limit = TRACK_MAX if track_max is None else track_max
        stop = (lambda: float(np.linalg.norm(moved())) > limit) if track and track_max is not None else None
        pre = pin.p - pin.pre * pin.a
        yield from self.travel(pre, q, pin.gap, z_clear=z_clear)
        d = moved()
        if float(np.linalg.norm(d)) > limit:
            return False
        if float(np.linalg.norm(d)) > 0.0005:
            yield from self.glide(pre + d, q, pin.gap, speed=0.03, t_min=0.1)
        pushing = slow_push and pin.push > PUSH_SLOW
        speed = PUSH_DESCEND if pushing else DESCEND_SPEED
        guard = push_guard if pushing and push_guard is not None else GUARD_N
        if pushing and two_stage:
            s = first_touch(self.grip, clutter_for(self.env, it), pin) + PUSH_ZONE
            if s < pin.pre - TOUCH_SCAN:
                yield from self.guarded(pin.p - s * pin.a, pin.gap, follow=moved if track else None, stop=stop)
        hit = yield from self.guarded(pin.p, pin.gap, speed=speed, guard=guard, follow=moved if track else None,
                                      stop=stop)
        if hit:
            yield from self.back_off(pin)
            return False
        d = moved()
        if float(np.linalg.norm(d)) > limit:
            yield from self.back_off(pin)
            return False
        yield from self.pilot.reach(pin.p + d, q, pin.gap, tol=0.0008, rot_tol=0.7 * DEG, timeout=1.5)
        self.p = pin.p + d
        tip = self.pilot.grasp_now() + self.approach() * self.grip.tip
        top = float(self.env.item_verts(it)[:, 2].max()) - self.table_z
        if float(tip[2]) - self.table_z < 0.004 and tilt_of(pin.a) < 20 * DEG and top < THIN:
            yield from self.touch()
        n = SQUEEZE_N.get(it.kind, 2.0) if squeeze is None else squeeze
        dirs = give(pin) if callable(give) else give
        if centre:
            yield from self.close_centred(q, pin.gap, n, give=dirs)
        else:
            yield from self.pilot.close(self.p, q, pin.gap, squeeze=n, give=dirs)
            self.gap = self.pilot.grip_gap
        if firm is not None:
            yield from self.firm_up(it, firm, slip=firm_slip)
        if self.holds(it, mates) if held_check is None else held_check():
            return True
        yield from self.back_off(pin)
        return False

    def close_centred(self, q, gap_from: float, squeeze: float, give=None, hold: float = 0.3,
                      speed: float = CENTRE_SPEED):
        """Close the fingers from ``gap_from`` at ``speed`` m/s of gap; while one pad touches something
        (CENTRE_TOUCH_N) and the other nothing, the hand moves towards the touching pad by half of each closing
        step, so that pad stays where it is and the other comes to meet the part (at most CENTRE_SHIFT, and not
        once the hand feels CENTRE_GUARD_N).  Pushed by one pad alone, a part turned or slid out from between them
        (03 l8-n12, seed 0: 0.0 and 1.19 N on the pads after the close, a long bolt; 0.42 and 0.04 N on l6p5-n12).
        With both pads on something (0.5 N each, as ``Pilot.close``), squeeze with ``squeeze`` N per finger
        (``Pilot.squeeze_gap``) and hold ``hold`` s; with none by the time the gap is closed, the drive squeezes
        with its force cap.  The arm yields along ``give`` meanwhile (``Pilot.give``; by default along all three
        axes, as ``Pilot.close``).  Leaves the gap command in ``self.gap`` and the grasp target in ``self.p``."""
        dirs = np.eye(3) if give is None else give
        c = self.closing()
        p = self.p.copy()
        step = speed * self.dt
        g = gap_from
        shift = 0.0
        for k in range(max(1, int(gap_from / step))):
            f = self.pilot.pad_forces()
            if min(f) > 0.5:
                g = self.pilot.squeeze_gap(squeeze, self.pilot.gap_now())
                break
            g = max(0.0, gap_from - step * (k + 1))
            if (max(f) > CENTRE_TOUCH_N > min(f) and shift < CENTRE_SHIFT
                    and float(np.linalg.norm(self.pilot.hand_force())) < CENTRE_GUARD_N):
                p = p + (0.5 * step if f[1] > f[0] else -0.5 * step) * c
                shift += 0.5 * step
            yield self.pilot.action(p, q, g)
            self.pilot.give(dirs)
        else:
            g = 0.0
        for _ in range(max(1, int(hold / self.dt))):
            if g <= 0.0 and min(self.pilot.pad_forces()) > 0.5:
                g = self.pilot.squeeze_gap(squeeze, self.pilot.gap_now())
            yield self.pilot.action(p, q, g)
            self.pilot.give(dirs)
        self.p, self.gap = p, g

    def firm_up(self, it, newtons: float, step: float = FIRM_STEP, max_close: float = FIRM_MAX,
                slip: float | None = None):
        """Close further, ``step`` of the gap command per control step, until both pads press on ``it`` with
        ``newtons`` (at most ``max_close`` past the squeeze), and hold 0.2 s: on a round or tilted part the pads
        pressed with 1.0 and 1.6 N after a close to EXTRACT_N, and pulled from the pile the part slid out (C04,
        seed 0).  ``slip``: stop, and open back by FIRM_SLIP_BACK, once the weaker pad's force falls below this
        fraction of the most it reached (the part turning out of the pinch)."""
        closed = top = 0.0
        while closed < max_close and min(self.env.pad_force(it)) < newtons:
            f = min(self.env.pad_force(it))
            top = max(top, f)
            if slip is not None and f < slip * top:
                self.gap += min(FIRM_SLIP_BACK, closed)
                break
            self.gap = max(0.0, self.gap - step)
            closed += step
            yield self.pilot.action(self.p, self.q, self.gap)
        yield from self.hold(0.2)

    def motion_since(self, it, point):
        """A function that gives how far the material point of part ``it`` now at ``point`` (world) has moved since
        this call (world, m), on the part's measured pose."""
        p0, R0 = self.env.item_pose(it)
        point = np.asarray(point, float)
        local = R0.T @ (point - p0)

        def moved() -> np.ndarray:
            p, R = self.env.item_pose(it)
            return p + R @ local - point
        return moved

    def touch(self, max_down: float = 0.0025, back: float = 0.0003):
        """Lower the fingertips onto the table in TOUCH_STEP steps until it pushes back with TOUCH_N, then lift them
        ``back`` off it: a thin part lying on the table is lower than the pads' lower ends otherwise, and the arm
        pressed on the table by its settling error pushes tens of N."""
        down = 0.0
        while down < max_down:
            self.p = self.p - UP * TOUCH_STEP
            down += TOUCH_STEP
            yield self.pilot.action(self.p, self.q, self.gap)
            if float(self.pilot.hand_force() @ UP) > TOUCH_N:
                break
        self.p = self.p + UP * back
        yield from self.hold(0.1)

    def back_off(self, pin: Pinch):
        """Open and leave back along the approach."""
        yield from self.open_to(pin.gap)
        yield from self.glide(self.p - pin.pre * pin.a, self.q, self.gap, speed=0.1)

    def open_to(self, gap: float, seconds: float = 0.4):
        g0 = self.gap
        n = max(1, int(seconds / self.dt))
        for k in range(n):
            self.gap = g0 + (gap - g0) * (k + 1) / n
            yield self.pilot.action(self.p, self.q, self.gap)
        self.gap = gap

    def lift(self, direction, dist: float, slow: float = 0.03):
        """Out along ``direction``: the first ``slow`` m at LIFT_SPEED, the rest at the travel speed."""
        d = unit(direction)
        yield from self.glide(self.p + d * min(slow, dist), self.q, self.gap, speed=LIFT_SPEED)
        if dist > slow:
            yield from self.glide(self.p + d * (dist - slow), self.q, self.gap)

    def release(self, it, retreat=None, open_by: float = 0.012, back: float = 0.05):
        """Open the fingers ``open_by`` past the hold, wait, and leave back along the approach (or ``retreat``)."""
        yield from self.open_to(self.gap + open_by)
        yield from self.hold(0.2)
        a = self.approach()
        d = -a if retreat is None else unit(retreat)
        yield from self.glide(self.p + d * back, self.q, self.gap, speed=0.08)

    def approach(self) -> np.ndarray:
        R = quat_to_mat(self.q)
        return R @ self.pilot.approach_w

    def closing(self) -> np.ndarray:
        R = quat_to_mat(self.q)
        return R @ self.pilot.closing_w

    def rest(self, seconds: float = 3.0, z: float = 0.30):
        """Up to ``z``, open, and still: the robot stops and touches nothing."""
        if self.p[2] < z:
            yield from self.glide(np.array([self.p[0], self.p[1], z]), self.q, self.gap, speed=0.15)
        yield from self.settle(tol=0.003, timeout=1.0)
        yield from self.hold(seconds)

    # ── the held part ──
    def held_points(self, it) -> np.ndarray:
        return self.env.item_verts(it, full=True)

    def carry_pose(self, it, R_turn: np.ndarray, place_low, place_xy=None, anchor="centre"):
        """The grasp point and wrist orientation that turn the held part by ``R_turn`` (about the grasp point) and
        put its lowest point at height ``place_low``, its footprint's centre (or its lowest point, ``anchor``
        "lowest") over ``place_xy``."""
        g = self.pilot.grasp_now()
        X = (self.held_points(it) - g) @ R_turn.T
        low = X[np.argmin(X[:, 2])]
        ref = 0.5 * (X.min(0) + X.max(0)) if anchor == "centre" else low
        p = np.array([place_xy[0] - ref[0], place_xy[1] - ref[1], place_low - low[2]])
        R0 = quat_to_mat(self.q)
        return p, mat_to_quat(R_turn @ R0)

    def wait_still(self, items, seconds: float = SETTLE_S, speed: float = 0.005, timeout: float = 2.5):
        """Hold until every part in ``items`` is slower than ``speed`` (at least ``seconds``)."""
        yield from self.hold(seconds)
        for _ in range(int(timeout / self.dt)):
            if all(self.env.speed(it) < speed for it in items):
                return True
            yield self.pilot.action(self.p, self.q, self.gap)
        return False


def wait_settled(pk: Picker, items, tol: float = 0.0005, window: float = 0.5, timeout: float = 4.0):
    """Hold until no point of ``items`` moves more than ``tol`` over ``window`` s (at most ``timeout`` s): a fill
    can still be settling when the episode starts (02 horizontal, seed 1: a chopstick resting on two others sank
    5 mm over the first 2 s with the arm held at home), and a plan made on a moving pile is out of date by the time
    the fingers come down.  Returns whether they came to rest."""
    env = pk.env
    waited = 0.0
    while waited < timeout:
        before = {it.label: env.item_verts(it).copy() for it in items}
        yield from pk.hold(window)
        waited += window
        if all(float(np.linalg.norm(env.item_verts(it) - before[it.label], axis=1).max()) < tol for it in items):
            return True
    return False


def yaw_to(axis_from, axis_to) -> np.ndarray:
    """The turn about the vertical that brings the horizontal direction of ``axis_from`` onto ``axis_to`` or its
    opposite, whichever is the smaller turn."""
    u = unit(axis_from - UP * float(axis_from @ UP))
    v = unit(axis_to - UP * float(axis_to @ UP))
    ang = math.atan2(float(np.cross(u, v) @ UP), float(u @ v))
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang < -math.pi / 2:
        ang += math.pi
    return axis_angle(UP, ang)


# ── picks and places shared by the experts ───────────────────────────────────────────────────────────────────────
def com_world(env, it) -> np.ndarray:
    """A part's centre of mass (world), from its link's inertial frame."""
    p, R = env.item_pose(it)
    link = it.entity.base_link
    c = getattr(link, "inertial_pos", None)
    c = np.zeros(3) if c is None else np.asarray(c.cpu() if hasattr(c, "cpu") else c, float).reshape(-1)[:3]
    return p + R @ c


def stations_along(env, it, step: float = 0.006, margin: float = 0.010) -> list:
    """World points along a part's long axis (its body x), every ``step``, ``margin`` in from its ends."""
    p, R = env.item_pose(it)
    c = 0.5 * (it.lo + it.hi)
    xs = np.arange(it.lo[0] + margin, it.hi[0] - margin + 1e-9, step)
    return [p + R @ np.array([x, c[1], c[2]]) for x in xs]


def lying_candidates(pk: Picker, it, tilts=(0.0, 15.0, -15.0, 30.0, -30.0)) -> list:
    """Pinches across a part lying along its body x (a utensil, a screw or bolt on its side), from above."""
    env = pk.env
    _, R = env.item_pose(it)
    if it.kind == "nut":                         # a nut on a face: across any two sides, from above
        return candidates(pk.grip, env.item_surface(it), frames_free(tilts=(0.0,), n_turns=12),
                          [com_world(env, it)], depths_bottom)
    return candidates(pk.grip, env.item_surface(it), frames_lying(R[:, 0], tilts), stations_along(env, it),
                      depths_bottom)


def lying_preference(env, it):
    """Prefer pinches near the part's centre of mass, from straight above, and (for a nut) across its flats."""
    com = com_world(env, it)
    L = float(it.hi[0] - it.lo[0])

    def f(pin: Pinch) -> float:
        return -3.0 * float(np.linalg.norm(pin.station - com)) / L - 1.0 * tilt_of(pin.a) - 60.0 * pin.width * (
            it.kind == "nut")
    return f


def avoiding(prefer, failed: list):
    """A preference that also keeps away from the grasp points of pinches that failed (``failed``)."""
    def f(pin: Pinch) -> float:
        base = prefer(pin) if prefer else 0.0
        return base - sum(2.0 for q in failed if np.linalg.norm(pin.p - q) < 0.006)
    return f


def pick(pk: Picker, it, plan, prefer=None, tries: int = 4, z_clear: float = 0.0, lift=UP, lift_by: float = 0.06):
    """Plan (``plan(pk, it)`` gives the candidates), pinch and lift ``it``, planning again after a failed try (away
    from where it failed).  Returns the pinch used, or None."""
    env = pk.env
    failed: list = []
    for _ in range(tries):
        cl = clutter_for(env, it)
        pin = best_pinch(pk.grip, cl, plan(pk, it), pk.table_z, prefer=avoiding(prefer, failed))
        if pin is None:
            return None
        ok = yield from pk.pinch(it, pin, z_clear=z_clear)
        if not ok:
            failed.append(pin.p.copy())
            continue
        yield from pk.lift(lift, lift_by)
        if pk.holds(it):
            return pin
        yield from pk.open_to(pin.gap)
        yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
    return None


def fit_offset(env, it, b, X: np.ndarray, offset) -> np.ndarray:
    """``offset`` (bin frame, xy) cut back so the part's footprint (its points ``X``, centred) fits the bin's
    opening 2 mm in from the rim."""
    o, Rb = env.bin_pose(b)
    Q = (X - X.mean(0)) @ Rb
    half = 0.5 * (Q.max(0) - Q.min(0))[:2]
    room = np.maximum(np.asarray(b.geom.inner_rim) - 0.002 - half, 0.0)
    return np.clip(np.asarray(offset, float), -room, room)


def along_turn(pk: Picker, axis_from, axis_to) -> np.ndarray:
    """The turn about the vertical that lays ``axis_from`` along ``axis_to`` either way round, whichever leaves the
    wrist nearer its home orientation."""
    R1 = yaw_to(axis_from, axis_to)
    R2 = axis_angle(UP, math.pi) @ R1
    return R1 if pk.wrist_off(pk.turned(R1)) <= pk.wrist_off(pk.turned(R2)) else R2


def finger_points(pk: Picker, p, q) -> np.ndarray:
    """The fingers' hull vertices (world) with the grasp point at ``p``, the wrist at ``q`` and the fingers as open
    as they are measured."""
    R = quat_to_mat(q)
    H = pk.grip.hull_vertices(p, R @ pk.pilot.approach_w, R @ pk.pilot.closing_w, pk.pilot.gap_now())
    return np.vstack([V for V, h in zip(H, pk.grip.hulls, strict=True) if h[1]])


def top_under(env, C: np.ndarray, skip, margin: float) -> float:
    """The highest point (world z) of the parts not in ``skip`` that lies within ``margin`` of the footprint of the
    points ``C`` (world; their convex hull in the horizontal), or -inf."""
    eq = ConvexHull(C[:, :2]).equations
    top = -np.inf
    for o in env.active():
        if any(o is s for s in skip):
            continue
        V = env.item_verts(o)
        m = np.all(V[:, :2] @ eq[:, :2].T + eq[:, 2] <= margin, axis=1)
        if m.any():
            top = max(top, float(V[m, 2].max()))
    return top


def put_in_bin(pk: Picker, it, b, offset=(0.0, 0.0), along: bool = False, above: float = 0.008, guard=None):
    """Carry the held part over bin ``b`` (turned to lie along the bin's length if ``along``), its footprint's centre
    over ``offset`` (bin frame) from the bin's centre and its lowest point ``above`` the rim, let go and leave
    upwards.  With ``guard`` (N), the way down stops once the contact force on the hand passes it and the part is
    let go there.  With parts standing out of the bin, the part and the fingers pass STAND_CLEAR over every part on
    the way, are let go at least STAND_CLEAR over the parts under them (STAND_MARGIN), and come down the last
    STAND_ZONE at DESCEND_SPEED, guarded (``guard``, else POCKET_GUARD_N): long bolts lean out of the fastener bin,
    and the fingers coming down at TRAVEL_SPEED met one at 43-45 N (08 llong n8, seed 0).  The fingers open unless
    nothing is left on a pad: a bolt pressed among those, another on a pad too, no longer counted as held, and
    without the release it went up with the hand (seed 2).  Returns whether the part came to rest in the bin."""
    env = pk.env
    o, Rb = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    g = pk.pilot.grasp_now()
    X = pk.held_points(it)
    hang = float(g[2] - X[:, 2].min())
    corners = np.array([o + Rb @ np.array([sx * b.geom.outer[0], sy * b.geom.outer[1], 0.0])
                        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)])
    standing = top_under(env, corners, [it], 0.0) > rim

    def aim():
        """The grasp point and wrist orientation where the part is let go, on its measured pose, and how far
        what is carried hangs below the grasp point there."""
        g = pk.pilot.grasp_now()
        X = pk.held_points(it)
        _, R = env.item_pose(it)
        R_turn = along_turn(pk, R[:, 0], Rb[:, 0]) if along else np.eye(3)
        off = fit_offset(env, it, b, (X - g) @ R_turn.T + g, offset)
        xy = (o + Rb @ np.array([off[0], off[1], 0.0]))[:2]
        p, q = pk.carry_pose(it, R_turn, rim + above, xy)
        C = np.vstack([(X - g) @ R_turn.T + p, finger_points(pk, p, q)])
        low = float(C[:, 2].min())
        hang = float(p[2]) - low
        if standing:
            p = p + UP * max(0.0, top_under(env, C, [it], STAND_MARGIN) + STAND_CLEAR - low)
        return p, q, hang

    p, q, hang_there = aim()
    if standing:
        hang_now = float(g[2]) - min(float(X[:, 2].min()), float(finger_points(pk, g, pk.q)[:, 2].min()))
        z_clear = max(rim + hang + 0.03, top_of_scene(env, it) + max(hang_now, hang_there) + STAND_CLEAR)
        stopped = yield from pk.travel(p + UP * STAND_ZONE, q, pk.gap, z_clear=z_clear, guard=guard)
        if not stopped:
            stopped = yield from pk.glide(p, q, pk.gap, speed=DESCEND_SPEED,
                                          guard=POCKET_GUARD_N if guard is None else guard)
    else:
        stopped = yield from pk.travel(p, q, pk.gap, z_clear=rim + hang + 0.03, guard=guard)
    if not any(max(env.pad_force(x)) > OTHER_N for x in env.active()):
        return env.in_bin(it, b)
    if not stopped and pk.holds(it):
        # aim again on the part's measured pose (it may have turned in the pads on the way)
        p, q, _ = aim()
        yield from pk.glide(p, q, pk.gap, speed=0.05,
                            guard=POCKET_GUARD_N if standing and guard is None else guard)
    yield from pk.settle()
    yield from pk.release(it, retreat=UP)
    yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
    yield from pk.wait_still([it])
    return env.in_bin(it, b)


def nearest(pk: Picker, items) -> list:
    """``items`` by the horizontal distance of their centre from the grasp point."""
    g = pk.pilot.grasp_now()
    return sorted(items, key=lambda it: float(np.linalg.norm(pk.env.item_pose(it)[0][:2] - g[:2])))


# ── standing parts: the vertical bin ─────────────────────────────────────────────────────────────────────────────
def up_axis(env, it) -> np.ndarray:
    """A part's long axis (body x), pointing up."""
    x = env.item_pose(it)[1][:, 0]
    return x if x[2] >= 0 else -x


def top_station(env, it) -> np.ndarray:
    """The point of a standing part's axis at its upper end."""
    p, R = env.item_pose(it)
    c = 0.5 * (it.lo + it.hi)
    return p + R @ np.array([it.hi[0] if R[2, 0] >= 0 else it.lo[0], c[1], c[2]])


def standing_candidates(pk: Picker, it, blends=(0.0, 0.35, 0.7, 1.0), n_turns: int = 12,
                        depths=(0.012, 0.018, 0.026, 0.034)) -> list:
    """Pinches on a standing part's upper end: the approach down its axis or blended towards straight down, the
    closing axis at any turn about it, the fingertips ``depths`` past its end (a chopstick's last 10 mm is its
    point)."""
    env = pk.env
    return candidates(pk.grip, env.item_surface(it), frames_axial(up_axis(env, it), blends, n_turns),
                      [top_station(env, it)], depths_top(*depths))


def standing_preference(env, it):
    """Prefer approaching along the part's axis (it is pulled out along it), pinching deeper on its end and, for a
    knife or a spoon, across its thickness: pinched across its width the pads met a blade's or a bowl's curved
    edges at a point each, the part turned about the line between them and slid out as it was pulled from the
    pile (C04, seed 0, with 0.4 and 4.4 N per pad).  A fork is left free: its head bends across its thickness."""
    up = up_axis(env, it)
    thin = 60.0 if it.kind in ("knife", "spoon") else 0.0

    def f(pin: Pinch) -> float:
        return -1.0 * math.acos(max(-1.0, min(1.0, float(pin.a @ -up)))) + 40.0 * min(pin.depth, 0.02) \
            - thin * pin.width
    return f


# a utensil standing in a bin with its neighbours leaning on its upper end may have no pinch clear of them (02 mixed
# n12, seed 2: every one of the 192 pinches on each of the three chopsticks had another utensil where the closing
# fingers would meet it): the closed fingers nudge its upper end sideways and the expert plans again (02 mixed n14,
# seed 0: a nudge with 1.25 N on the hand moved a chopstick's upper end by 40 mm, and it could be pinched).  Shoved
# further, a jammed bundle pushes back: in n12 seed 2 a 27 mm sweep at 30 mm/s met 17-26 N within a control step and
# freed nothing
STIR_BELOW = 0.025           # m, the fingertips under the top
STIR_CLEAR = 0.003           # m, the leading finger behind the upper end before the nudge
STIR_PUSH = 0.008            # m, the upper end pushed this far
STIR_SPEED = 0.01            # m/s
STIR_GAP = 0.004             # m, the fingers' opening while they nudge


def stir(pk: Picker, items):
    """Nudge the upper end of one of ``items`` (standing in a bin) sideways with the closed fingers, STIR_PUSH
    at STIR_SPEED and stopping at GUARD_N: the highest with a place beside its upper end, on the side away from the
    push, that the fingers reach from above 2 mm clear of everything, the hand clear of the bins, pushing it where
    there is the most room.  Returns whether a nudge was made."""
    env = pk.env
    walls = np.vstack([env.bin_surface(bb) for bb in env.bins])
    for it in highest_first(env, items):
        S = env.item_surface(it)
        top = S[np.argmax(S[:, 2])]
        z_tip = float(top[2]) - STIR_BELOW
        sec = S[S[:, 2] > z_tip - 0.005]
        others = [env.item_surface(o) for o in env.active() if o is not it]
        X = np.vstack(others) if others else np.full((1, 3), 1e3)
        X = X[np.linalg.norm(X[:, :2] - top[:2], axis=1) < 0.15]
        otree = cKDTree(X) if len(X) else None
        best = None
        for k in range(8):
            d = np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0.0])
            g = np.array([top[0], top[1], z_tip + pk.grip.tip])
            P = pk.grip.world(g, DOWN, d, STIR_GAP)
            P = P[(P[:, 2] > z_tip - 0.005) & (P[:, 2] < float(top[2]) + 0.005)]     # the fingers beside the section
            g = g + d * (float(((sec - top) @ d).min()) - STIR_CLEAR - float(((P - g) @ d).max()))
            run = STIR_CLEAR + STIR_PUSH
            if any(pk.grip.clearance(X, g + UP * s, DOWN, d, STIR_GAP) < 0.002 for s in (0.0, 0.02, 0.05, 0.08)):
                continue
            if any(pk.grip.clearance(walls, g + d * s, DOWN, d, STIR_GAP, fingers=False) < CLEAR_WALL
                   for s in (0.0, run)):
                continue
            room = float(otree.query(sec + d * STIR_PUSH)[0].min()) if otree else 1.0
            if best is None or room > best[0]:
                best = (room, g, d)
        if best is None:
            continue
        _, g, d = best
        yield from pk.travel(g + UP * 0.08, pk.quat(DOWN, d), STIR_GAP, z_clear=top_of_scene(env) + 0.03)
        if not (yield from pk.guarded(g, STIR_GAP, guard=GUARD_N)):
            yield from pk.guarded(g + d * (STIR_CLEAR + STIR_PUSH), STIR_GAP, speed=STIR_SPEED, guard=GUARD_N)
        yield from pk.glide(pk.p + UP * 0.08, pk.q, STIR_GAP, speed=0.1)
        yield from pk.wait_still(list(env.active()), timeout=2.0)
        return True
    return False


def extract_along(pk: Picker, it, b, margin: float = 0.02, speed: float = 0.08, direction=None, mates=None):
    """Pull the held part out of bin ``b`` along its own axis (or ``direction``) until its lowest point is
    ``margin`` over the rim.  Returns whether both pads still hold it (its neighbours may brush a pad on the way
    out), or with ``mates`` whether it is held with them (``Picker.bundle_held``)."""
    env = pk.env
    up = up_axis(env, it) if direction is None else unit(direction)
    o, _ = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    dist = (rim + margin - float(env.lowest(it)[2])) / max(float(up[2]), 0.3)
    if dist > 0:
        yield from pk.glide(pk.p + up * min(0.02, dist), pk.q, pk.gap, speed=0.03)
        if dist > 0.02:
            yield from pk.glide(pk.p + up * (dist - 0.02), pk.q, pk.gap, speed=speed)
    return env.held(it, HELD_N) if mates is None else pk.bundle_held(it, mates)


def top_of_scene(env, but=None) -> float:
    """The highest point of the parts (``but`` the held one, or a list of the held ones) and the bins (world z)."""
    skip = but if isinstance(but, list) else [but]
    tops = [float(env.item_verts(it)[:, 2].max()) for it in env.active() if not any(it is s for s in skip)]
    tops += [float(env.bin_pose(b)[0][2] + b.geom.rim) for b in env.bins]
    return max(tops)


def yaw_onto(u, d) -> np.ndarray:
    """The turn about the vertical that brings the horizontal direction of ``u`` onto ``d``."""
    u = unit(u - UP * float(u @ UP))
    d = unit(d - UP * float(d @ UP))
    return axis_angle(UP, math.atan2(float(np.cross(u, d) @ UP), float(u @ d)))


def footprint_clear(env, X: np.ndarray, margin: float) -> bool:
    """The points ``X`` (world) are ``margin`` clear of every bin's outer footprint, in the horizontal."""
    for b in env.bins:
        Q = env.to_bin(b, X)
        g = b.geom
        if np.any((np.abs(Q[:, 0]) < g.outer[0] + margin) & (np.abs(Q[:, 1]) < g.outer[1] + margin)):
            return False
    return True


REACH_BOX = (0.30, 0.62, -0.32, 0.32)   # m, world x and y where parts are laid on the table


def table_spot(pk: Picker, X_rel: np.ndarray, margin: float = 0.05, step: float = 0.02):
    """The free place nearest the grasp point where a part's points ``X_rel`` (world offsets from the place) lie
    on the table inside REACH_BOX, ``margin`` clear of every bin and every other part."""
    env = pk.env
    others = [it for it in env.active() if not any(env.in_bin(it, b) for b in env.bins)]
    obst = np.vstack([env.item_verts(it) for it in others]) if others else np.zeros((0, 3))
    g = pk.pilot.grasp_now()
    best, bd = None, np.inf
    for x in np.arange(REACH_BOX[0], REACH_BOX[1] + 1e-9, step):
        for y in np.arange(REACH_BOX[2], REACH_BOX[3] + 1e-9, step):
            P = X_rel + np.array([x, y, 0.0])
            if P[:, 0].min() < REACH_BOX[0] - 0.05 or P[:, 0].max() > REACH_BOX[1] + 0.12 or \
                    np.abs(P[:, 1]).max() > REACH_BOX[3] + 0.05:
                continue
            if not footprint_clear(env, P, margin):
                continue
            if len(obst) and cKDTree(obst[:, :2]).query(P[:, :2])[0].min() < margin:
                continue
            d = float(np.hypot(x - g[0], y - g[1]))
            if d < bd:
                best, bd = np.array([x, y]), d
    return best


def push_path(p0, p1, down: float, n: int = 4) -> list:
    """Grasp points along the way of a push with the closed fingers from over a part (grasp point ``p0``) down onto
    it and across to ``p1``: down to ``down`` under ``p0`` (as far as the fingers go if they touch nothing), then
    across to ``p1`` at that height or lower (``n`` steps each), where the gripper is checked against the walls.
    Checked only at the two ends, the closed fingers came down beside a chopstick near a wall, met the bin instead
    and pressed on it at 16-73 N (02 horizontal chopstick n14, seed 0, four rolls)."""
    low = p0 - UP * down
    end = np.array([p1[0], p1[1], min(p1[2], low[2])])
    return [p0 - UP * down * k / n for k in range(n + 1)] + [low + (end - low) * k / n for k in range(1, n + 1)]


def grip_world(pk: Picker, p, q, gap) -> np.ndarray:
    """The gripper's surface points (world) for grasp point ``p``, wrist orientation ``q``, opening ``gap``."""
    R = quat_to_mat(q)
    return pk.grip.world(p, R @ pk.pilot.approach_w, R @ pk.pilot.closing_w, gap)


def lay_down(pk: Picker, it, pivot_to: float = 70.0 * DEG, low: float = 0.004, guard: float | None = None,
             mates=None, follow: bool = False):
    """Lay a part held by its upper end on the table: turned about the vertical to lean away from the bins, carried
    to a free place with its lowest point ``low`` over the table, tipped about that point towards lying (as far as
    ``pivot_to`` from upright, the gripper kept clear of the table), and let go.  With ``guard`` (N), the last
    descent and the tipping stop once the contact force on the hand passes that, and the part is let go there (02
    mixed knife n12, seed 1: the tipping pressed the gripper on the table with 33 N).  With ``mates`` (``mates(it,
    o)``, as in ``Picker.holds``), the parts on the pads along with ``it`` are laid down with it: the place, the
    height and the pivot are found for all of them.  With ``follow``, the tipping stops where the arm no longer
    follows it (the grasp point still more than LAG_MAX off its target once ``glide`` has waited), and the part is
    let go from where the hand is: tipping a chopstick towards the robot's base, 0.44 m from it, the arm fell 35 mm
    behind as the target went on down, then swung the hand into the table at 168 N (02 vertical chopstick n12, seed
    1; at 1146 N for the rest of the episode on n14, seed 1).  Returns whether ``it`` came to rest on the table."""
    env = pk.env
    up = up_axis(env, it)
    g = pk.pilot.grasp_now()
    carried = [it] + ([o for o in env.active() if o is not it and mates(it, o) and max(env.pad_force(o)) > OTHER_N]
                      if mates is not None else [])
    X = np.vstack([pk.held_points(o) for o in carried])
    L = float(np.ptp(X @ up))
    hang = float(g[2] - X[:, 2].min())
    best = None
    for ang in np.arange(0.0, 2 * math.pi, math.pi / 4):
        d = np.array([math.cos(ang), math.sin(ang), 0.0])
        R_turn = yaw_onto(up, d)
        Xt = (X - g) @ R_turn.T
        low_pt = Xt[np.argmin(Xt[:, 2])]
        # the part lying from its lowest point towards d
        lying = np.array([low_pt + d * s for s in np.linspace(0.0, L, 12)]) - low_pt
        lying[:, 2] = 0.0
        if pk.wrist_off(pk.turned(R_turn)) > WRIST_MAX:
            continue
        spot = table_spot(pk, lying)
        if spot is None:
            continue
        cost = float(np.hypot(*(spot - g[:2]))) + 0.05 * abs(ang - math.pi)
        if best is None or cost < best[0]:
            best = (cost, d, R_turn, spot)
    if best is None:
        return False
    _, d, R_turn, spot = best
    Xt = (X - g) @ R_turn.T                  # as ``Picker.carry_pose`` (anchor "lowest"), over all that is carried
    low_pt = Xt[np.argmin(Xt[:, 2])]
    p = np.array([spot[0] - low_pt[0], spot[1] - low_pt[1], pk.table_z + low + 0.03 - low_pt[2]])
    q = mat_to_quat(R_turn @ quat_to_mat(pk.q))
    yield from pk.travel(p, q, pk.gap, z_clear=top_of_scene(env, carried) + hang + 0.03)
    hit = yield from pk.glide(p - UP * 0.03, q, pk.gap, speed=0.04, guard=guard)
    if not pk.holds(it, mates):
        return False
    # tip it over about its lowest point, as far as the gripper stays 4 mm over the table
    piv = min((env.lowest(o) for o in carried), key=lambda P: float(P[2])).copy()
    k = unit(np.cross(UP, d))
    tilt = math.acos(max(-1.0, min(1.0, float(up_axis(env, it) @ UP))))
    p0, R0 = pk.p.copy(), quat_to_mat(pk.q)
    th_max = 0.0
    for th in np.arange(2.0 * DEG, max(0.0, pivot_to - tilt) + 1e-9, 2.0 * DEG):
        Rk = axis_angle(k, th)
        if float(grip_world(pk, piv + Rk @ (p0 - piv), mat_to_quat(Rk @ R0), pk.gap)[:, 2].min()) < \
                pk.table_z + 0.004:
            break
        th_max = th
    n = max(1, int(th_max / (2.0 * DEG)))
    for j in range(1, n + 1):
        if hit:
            break
        Rk = axis_angle(k, th_max * j / n)
        hit = yield from pk.glide(piv + Rk @ (p0 - piv), mat_to_quat(Rk @ R0), pk.gap, speed=0.08, t_min=0.1,
                                  guard=guard)
        if follow and pk.lag()[0] > LAG_MAX:
            pk.p = pk.pilot.grasp_now() - pk.pilot.bias
            break
    yield from pk.release(it, back=0.04)
    yield from pk.glide(pk.p + UP * 0.06, pk.q, pk.gap, speed=0.1)
    yield from pk.wait_still(carried, timeout=4.0)
    return env.on_table(it)


def place_on_table(pk: Picker, it, low: float = 0.003, guard: float | None = None):
    """Put a part held from above down on a free place on the table (its lowest point ``low`` over it) and let
    go; with ``guard`` (N), the last descent stops once the contact force on the hand passes that.  Returns whether
    it came to rest on the table."""
    env = pk.env
    g = pk.pilot.grasp_now()
    X = pk.held_points(it)
    hang = float(g[2] - X[:, 2].min())
    Xr = X - 0.5 * (X.min(0) + X.max(0))
    Xr[:, 2] = 0.0
    spot = table_spot(pk, Xr)
    if spot is None:
        return False
    p, q = pk.carry_pose(it, np.eye(3), pk.table_z + low + 0.03, spot)
    yield from pk.travel(p, q, pk.gap, z_clear=top_of_scene(env, it) + hang + 0.03)
    yield from pk.glide(p - UP * 0.03, q, pk.gap, speed=0.04, guard=guard)
    yield from pk.release(it, retreat=UP)
    yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap)
    yield from pk.wait_still([it])
    return env.on_table(it)


# ── into the vertical bin ────────────────────────────────────────────────────────────────────────────────────────
def pocket(pk: Picker, it, b, depth: float, step: float = 0.003, turns=(0.0, 45.0, 90.0, 135.0), avoid=(),
           max_turn=None, reach=None):
    """Where to lower a part held by its upper end into bin ``b``: over the bin's opening, its lowest point
    ``depth`` under the rim, turned about the vertical by one of ``turns`` (deg).  The part's lower end (what goes
    into the bin) keeps POCKET_WALL from the bin's walls; among the parts already in the bin the place with the most
    room for it is chosen, the room for its upper end and the gripper counting less (the parts standing in the bin
    are loose: brushing their upper ends aside is how a hand puts one more in).  ``avoid``: places (world xy) that
    did not work, kept 8 mm away from.  ``max_turn`` (rad): leave out turns of the wrist larger than that (a part
    stood up by ``stand_up`` must not be turned through the home orientation on the way).  ``reach`` (m): leave
    out places whose grasp point is farther than that from the robot's base, horizontally (a part leaning in the
    hand puts the grasp point well off its lowest point).  Returns (grasp point, wrist orientation, score) or
    None."""
    env = pk.env
    o, Rb = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    g = pk.pilot.grasp_now()
    S = env.item_surface(it)
    stored = [env.item_surface(o_) for o_ in env.active() if o_ is not it]
    obst = np.vstack(stored) if stored else np.full((1, 3), 1e3)
    obst = obst[np.linalg.norm(obst[:, :2] - o[:2], axis=1) < 0.30] if stored else obst
    otree = cKDTree(obst if len(obst) else np.full((1, 3), 1e3))
    W = np.vstack([env.bin_surface(bb) for bb in env.bins])
    wtree = cKDTree(W[np.linalg.norm(W[:, :2] - o[:2], axis=1) < 0.30])
    hx, hy = (np.asarray(b.geom.inner_rim) - POCKET_WALL)
    best = None
    for t in turns:
        R_turn = axis_angle(UP, t * DEG)
        R_back = axis_angle(UP, (t - 180.0) * DEG)       # the same footprint turned the other way round
        if pk.wrist_off(pk.turned(R_back)) < pk.wrist_off(pk.turned(R_turn)):
            R_turn = R_back
        St = (S - g) @ R_turn.T
        low = St[np.argmin(St[:, 2])]
        lower = St[St[:, 2] < low[2] + depth + 0.02]
        upper = St[St[:, 2] >= low[2] + depth + 0.02]
        R1 = R_turn @ quat_to_mat(pk.q)
        q1 = mat_to_quat(R1)
        if max_turn is not None and quat_angle(pk.q, q1) > max_turn + 1e-6:
            continue
        G = grip_world(pk, np.zeros(3), q1, pk.gap)
        for x in np.arange(-hx, hx + 1e-9, step):
            for y in np.arange(-hy, hy + 1e-9, step):
                target = o + Rb @ np.array([x, y, 0.0])
                if any(np.hypot(*(target[:2] - np.asarray(a_))) < 0.008 for a_ in avoid):
                    continue
                p = np.array([target[0] - low[0], target[1] - low[1], rim - depth - low[2]])
                if reach is not None and float(np.linalg.norm(p[:2])) > reach:
                    continue
                if float(wtree.query(lower + p, distance_upper_bound=0.01)[0].min()) < POCKET_WALL or \
                        float(wtree.query(G + p, distance_upper_bound=0.01)[0].min()) < CLEAR_WALL:
                    continue
                d_low = float(otree.query(lower + p, distance_upper_bound=0.01)[0].min())
                d_up = float(otree.query(upper + p, distance_upper_bound=0.01)[0].min()) if len(upper) else 0.01
                d_grip = float(otree.query(G + p, distance_upper_bound=0.01)[0].min())
                score = min(d_low, 0.008) + 0.3 * min(d_up, 0.008) + 0.3 * min(d_grip, 0.008)
                if best is None or score > best[2]:
                    best = (p, q1, score, target[:2].copy())
    return best


STAND_TURN_S = 3.0           # s, the least time a stand-up turn takes
STAND_SETTLE_S = 3.0         # s, the longest the arm is given to reach the turned pose


def stand_up(pk: Picker, it, clear: float = 0.03, over=None):
    """Turn a part picked lying (pinched across it from above, near its centre of mass) to stand upright between the
    pads, as ``insert_upright`` wants it: raised first so that its ends clear everything under them by ``clear``
    while it turns, then turned by 90 deg about the closing axis over STAND_TURN_S, and held until the arm has
    reached the turned pose.  Returns whether it is still held.

    Where it is turned decides which way: in place, the way that swings the wrist away from the robot's base (within
    WRIST_MAX of its home orientation; the other way, with the fingers pointing away from the base at 0.5 m out and
    0.32 m up, the grasp point strayed 54 mm from its target, C04 seed 0).  With ``over`` (world xy, where the part
    goes next) it is carried there lying and turned the way that keeps the wrist nearer the base: with the wrist on
    the far side of the grasp point over C04's sorting bins, 0.62-0.69 m out, the arm could not reach the pockets
    (the grasp point 51 mm off, C04 seed 0)."""
    env = pk.env
    reach = float(np.linalg.norm(pk.held_points(it) - pk.pilot.grasp_now(), axis=1).max())
    z = top_of_scene(env, it) + reach + clear
    if z > pk.p[2]:
        yield from pk.glide(np.array([pk.p[0], pk.p[1], z]), pk.q, pk.gap)
    if over is not None:
        yield from pk.glide(np.array([over[0], over[1], max(z, pk.p[2])]), pk.q, pk.gap)
    c = pk.closing()
    turns = [pk.turned(axis_angle(c, s * 0.5 * math.pi)) for s in (1.0, -1.0)]
    ok = [q for q in turns if pk.wrist_off(q) <= WRIST_MAX] or [min(turns, key=pk.wrist_off)]
    def out(q) -> float:                  # the wrist's distance from the base, on the horizontal
        return float(np.linalg.norm(pk.pilot.wrist_for(pk.p, q)[:2]))
    q1 = max(ok, key=out) if over is None else min(ok, key=out)
    yield from pk.glide(pk.p, q1, pk.gap, t_min=STAND_TURN_S, wait=2.0)
    yield from pk.pilot.reach(pk.p, pk.q, pk.gap, tol=0.002, rot_tol=1.0 * DEG, timeout=STAND_SETTLE_S)
    return pk.holds(it)


def insert_upright(pk: Picker, it, b, depth: float = 0.03, above: float = 0.03, tries: int = 3, max_turn=None,
                   reach=None):
    """Lower a part held by its upper end into a pocket of bin ``b`` (its lowest point ``depth`` under the rim;
    the descent guarded at POCKET_GUARD_N), let go and leave upwards.  On the way down the hand follows the part's
    measured lowest point, keeping it over the pocket (see POCKET_FOLLOW).  A descent stopped with the part's lowest
    point still over the rim, or ending outside the bin's inner footprint, goes back up and tries the next best
    pocket (``max_turn``, ``reach``: see ``pocket``).  Returns whether it came to rest in the bin."""
    env = pk.env
    o, _ = env.bin_pose(b)
    rim = float(o[2] + b.geom.rim)
    avoid: list = []
    for _ in range(tries):
        best = pocket(pk, it, b, depth, avoid=avoid, max_turn=max_turn, reach=reach)
        if best is None:
            return False
        p, q, _, xy = best
        g = pk.pilot.grasp_now()
        hang = float(g[2] - pk.held_points(it)[:, 2].min())
        lift = UP * (depth + above)
        planned = np.array([xy[0], xy[1], rim - depth]) - p      # the lowest point from the grasp point, as planned

        def follow(planned=planned):
            d = planned - (env.lowest(it) - pk.pilot.grasp_now())
            d[2] = 0.0
            n = float(np.linalg.norm(d))
            return d if n <= POCKET_FOLLOW else d * (POCKET_FOLLOW / n)
        yield from pk.travel(p + lift, q, pk.gap, z_clear=top_of_scene(env, it) + hang + 0.03)
        yield from pk.guarded(p, pk.gap, speed=0.03, guard=POCKET_GUARD_N, follow=follow)
        if (env.in_bin(it, b) and float(env.lowest(it)[2]) < rim + POCKET_IN) or not pk.holds(it):
            break
        avoid.append(xy)
        yield from pk.glide(pk.p + lift, pk.q, pk.gap, speed=0.05)
    yield from pk.release(it, retreat=UP, back=0.03)
    yield from pk.glide(pk.p + UP * 0.08, pk.q, pk.gap, speed=0.1)
    yield from pk.wait_still([it], timeout=3.0)
    return env.in_bin(it, b)


# ── parts in any orientation: fasteners in a bin or a pile ──────────────────────────────────────────────────────
def fastener_stations(env, it) -> list:
    """Where the pads may centre on a fastener: its centre of mass and, for a screw or bolt, its head (the kit's
    heads are at the body's +x end) and the middle of its shank."""
    p, R = env.item_pose(it)
    st = [com_world(env, it)]
    if it.kind != "nut":
        c = 0.5 * (it.lo + it.hi)
        L = float(it.hi[0] - it.lo[0])
        st += [p + R @ np.array([it.hi[0] - 0.005, c[1], c[2]]), p + R @ np.array([it.lo[0] + 0.3 * L, c[1], c[2]])]
    return st


def free_candidates(pk: Picker, it, tilts=(0.0, 12.0, 24.0), n_az: int = 6, n_turns: int = 12,
                    depths=depths_bottom) -> list:
    """Pinches on a part in any orientation, from above or tilted up to 24 deg, the closing axis at any turn, the
    fingertips at ``depths``; on a screw or bolt standing or leaning more than STEEP from the horizontal, also on its
    upper end, down its axis (the fingertips 8-16 mm past the end).  The opening is FASTENER_MARGIN each side (the
    fastener bin is tight)."""
    env = pk.env
    S = env.item_surface(it)
    out = candidates(pk.grip, S, frames_free(tilts, n_az, n_turns), fastener_stations(env, it), depths,
                     margin=FASTENER_MARGIN)
    if it.kind != "nut" and float(up_axis(env, it)[2]) > math.sin(STEEP):
        out += candidates(pk.grip, S, frames_axial(up_axis(env, it), (0.0, 0.5, 1.0), n_turns),
                          [top_station(env, it)], depths_top(0.008, 0.012, 0.016), margin=FASTENER_MARGIN)
    return out


# the UMI's fingers fill a kit bin's opening closely: the fastener bin is 37 x 52 mm inside, the fingers 26-33 mm wide
# and, over their last 40 mm, 2-22 mm thick each.  Closing along the bin's length with a 10 mm opening, 0.5 mm from
# the walls (measured on the hulls' sections): the fingers' middle has to be within 2 mm of the bin's long centre
# line, and their tips reach 6.7 mm over the floor at the bin's middle, 12 mm at 4-12 mm from it with the approach
# tilted 8-16 deg towards the near end wall, 18 mm at 16 mm with 24 deg.  A closing axis 5 deg off the bin's length
# costs about 5 mm of depth, and the world-fixed turns of ``frames_free`` (every 15 deg, the bin turned by up to
# 15 deg) left no pinch on a fastener under the rim that cleared the walls (03 n9, seed 0)
BIN_TURNS = (0.0, -2.5, 2.5)     # deg, the closing axis turned off the bin's axis about the vertical
BIN_TILTS = (0.0, 8.0, -8.0, 16.0, -16.0, 24.0, -24.0)   # deg, the approach tilted along the closing axis


def bin_frames(env, b, along: int, turns=BIN_TURNS, tilts=BIN_TILTS) -> list:
    """Grasp frames lined up with bin ``b``: the closing axis along its long (``along`` 0) or short (1) horizontal
    axis, turned off it about the vertical by each of ``turns`` (deg); the approach straight down, tilted along the
    closing axis by each of ``tilts`` (deg); both closing senses."""
    _, R = env.bin_pose(b)
    e = unit(R[:, along] - UP * float(R[:, along] @ UP))
    out = []
    for t in turns:
        c0 = axis_angle(UP, t * DEG) @ e
        w0 = np.cross(DOWN, c0)
        for s in tilts:
            Rt = axis_angle(w0, s * DEG)
            a, c = Rt @ DOWN, Rt @ c0
            out += [(a, c), (a, -c)]
    return out


def bin_stations(env, b, along: int, stations) -> list:
    """``stations`` and each of them moved across the pads' width (along the bin's other horizontal axis) onto the
    bin's centre line: there the fingers, as wide as the bin's narrow side, clear its walls."""
    o, R = env.bin_pose(b)
    u = R[:, 1 - along]
    return [*stations, *(s - u * float((s - o) @ u) for s in stations)]


def bin_candidates(pk: Picker, it, b, along=(0, 1), stations=None, depths=depths_bottom,
                   margin: float = FASTENER_MARGIN) -> list:
    """Pinches on a part in bin ``b`` with the gripper lined up with the bin (``bin_frames``, the closing axis along
    each of its axes in ``along``), the pads centred on the part's ``stations`` (a fastener's by default) or on the
    bin's centre line beside them (``bin_stations``), the fingertips at ``depths``."""
    env = pk.env
    S = env.item_surface(it)
    st = fastener_stations(env, it) if stations is None else stations
    out = []
    for ax in along:
        out += candidates(pk.grip, S, bin_frames(env, b, ax), bin_stations(env, b, ax, st), depths, margin=margin)
    return out


def free_preference(env, it):
    """Prefer an upright approach and a narrow section (the pads on two sides of the part, not its ends)."""
    def f(pin: Pinch) -> float:
        return -1.0 * tilt_of(pin.a) - 40.0 * pin.width
    return f


def highest_first(env, items) -> list:
    """``items`` by the height of their highest point, highest first (the top of a pile is the clearest)."""
    return sorted(items, key=lambda it: -float(env.item_verts(it)[:, 2].max()))


def first_over(pk: Picker, items, plan, prefer, failed=(), clear_wall: float = CLEAR_WALL, max_push: float = np.inf,
               mates=None, rim: bool = False):
    """The best pinch on the first of ``items`` (in the given order) that has one (pushing into the other parts
    at most ``max_push``; ``mates(it, o)``: part ``o`` may be pinched along with ``it``; ``rim``: see
    ``best_pinch``): (item, pinch) or None.  Cheaper than ``best_over`` where planning a part is slow (a fastener's
    grid is a few thousand candidates)."""
    env = pk.env
    for it in items:
        cl = clutter_for(env, it, mates=None if mates is None else (lambda o, it=it: mates(it, o)))
        pin = best_pinch(pk.grip, cl, plan(pk, it), pk.table_z,
                         prefer=avoiding(prefer(env, it), list(failed)), clear_wall=clear_wall, max_push=max_push,
                         rim=rim)
        if pin is not None:
            return it, pin
    return None


def best_over(pk: Picker, items, plan, prefer, failed=(), mates=None):
    """The best pinch over ``items`` (``plan(pk, it)`` its candidates, ``prefer(env, it)`` its preference), away
    from the grasp points in ``failed`` (``mates`` as in ``first_over``): (item, pinch) or None."""
    env = pk.env
    best = None
    for it in items:
        cl = clutter_for(env, it, mates=None if mates is None else (lambda o, it=it: mates(it, o)))
        pin = best_pinch(pk.grip, cl, plan(pk, it), pk.table_z,
                         prefer=avoiding(prefer(env, it), list(failed)))
        if pin is not None and (best is None or pin.score > best[1].score):
            best = (it, pin)
    return best


# ── moving a part off the copies of a target, inside their bin (02 horizontal, 03) ──────────────────────────────
DIG_CANDIDATES = 400         # pinches per copy looked at to find what is in their way (evenly spread)
DIG_CLEAR = 0.003            # m, a moved part and the fingers this far over the rim while it is carried across:
                             # its lowest point stays within the bin's footprint and, mostly, within ContactBench's
                             # 10 mm over the rim, so it does not leave the bin
DIG_MARGIN = 0.003           # m, its footprint this far inside the rim where it is let go
DIG_STEP = 0.004             # m, the grid of places it may be let go
DIG_SPEED = 0.03             # m/s, how fast it is carried
DIG_OPEN = 0.004             # m, the fingers open by this past the hold to let it go, and at least to the opening
                             # they came down with; by this again while a part is still on a pad (02 horizontal fork
                             # n14, seed 0: a chopstick held with 3.4 and 2.0 N at a 2.4 mm gap stayed between the
                             # pads opened 4 mm past the hold, and went up with the hand out of the bin)
DIG_RELEASES = 3             # times the fingers open by DIG_OPEN more while a part is still on a pad


def in_the_way(pk: Picker, it, cands, limit: int = DIG_CANDIDATES) -> Counter:
    """For pinches ``cands`` on part ``it`` (at most ``limit`` of them, evenly spread): how many each other part
    blocks, by lying within CLEAR_PART of the fingers at the grasp pose or where the closing fingers would meet it
    ({label: count})."""
    env = pk.env
    others = [o for o in env.active() if o is not it]
    out: Counter = Counter()
    if not others or not cands:
        return out
    S = [env.item_surface(o) for o in others]
    lab = np.concatenate([np.full(len(s), k) for k, s in enumerate(S)])
    X_all = np.vstack(S)
    tree = cKDTree(X_all)
    step = max(1, len(cands) // limit)
    for pin in cands[::step]:
        X = pk.grip.world(pin.p, pin.a, pin.c, pin.gap, near=True)
        d, idx = tree.query(X, distance_upper_bound=CLEAR_PART)
        hit = set(lab[idx[np.isfinite(d)]].tolist())
        Q = X_all - pin.p
        A, C, W = Q @ pin.a, np.abs(Q @ pin.c), Q @ pin.w
        between = ((A > pk.grip.pad_a[0]) & (A < pk.grip.tip) & (np.abs(W) < pk.grip.pad_w)
                   & (C > 0.5 * pin.width - 0.0005) & (C < 0.5 * pin.gap + 0.0005))
        hit |= set(lab[between].tolist())
        for k in hit:
            out[others[k].label] += 1
    return out


def drop_spot(env, b, held, copies) -> np.ndarray:
    """The place in bin ``b`` (bin frame, x and y) where the parts ``held`` are let go: of a DIG_STEP grid over the
    bin's opening that keeps their footprint DIG_MARGIN inside the rim, the point farthest from ``copies`` (their
    centres of mass)."""
    g = b.geom
    P = env.to_bin(b, np.vstack([env.item_verts(o) for o in held]))
    half = 0.5 * (P.max(0) - P.min(0))
    lim = [max(0.0, float(g.half_width(ax, g.rim)) - float(half[ax]) - DIG_MARGIN) for ax in (0, 1)]
    xs = np.arange(-lim[0], lim[0] + 1e-9, DIG_STEP) if lim[0] > 0 else np.zeros(1)
    ys = np.arange(-lim[1], lim[1] + 1e-9, DIG_STEP) if lim[1] > 0 else np.zeros(1)
    G = np.array([(x, y) for x in xs for y in ys])
    C = np.array([env.to_bin(b, com_world(env, o))[0][:2] for o in copies]) if copies else np.zeros((1, 2))
    far = np.linalg.norm(G[:, None, :] - C[None, :, :], axis=2).min(1)
    return G[int(np.argmax(far))]


def let_go(pk: Picker, gap: float, step: float = DIG_OPEN, tries: int = DIG_RELEASES):
    """Open the fingers to ``gap`` or ``step`` past the hold, whichever is wider, then by ``step`` more while a part
    is still on a pad (at most ``tries`` times, and no wider than the gripper opens)."""
    env = pk.env
    yield from pk.open_to(min(max(pk.gap + step, gap), pk.grip.max_gap))
    yield from pk.hold(0.3)
    for _ in range(tries):
        if pk.gap >= pk.grip.max_gap or not any(max(env.pad_force(x)) > OTHER_N for x in env.active()):
            break
        yield from pk.open_to(min(pk.gap + step, pk.grip.max_gap))
        yield from pk.hold(0.2)


def dig(pk: Picker, b, plan_copy, plan_part, prefer, tried: Counter, clear_walls=(CLEAR_WALL,), tries: int = 2,
        max_push: float = np.inf, table: float | None = None, place_guard: float | None = None, **pinch):
    """Move parts off the copies of the target, inside bin ``b``: of the parts in the way of the copies' pinches
    (``plan_copy(pk, copy)``, ``in_the_way``; with none planned, those lying over a copy), the one in the way of the
    most that is not a copy, was tried fewer than ``tries`` times before (``tried``, by label) and has a clear pinch
    of its own (``plan_part(pk, part)``, ``prefer(env, part)``, the fingers each of ``clear_walls`` in turn from the
    walls, pushing into the others at most ``max_push``; other parts that are not copies may come along) is pinched
    (``pinch``: ``Picker.pinch``'s keywords), lifted until what is held and the fingers are DIG_CLEAR over the rim,
    carried over the place in the bin farthest from the copies (``drop_spot``) and let go (``let_go``): it falls onto
    the parts there.  ``table`` (m): instead, what is held is lifted until its lowest point is this over the rim and
    set down on a free place on the table (``place_on_table``, guarded at ``place_guard``), out of the copies' way
    for good (the task's expert puts it back later).  Returns whether one was tried."""
    env = pk.env
    copies = env.targets()
    rim = float(env.bin_pose(b)[0][2] + b.geom.rim)

    def mates(it, o) -> bool:
        return not env.is_target(o)
    count: Counter = Counter()
    for it in copies:
        count.update(in_the_way(pk, it, plan_copy(pk, it)))
    if not count:
        for it in copies:
            V = env.item_verts(it)
            for o in env.active():
                if o is not it and not env.is_target(o):
                    W = env.item_verts(o)
                    near = np.linalg.norm(W[:, None, :2] - V[None, ::8, :2], axis=2).min(1) < 0.008
                    if np.any(near & (W[:, 2] > float(V[:, 2].max()) - 0.002)):
                        count[o.label] += 1
    for lab, _ in count.most_common():
        o = next((x for x in env.active() if x.label == lab), None)
        if o is None or env.is_target(o) or tried[lab] >= tries:
            continue
        cands, cl = plan_part(pk, o), clutter_for(env, o, mates=lambda x, o=o: mates(o, x))
        pin = None
        for cw in clear_walls:
            pin = best_pinch(pk.grip, cl, cands, pk.table_z, prefer=prefer(env, o), clear_wall=cw, max_push=max_push,
                             rim=True)
            if pin is not None:
                break
        if pin is None:
            continue
        tried[lab] += 1
        if not (yield from pk.pinch(o, pin, mates=mates, **pinch)):
            return True
        held = [x for x in env.active() if max(env.pad_force(x)) > OTHER_N] or [o]
        if table is not None:
            yield from pk.lift(UP, max(0.03, rim + table - min(float(env.lowest(x)[2]) for x in held)))
            if pk.holds(o, mates):
                several = len([x for x in env.active() if max(env.pad_force(x)) > OTHER_N]) > 1
                yield from place_on_table(pk, o, low=0.010 if several else 0.003, guard=place_guard)
            yield from let_go(pk, pin.gap)
            yield from pk.glide(pk.p + UP * 0.04, pk.q, pk.gap, speed=0.05)
            return True
        low = min(min(float(env.lowest(x)[2]) for x in held),
                  pk.grip.lowest(pk.pilot.grasp_now(), pk.approach(), pk.closing(), pk.gap))
        yield from pk.lift(UP, max(0.0, rim + DIG_CLEAR - low))
        if pk.holds(o, mates):
            held = [x for x in env.active() if max(env.pad_force(x)) > OTHER_N] or [o]
            P = env.to_bin(b, np.vstack([env.item_verts(x) for x in held]))
            here = 0.5 * (P.min(0) + P.max(0))
            to = drop_spot(env, b, held, copies)
            d = env.from_bin(b, np.array([to[0], to[1], here[2]]))[0] - env.from_bin(b, here)[0]
            yield from pk.guarded(pk.p + d, pk.gap, speed=DIG_SPEED, guard=GUARD_N)
        yield from let_go(pk, pin.gap)
        yield from pk.glide(pk.p + UP * 0.05, pk.q, pk.gap, speed=0.05)
        yield from pk.wait_still(list(env.active()), timeout=2.0)
        return True
    return False
