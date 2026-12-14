"""ContactBench in-hand tasks: 11 ``in_hand_repose`` and 12 ``in_hand_grasp_transition``.

ContactBench (website and paper tasks 11 and 12, paper Sec. III-A) has no simulation of these two tasks: they rely
"on controlled sliding and rolling inside the grasp, which depends on pad friction and compliance that are not
calibrated in this simulation".  Here they run on the UMI pad model every ContactBench task shares (see
:mod:`._base`, "Gripper.": pad friction 1.4, the pad time constant, Genesis's no-slip pass, the pads' torsional
friction), and success comes from the object's pose measured relative to the pads.

The task.  The object starts pinched between the pads, across the fingers.  The robot turns it in the hand until it
is in the variant's desired pose (task 11) or grasp type (task 12) relative to the pads, and holds it there.  It may
push the object on the table, let it turn under gravity in a light grip, or let it slip; it may not drop it, put it
down or re-grasp it.  Opening the pads off the object for more than DROP_S fails ``held_throughout`` for good.

The pads' frame.  o is the centre between the two pads, a the approach (towards the fingertips), c the closing axis
(left pad to right pad) and b = c x a.  :meth:`InHandTask.in_hand` measures, from the pads' and the object's poses:

* ``theta``: the object's reference axis (``Held.axis``, towards its leading end) from a, about c;
* ``plane``: that axis's angle out of the pads' plane (a, b);
* ``face``: a flat object's face normal from c (its faces against the pads' faces);
* ``root_out``: how far the object's root point (``Held.root``) is past the fingertips, along a;
* ``overlap`` (task 12): the length, along a, of the part of the handle's centreline (the segment ``Held.handle``)
  that lies between the pads: inside their outline in the (a, b) plane, 2 ``pad_half_a`` by 2 ``pad_half_b``.

Desired pose (task 11): the axis along the fingers (|theta| <= THETA_TOL, plane <= PLANE_TOL, a flat object's faces
within PLANE_TOL of the pads'), the object pointing out of the hand with its leading part past the fingertips:

* Key 1 (``key1``): pinched by the bow, the whole blade (from the bow's shoulder) past the fingertips: the pose for
  pushing it into the lock.
* USB (``usb``): pinched by the body, the plug and 2.5 mm of the body past the fingertips: the pose for a USB slot.
* Screw (``screw``): pinched by the head, at least half the shank past the fingertips: the pose for starting it in
  a hole.

Grasp type (task 12), after the GRASP taxonomy (Feix et al. 2016, the paper's [39]).  The start is a palmar pinch
(Feix 9): the tool across the fingers, pinched near the pads' tips over the width of its handle.  The goal is a
parallel extension (Feix 22): the tool along the fingers (theta, plane and face as above), its handle between the
pads over at least ``Held.overlap`` = 30 mm of its length (most of the pads' 67 mm), and its working end out past the
fingertips:

* Allen key (``allen``): the long leg between the pads, its end at least 15 mm past the fingertips (to reach a
  screw head);
* Screwdriver (``screwdriver``): the handle between the pads, the shaft from the collar on past the fingertips;
* Wrench (``wrench``): the handle between the pads, the jaw past the fingertips.

Checks (``info["criteria"]``, success is all of them):

* ``held_throughout``: both pads touch the object (more than PAD_TOUCH_N) at every physics step since the reset;
  contact gaps up to DROP_S are allowed.
* ``at_desired_pose`` (task 11) or ``desired_grasp_type`` (task 12): the pose above, now.
* ``stable_in_hand``: in that pose, held by the pads alone (no contact with the table or the floor), and still
  relative to the pads (theta and plane within STABLE_ANG, the grip point within STABLE_POS) for STABLE_S.

The start (:meth:`InHandTask._reset_task`, drawn from ``self._rng``): the pads' centre START_Z above the table,
uniform in the 0.15 m square around START_XY; the approach straight down, the closing axis yawed up to
START_YAW_BAND; the object's axis START_THETA off the approach in the pads' plane, either way, with either face on
the left pad; the grip point ``Held.depth`` from the pads' centre towards the fingertips and up to ``Held.slide``
along the object.  The arm is set there and the fingers closed on the object with ``Held.squeeze`` per pad at the
reset's physics step (:class:`_InHandStart`, after the robot's own reset), so the pads' contact holds the object; it
is a free body, never welded.

The pads, the objects and the fences.  Friction is the larger of the two geoms' values: 1.4 between the pads and
these objects (the kit gives the objects 0.4-0.5), 1.0 between the objects and the table.  Measured in this scene,
with the base's no-slip pass: a pinch holds about 1.7 times the pad force along the object; an end pressed on the
table slides at 0.2-0.36 of the press; the torsional grip about c (an external torque on the object ramped at 5 mN m
per s until the object has turned 10 deg, 0.6 N per pad) is 23 mm times the pad force for the key, 31 mm for the
stick and 38 mm for the Allen key, the screwdriver and the wrench, about 10 mm of it the pads' torsional friction
(``_base.PadTorsion``, 5 mm per pad), and 10-20 mm for the screw's round head (0.6-0.05 N per pad), which each pad
touches at two points.  So gravity turns none of them: the screw (1.59 g, its centre of mass 5.4 mm from the pinch)
has at most 0.09 mN m about the pinch, which the pads' torsional friction holds above 8.4 mN per pad, and its weight
needs about 9 mN per pad to hold.  A push of the table on the far end turns the object in the pinch only if the
object leans past vertical away from its side of the approach, and further the shorter its lever: the screwdriver
(92 mm from the pinch) and the wrench (77 mm) turn that way with the hand tilted at most 78 deg; the key (38 mm),
the stick (31 mm) and the Allen key (34 mm) needed 100-115 deg for a start 90 deg off.  The scene therefore has two
fences, boards FENCE_H tall along x on either side of the start square: a fence's vertical face pushes at right
angles to an object hanging from the pinch.  A single push leaves the pads' contact free to pivot about its far end,
so the slipping pinch also carries the object sideways: 1-3 mm for the key and the stick, 9.5 mm for the screwdriver
on the table (which then lost a pad: 1 of 3 seeds), 25-31 mm for the Allen key on a face, whose thin leg left the
pads for its short leg (4 of 4 seeds), and with the pads' torsional friction 16-19 mm for the wrench, on the table
or on a face, which leaves its handle's centreline outside the pads' outline (3 of 3 seeds each).  For the Allen key
and the screwdriver (a 5 mm leg, a 5 mm shaft) the fences have a groove along their faces, ``Held.groove`` = 6 mm
wide: with the far end 10 mm deep in it, the groove's two walls hold the end and the pads slip round the pinch's
centre.  The wrench's jaw, 16 mm across, goes astride a plain fence's 10 mm top instead.  The experts
(``scripts/contactbench/experts/in_hand_*.py``) turn the key, the stick and the screw on a fence's face, the Allen
key and the screwdriver in its groove and the wrench astride its top.

Objects.  The website lists "Key 1", "USB", "Screw" (11) and "Allen key", "Screwdriver", "Wrench" (12).  USB is the
kit's usb_stick_3 (37 x 20 x 10 mm, 2.8 g): stick 1 (20 mm long) leaves too little body to pinch behind its plug,
stick 2 (52 x 20 x 13 mm) and stick 4 (38.5 x 12 x 5 mm) would serve as well.  Screw is the kit's 6.5-revolution
screw (l6p5).  The horizon is the website's 60 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import genesis as gs
import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import (
    SIM_DT, TABLE_Z, Axis, ContactBenchEnv, register_cb_task)
from dexsuite.utils import contactbench as cb
from dexsuite.utils.articulation_utils import quat_rotate_wxyz

DEG = math.pi / 180.0


@dataclass(frozen=True)
class Held:
    """A kit object as the tasks hold it; points and directions in its body frame (m)."""

    asset: str
    variant: str | None
    axis: tuple            # the reference axis, towards the leading end (insertion or working end); unit
    normal: tuple          # the direction the pads close along at the grip (the object's thickness there); unit
    round: bool            # round about the axis: no face to put on the pads
    grip: tuple            # the point pinched at the start
    gap: float             # the object's thickness at the grip
    tip: tuple             # the far end of the leading end
    root: tuple            # the point that must be past the fingertips in the goal ...
    clear: float           # ... by at least this much
    depth: tuple           # start: the grip point this far from the pads' centre towards the fingertips (lo, hi)
    slide: float = 0.0     # start: the grip point moved along the axis by up to this much, either way
    squeeze: float = 2.0   # start: N per pad
    handle: tuple = ()     # task 12: the segment that must lie between the pads in the goal ...
    overlap: float = 0.0   # ... over at least this length (along the approach)
    groove: float = 0.0    # the fences have a groove this wide along their faces (0: plain faces)


# Body-frame numbers from the kit's meshes (scripts/assets/contactbench): the key's bow spans x -24.9..-1.2 mm and
# its blade x -1.2..24.9; the stick's plug x 6.5..18.5 and its body x -18.5..6.5; the screw's head x 4.7..11.75 and
# its shank x -11.75..4.7; the Allen key's long leg x -33.75..28.75 at y -12.5 (5 mm square), its short leg at
# x 31.25; the screwdriver's handle x -62.5..2.55 (12 mm), its collar to x 12.56 and its tip at x 62.5; the wrench's
# handle x -56.5..17 (14.6 mm wide) and its jaw x 17..56.5 (7.5 mm thick).  The tools are pinched at the handle's
# middle, so that once along the fingers the handle already spans the pads.  The screw starts 22.5-25 mm deep (26-29
# until 2026-12-09): the repose expert's fence pivot slides its head 2-7 mm towards the fingertips, and a head that
# nears the pads' end tilts out of their plane or drops.
OBJECTS = {
    "key1": Held("key_1", None, axis=(1, 0, 0), normal=(0, 0, 1), round=False, grip=(-0.013, 0, 0), gap=0.0025,
                 tip=(0.02487, 0, 0), root=(-0.00124, 0, 0), clear=0.0, depth=(0.026, 0.029), slide=0.002),
    "usb": Held("usb_stick_3", None, axis=(1, 0, 0), normal=(0, 0, 1), round=False, grip=(-0.012, 0, 0), gap=0.010,
                tip=(0.0185, 0, 0), root=(0.004, 0, 0), clear=0.0, depth=(0.022, 0.026), slide=0.002),
    "screw": Held("screw", "l6p5", axis=(-1, 0, 0), normal=(0, 0, 1), round=True, grip=(0.00825, 0, 0), gap=0.015,
                  tip=(-0.01175, 0, 0), root=(-0.0035, 0, 0), clear=0.0, depth=(0.0225, 0.025)),
    "allen": Held("allen_key", None, axis=(-1, 0, 0), normal=(0, 0, 1), round=False, grip=(0.0, -0.0125, 0),
                  gap=0.005, tip=(-0.03375, -0.0125, 0), root=(-0.03375, -0.0125, 0), clear=0.015,
                  depth=(0.018, 0.022), slide=0.003, handle=((-0.03375, -0.0125, 0), (0.02875, -0.0125, 0)),
                  overlap=0.030, groove=0.006),
    "screwdriver": Held("screwdriver", None, axis=(1, 0, 0), normal=(0, 0, 1), round=True, grip=(-0.030, 0, 0),
                        gap=0.012, tip=(0.0625, 0, 0), root=(0.01256, 0, 0), clear=0.0, depth=(0.022, 0.026),
                        slide=0.003, handle=((-0.0625, 0, 0), (0.00255, 0, 0)), overlap=0.030, groove=0.006),
    "wrench": Held("wrench", None, axis=(1, 0, 0), normal=(0, 0, 1), round=False, grip=(-0.020, 0, 0), gap=0.0075,
                   tip=(0.0565, 0, 0), root=(0.017, 0, 0), clear=0.0, depth=(0.022, 0.026), slide=0.003,
                   handle=((-0.0565, 0, 0), (0.017, 0, 0)), overlap=0.030),
}

START_XY = (0.45, 0.0)         # m: the pads' centre over the table at the start ...
START_XY_BAND = 0.075          # m: ... uniform in a 0.15 m square (the paper's start band)
START_Z = 0.22                 # m above the table top
START_YAW_BAND = 30.0 * DEG    # the closing axis's yaw about +z, either way
START_THETA = (60.0 * DEG, 90.0 * DEG)   # the reference axis this far off the approach, either way
PARK_XY = (0.65, 0.35)         # m: where the object waits for the reset's physics step (off the hand's path)
FENCE_Y = 0.16                 # m: two fences stand on the table, their mid-planes at y = +-FENCE_Y ...
FENCE_X = (0.30, 0.62)         # m: ... along x over this range,
FENCE_T = 0.010                # m: this thick
FENCE_H = 0.040                # m: and this tall
FENCE_MU = 1.0                 # their friction: the table's (MuJoCo's default, which the vention table keeps)
GROOVE_T = 0.004               # m: the board in front of a grooved fence's face, this thick
PAD_TOUCH_N = 1e-3             # N: a pad touches the object
DROP_S = 0.10                  # s: both pads off the object longer than this is a drop
THETA_TOL = 10.0 * DEG         # the goal's axis from the approach (and out of the pads' plane, and face to face)
PLANE_TOL = 10.0 * DEG
STABLE_S = 1.0                 # s: held still at the goal this long
STABLE_ANG = 1.0 * DEG         # "still": theta and plane move less than this ...
STABLE_POS = 0.0005            # m: ... and the grip point less than this, relative to the pads


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    t = float(np.trace(R))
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


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _inside(s0: torch.Tensor, d: torch.Tensor, half: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The range of t for which |s0 + t d| <= half (empty when lo > hi)."""
    flat = d.abs() < 1e-9
    t0 = (-half - s0) / torch.where(flat, torch.ones_like(d), d)
    t1 = (half - s0) / torch.where(flat, torch.ones_like(d), d)
    big = torch.full_like(d, 1e9)
    inside = s0.abs() <= half
    lo = torch.where(flat, torch.where(inside, -big, big), torch.minimum(t0, t1))
    hi = torch.where(flat, torch.where(inside, big, -big), torch.maximum(t0, t1))
    return lo, hi


class _InHandStart:
    """Puts the arm at the start and the object between the pads at the reset's physics step, after the robot's
    own reset (which would otherwise send the arm home and open the fingers)."""

    def __init__(self, env):
        self.env, self.armed, self.idx = env, False, None

    def reset(self, envs_idx=None) -> None:
        self.armed, self.idx = True, envs_idx

    def pre_step(self) -> None:
        if self.armed:
            self.armed = False
            self.env._start_in_hand(self.idx)

    def post_step(self) -> None:
        pass


class InHandTask(ContactBenchEnv):
    """The shared in-hand task: the object pinched across the fingers at the start, the goal a pose relative to the
    pads (module docstring).  Subclasses set the object axis and GOAL, the name of the pose check."""

    SKILLS = ("In-hand Repositioning",)
    HORIZON = 1200                 # control steps: the website's 60 s at 20 Hz
    GOAL = "at_desired_pose"

    def held(self) -> Held:
        return OBJECTS[self.value("Object type")]

    def _build_scene(self) -> None:
        h = self.held()
        v = cb.variant(h.asset, h.variant) if h.variant else cb.variant(h.asset)
        self.obj = self.add_part(v, pos=(*PARK_XY, 0.05), fixed=False)
        x0, x1 = FENCE_X
        boards = [(FENCE_Y, FENCE_T)]
        if h.groove:
            boards.append((FENCE_Y - 0.5 * FENCE_T - h.groove - 0.5 * GROOVE_T, GROOVE_T))
        self._fence_ents = [
            self.scene.add_entity(
                gs.morphs.Box(pos=(0.5 * (x0 + x1), side * y, TABLE_Z + 0.5 * FENCE_H),
                              size=(x1 - x0, t, FENCE_H), fixed=True),
                material=gs.materials.Rigid(friction=FENCE_MU))
            for side in (1.0, -1.0) for y, t in boards]
        hook = _InHandStart(self)
        self.obj.hooks.append(hook)
        self._hooks.append(hook)

    def _after_build(self) -> None:
        super()._after_build()
        h, dev = self.held(), self.device
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
        self._ax_b, self._n_b, self._grip_b, self._root_b = f(h.axis), f(h.normal), f(h.grip), f(h.root)
        self._handle_b = f(h.handle) if h.handle else None
        hand = self.robot.hand_ent
        self._pads = [hand.get_link(n) for n in self.robot.gripper.tactile_links]
        self._pad_idx = [lk.idx for lk in self._pads]
        self._wrist = self.robot.arm_ctrl._link
        self._fdofs = list(range(hand.n_dofs))[-int(self.robot.gripper.dof):]
        self._fsign = [1.0 if float(v) > 0 else -1.0 for v in self.robot.gripper.q_hi.reshape(-1)]
        self.hand_geom = None
        self._theta0 = torch.zeros(self._B, device=dev)
        self._unpinched = torch.zeros(self._B, device=dev)
        self._dropped = torch.zeros(self._B, dtype=torch.bool, device=dev)
        self._settled = torch.zeros(self._B, device=dev)
        self._ref = None
        self._start = None

    # ── the hand ──
    def _measure_hand(self) -> None:
        """The pads' frame in the wrist frame, the pads' size and the fingertips' reach, read once with the arm at
        home (approach straight down)."""
        hand = self.robot.hand_ent
        boxes = [np.asarray(lk.get_AABB().reshape(-1, 2, 3)[0].cpu(), float) for lk in self._pads]
        pl, pr = (b.mean(0) for b in boxes)
        o = 0.5 * (pl + pr)
        wp = np.asarray(self._wrist.get_pos().reshape(-1, 3)[0].cpu(), float)
        Rw = _quat_to_mat(np.asarray(self._wrist.get_quat().reshape(-1, 4)[0].cpu(), float))
        c = (pr - pl) / np.linalg.norm(pr - pl)
        a = np.array([0.0, 0.0, -1.0])
        a = a - c * float(a @ c)
        a /= np.linalg.norm(a)
        b = np.cross(c, a)
        ext = boxes[0][1] - boxes[0][0]
        reach = 0.0
        for lk in hand.links:
            try:
                bb = np.asarray(lk.get_AABB().reshape(-1, 2, 3)[0].cpu(), float)
            except Exception:          # a link without collision geometry
                continue
            corners = np.array([[bb[i, 0], bb[j, 1], bb[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            reach = max(reach, float(((corners - o) @ a).max()))
        q = np.abs(np.asarray(hand.get_dofs_position().reshape(-1, hand.n_dofs)[0].cpu(), float)[self._fdofs]).mean()
        self.hand_geom = {
            "g_w": Rw.T @ (o - wp), "a_w": Rw.T @ a, "c_w": Rw.T @ c,
            "pad_half_a": 0.5 * float(abs(ext @ a)), "pad_half_b": 0.5 * float(abs(ext @ b)),
            "pad_t": float(abs(ext @ c)), "tip_reach": reach, "q_c": float(np.linalg.norm(pr - pl)) - 2.0 * q,
        }
        dev = self.device
        self._a_w = torch.tensor(self.hand_geom["a_w"], dtype=torch.float32, device=dev)
        self._c_w = torch.tensor(self.hand_geom["c_w"], dtype=torch.float32, device=dev)

    def pad_frame(self):
        """(B, 3) each: the pads' centre o, the approach a, b = c x a and the closing axis c, measured."""
        pl, pr = (lk.get_AABB().reshape(self._B, 2, 3).mean(dim=1) for lk in self._pads)
        wq = self._wrist.get_quat().reshape(self._B, 4)
        a = quat_rotate_wxyz(wq, self._a_w.expand(self._B, 3))
        c = quat_rotate_wxyz(wq, self._c_w.expand(self._B, 3))
        return 0.5 * (pl + pr), a, torch.cross(c, a, dim=-1), c

    def in_hand(self) -> dict[str, torch.Tensor]:
        """The object's pose relative to the pads, measured; (B,) each (module docstring).  ``grip_a/b/c`` is the
        start's grip point relative to o."""
        g = self.hand_geom
        o, a, b, c = self.pad_frame()
        ent = self.obj.entity
        p = ent.get_pos().reshape(self._B, 3)
        q = ent.get_quat().reshape(self._B, 4)
        rot = lambda v: quat_rotate_wxyz(q, v.expand(self._B, 3))
        dot = lambda u, v: (u * v).sum(-1)
        ax = rot(self._ax_b)
        gp = p + rot(self._grip_b) - o
        out = {
            "theta": torch.atan2(dot(ax, b), dot(ax, a)),
            "plane": torch.asin(dot(ax, c).abs().clamp(max=1.0)),
            "face": torch.acos(dot(rot(self._n_b), c).abs().clamp(max=1.0)),
            "grip_a": dot(gp, a), "grip_b": dot(gp, b), "grip_c": dot(gp, c),
            "root_out": dot(p + rot(self._root_b) - o, a) - g["tip_reach"],
        }
        if self._handle_b is not None:
            e0, e1 = (p + rot(self._handle_b[k]) - o for k in (0, 1))
            lo, hi = torch.zeros_like(out["theta"]), torch.ones_like(out["theta"])
            for u, half in ((a, g["pad_half_a"]), (b, g["pad_half_b"])):
                lo_u, hi_u = _inside(dot(e0, u), dot(e1 - e0, u), half)
                lo, hi = torch.maximum(lo, lo_u), torch.minimum(hi, hi_u)
            out["overlap"] = (hi - lo).clamp(min=0.0) * dot(e1 - e0, a).abs()
        return out

    def pad_object_force(self) -> torch.Tensor:
        """(B, 2) contact force between each pad and the object (N)."""
        out = torch.zeros(self._B, 2, device=self.device)
        cts = self.robot.hand_ent.get_contacts(with_entity=self.obj.entity)
        if not cts or "force_a" not in cts:
            return out
        f = torch.as_tensor(cts["force_a"], device=self.device).reshape(self._B, -1, 3).norm(dim=-1)
        if "valid_mask" in cts:
            f = f * torch.as_tensor(cts["valid_mask"], device=self.device).reshape(self._B, -1)
        la = torch.as_tensor(cts["link_a"], device=self.device).reshape(self._B, -1)
        lb = torch.as_tensor(cts["link_b"], device=self.device).reshape(self._B, -1)
        for k, idx in enumerate(self._pad_idx):
            out[:, k] = (f * ((la == idx) | (lb == idx)).float()).sum(dim=1)
        return out

    def fences(self) -> list[dict]:
        """The fences' faces towards the start square: ``n`` the face's normal, ``y`` its y, ``x`` its x range,
        ``top`` its top's z and ``groove`` the y of the groove's mid-plane (None without one) (m)."""
        w = self.held().groove
        return [{"n": np.array([0.0, -side, 0.0]), "y": side * (FENCE_Y - 0.5 * FENCE_T), "x": FENCE_X,
                 "top": TABLE_Z + FENCE_H, "groove": side * (FENCE_Y - 0.5 * FENCE_T - 0.5 * w) if w else None}
                for side in (1.0, -1.0)]

    def object_on_world(self) -> torch.Tensor:
        """(B,) contact force between the object and the table, the fences or the floor (N)."""
        out = torch.zeros(self._B, device=self.device)
        for ent in (self.arena.table_ent, self.arena.plane_ent, *self._fence_ents):
            if ent is None:
                continue
            cts = self.obj.entity.get_contacts(with_entity=ent)
            if not cts or "force_a" not in cts:
                continue
            f = torch.as_tensor(cts["force_a"], device=self.device).reshape(self._B, -1, 3).norm(dim=-1)
            if "valid_mask" in cts:
                f = f * torch.as_tensor(cts["valid_mask"], device=self.device).reshape(self._B, -1)
            out += f.sum(dim=1)
        return out

    # ── the start ──
    def _reset_task(self, envs_idx) -> None:
        n, r, h = self._n(envs_idx), self._rng, self.held()
        self._start = {
            "xy": np.array(START_XY) + r.uniform(-START_XY_BAND, START_XY_BAND, (n, 2)),
            "yaw": r.uniform(-START_YAW_BAND, START_YAW_BAND, n),
            "theta": r.choice([-1.0, 1.0], n) * r.uniform(*START_THETA, n),
            "flip": r.random(n) < 0.5,
            "depth": r.uniform(*h.depth, n),
            "slide": r.uniform(-h.slide, h.slide, n),
        }
        self.place(self.obj, PARK_XY, 0.0, envs_idx=envs_idx)

    def _rows(self, envs_idx) -> list[int]:
        return list(range(self._B)) if envs_idx is None else [int(i) for i in np.asarray(envs_idx).reshape(-1)]

    def _start_in_hand(self, envs_idx) -> None:
        """The start drawn in _reset_task: the arm by inverse kinematics (approach down, the closing axis at the
        drawn yaw), then the object between the pads."""
        if self.hand_geom is None:
            self._measure_hand()
        s, g, dev = self._start, self.hand_geom, self.device
        rows = self._rows(envs_idx)
        n = len(rows)
        arm = self.robot.arm_ent
        aw, cw = g["a_w"], g["c_w"]
        Rw_h = np.stack([aw, np.cross(cw, aw), cw], axis=1)
        pos, quat = [], []
        for k in range(n):
            yaw = float(s["yaw"][k])
            at, ct = np.array([0.0, 0.0, -1.0]), np.array([math.cos(yaw), math.sin(yaw), 0.0])
            Rw = np.stack([at, np.cross(ct, at), ct], axis=1) @ Rw_h.T
            o = np.array([s["xy"][k][0], s["xy"][k][1], TABLE_Z + START_Z])
            pos.append(o - Rw @ g["g_w"])
            quat.append(_mat_to_quat(Rw))
        pos = torch.tensor(np.array(pos), dtype=torch.float32, device=dev)
        quat = torch.tensor(np.array(quat), dtype=torch.float32, device=dev)
        home = self.robot.arm_ctrl.home_q.reshape(1, -1).to(dev)
        dofs = self.robot.arm_ctrl.dofs_idx
        if self.n_envs <= 1:
            qa = arm.inverse_kinematics(self._wrist, pos=pos[0], quat=quat[0], init_qpos=home[0])
            qa = qa.reshape(-1)[: len(dofs)]
        else:
            qa = arm.inverse_kinematics(self._wrist, pos=pos, quat=quat, init_qpos=home.repeat(n, 1),
                                        envs_idx=envs_idx)
            qa = qa.reshape(n, -1)[:, : len(dofs)]
        arm.set_dofs_position(qa, dofs, envs_idx=envs_idx, zero_velocity=True)
        arm.control_dofs_position(qa, dofs, envs_idx=envs_idx)
        self.place_in_hand(s["theta"], s["depth"], flip=s["flip"], slide=s["slide"], envs_idx=envs_idx)
        idx = torch.as_tensor(rows, dtype=torch.long, device=dev)
        self._theta0[idx] = torch.as_tensor(s["theta"], dtype=torch.float32, device=dev)
        self._unpinched[idx] = 0.0
        self._dropped[idx] = False
        self._settled[idx] = 0.0
        self._ref = None

    def place_in_hand(self, theta, depth, *, flip=False, slide=0.0, tilt=0.0, across=0.0, envs_idx=None) -> None:
        """Set the object between the pads where the hand is now and close the fingers on it with ``Held.squeeze``
        per pad (state set: the start, and the tests of the checks).  Scalars or one value per env row.

        theta: the reference axis from the approach in the pads' plane (rad); depth: the grip point this far from
        the pads' centre towards the fingertips (m); flip: the object's normal against the closing axis; slide: the
        grip point moved along the object's axis (m); tilt: the axis turned out of the pads' plane (rad); across: the
        grip point moved along b (m)."""
        if self.hand_geom is None:
            self._measure_hand()
        h, g, dev = self.held(), self.hand_geom, self.device
        rows = self._rows(envs_idx)
        n = len(rows)
        per = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (n,))
        theta, depth, flip, slide, tilt, across = (per(v) for v in (theta, depth, flip, slide, tilt, across))
        hand = self.robot.hand_ent
        half = 0.5 * (h.gap + g["pad_t"] - g["q_c"])
        tgt = half - h.squeeze / float(self.GRIP_KP)
        qf = torch.tensor([[half * sg for sg in self._fsign]] * n, dtype=torch.float32, device=dev)
        tf = torch.tensor([[tgt * sg for sg in self._fsign]] * n, dtype=torch.float32, device=dev)
        if self.n_envs <= 1:
            qf, tf = qf[0], tf[0]
        hand.set_dofs_position(qf, self._fdofs, envs_idx=envs_idx, zero_velocity=True)
        hand.control_dofs_position(tf, self._fdofs, envs_idx=envs_idx)
        o, a, b, c = (t.cpu().numpy() for t in self.pad_frame())
        ax_b, n_b = np.asarray(h.axis, float), np.asarray(h.normal, float)
        Rb = np.stack([ax_b, np.cross(n_b, ax_b), n_b], axis=1)
        P, Q = [], []
        for k, j in enumerate(rows):
            x = math.cos(tilt[k]) * (math.cos(theta[k]) * a[j] + math.sin(theta[k]) * b[j]) + math.sin(tilt[k]) * c[j]
            nrm = c[j] - x * float(x @ c[j])
            nrm = (-1.0 if flip[k] else 1.0) * nrm / np.linalg.norm(nrm)
            R = np.stack([x, np.cross(nrm, x), nrm], axis=1) @ Rb.T
            P.append(o[j] + depth[k] * a[j] + across[k] * b[j] - R @ (np.asarray(h.grip, float) + ax_b * slide[k]))
            Q.append(_mat_to_quat(R))
        P = torch.tensor(np.array(P), dtype=torch.float32, device=dev)
        Q = torch.tensor(np.array(Q), dtype=torch.float32, device=dev)
        if self.n_envs <= 1:
            P, Q = P[0], Q[0]
        ent = self.obj.entity
        ent.set_pos(P, envs_idx=envs_idx)
        ent.set_quat(Q, envs_idx=envs_idx)
        ent.set_dofs_velocity(torch.zeros((6,) if self.n_envs <= 1 else (n, 6), device=dev), envs_idx=envs_idx)

    # ── the checks ──
    def goal(self, ih: dict[str, torch.Tensor]) -> torch.Tensor:
        """(B,) the desired pose or grasp type, from :meth:`in_hand`."""
        h = self.held()
        ok = (ih["theta"].abs() <= THETA_TOL) & (ih["plane"] <= PLANE_TOL) & (ih["root_out"] >= h.clear)
        if not h.round:
            ok &= ih["face"] <= PLANE_TOL
        if "overlap" in ih:
            ok &= ih["overlap"] >= h.overlap
        return ok

    def _track(self) -> None:
        """Every physics step: the drop timer, the stillness at the goal, the stages."""
        if self.hand_geom is None:
            return
        pinched = (self.pad_object_force() > PAD_TOUCH_N).all(dim=1)
        self._unpinched = torch.where(pinched, torch.zeros_like(self._unpinched), self._unpinched + SIM_DT)
        self._dropped |= self._unpinched > DROP_S
        ih = self.in_hand()
        at_goal = self.goal(ih)
        pose = torch.stack([ih["theta"], ih["plane"], ih["grip_a"], ih["grip_b"]], dim=-1)
        if self._ref is None:
            self._ref = pose.clone()
        moved = ((pose[:, :2] - self._ref[:, :2]).abs() > STABLE_ANG).any(-1) \
            | ((pose[:, 2:] - self._ref[:, 2:]).abs() > STABLE_POS).any(-1)
        ok = at_goal & pinched & (self.object_on_world() <= 0.0) & ~moved
        self._settled = torch.where(ok, self._settled + SIM_DT, torch.zeros_like(self._settled))
        self._ref = torch.where((~ok).reshape(-1, 1), pose, self._ref)
        self.reach_stage(1, ih["theta"].abs() <= 0.5 * self._theta0.abs())
        self.reach_stage(2, at_goal)
        self.reach_stage(3, self._settled >= STABLE_S)

    def _criteria(self) -> dict[str, torch.Tensor]:
        if self.hand_geom is None:
            return {}
        return {"held_throughout": ~self._dropped, self.GOAL: self.goal(self.in_hand()),
                "stable_in_hand": self._settled >= STABLE_S}

    def _task_obs(self) -> dict[str, torch.Tensor]:
        ent = self.obj.entity
        out = {"object_pos": ent.get_pos().reshape(self._B, 3), "object_quat": ent.get_quat().reshape(self._B, 4)}
        if getattr(self, "hand_geom", None) is None:      # before the first reset measured the hand
            z = torch.zeros(self._B, 1, device=self.device)
            out.update({"in_hand_theta": z, "in_hand_plane": z, "in_hand_grip": z.repeat(1, 3),
                        "pad_object_force": z.repeat(1, 2)})
            return out
        ih = self.in_hand()
        out.update({"in_hand_theta": ih["theta"].reshape(-1, 1), "in_hand_plane": ih["plane"].reshape(-1, 1),
                    "in_hand_grip": torch.stack([ih["grip_a"], ih["grip_b"], ih["grip_c"]], dim=-1),
                    "pad_object_force": self.pad_object_force()})
        return out


OBJECT_TYPE_11 = Axis("Object type", {"key1": "key1", "usb": "usb", "screw": "screw"}, "key1",
                      {"key1": "Key 1", "usb": "USB", "screw": "Screw"})
OBJECT_TYPE_12 = Axis("Object type", {"allen": "allen", "screwdriver": "screwdriver", "wrench": "wrench"}, "allen",
                      {"allen": "Allen key", "screwdriver": "Screwdriver", "wrench": "Wrench"})


@register_cb_task
class InHandRepose(InHandTask):
    """Task 11: turn the held object into its desired pose relative to the pads.

    Name grammar ``cb_in_hand_repose-<object>``, ``<object>`` one of ``key1`` (Key 1, the default), ``usb`` (USB
    stick 3) and ``screw`` (the 6.5-revolution screw): 3 variants.  The desired pose of each is in the module
    docstring.
    """

    TASK = "in_hand_repose"
    NAME = "In-hand repose"
    WEB_ID, PAPER_ID = "11", "11"
    SUCCESS_CRITERION = ("The target object pose converges and stabilizes to the desired pose, and remains within the "
                         "robot end-effector throughout the execution without being dropped.")
    AXES = (OBJECT_TYPE_11,)
    GOAL = "at_desired_pose"
    STAGES = ("turned halfway", "at the desired pose", "stable at the desired pose")


@register_cb_task
class InHandGraspTransition(InHandTask):
    """Task 12: change the grasp on the held tool from a palmar pinch to a parallel extension.

    Name grammar ``cb_in_hand_grasp_transition-<object>``, ``<object>`` one of ``allen`` (Allen key, the default),
    ``screwdriver`` and ``wrench``: 3 variants.  Both grasp types are defined in the module docstring.
    """

    TASK = "in_hand_grasp_transition"
    NAME = "In-hand grasp transition"
    WEB_ID, PAPER_ID = "12", "12"
    SUCCESS_CRITERION = ("The target object pose converges and stabilizes with the desired grasp type, and remains "
                         "within the robot end-effector throughout the execution without being dropped.")
    AXES = (OBJECT_TYPE_12,)
    GOAL = "desired_grasp_type"
    STAGES = ("turned halfway", "in the desired grasp type", "stable in the desired grasp type")
