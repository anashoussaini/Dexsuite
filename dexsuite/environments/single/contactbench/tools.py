"""ContactBench tool tasks: a hand tool held in the gripper turns a fastener of the kit's toy assembly block.

``cb_tighten_screw_with_allen_key``     Tighten screw with Allen key (website task 13, paper task 13).
``cb_loosen_screw_with_allen_key``      Loosen screw with Allen key (website 14, paper 14).
``cb_tighten_screw_with_screwdriver``   Tighten screw with screwdriver (website 15, paper 15).
``cb_loosen_screw_with_screwdriver``    Loosen screw with screwdriver (website 16, paper 16).
``cb_tighten_nut_with_wrench``          Tighten nut with wrench (website 17, paper 17).
``cb_loosen_nut_with_wrench``           Loosen nut with wrench (website 18, paper 18).

    Name tokens of the tasks that tighten a screw: the kit's screw length ``l6p5`` (default) / ``l7p5`` (6.5 or 7.5
    revolutions of thread: ContactBench's "Required rotation amount"), e.g. ``cb_tighten_screw_with_allen_key-l7p5``.
    The loosening tasks have no variants (the kit's 7.5-revolution screw, ContactBench's).
    Name tokens of ``cb_tighten_nut_with_wrench``: the kit's bolt ``l7`` (default) / ``l8`` / ``l9`` (7, 8, 9
    revolutions of thread, standing on its head on the table) / ``llong`` (the long bolt through the toy block),
    ContactBench's "Required rotation amount": the nut starts at the thread's start, 6.50 / 7.51 / 8.51 / 9.07 turns
    above its seat.  ``cb_loosen_nut_with_wrench`` has no variants (the long bolt through the block, ContactBench's
    bolt block).

The block is the kit's toy assembly block with the screw installed in its hole (``cb.installed("toy_assembly_block",
"", "screw-<l>")``): both halves and the captive nut are fixed on the table; the screw sits on its thread joint (a
slide along the screw axis and a hinge about it, coupled at the CAD lead) and carries the kit's screw friction
(``cb.ThreadFriction``: ContactBench's screw model, 1.5 mN m + 1.5 mN m per N of thread load, breakaway 0.7 x the
seating torque).  The screw's head has a 5.4 mm square socket; the Allen key's leg and the screwdriver's tip are
5.0 mm square.  Nothing joins the tool to the screw: the tool turns the screw only through the contacts of its
flats on the socket's flats, and the gripper holds the tool only by the pads' contact.

Start.  The tool starts pinched between the pads (an initial state, placed between the pads and squeezed at the
first physics step after the robot's reset).  To tighten, the screw sits in its hole on the start of the nut's
thread, its threads not yet engaged: the slide's upper end, where the CAD's threads stop overlapping (0.63 turns
above the seat for the 6.5-revolution screw, 1.63 for the 7.5).  Turned the tightening way it rides the helix
from the first degree, as ContactBench's screw does; it cannot be lifted out of the hole (the kit's installed pair
holds it on the thread axis).  To loosen, the screw starts seated with ContactBench's loosening preload (20 mN m of
breakaway above the running friction).  The block's centre and yaw are drawn from a band on the table.

Success (ContactBench's checks, appendix_tasks/_allen_key.py and _screwdriver_table.py):
* tightened: seated on its head (within 1 deg of the seat) after a seating torque of at least 24 mN m through the
  tool; loosened: backed off at least 180 deg from the seat after breaking the preload with more than 20 mN m;
* the holding test, run by the task once the robot has left and stopped: 5 mN m on the screw for 1 s the
  loosening way, then 1 s the tightening way; a tightened screw moves less than 1 deg in each, a loosened screw
  more than 5 deg in each;
* turned by the tool in the hand: both pads on the tool for 98 % of the turning, no contact between the robot itself
  and the block, less than 2 deg of turning without the tool on the screw (the holding test's turning is not
  counted, nor the part's coasting on after its torque is removed: a loosened nut dragged at 60 deg/s runs on
  3-5 deg on the kit's thread);
* the tool stayed seated: while it turned the screw, its tip was inside the socket (at least 1 mm deep), within
  1 mm of the screw axis and its flats within 15 deg of the socket's (no cam-out);
* the tool is still in the hand (pinched by both pads at the end and for 98 % of the episode, never on the table,
  its centre within 8 mm of its start in the hand frame: ContactBench's screwdriver_kept_in_hand);
* the tool is off the screw: no contact, its tip at least 10 mm above the head and 30 mm from it; the robot has
  moved at least 50 mm from where the tool last touched the screw, and has stopped (grasp point under 5 mm/s for
  the last second).

The nut tasks (ContactBench's wrench tasks, appendix_tasks/_wrench_hook.py, with the wrench in the hand as the
paper's task starts): the kit's installed bolt and nut (``cb.installed("bolt", "l7", "nut")``, the bolt fixed on the
table; or ``cb.installed("toy_assembly_block", "", "bolt-llong-nut")``), the nut on its thread joint with the kit's
thread friction.  The wrench is the kit's, with the planar-jaw collision asset
(``scripts/assets/contactbench/wrench_planar_jaw.py``: the kit's convex decomposition narrows the 16.10 mm jaw to
15.4 mm, so its 15.50 mm nut fitted only at the mouth); it is pinched across the shank at its balance point, 45 mm
from the nut's seat in the jaw, the fingertips 3 mm past its lower face.  Only the contacts of the jaw's faces on
the flats turn the nut.  To loosen, the nut starts seated with ContactBench's 20 mN m breakaway preload.  The
holding test is ContactBench's torque-limited drag (at most 5 mN m, its reference advancing at 60 deg/s, 1 s each
way).  Success: tightened, seated after a seating torque of at least 30 mN m through the wrench (ContactBench's
stall torque) and held within 1 deg each way while the drag saturates; loosened, backed off at least 90 deg after
the wrench broke the preload, and following the drag at least 30 deg the loosening way at under half the cap; the
jaw seated while it turned the nut (over at least 3 mm of the flats, the nut's axis within 1.5 mm of the throat's
centre, the faces within 10 deg of the flats), the wrench in the hand and never on the bolt or the block (under
0.05 N), and the shared checks above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import Axis, ContactBenchEnv, register_cb_task
from dexsuite.utils import contactbench as cb

DEG = math.pi / 180.0

SCREWS = Axis("Required rotation amount", {"l6p5": "l6p5", "l7p5": "l7p5"}, "l6p5",
              {"l6p5": "6.5 revolutions", "l7p5": "7.5 revolutions"})

# the block on the table: its centre and yaw (ContactBench's in-hand screw rows: the block's xy uniform +-75 mm,
# its yaw +-30 deg about 90 deg; the paper randomizes the real starts in a 0.15 m square)
BLOCK_XY = (0.50, 0.0)
BLOCK_XY_BAND = 0.075        # m, uniform in x and y
BLOCK_YAW = 90.0 * DEG
BLOCK_YAW_BAND = 30.0 * DEG  # rad, uniform

# ContactBench's screw checks (appendix_tasks/_allen_key.py, _screwdriver_table.py)
SEAT_TORQUE_MIN = 0.024      # N m through the tool while seated
BREAK_TORQUE_MIN = 0.020     # N m through the tool to break the loosening preload
BACKED_OFF_MIN = 180.0 * DEG
PROBE_TORQUE = 0.005         # N m (the kit's probe_tau_Nm, ContactBench's PROBE_TAU)
PROBE_WINDOW = 1.0           # s each way
HELD_MAX = 1.0 * DEG         # a tightened screw moves less than this in each window
FREE_MIN = 5.0 * DEG         # a loosened screw moves more than this in each window
PINCHED_FRAC = 0.98          # both pads on the tool for this share of the turning
PAD_TOUCH_N = 0.5            # N, a pad touches the tool
TOUCH_N = 0.05               # N, contact (robot or tool on the block)
TURN_FREE_MAX = 2.0 * DEG    # turning without the tool on the screw
COAST_STILL = 0.01 * DEG     # rad in a physics step: the part at rest again after the holding test's torque
SEATED_DEPTH = 0.001         # m, the tool's tip inside the socket while it turns the screw
OFF_AXIS_MAX = 0.001         # m
FLAT_ERR_MAX = 15.0 * DEG    # the tool's flats vs the socket's
UNSEATED_TURN_MAX = 1.0 * DEG
CLEAR_ABOVE = 0.010          # m, the tool's tip above the head
CLEAR_AWAY = 0.030           # m, the tool's tip from the head
MOVED_AWAY = 0.050           # m, the grasp point from where the tool last touched the screw
STOP_SPEED = 0.005           # m/s, the robot has stopped (grasp point)
STOP_JOINT_SPEED = 0.05      # rad/s, and no arm joint turns faster (a hand turning about its grasp point)
STOP_TIME = 1.0              # s
PROBE_SETTLE = 0.3           # s stopped and clear before the holding test starts
SPEED_TC = 0.05              # s, low-pass of the grasp point's speed
DRIFT_MAX = 0.008            # m, the tool centre's drift in the hand (ContactBench's screwdriver_kept_in_hand)

NUTS = Axis("Required rotation amount", {"l7": "l7", "l8": "l8", "l9": "l9", "llong": "llong"}, "l7",
            {"l7": "7 revolutions", "l8": "8 revolutions", "l9": "9 revolutions", "llong": "Long"})
NUT_HALF = 0.0035115         # m, the nut's half-thickness (manifest bounds): its top face from its link origin
LOOSE_NUT_PRELOAD = 0.020    # N m of breakaway above the running friction at the loosening start (ContactBench's
                             # LOOSE_PRELOAD; the kit's nut pairs carry no loosening preload)
NUT_SEAT_TORQUE_MIN = 0.030  # N m through the wrench while seated (ContactBench's TAU_TIGHT stall)
NUT_BACKED_OFF_MIN = 90.0 * DEG   # ContactBench: 0.9 x its 100 deg loosening target
NUT_FREE_MIN = 30.0 * DEG    # the drag's loosening way (ContactBench's FREE_MIN_DEG)
PROBE_RATE = 60.0 * DEG      # rad/s, the drag's reference (ContactBench's PROBE_RATE)
NUT_TOUCH_N = 0.001          # N, the wrench on the nut (the free nut takes 2-4 mN to turn; TOUCH_N is 50 mN)
NUT_ENGAGED = 0.003          # m, the jaw over this much of the flats while it turns the nut

#: the screws' half-length along their axis (manifest bounds): the head's top is this far from the link origin
SCREW_HALF = {"l6p5": 0.01175, "l7p5": 0.012925}
SOCKET_DEPTH = 0.0038        # m, the socket's square walls end 3.8 mm below the head's top (collision geometry)


# ── the tools in the hand ────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ToolGrip:
    """How a tool sits between the pads and where it drives.

    The hand frame is (a, b, c): a the approach (wrist to the grasp point), c the closing axis (left pad to right
    pad), b = a x c.  ``axes`` gives the tool frame's x, y, z axes as combinations of (a, b, c); ``grasp`` is the
    tool-frame point at the grasp point; ``tip`` the centre of the drive end's face and ``drive`` the direction from
    the tip into the tool (tool frame); ``flat`` a normal of the drive end's flats; ``width`` the pinched thickness."""

    asset: str
    axes: tuple
    grasp: tuple
    tip: tuple
    drive: tuple
    flat: tuple
    width: float
    file: str | None = None      # the tool's MJCF in its asset directory, if not the kit's

    def rotation(self, a, b, c):
        """(B, 3, 3) tool rotation from the hand frame's axes ((B, 3) each)."""
        basis = torch.stack([a, b, c], dim=-1)                       # columns a, b, c
        m = torch.tensor(self.axes, dtype=a.dtype, device=a.device)  # rows: tool x, y, z in (a, b, c)
        return basis @ m.T


# The Allen key lies flat between the pads, its long leg on the grasp axis with the drive end down and 45 mm below
# the grasp point (10 mm past the UMI's fingertips, which reach 35 mm), the short leg across the pads near their top:
# pinched over both legs, it cannot turn about the long leg in the hand (the short leg would have to leave the pads'
# plane).  Kit frame: the long leg's 5 x 5 mm box runs along x from the drive end at -33.75 mm, at y -15..-10 mm.
ALLEN_KEY = ToolGrip(
    asset="allen_key",
    axes=((-1, 0, 0), (0, 1, 0), (0, 0, 1)),     # x up the long leg (-a), y along the short leg (b), z across (c)
    grasp=(-0.03375 + 0.045, -0.0125, 0.0),
    tip=(-0.03375, -0.0125, 0.0),
    drive=(1.0, 0.0, 0.0),
    flat=(0.0, 1.0, 0.0),
    width=0.005,
)
# The screwdriver points down the grasp axis, the pads on the handle's flats (12 mm across) 95 mm from the tip
# (ContactBench's in-hand screwdriver grasp).  Kit frame: the tip at x +62.5 mm, the 5 x 5 mm shank from 12.6 mm.
SCREWDRIVER = ToolGrip(
    asset="screwdriver",
    axes=((1, 0, 0), (0, -1, 0), (0, 0, 1)),     # x down to the tip (a), z across (c)
    grasp=(0.0625 - 0.095, 0.0, 0.0),
    tip=(0.0625, 0.0, 0.0),
    drive=(-1.0, 0.0, 0.0),
    flat=(0.0, 1.0, 0.0),
    width=0.012,
)


# The wrench lies flat, pinched across the shank's width at its balance point (45 mm from the nut's seat in the
# jaw), the fingertips 3 mm past its lower face (ContactBench's wrench grasp: the shank's width takes the stroke's
# load on the pads' normal).  Kit frame: the jaw at +x (its throat's centre at (49.36, 1.04) mm, its faces 10 deg
# off the shank and 16.10 mm apart, their normal at -80 deg), the shank along x, the thickness along z (+-3.75 mm).
WRENCH = ToolGrip(
    asset="wrench",
    axes=((0, 1, 0), (0, 0, 1), (-1, 0, 0)),     # x along the shank to the jaw (b), y across (c), z up (-a)
    grasp=(0.00417, 0.0, 0.02825),               # the balance point, the grasp point 28.25 mm above the mid-plane
    tip=(0.049359, 0.001039, -0.00375),          # the throat's centre on the lower face
    drive=(0.0, 0.0, 1.0),
    flat=(math.cos(-80.0 * DEG), math.sin(-80.0 * DEG), 0.0),
    width=0.01196,                               # the shank's width at the balance point
    file="wrench_planar_jaw.xml",
)


@dataclass(frozen=True)
class ToolFile(cb.Variant):
    """A kit tool with its own MJCF file (``path``, in the asset's directory)."""

    path: str = ""

    def file(self, role: str | None = None):
        return cb.ROOT / self.asset / self.path


def quat_to_R(q: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) rotation matrices of (B, 4) wxyz quaternions."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def R_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(B, 4) wxyz quaternions of (B, 3, 3) rotation matrices."""
    out = []
    for m in R.reshape(-1, 3, 3).detach().cpu().double().numpy():
        t = np.trace(m)
        if t > 0:
            s = math.sqrt(t + 1.0) * 2
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        else:
            i = int(np.argmax(np.diag(m)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
            q = [0.0] * 4
            q[0] = (m[k, j] - m[j, k]) / s
            q[1 + i] = 0.25 * s
            q[1 + j] = (m[j, i] + m[i, j]) / s
            q[1 + k] = (m[k, i] + m[i, k]) / s
        out.append(q)
    return torch.tensor(out, dtype=R.dtype, device=R.device)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)


class HeldAtStart:
    """The tool pinched between the pads at the start of an episode.

    The robot's reset runs after the task's (it opens the gripper), so the tool is put in the hand at the first
    physics step after it: the fingers are set to touch the tool's faces, the tool is placed between them in its
    grip pose relative to the pads (at rest), and the finger drives are commanded ``squeeze`` N past the touch.
    That is the episode's initial state; from then on only the pads' contact holds the tool."""

    def __init__(self, env, part, grip: ToolGrip, squeeze: float):
        self.env, self.part, self.grip, self.squeeze = env, part, grip, float(squeeze)
        self.armed = False

    def reset(self, envs_idx=None) -> None:
        self.armed = True

    def pre_step(self) -> None:
        if not self.armed:
            return
        self.armed = False
        env, g = self.env, self.grip
        hand, ctrl = env.robot.hand_ent, env.robot.hand_ctrl
        B, dev = env._B, env.device
        left, right, gp, a, c = env.hand_frame()
        # finger drive -> pad gap (as Pilot): pad-centre separation = 2 q + q_c, the face gap that minus the pad's
        # thickness
        dofs = list(ctrl.dofs_idx)
        q_now = hand.get_dofs_position(dofs).reshape(B, -1).abs().mean(dim=1)
        sep = (right - left).norm(dim=-1)
        q_c = sep - 2 * q_now
        pad_t = env.pad_thickness()
        q_touch = (g.width + pad_t - q_c) / 2
        kp = float(env.GRIP_KP or 4000.0)
        q_cmd = (q_touch - self.squeeze / kp).clamp(min=0.0)
        hi = env.robot.gripper.q_hi.reshape(-1)
        sign = torch.tensor([1.0 if float(h) > 0 else -1.0 for h in hi], device=dev)
        pos = q_touch.reshape(B, 1) * sign
        tgt = q_cmd.reshape(B, 1) * sign
        if env.n_envs <= 1:
            pos, tgt = pos[0], tgt[0]
        hand.set_dofs_position(pos, dofs, zero_velocity=True)
        hand.control_dofs_position(tgt, dofs)
        b = torch.cross(a, c, dim=-1)
        R = g.rotation(a, b, c)
        p = gp - (R @ torch.tensor(g.grasp, dtype=R.dtype, device=dev).reshape(3, 1)).squeeze(-1)
        q = R_to_quat(R)
        if env.n_envs <= 1:
            p, q = p[0], q[0]
        self.part.entity.set_pos(p, zero_velocity=True)
        self.part.entity.set_quat(q, zero_velocity=True)

    def post_step(self) -> None:
        pass


class ScrewThread(cb.ThreadFriction):
    """The kit's thread friction with a preload restored at every episode start (``start_preload``, N m)."""

    def __init__(self, scene, entity, entry, start_preload: float | None = None):
        self.start_preload = start_preload
        super().__init__(scene, entity, entry, preload0=start_preload)

    def reset(self, envs_idx=None, preload: float | None = None) -> None:
        super().reset(envs_idx=envs_idx, preload=self.start_preload if preload is None else preload)


class HoldingProbe:
    """ContactBench's holding test, applied by the task: once ``ready`` holds (the part done, the robot clear and
    stopped), a torque of ``torque`` N m on the part's hinge for ``window`` s the loosening way (+), then the
    tightening way; the part's travel along the torque and its largest excursion in each window are recorded.
    Leaving ``ready`` aborts the test (the torque is removed); a finished test is not repeated until ``ready`` has
    dropped again.  ``coast``: the torque has been removed (the test ended or was aborted) and the part has not yet
    come to rest (it moved more than COAST_STILL in the last physics step)."""

    IDLE, LOOSEN, TIGHTEN, FINISHED = 0, 1, 2, 3

    def __init__(self, B: int, device, dt: float, torque: float = PROBE_TORQUE, window: float = PROBE_WINDOW):
        self.B, self.dt, self.torque, self.window = B, float(dt), float(torque), float(window)
        z = lambda *s, **k: torch.zeros(B, *s, device=device, **k)  # noqa: E731
        self.state = z(dtype=torch.long)
        self.t = z()
        self.q0 = z()
        self.peak = z(2)
        self.travel = z(2)
        self.done = z(dtype=torch.bool)
        self.n_done = z(dtype=torch.long)
        self.coast = z(dtype=torch.bool)
        self.q_last = z()

    def reset(self, idx) -> None:
        for v in (self.t, self.q0, self.peak, self.travel, self.q_last):
            v[idx] = 0.0
        self.state[idx] = self.IDLE
        self.done[idx] = False
        self.coast[idx] = False
        self.n_done[idx] = 0

    def _settle(self, was_running: torch.Tensor, q: torch.Tensor) -> None:
        """``coast`` from the step the torque is removed until the part has come to rest."""
        moved = (q - self.q_last).abs() > COAST_STILL
        self.coast = (self.coast | (was_running & ~self.running)) & moved
        self.q_last = q.clone()

    def step(self, ready: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Advance by one physics step (``q`` the part's hinge angle now); returns the torque for the next step."""
        s = self.state
        running = (s == self.LOOSEN) | (s == self.TIGHTEN)
        was = running.clone()
        s[(~ready) & (running | (s == self.FINISHED))] = self.IDLE
        start = ready & (s == self.IDLE)
        self.q0 = torch.where(start, q, self.q0)
        self.t = torch.where(start, torch.zeros_like(self.t), self.t)
        self.peak[start] = 0.0
        self.travel[start] = 0.0
        s[start] = self.LOOSEN
        for w, st, sign in ((0, self.LOOSEN, 1.0), (1, self.TIGHTEN, -1.0)):
            on = (s == st) & ~start
            d = q - self.q0
            self.peak[:, w] = torch.where(on, torch.maximum(self.peak[:, w], d.abs()), self.peak[:, w])
            self.travel[:, w] = torch.where(on, sign * d, self.travel[:, w])
        self.t = torch.where((s == self.LOOSEN) | (s == self.TIGHTEN), self.t + self.dt, self.t)
        end1 = (s == self.LOOSEN) & (self.t >= self.window)
        self.q0 = torch.where(end1, q, self.q0)
        self.t = torch.where(end1, torch.zeros_like(self.t), self.t)
        s[end1] = self.TIGHTEN
        end2 = (s == self.TIGHTEN) & (self.t >= self.window)
        s[end2] = self.FINISHED
        self.done |= end2
        self.n_done += end2.long()
        tau = torch.zeros(self.B, device=q.device)
        tau = torch.where(s == self.LOOSEN, torch.full_like(tau, self.torque), tau)
        tau = torch.where(s == self.TIGHTEN, torch.full_like(tau, -self.torque), tau)
        self._settle(was, q)
        return tau

    @property
    def running(self) -> torch.Tensor:
        return (self.state == self.LOOSEN) | (self.state == self.TIGHTEN)

    @property
    def busy(self) -> torch.Tensor:
        """The torque is on, or the part still coasts on from it."""
        return self.running | self.coast


class DragProbe(HoldingProbe):
    """ContactBench's holding test of the wrench tasks (``_wrench_hook.py``): a torque-limited drag on the part's
    hinge, its reference advancing at ``rate`` from the part's angle at each window's start (the loosening way, then
    the tightening way), the torque a PD on the reference clipped to ``torque``.  A tight part holds and the torque
    saturates; a loose part follows at a fraction of the cap.  Per window: the excursion and travel (as
    :class:`HoldingProbe`), the largest torque and the steps with the torque past half the cap."""

    KP = 0.03                    # N m/rad: the cap at 9.5 deg behind the reference
    KD = 2e-4                    # N m s/rad (the nut's hinge inertia is 1.2e-6 kg m^2: kd dt / I = 0.33)

    def __init__(self, B: int, device, dt: float, torque: float = PROBE_TORQUE, window: float = PROBE_WINDOW,
                 rate: float = PROBE_RATE):
        super().__init__(B, device, dt, torque, window)
        self.rate = float(rate)
        z = lambda *s: torch.zeros(B, *s, device=device)  # noqa: E731
        self.q_prev = z()
        self.tau_max = z(2)
        self.n_hi = z(2)
        self.n = z(2)

    def reset(self, idx) -> None:
        super().reset(idx)
        for v in (self.q_prev, self.tau_max, self.n_hi, self.n):
            v[idx] = 0.0

    def step(self, ready: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        s = self.state
        running = (s == self.LOOSEN) | (s == self.TIGHTEN)
        was = running.clone()
        s[(~ready) & (running | (s == self.FINISHED))] = self.IDLE
        start = ready & (s == self.IDLE)
        self.q0 = torch.where(start, q, self.q0)
        self.t = torch.where(start, torch.zeros_like(self.t), self.t)
        for v in (self.peak, self.travel, self.tau_max, self.n_hi, self.n):
            v[start] = 0.0
        s[start] = self.LOOSEN
        for w, st, sign in ((0, self.LOOSEN, 1.0), (1, self.TIGHTEN, -1.0)):
            on = (s == st) & ~start
            d = q - self.q0
            self.peak[:, w] = torch.where(on, torch.maximum(self.peak[:, w], d.abs()), self.peak[:, w])
            self.travel[:, w] = torch.where(on, sign * d, self.travel[:, w])
        self.t = torch.where((s == self.LOOSEN) | (s == self.TIGHTEN), self.t + self.dt, self.t)
        end1 = (s == self.LOOSEN) & (self.t >= self.window)
        self.q0 = torch.where(end1, q, self.q0)
        self.t = torch.where(end1, torch.zeros_like(self.t), self.t)
        s[end1] = self.TIGHTEN
        end2 = (s == self.TIGHTEN) & (self.t >= self.window)
        s[end2] = self.FINISHED
        self.done |= end2
        self.n_done += end2.long()
        qd = torch.where(start, torch.zeros_like(q), (q - self.q_prev) / self.dt)
        self.q_prev = q.clone()
        tau = torch.zeros(self.B, device=q.device)
        for w, st, sign in ((0, self.LOOSEN, 1.0), (1, self.TIGHTEN, -1.0)):
            on = s == st
            ref = self.q0 + sign * self.rate * self.t
            u = (self.KP * (ref - q) + self.KD * (sign * self.rate - qd)).clamp(-self.torque, self.torque)
            tau = torch.where(on, u, tau)
            self.tau_max[:, w] = torch.where(on, torch.maximum(self.tau_max[:, w], u.abs()), self.tau_max[:, w])
            self.n_hi[:, w] += (on & (u.abs() > 0.5 * self.torque)).float()
            self.n[:, w] += on.float()
        self._settle(was, q)
        return tau


# ── the base of the tool tasks ───────────────────────────────────────────────────────────────────────────────────
class ToolTask(ContactBenchEnv):
    """A tool task: the toy block with an installed fastener, a tool held in the hand, the holding test."""

    SKILLS = ("Extrinsic Contact Control", "Insertion and Alignment")
    HORIZON = 1200               # control steps: the paper's one-minute rollout limit at 20 Hz
    GRIP_KP, GRIP_FORCE = 5000.0, 40.0
    BATCH_DOFS_INFO = True       # the thread friction is per env
    GRIP: ToolGrip = ALLEN_KEY
    START_SQUEEZE = 10.0         # N per finger, commanded past the touch at the start (ContactBench's in-hand rows:
                                 # 9.5-12 N); the soft pads sink until the finger frames share the load, so it
                                 # measures 7-8 N per finger (``squeeze_on_tool``), 3-4 N of it on the pad
    PART_AXIS = 0                # the fastener's axis out of its seat: this column of its link's frame (the screw's x)
    FLAT_PERIOD = math.pi / 2    # the drive's symmetry (the square socket)
    SEATED_DEPTH = SEATED_DEPTH
    OFF_AXIS_MAX = OFF_AXIS_MAX
    FLAT_ERR_MAX = FLAT_ERR_MAX

    # ── the scene ──
    def pair_key(self) -> str:
        raise NotImplementedError

    def fastener_pair(self) -> cb.Installed:
        return cb.installed("toy_assembly_block", "", self.pair_key())

    def tool_variant(self):
        v = cb.variant(self.GRIP.asset)
        return v if self.GRIP.file is None else ToolFile(v.asset, v.name, v.kind, v.entry, self.GRIP.file)

    def make_probe(self) -> HoldingProbe:
        return HoldingProbe(self._B, self.device, self.SIM_DT)

    def draw_pose(self, r) -> tuple[float, float, float]:
        """The fastener's static part on the table: (dx, dy) off BLOCK_XY and its yaw."""
        dx, dy = r.uniform(-BLOCK_XY_BAND, BLOCK_XY_BAND, 2)
        return dx, dy, BLOCK_YAW + r.uniform(-BLOCK_YAW_BAND, BLOCK_YAW_BAND)

    def _build_scene(self) -> None:
        self.blk_v = self.fastener_pair()
        self.blk = self.add_part(self.blk_v, pos=(*BLOCK_XY, 0.0), yaw=BLOCK_YAW)
        self.tool = self.add_part(self.tool_variant(), pos=(0.3, 0.3, 0.3), fixed=False, role=None)

    def _after_build(self) -> None:
        super()._after_build()
        B, dev = self._B, self.device
        ent = self.blk.entity
        self.thread = ScrewThread(self.scene, ent, self.blk_v, start_preload=self.start_preload())
        self.blk.hooks.append(self.thread)
        self._hooks.append(self.thread)
        self.held = HeldAtStart(self, self.tool, self.GRIP, self.START_SQUEEZE)
        self._hooks.append(self.held)
        self._jz = ent.get_joint(self.blk_v.joints["slide"]).dofs_idx_local[0]
        self._jq = ent.get_joint(self.blk_v.joints["hinge"]).dofs_idx_local[0]
        self._part_link = ent.get_link(self.moving_link())
        self.probe = self.make_probe()
        self._g = {k: (e.geom_start, e.geom_end) for k, e in (
            ("tool", self.tool.entity), ("blk", self.blk.entity), ("hand", self.robot.hand_ent),
            ("arm", self.robot.arm_ent))}
        hand = self.robot.hand_ent
        pads = [hand.get_link(n) for n in self.robot.gripper.tactile_links]
        self._pad_links = [p.idx for p in pads]
        # each finger: its pad and the finger frame the pad sits on (the frame's hull reaches within 0.2 mm of the
        # pad's face, so a pad pressed into the tool sinks until the frame shares the load: about half of it)
        self._finger_links = [(p.idx, hand.links[p.parent_idx - hand.link_start].idx) for p in pads]
        self._tip = torch.tensor(self.GRIP.tip, device=dev)
        self._drive = torch.tensor(self.GRIP.drive, device=dev)
        self._flat = torch.tensor(self.GRIP.flat, device=dev)
        self._probe_tau = torch.zeros(B, device=dev)

    def start_preload(self) -> float | None:
        return None

    def moving_link(self) -> str:
        raise NotImplementedError

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy, yaw = self.draw_pose(r)
        self.place(self.blk, (BLOCK_XY[0] + dx, BLOCK_XY[1] + dy), yaw, envs_idx=envs_idx)
        cb.set_turns(self.blk.entity, self.blk_v, self.start_turns(), envs_idx=envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        dev = self.device
        if not hasattr(self, "_t_ep"):
            B = self._B
            z = lambda **k: torch.zeros(B, device=dev, **k)  # noqa: E731
            self._t_ep = z()
            self._gp_prev = torch.zeros(B, 3, device=dev)
            self._v_f = torch.zeros(B, 3, device=dev)
            self._still_t = z()
            self._turn_t = z()
            self._turn_pinched_t = z()
            self._turn_free = z()
            self._turn_unseated = z()
            self._robot_touch = z()
            self._tool_dropped = z(dtype=torch.bool)
            self._peak_drive = z()
            self._peak_seat_drive = z()
            self._off_axis = z()
            self._flat_err = z()
            self._last_touch_gp = torch.zeros(B, 3, device=dev)
            self._touched = z(dtype=torch.bool)
            self._q_prev = z()
            self._grip0 = torch.zeros(B, 3, device=dev)
            self._drift = z()
            self._held_t = z()
            self._peak_tool_part = z()
            self._tool_static = z()
            self._c = {}
        for v in (self._t_ep, self._still_t, self._turn_t, self._turn_pinched_t, self._turn_free,
                  self._turn_unseated, self._robot_touch, self._peak_drive, self._peak_seat_drive, self._off_axis,
                  self._flat_err, self._drift, self._held_t, self._peak_tool_part, self._tool_static):
            v[idx] = 0.0
        self._v_f[idx] = 0.0
        self._tool_dropped[idx] = False
        self._touched[idx] = False
        self._gp_prev[idx] = float("nan")
        self._grip0[idx] = float("nan")
        self._q_prev[idx] = float("nan")
        self.probe.reset(idx)
        self._probe_tau[idx] = 0.0
        self._apply_probe()

    def start_turns(self) -> float:
        raise NotImplementedError

    # ── measured state ──
    def hand_frame(self):
        """(left pad centre, right pad centre, grasp point, approach a, closing c), each (B, 3), from the pads and
        the wrist (the arm controller's end link)."""
        hand = self.robot.hand_ent
        pads = [hand.get_link(n).get_AABB().reshape(self._B, 2, 3).mean(dim=1)
                for n in self.robot.gripper.tactile_links]
        left, right = pads
        gp = 0.5 * (left + right)
        wrist = self.robot.arm_ctrl._link.get_pos().reshape(self._B, 3)
        a = _unit(gp - wrist)
        c = right - left
        c = _unit(c - a * (c * a).sum(-1, keepdim=True))
        return left, right, gp, a, c

    def pad_thickness(self) -> torch.Tensor:
        """(B,) the pads' thickness along the closing axis (m)."""
        hand = self.robot.hand_ent
        left, right, gp, a, c = self.hand_frame()
        out = []
        for n in self.robot.gripper.tactile_links:
            box = hand.get_link(n).get_AABB().reshape(self._B, 2, 3)
            out.append(((box[:, 1] - box[:, 0]) * c).sum(-1).abs())
        return torch.minimum(*out)

    def part_q(self) -> torch.Tensor:
        """(B,) the fastener's turn off its seat (rad, + = loosened; 0 = seated)."""
        return self.blk.entity.get_dofs_position([self._jq]).reshape(self._B)

    def part_rise(self) -> torch.Tensor:
        """(B,) the fastener's height above its seat (m)."""
        return self.blk.entity.get_dofs_position([self._jz]).reshape(self._B)

    def part_frame(self):
        """(B, 3) origin and (B, 3, 3) rotation of the fastener's link; its axis (column 0 for the screw) points out
        of the hole."""
        lk = self._part_link
        return lk.get_pos().reshape(self._B, 3), quat_to_R(lk.get_quat().reshape(self._B, 4))

    def tool_frame(self):
        e = self.tool.entity
        return e.get_pos().reshape(self._B, 3), quat_to_R(e.get_quat().reshape(self._B, 4))

    def tool_tip(self):
        """(B, 3) the drive end's centre, (B, 3) the drive axis (from the tip into the tool), (B, 3) a normal of the
        drive end's flats (world)."""
        p, R = self.tool_frame()
        return (p + (R @ self._tip.reshape(3, 1)).squeeze(-1), (R @ self._drive.reshape(3, 1)).squeeze(-1),
                (R @ self._flat.reshape(3, 1)).squeeze(-1))

    def _contacts(self) -> dict[str, torch.Tensor]:
        """This physics step's contact forces: the tool on the moving part (N) and its torque about the part's axis
        (N m, + = loosening), the tool on the rest of the block, each pad on the tool, the robot on the block, the
        tool on anything else (the table)."""
        B, dev = self._B, self.device
        c = self.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
        ga, gb = c["geom_a"].reshape(B, -1), c["geom_b"].reshape(B, -1)
        out = {k: torch.zeros(B, device=dev) for k in ("tool_part", "tool_block", "robot_block", "tool_other",
                                                         "tau", "pad0", "pad1", "finger0", "finger1")}
        if ga.shape[1] == 0:
            return out
        # (with several envs the rows past an env's contacts hold geom -1 and no force)
        la, lb = c["link_a"].reshape(B, -1), c["link_b"].reshape(B, -1)
        pos = c["position"].reshape(B, -1, 3).to(dev)
        f = c["force"].reshape(B, -1, 3).to(dev)          # the force on geom b

        def is_(g, k):
            lo, hi = self._g[k]
            return (g >= lo) & (g < hi)

        ta, tb = is_(ga, "tool"), is_(gb, "tool")
        ba, bb = is_(ga, "blk"), is_(gb, "blk")
        ha, hb = is_(ga, "hand") | is_(ga, "arm"), is_(gb, "hand") | is_(gb, "arm")
        fn = f.norm(dim=-1)
        part = self._part_link.idx
        # tool <-> block: the force on the block's geom
        tool_blk_ab = ta & bb
        tool_blk_ba = tb & ba
        f_blk = torch.where(tool_blk_ab.unsqueeze(-1), f, -f) * (tool_blk_ab | tool_blk_ba).unsqueeze(-1)
        on_part = (tool_blk_ab & (lb == part)) | (tool_blk_ba & (la == part))
        p0, R = self.part_frame()
        axis = R[:, :, self.PART_AXIS]
        tau = (torch.cross(pos - p0.unsqueeze(1), f_blk, dim=-1) * axis.unsqueeze(1)).sum(-1)
        out["tau"] = (tau * on_part).sum(-1)
        out["tool_part"] = (fn * on_part).sum(-1)
        out["tool_block"] = (fn * (tool_blk_ab | tool_blk_ba)).sum(-1)
        out["robot_block"] = (fn * ((ha & bb) | (hb & ba))).sum(-1)
        out["tool_other"] = (fn * ((ta & ~(hb | bb)) | (tb & ~(ha | ba)))).sum(-1)
        f_tool = torch.where(tb.unsqueeze(-1), f, -f)       # the force on the tool
        closing = self.hand_frame()[4]
        for i, (pad_l, frame_l) in enumerate(self._finger_links):
            pad = (ta & (lb == pad_l)) | (tb & (la == pad_l))
            frame = (ta & (lb == frame_l)) | (tb & (la == frame_l))
            out[f"pad{i}"] = (fn * pad).sum(-1)
            fin = (f_tool * (pad | frame).unsqueeze(-1)).sum(1)
            out[f"finger{i}"] = (fin * closing).sum(-1).abs()
        return out

    def drive_torque(self) -> torch.Tensor:
        """(B,) the torque of the tool on the fastener at the last physics step (N m, + = loosening way)."""
        return self._c.get("tau", torch.zeros(self._B, device=self.device))

    def tool_contact(self) -> torch.Tensor:
        """(B,) the tool's contact force on the fastener at the last physics step (N)."""
        return self._c.get("tool_part", torch.zeros(self._B, device=self.device))

    def pads_on_tool(self) -> torch.Tensor:
        """(B, 2) each pad's contact force on the tool at the last physics step (N)."""
        z = torch.zeros(self._B, device=self.device)
        return torch.stack([self._c.get("pad0", z), self._c.get("pad1", z)], dim=-1)

    def squeeze_on_tool(self) -> torch.Tensor:
        """(B, 2) each finger's squeeze on the tool at the last physics step: the contact force of its pad and of
        the finger frame under the pad along the closing axis (N; what a finger force sensor reads)."""
        z = torch.zeros(self._B, device=self.device)
        return torch.stack([self._c.get("finger0", z), self._c.get("finger1", z)], dim=-1)

    def _apply_probe(self) -> None:
        tau = self._probe_tau.reshape(self._B, 1)
        self.blk.entity.control_dofs_force(tau if self.n_envs > 1 else tau[0], [self._jq])

    # ── the episode's events (every physics step) ──
    def _track_tool(self, head: torch.Tensor, axis: torch.Tensor, socket_flat: torch.Tensor, q: torch.Tensor):
        """Events shared by the tool tasks: the tool's engagement and seating while the part turns, the robot's and
        the tool's contacts, the grasp point's speed.  ``head`` is the driven face's centre (the screw head's top),
        ``axis`` the part's axis out of the hole and ``socket_flat`` a normal of the drive's flats (each (B, 3))."""
        dt = self.SIM_DT
        c = self._contacts()
        self._c = c
        self._t_ep += dt
        left, right, gp, a, cl = self.hand_frame()
        tip, drive, flat_t = self.tool_tip()
        # the grasp point's speed (low-passed) and the time it has been still
        fresh = torch.isnan(self._gp_prev[:, 0])
        v = torch.where(fresh.unsqueeze(-1), torch.zeros_like(gp), (gp - self._gp_prev) / dt)
        self._v_f += (dt / (SPEED_TC + dt)) * (v - self._v_f)
        self._gp_prev = gp.clone()
        still = (self._v_f.norm(dim=-1) < STOP_SPEED) & (self.arm_speed() < STOP_JOINT_SPEED)
        self._still_t = torch.where(still, self._still_t + dt, torch.zeros_like(self._still_t))
        # the tool's slip in the hand: its centre (its frame's origin) in the hand frame against the start
        # (ContactBench's tool_centre_to_tcp_drift; the tip would count a tilt in the pads 2-3 x over)
        b = torch.cross(a, cl, dim=-1)
        rel = self.tool_frame()[0] - gp
        ctr_h = torch.stack([(rel * a).sum(-1), (rel * b).sum(-1), (rel * cl).sum(-1)], dim=-1)
        self._grip0 = torch.where(torch.isnan(self._grip0), ctr_h, self._grip0)
        self._drift = torch.maximum(self._drift, (ctr_h - self._grip0).norm(dim=-1))
        # the tool's tip against the drive: depth inside, distance off the axis, the flats' misalignment (mod 90)
        d = tip - head
        depth = -(d * axis).sum(-1)
        off = (d - axis * (d * axis).sum(-1, keepdim=True)).norm(dim=-1)
        ft = flat_t - axis * (flat_t * axis).sum(-1, keepdim=True)
        ang = torch.atan2((torch.cross(socket_flat, ft, dim=-1) * axis).sum(-1), (socket_flat * ft).sum(-1))
        P = self.FLAT_PERIOD
        flat_err = torch.remainder(ang + P / 2, P) - P / 2
        self._depth, self._off, self._flat_now = depth, off, flat_err
        # the part's turning: by the tool, with the pads on it, seated in the drive; never without the tool
        dq = torch.where(torch.isnan(self._q_prev), torch.zeros_like(q), q - self._q_prev)
        self._q_prev = q.clone()
        probing = self.probe.busy               # the holding test's torque, or the part coasting on from it
        turning = (dq.abs() > 0.01 * DEG) & ~probing
        seated_in = (depth >= self.SEATED_DEPTH) & (off <= self.OFF_AXIS_MAX) & (flat_err.abs() <= self.FLAT_ERR_MAX)
        touching = self.tool_on_part(c, seated_in)
        pinched = (c["pad0"] > PAD_TOUCH_N) & (c["pad1"] > PAD_TOUCH_N)
        self._turn_t += dt * turning
        self._held_t += dt * pinched
        self._peak_tool_part = torch.maximum(self._peak_tool_part, c["tool_part"])
        self._tool_static = torch.maximum(self._tool_static, c["tool_block"] - c["tool_part"])
        self._turn_pinched_t += dt * (turning & pinched)
        self._turn_free += dq.abs() * (~touching & ~probing)
        self._turn_unseated += dq.abs() * (turning & touching & ~seated_in)
        on = turning & touching
        self._off_axis = torch.where(on, torch.maximum(self._off_axis, off), self._off_axis)
        self._flat_err = torch.where(on, torch.maximum(self._flat_err, flat_err.abs()), self._flat_err)
        self._peak_drive = torch.where(touching, torch.maximum(self._peak_drive, c["tau"].abs()), self._peak_drive)
        self._robot_touch = torch.maximum(self._robot_touch, c["robot_block"])
        self._tool_dropped |= c["tool_other"] > TOUCH_N
        self._touched |= touching
        self._last_touch_gp = torch.where(touching.unsqueeze(-1), gp, self._last_touch_gp)
        self._gp_now = gp
        self._head_now = head
        self._tip_now = tip
        return touching

    def tool_on_part(self, c: dict[str, torch.Tensor], seated_in: torch.Tensor) -> torch.Tensor:
        """(B,) the tool is on the moving part this physics step: its contact force past TOUCH_N."""
        return c["tool_part"] > TOUCH_N

    def tool_clear(self) -> torch.Tensor:
        """(B,) the tool is off the part: no contact with the block, its tip CLEAR_ABOVE above the drive's face and
        CLEAR_AWAY from it; and the robot itself does not touch the block."""
        c = self._c
        d = self._tip_now - self._head_now
        return ((c["tool_block"] < TOUCH_N) & (c["robot_block"] < TOUCH_N) & (-self._depth >= CLEAR_ABOVE)
                & (d.norm(dim=-1) >= CLEAR_AWAY))

    def robot_stopped(self, t: float = STOP_TIME) -> torch.Tensor:
        return self._still_t >= t

    def moved_away(self) -> torch.Tensor:
        return self._touched & ((self._gp_now - self._last_touch_gp).norm(dim=-1) >= MOVED_AWAY)

    def tool_in_hand(self) -> torch.Tensor:
        c = self._c
        return ((c["pad0"] > PAD_TOUCH_N) & (c["pad1"] > PAD_TOUCH_N) & ~self._tool_dropped
                & (self._drift < DRIFT_MAX) & (self._held_t >= PINCHED_FRAC * self._t_ep))

    def _shared_criteria(self) -> dict[str, torch.Tensor]:
        turned = self._turn_t > 0
        return {
            "turned_by_tool_in_hand": (turned & (self._turn_pinched_t >= PINCHED_FRAC * self._turn_t)
                                       & (self._robot_touch < TOUCH_N) & (self._turn_free < TURN_FREE_MAX)),
            "tool_stayed_seated": turned & (self._turn_unseated < UNSEATED_TURN_MAX),
            "tool_kept_in_hand": self.tool_in_hand(),
            "tool_off_fastener": self.tool_clear(),
            "moved_away_and_stopped": self.moved_away() & self.robot_stopped(),
        }


class ScrewTask(ToolTask):
    """A screw task: the toy block with the kit's screw installed in its +x hole, turned by a tool in the hand."""

    TIGHTEN = True
    SEAT_TORQUE_MIN = SEAT_TORQUE_MIN
    BREAK_TORQUE_MIN = BREAK_TORQUE_MIN
    BACKED_OFF_MIN = BACKED_OFF_MIN
    LOOSE_SCREW = "l7p5"         # the loosening tasks' screw: 1.63 turns of thread above the seat, as ContactBench's
                                 # (1.71; the kit's l6p5 has 0.63, and the holding test's free turn after a 180 deg
                                 # back-off ran it into the slide's upper end, where the thread locks)

    def screw(self) -> str:
        if self.AXES:
            return self.value("Required rotation amount")
        return SCREWS.default if self.TIGHTEN else self.LOOSE_SCREW

    def pair_key(self) -> str:
        return f"screw-{self.screw()}"

    def moving_link(self) -> str:
        return "screw"

    def start_turns(self) -> float:
        return float(self.blk_v.thread["disengage_turns"]) if self.TIGHTEN else 0.0

    def start_preload(self) -> float | None:
        return None if self.TIGHTEN else float(self.blk_v.params["loose_preload0_Nm"])

    def _reset_task(self, envs_idx) -> None:
        super()._reset_task(envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        if not hasattr(self, "_q_max"):
            z = lambda **k: torch.zeros(self._B, device=self.device, **k)  # noqa: E731
            self._q_max = z()
            self._peak_loosen = z()
        self._q_max[idx] = 0.0
        self._peak_loosen[idx] = 0.0
        self.held.reset()

    # ── the screw ──
    def screw_head(self):
        """(B, 3) the centre of the screw head's top, (B, 3) the screw axis (out of the hole), (B, 3) a normal of
        the socket's flats."""
        p, R = self.part_frame()
        axis = R[:, :, 0]
        return p + axis * SCREW_HALF[self.screw()], axis, R[:, :, 1]

    def fastener_face(self):
        """(B, 3) the driven face's centre, (B, 3) the fastener's axis out of its seat, (B, 3) a normal of its
        flats."""
        return self.screw_head()

    def seated(self) -> torch.Tensor:
        """(B,) within the kit's seat tolerance (``seat_tol_deg``, 1 deg) of the seat, read on the fastener's turn as
        ContactBench reads it (``appendix_tasks/_allen_key.py``: ``degrees(q) >= -SEAT_TOL_DEG``).  The thread's own
        test (``ThreadFriction.seated``) reads the slide against that tolerance's rise (6.5 um), and the slide (a 1-2
        g part, no armature) jitters past it for a few physics steps while the turn stands still: on nut l8 seed 0 it
        dropped out four times after the tightening, the turn at -0.225 deg throughout, and one drop aborted the
        holding test 70 ms before its end."""
        return self.part_q() <= math.radians(float(self.thread.p["seat_tol_deg"]))

    def released(self) -> torch.Tensor:
        """(B,) the preload is gone (the screw has been turned back past the kit's release angle)."""
        return torch.as_tensor(self.thread.F_mem == 0.0, device=self.device).reshape(self._B)

    def _track(self) -> None:
        head, axis, flat = self.fastener_face()
        q = self.part_q()
        touching = self._track_tool(head, axis, flat, q)
        tau = self._c["tau"]
        seated = self.seated()
        self._q_max = torch.maximum(self._q_max, q)
        # the tightening torque is negative (the tightening way), the loosening torque positive
        self._peak_seat_drive = torch.where(touching & seated, torch.maximum(self._peak_seat_drive, -tau),
                                            self._peak_seat_drive)
        self._peak_loosen = torch.where(touching, torch.maximum(self._peak_loosen, tau), self._peak_loosen)
        done = self.screw_done()
        ready = done & self.tool_clear() & self.robot_stopped(PROBE_SETTLE)
        self._probe_tau = self.probe.step(ready, q)
        self._apply_probe()
        engaged = touching & (self._depth >= self.SEATED_DEPTH)
        self.reach_stage(1, engaged)
        if self.TIGHTEN:
            self.reach_stage(2, seated)
            self.reach_stage(3, done)
        else:
            self.reach_stage(2, self.released())
            self.reach_stage(3, done)
        self.reach_stage(4, done & self.tool_clear() & self.robot_stopped())
        self.reach_stage(5, self.probe_passed())

    def screw_done(self) -> torch.Tensor:
        """(B,) tightened (seated after the seating torque) or loosened (backed off, preload broken by the tool)."""
        if self.TIGHTEN:
            return self.seated() & (self._peak_seat_drive >= self.SEAT_TORQUE_MIN)
        return ((self._q_max >= self.BACKED_OFF_MIN) & self.released()
                & (self._peak_loosen > self.BREAK_TORQUE_MIN))

    def probe_passed(self) -> torch.Tensor:
        p = self.probe
        if self.TIGHTEN:
            return p.done & (p.peak < HELD_MAX).all(dim=-1)
        return p.done & (p.travel > FREE_MIN).all(dim=-1)

    def _criteria(self) -> dict[str, torch.Tensor]:
        if self.TIGHTEN:
            out = {"screw_tightened": self.screw_done(), "stationary_under_small_torque": self.probe_passed()}
        else:
            out = {"screw_loosened": self.screw_done(), "rotates_freely_under_small_torque": self.probe_passed()}
        out.update(self._shared_criteria())
        return out

    def _task_obs(self) -> dict[str, torch.Tensor]:
        head, axis, flat = self.screw_head()
        tip, drive, flat_t = self.tool_tip()
        B = self._B
        return {
            "screw_head": head,
            "screw_axis": axis,
            "socket_flat": flat,
            "screw_turn": self.part_q().reshape(B, 1),
            "tool_tip": tip,
            "tool_axis": drive,
            "tool_flat": flat_t,
            "drive_torque": self.drive_torque().reshape(B, 1),
        }


SCREW_STAGES_TIGHTEN = ("tool in the screw head", "screw seated", "seating torque reached",
                        "tool off the screw and robot stopped", "screw holds under the small torque")
SCREW_STAGES_LOOSEN = ("tool in the screw head", "preload broken", "screw backed off 180 deg",
                       "tool off the screw and robot stopped", "screw turns freely under the small torque")
TIGHTEN_SCREW = ("The screw is tightened and remains stationary when a small force is applied in an attempt to "
                 "rotate the screw. The robot movement stops after terminating the tightening motion, moving away "
                 "from, and breaking contact with the screw.")
LOOSEN_SCREW = ("The screw is loosened and can rotate freely when a small force is applied in an attempt to rotate "
                "the screw. The robot movement stops after terminating the loosening motion, moving away from, and "
                "breaking contact with the screw.")


@register_cb_task
class TightenScrewWithAllenKey(ScrewTask):
    """Tighten screw with Allen key: the key in the hand engages the screw head's socket and drives the screw down
    its thread onto its seat, tightens it, and leaves it.  Tokens: ``l6p5`` (default) ``l7p5``."""

    TASK = "tighten_screw_with_allen_key"
    NAME = "Tighten screw with Allen key"
    WEB_ID, PAPER_ID = "13", "13"
    SUCCESS_CRITERION = TIGHTEN_SCREW
    AXES = (SCREWS,)
    STAGES = SCREW_STAGES_TIGHTEN
    GRIP = ALLEN_KEY


@register_cb_task
class LoosenScrewWithAllenKey(ScrewTask):
    """Loosen screw with Allen key: the key breaks the seated screw's preload and backs it off its seat.  No
    variants (the kit's 7.5-revolution screw, ContactBench's)."""

    TASK = "loosen_screw_with_allen_key"
    NAME = "Loosen screw with Allen key"
    WEB_ID, PAPER_ID = "14", "14"
    SUCCESS_CRITERION = LOOSEN_SCREW
    STAGES = SCREW_STAGES_LOOSEN
    GRIP = ALLEN_KEY
    TIGHTEN = False


@register_cb_task
class TightenScrewWithScrewdriver(ScrewTask):
    """Tighten screw with screwdriver: the screwdriver's tip engages the screw head's socket and drives the screw
    down its thread onto its seat, tightens it, and leaves it.  Tokens: ``l6p5`` (default) ``l7p5``."""

    TASK = "tighten_screw_with_screwdriver"
    NAME = "Tighten screw with screwdriver"
    WEB_ID, PAPER_ID = "15", "15"
    SUCCESS_CRITERION = TIGHTEN_SCREW
    AXES = (SCREWS,)
    STAGES = SCREW_STAGES_TIGHTEN
    GRIP = SCREWDRIVER
    START_SQUEEZE = 12.0         # N per pad (ContactBench's screwdriver rows: 11-12 N)


@register_cb_task
class LoosenScrewWithScrewdriver(ScrewTask):
    """Loosen screw with screwdriver: the screwdriver breaks the seated screw's preload and backs it off its seat.
    No variants (the kit's 7.5-revolution screw, ContactBench's)."""

    TASK = "loosen_screw_with_screwdriver"
    NAME = "Loosen screw with screwdriver"
    WEB_ID, PAPER_ID = "16", "16"
    SUCCESS_CRITERION = LOOSEN_SCREW
    STAGES = SCREW_STAGES_LOOSEN
    GRIP = SCREWDRIVER
    START_SQUEEZE = 12.0
    TIGHTEN = False


# ── the nut tasks ────────────────────────────────────────────────────────────────────────────────────────────────
class NutTask(ScrewTask):
    """A nut task: the kit's nut on its bolt (on the table, or through the toy block), turned by the wrench in the
    hand."""

    GRIP = WRENCH
    START_SQUEEZE = 10.0
    PART_AXIS = 2                # the nut's thread axis: its link's z (up, out of the seat)
    FLAT_PERIOD = math.pi / 3    # the hex
    SEATED_DEPTH = NUT_ENGAGED
    OFF_AXIS_MAX = 0.0015        # the nut's axis off the throat's centre (the faces reach 4.5 mm either side of it)
    FLAT_ERR_MAX = 10.0 * DEG    # the jaw's faces vs the flats (in the jaw's 0.6 mm clearance the nut turns 4 deg)
    SEAT_TORQUE_MIN = NUT_SEAT_TORQUE_MIN
    BACKED_OFF_MIN = NUT_BACKED_OFF_MIN
    LOOSE_BOLT = "llong"         # the loosening task's bolt: through the block (ContactBench's bolt block)
    HORIZON = 6000               # control steps (300 s): the expert's stage times (docs/contactbench_tasks/tools.md)
                                 # put the long bolt's 9.07 turns at about 230 s; ContactBench's T_BUDGET is 150 s,
                                 # the paper's 60 s

    def bolt(self) -> str:
        if self.AXES:
            return self.value("Required rotation amount")
        return NUTS.default if self.TIGHTEN else self.LOOSE_BOLT

    def screw(self) -> str:
        return self.bolt()

    def pair_key(self) -> str:
        return "bolt-llong-nut" if self.bolt() == "llong" else "nut"

    def fastener_pair(self) -> cb.Installed:
        if self.bolt() == "llong":
            return cb.installed("toy_assembly_block", "", "bolt-llong-nut")
        return cb.installed("bolt", self.bolt(), "nut")

    def moving_link(self) -> str:
        return "nut"

    def start_preload(self) -> float | None:
        return None if self.TIGHTEN else LOOSE_NUT_PRELOAD

    def draw_pose(self, r) -> tuple[float, float, float]:
        dx, dy = r.uniform(-BLOCK_XY_BAND, BLOCK_XY_BAND, 2)
        if self.bolt() == "llong":
            return dx, dy, BLOCK_YAW + r.uniform(-BLOCK_YAW_BAND, BLOCK_YAW_BAND)
        return dx, dy, r.uniform(0.0, 2.0 * math.pi)       # a bolt on its head: any yaw

    def make_probe(self) -> HoldingProbe:
        return DragProbe(self._B, self.device, self.SIM_DT)

    # ── the nut ──
    def fastener_face(self):
        """(B, 3) the centre of the nut's top face, (B, 3) its axis (up, out of the seat), (B, 3) a normal of its
        flats."""
        p, R = self.part_frame()
        axis = R[:, :, 2]
        return p + axis * NUT_HALF, axis, R[:, :, 1]

    def seat_height(self) -> torch.Tensor:
        """(B,) the height of the nut's seat (its lower face when seated: the bolt head's or the block's top)."""
        p, R = self.part_frame()
        return p[:, 2] - self.part_rise() * R[:, 2, 2] - NUT_HALF

    def tool_on_part(self, c: dict[str, torch.Tensor], seated_in: torch.Tensor) -> torch.Tensor:
        """(B,) the wrench is on the nut: in contact with it (past NUT_TOUCH_N), or its jaw seated on the flats.  The
        free nut runs down under 0.016 mN m (the kit's thread friction under its 0.95 g), so the jaw drives it with
        2-4 mN, below TOUCH_N; inside the seated jaw the nut turns at most 4 deg without its faces on the flats."""
        return (c["tool_part"] > NUT_TOUCH_N) | seated_in

    def wrench_clear(self) -> torch.Tensor:
        """(B,) the wrench never touched the bolt or the block (ContactBench: the jaw rides 1 mm above the block)."""
        return self._tool_static < TOUCH_N

    def probe_passed(self) -> torch.Tensor:
        p = self.probe
        if self.TIGHTEN:
            return p.done & (p.peak < HELD_MAX).all(dim=-1) & (p.tau_max > 0.9 * p.torque).all(dim=-1)
        return p.done & (p.travel[:, 0] >= NUT_FREE_MIN) & (p.n_hi[:, 0] <= 0.5 * p.n[:, 0])

    def _criteria(self) -> dict[str, torch.Tensor]:
        if self.TIGHTEN:
            out = {"nut_tightened": self.screw_done(), "stationary_under_small_torque": self.probe_passed()}
        else:
            out = {"nut_loosened": self.screw_done(), "rotates_freely_under_small_torque": self.probe_passed()}
        out.update(self._shared_criteria())
        out["wrench_clear_of_the_bolt"] = self.wrench_clear()
        return out

    def _task_obs(self) -> dict[str, torch.Tensor]:
        top, axis, flat = self.fastener_face()
        tip, drive, flat_t = self.tool_tip()
        B = self._B
        return {
            "nut_top": top,
            "nut_axis": axis,
            "nut_flat": flat,
            "nut_turn": self.part_q().reshape(B, 1),
            "seat_height": self.seat_height().reshape(B, 1),
            "jaw": tip,
            "jaw_axis": drive,
            "jaw_face": flat_t,
            "drive_torque": self.drive_torque().reshape(B, 1),
        }


NUT_STAGES_TIGHTEN = ("wrench on the nut", "nut seated", "tightening torque reached",
                      "wrench off the nut and robot stopped", "nut holds under the small torque")
NUT_STAGES_LOOSEN = ("wrench on the nut", "preload broken", "nut backed off 90 deg",
                     "wrench off the nut and robot stopped", "nut follows the small torque")
TIGHTEN_NUT = ("The nut is tightened and remains stationary when a small force is applied in an attempt to rotate "
               "the nut. The robot movement stops after terminating the tightening motion, moving away from, and "
               "breaking contact with the nut.")
LOOSEN_NUT = ("The nut is loosened and can rotate freely when a small force is applied in an attempt to rotate the "
              "nut. The robot movement stops after terminating the loosening motion, moving away from, and breaking "
              "contact with the nut.")


@register_cb_task
class TightenNutWithWrench(NutTask):
    """Tighten nut with wrench: the wrench in the hand runs the nut down the bolt's thread in strokes re-seated on
    its flats, tightens it on its seat, and leaves it.  Tokens: ``l7`` (default) ``l8`` ``l9`` ``llong``."""

    TASK = "tighten_nut_with_wrench"
    NAME = "Tighten nut with wrench"
    WEB_ID, PAPER_ID = "17", "17"
    SUCCESS_CRITERION = TIGHTEN_NUT
    AXES = (NUTS,)
    STAGES = NUT_STAGES_TIGHTEN


@register_cb_task
class LoosenNutWithWrench(NutTask):
    """Loosen nut with wrench: the wrench breaks the seated nut's preload and backs it off its seat.  No variants
    (the long bolt through the toy block, ContactBench's bolt block)."""

    TASK = "loosen_nut_with_wrench"
    NAME = "Loosen nut with wrench"
    WEB_ID, PAPER_ID = "18", "18"
    SUCCESS_CRITERION = LOOSEN_NUT
    STAGES = NUT_STAGES_LOOSEN
    TIGHTEN = False
